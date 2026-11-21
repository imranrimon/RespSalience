"""Train ONE fold-specific EfficientPhys flow extractor and write its fold-specific signal set.

Handoff section 2 (P0).  Replaces the flawed scripts/build_efficientphys_flow_cleanfold.py, which
extracted only each fold's TEST children into one shared directory and silently dropped children
without a cache entry.  Here, for outer fold k, ONE extractor k produces every signal that fold-k
models need (train, val and test, all 332 children); for inner fold (k, j), ONE inner extractor
produces the signals of the whole outer-training population of k, having never seen the
inner-validation children (or any outer-test child).

Frozen settings: outputs/rerun_cleanouter_v2/extractor_config_frozen.yaml (drift => STOP).
Training is the executed clean-build recipe verbatim (train_learned_extractor_pedrr.FULL_DEFAULTS,
air-400 BaseTrainer), minus the cache filter.  Extraction uses the FINAL-epoch weights (verified
equal to EfficientPhys_Epoch14.pth before any signal is written).

One fit per process (host RAM is the binding constraint on this machine):
    python scripts/rerun_v2/rv2_extractor.py --outer 0
    python scripts/rerun_v2/rv2_extractor.py --outer 0 --inner 2
    python scripts/rerun_v2/rv2_extractor.py --outer 0 --dry-run     # ID sets + checks only, no torch
Outputs: outputs/rerun_cleanouter_v2/extractors/<scope>/{provenance.json, DONE.json, extractor.log,
         extractor_rr_qc.csv, model/...} and data/pedrr_signals_learned_{outerfold,innerfold}/<scope dir>/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before torch/CUDA initialise
os.environ.setdefault("PEDRR_FLOW_WORKERS", "1")              # the cache is complete; never spawn a flow Pool

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import yaml                   # noqa: E402
import rv2_common as C        # noqa: E402

FROZEN = C.OUT / "extractor_config_frozen.yaml"
FINAL_EPOCH = 14              # 0-indexed final epoch of 15


# --------------------------------------------------------------------------------------------- #
def resolve(outer_k: int, inner_j: int | None, smoke_root: Path | None = None) -> dict:
    cohort = C.load_cohort()
    outer = C.load_outer_folds(cohort)
    if smoke_root is not None:          # mechanics test only: tiny ID sets, scratch outputs, never the real roots
        R = resolve(outer_k, inner_j)
        pick = lambda ids, n: sorted(ids)[:n]
        opt, mon = pick(R["opt"], 2), pick(R["mon"], 1)
        test_like = [s for s in R["extract"] if s not in R["opt"] and s not in R["mon"]][:1]
        extract = sorted(set(opt) | set(mon) | set(test_like))
        R.update({"opt": opt, "mon": mon, "extract": extract, "roles": {s: R["roles"][s] for s in extract},
                  "sig_dir": smoke_root / "signals" / R["sig_dir"].name, "run_dir": smoke_root / "extractors" / R["scope"],
                  "name": R["name"] + "_SMOKE"})
        return R
    if inner_j is None:
        scope = f"outer{outer_k}"
        opt, mon = outer[outer_k]["train"], outer[outer_k]["val"]
        extract = sorted(cohort["subject_id"])
        sig_dir = C.OUTER_SIG_ROOT / f"fold{outer_k}"
        roles = ({s: "train" for s in outer[outer_k]["train"]} | {s: "val" for s in outer[outer_k]["val"]}
                 | {s: "test" for s in outer[outer_k]["test"]})
    else:
        inner = C.load_inner_folds()
        s = C.inner_sets(outer_k, inner_j, outer, inner)
        scope = f"outer{outer_k}_inner{inner_j}"
        opt, mon, extract = s["extr_opt"], s["extr_mon"], s["extract"]
        sig_dir = C.INNER_SIG_ROOT / scope
        roles = ({x: "extr_opt" for x in opt} | {x: "extr_mon" for x in mon} | {x: "inner_val" for x in s["iv"]})
        C.assert_disjoint(s["iv"], opt + mon, f"{scope}: inner-validation children in inner extractor training")
    C.assert_disjoint(outer[outer_k]["test"], opt + mon, f"{scope}: outer-test children in extractor training")
    C.assert_disjoint(opt, mon, f"{scope}: optimisation vs monitoring")
    if inner_j is not None:
        C.assert_disjoint(outer[outer_k]["test"], extract, f"{scope}: inner extractor must not touch outer-test children")
    C.assert_same_ids(extract, list(roles), f"{scope}: role map covers the extraction set")
    return {"scope": scope, "outer": outer_k, "inner": inner_j, "cohort": cohort, "opt": sorted(opt),
            "mon": sorted(mon), "extract": sorted(extract), "roles": roles, "sig_dir": sig_dir,
            "run_dir": C.EXTRACTOR_ROOT / scope, "name": f"rv2_effphys_{scope}"}


def preflight_cache(ids, cohort) -> str:
    meta_p = C.CACHE_SUB / "meta.json"
    meta = json.load(open(meta_p, encoding="utf-8"))
    if meta["HASH"] != C.CACHE_HASH:
        C.stop("cache meta.json HASH differs from the frozen cache hash")
    indices = set(meta["PREPROCESSED_INDICES"])
    inv = pd.read_csv(C.OUT / "inventory" / "cache_files.csv").set_index("file")
    vid = dict(zip(cohort["subject_id"], cohort["video_id"]))
    bad = []
    for s in ids:
        idx = f"{s}_{vid[s]}"
        if idx not in indices:
            bad.append(f"{idx}: not in PREPROCESSED_INDICES"); continue
        for i in range(C.CHUNKS_PER_CLIP):
            for kind in ("input", "label"):
                f = C.CACHE_SUB / f"{idx}_{kind}_{i:03d}.npy"
                if not f.is_file():
                    bad.append(f"{f.name}: missing"); continue
                if f.name not in inv.index or int(inv.at[f.name, "size_bytes"]) != f.stat().st_size:
                    bad.append(f"{f.name}: size differs from frozen cache inventory")
        if (C.CACHE_SUB / f"{idx}_input_{C.CHUNKS_PER_CLIP:03d}.npy").exists():
            bad.append(f"{idx}: unexpected 9th chunk")
    if bad:
        C.stop(f"preprocessing cache check failed ({len(bad)} problems): {bad[:10]}")
    return C.sha256_file(meta_p)


def check_frozen(config: dict, p: dict, T) -> None:
    fz = yaml.safe_load(open(FROZEN, encoding="utf-8"))
    pre = config["TRAIN"]["DATA"][0]["PREPROCESS"]
    checks = {
        "model.name": (config["MODEL"]["NAME"], fz["model"]["name"]),
        "model.in_channels": (config["MODEL"]["IN_CHANNELS"], fz["model"]["in_channels"]),
        "model.frame_depth": (config["MODEL"]["FRAME_DEPTH"], fz["model"]["frame_depth"]),
        "model.img_size": (pre["DOWNSAMPLE_SIZE_BEFORE_TRAINING"][1], fz["model"]["img_size"]),
        "model.drop_rate": (config["MODEL"]["DROP_RATE"], fz["model"]["drop_rate"]),
        "training.seed": (config["SEED"], fz["training"]["seed"]),
        "training.epochs": (config["TRAIN"]["EPOCHES"], fz["training"]["epochs"]),
        "training.batch_size": (config["TRAIN"]["BATCH_SIZE"], fz["training"]["batch_size"]),
        "training.lr": (float(config["TRAIN"]["LR"]), float(fz["training"]["lr"])),
        "training.num_workers": (config["SYSTEM"]["NUM_WORKERS"], fz["training"]["num_workers"]),
        "training.pin_memory": (config["SYSTEM"]["PIN_MEMORY"], fz["training"]["pin_memory"]),
        "training.loss_band": ([T.PEDRR_LOW_HZ, T.PEDRR_HIGH_HZ], fz["training"]["loss_band_hz"]),
        "inference.batch_size": (config["INFERENCE"]["BATCH_SIZE"], fz["inference"]["batch_size"]),
        "preprocessing.chunk_length": (pre["CHUNK_LENGTH"], fz["preprocessing"]["chunk_length_frames"]),
        "preprocessing.downsample_before_preprocess": (pre["DOWNSAMPLE_SIZE_BEFORE_PREPROCESS"], fz["preprocessing"]["downsample_before_preprocess"]),
        "preprocessing.downsample_before_training": (pre["DOWNSAMPLE_SIZE_BEFORE_TRAINING"], fz["preprocessing"]["downsample_before_training"]),
        "preprocessing.of_method": (pre["OF_METHOD"], "coarse2fine"),
        "preprocessing.infant_region": (pre["INFANT_REGION"], "Body"),
        "preprocessing.data_normalize": (pre["DATA_NORMALIZE_TYPE"], "Standardized"),
        "preprocessing.flow_normalize": (pre["FLOW_NORMALIZE_TYPE"], "Standardized"),
        "preprocessing.label_normalize": (pre["LABEL_NORMALIZE_TYPE"], "DiffNormalized"),
        "checkpoint_policy": ("final_epoch", fz["checkpoint_policy"]["weights_used_for_extraction"]),
    }
    drift = {k: v for k, v in checks.items() if v[0] != v[1]}
    if drift:
        C.stop(f"extractor configuration drifts from the frozen settings: {drift}")
    if p["max_frames"] != 0 or p["train_limit"] or p["val_limit"] or p["test_limit"]:
        C.stop("subset limits must be 0 (full data)")


def loaded_subjects(ds) -> dict:
    """subject_id -> number of chunks actually loaded by an air-400 ConcatDataset."""
    out = {}
    for sub in ds.datasets:
        for path in sub.inputs:
            s = os.path.basename(path).split("_input_")[0].split("_")[0]
            out[s] = out.get(s, 0) + 1
    return out


def rel(p: Path) -> str:
    """Path relative to the project root when inside it (portable provenance), else absolute (smoke tests)."""
    try:
        return str(Path(p).resolve().relative_to(C.ROOT))
    except ValueError:
        return str(Path(p).resolve())


def move_aside(path: Path, scope: str) -> None:
    if path.exists():
        dest = path.parent / "_failed_attempts" / f"{path.name}_{dt.datetime.now():%Y%m%d-%H%M%S}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(dest))
        print(f"[{scope}] moved incomplete attempt {path} -> {dest}", flush=True)


# --------------------------------------------------------------------------------------------- #
def extract(trainer, loader, R, ckpt_sha, state_sha, train_hash, val_hash, logger):
    """Mirror of build_learned_flow_signals.extract_split (same forward, aggregation and
    post-processing), but strict: every child must be produced exactly once, every waveform must
    be finite / 1440 samples / non-constant, and nothing is overwritten."""
    import torch
    from collections import defaultdict
    dev = trainer.device
    preds, fs_map = defaultdict(list), {}
    trainer.model.eval()
    with torch.no_grad():
        for batch in loader:
            data, labels, subj_idx, _chunk, ds_names, fs_list = batch
            data, labels = data.to(dev), labels.to(dev)
            if trainer.model_name.lower() not in ["deepphys", "tscan"]:
                data = (data[:, :, :trainer.in_channels, ...] if trainer.do_optical_flow
                        else data[:, :, trainer.in_channels:, ...])
            N, D, Cc, H, W = data.shape
            data = data.view(N * D, Cc, H, W)
            labels = labels.view(-1, 1)
            valid = (data.shape[0] // trainer.base_len) * trainer.base_len
            data, labels = data[:valid], labels[:valid]
            if trainer.model_name.lower().startswith("efficientphys"):
                last = torch.unsqueeze(data[-1], 0).repeat(trainer.num_of_gpu, 1, 1, 1)
                data = torch.cat((data, last), 0)
            pred = trainer.model(data)
            sp, _sl, _dm, fm = trainer._aggregate_batch_by_subject(pred, labels, subj_idx, ds_names, fs_list)
            for s in sp:
                preds[s].extend(sp[s]); fs_map[s] = fm[s]

    cohort = R["cohort"].set_index("subject_id")
    produced = {k.rsplit("_", 1)[0]: k for k in preds}
    C.assert_same_ids(R["extract"], list(produced), f"{R['scope']}: extracted children")
    part = R["sig_dir"].with_name(R["sig_dir"].name + ".partial")
    if part.exists() or R["sig_dir"].exists():
        C.stop(f"signal directory already exists: {R['sig_dir']} (never overwritten)")
    part.mkdir(parents=True)
    rows, created = [], C.now_utc()
    for s in R["extract"]:
        key = produced[s]
        if len(preds[key]) != C.CHUNKS_PER_CLIP:
            C.stop(f"{s}: {len(preds[key])} chunk predictions (expected {C.CHUNKS_PER_CLIP})")
        if int(fs_map[key]) != C.FPS:
            C.stop(f"{s}: fs {fs_map[key]} != {C.FPS}")
        pred_subj = torch.cat(preds[key], 0).detach().cpu().numpy().astype(np.float64).flatten()
        processed, rr = trainer.post_processor.post_process(torch.from_numpy(pred_subj), fs=fs_map[key],
                                                            diff_flag=True, use_bandpass=True, eval_method="FFT")
        wave = np.asarray(processed, dtype=np.float32).flatten()
        if wave.size != C.SIGNAL_LEN or not np.all(np.isfinite(wave)) or float(np.std(wave)) <= 1e-8:
            C.stop(f"{s}: invalid waveform (len={wave.size}, finite={bool(np.all(np.isfinite(wave)))}, std={float(np.std(wave)):.3g})")
        vid = cohort.at[s, "video_id"]
        src = C.V3_DIR / C.signal_name(s, vid)
        if not src.is_file():
            C.stop(f"{s}: v3 source signal missing ({src})")
        z = dict(np.load(src, allow_pickle=True))
        if abs(float(z["gt"]) - float(cohort.at[s, "gt_rr_bpm"])) > 1e-6:
            C.stop(f"{s}: v3 gt {float(z['gt'])} != cohort RR {cohort.at[s, 'gt_rr_bpm']}")
        if float(z["age_months"]) != float(cohort.at[s, "age_months"]):
            C.stop(f"{s}: v3 age {float(z['age_months'])} != corrected age {cohort.at[s, 'age_months']}")
        if str(z["subject_id"]) != s or str(z["video_id"]) != vid:
            C.stop(f"{s}: v3 ID fields disagree ({z['subject_id']}, {z['video_id']})")
        z["flow"] = wave
        z["rv2_extractor_id"] = np.array(R["scope"])
        z["rv2_extractor_ckpt_sha256"] = np.array(ckpt_sha)
        z["rv2_extractor_state_sha256"] = np.array(state_sha)
        z["rv2_extractor_train_ids_sha256"] = np.array(train_hash)
        z["rv2_extractor_val_ids_sha256"] = np.array(val_hash)
        z["rv2_scope"] = np.array(R["roles"][s])
        z["rv2_created_utc"] = np.array(created)
        out = part / C.signal_name(s, vid)
        np.savez_compressed(out, **z)
        rows.append({"subject_id": s, "video_id": vid, "role": R["roles"][s], "extractor_fft_rr_bpm": float(rr),
                     "gt_rr_bpm": float(cohort.at[s, "gt_rr_bpm"]), "signal_file": out.name,
                     "signal_sha256": C.sha256_file(out)})
    os.replace(part, R["sig_dir"])
    qc = pd.DataFrame(rows)
    qc["abs_err"] = (qc["extractor_fft_rr_bpm"] - qc["gt_rr_bpm"]).abs()
    logger.info("extraction QC (extractor FFT-RR MAE by role): %s",
                qc.groupby("role")["abs_err"].mean().round(3).to_dict())
    return qc


# --------------------------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", type=int, required=True)
    ap.add_argument("--inner", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-free-ram-gb", type=float, default=3.0)
    ap.add_argument("--smoke-skip-train", action="store_true", help="smoke only: save initial weights instead of training")
    ap.add_argument("--smoke-root", default="", help="MECHANICS TEST ONLY: 1 epoch on 2-3 children, outputs under this "
                                                     "scratch dir; skips the frozen-config check; never a real result")
    a = ap.parse_args()
    if not (0 <= a.outer < C.N_FOLDS) or (a.inner is not None and not (0 <= a.inner < C.N_INNER)):
        C.stop("fold index out of range")
    smoke = Path(a.smoke_root).resolve() if a.smoke_root else None
    if smoke is not None and str(smoke).startswith(str(C.ROOT)):
        C.stop("--smoke-root must be outside the project tree")
    R = resolve(a.outer, a.inner, smoke)
    scope, run_dir = R["scope"], R["run_dir"]
    done = run_dir / "DONE.json"
    if done.exists():
        print(f"[{scope}] already complete ({done}); nothing to do", flush=True)
        return 0
    meta_sha_before = preflight_cache(sorted(set(R["opt"]) | set(R["mon"]) | set(R["extract"])), R["cohort"])
    plan = {k: len(R[k]) for k in ("opt", "mon", "extract")}
    print(f"[{scope}] ID sets OK {plan}; cache OK; signal dir -> {R['sig_dir']}", flush=True)
    if a.dry_run:
        return 0
    ram = C.free_ram_gb()
    if ram < a.min_free_ram_gb:
        C.stop(f"only {ram:.2f} GB host RAM free (< {a.min_free_ram_gb}); refusing to start (machine has hung before)")

    move_aside(run_dir, scope)
    move_aside(R["sig_dir"].with_name(R["sig_dir"].name + ".partial"), scope)
    if R["sig_dir"].exists():
        C.stop(f"{R['sig_dir']} exists without a DONE record for {scope}; inspect manually (never overwritten)")
    run_dir.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        handlers=[logging.FileHandler(run_dir / "extractor.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    logger = logging.getLogger("rv2_extractor")
    t_start = time.time()

    sys.path.insert(0, str(C.ROOT / "scripts"))
    import torch                                        # noqa: E402
    import train_learned_extractor_pedrr as T          # noqa: E402  (also puts external/air-400 on sys.path)
    import infer as air_infer                          # noqa: E402
    from trainers.base_trainer import BaseTrainer      # noqa: E402
    from loss.psdmse import PSDMSE                      # noqa: E402

    T.air_main.set_random_seeds(100)                    # exactly as the executed clean build, per fold
    combined_manifest, _bs, subject_gt = T.build_combined_manifest(False)
    cm = json.load(open(combined_manifest, encoding="utf-8"))
    cmi = {str(r["subject_id"]): r for r in cm}
    coh = R["cohort"].set_index("subject_id")
    for s in R["extract"]:
        if s not in cmi or int(cmi[s]["fs"]) != C.FPS or abs(float(cmi[s]["gt_rr_bpm"]) - float(coh.at[s, "gt_rr_bpm"])) > 1e-6:
            C.stop(f"combined manifest disagrees with the cohort for {s}")

    p = dict(T.FULL_DEFAULTS); p["train_limit"] = 0; p["val_limit"] = 0; p["test_limit"] = 0
    if smoke is not None:
        p["epochs"], p["batch"], p["infer_batch"] = 1, 1, 1      # mechanics only; minimal host memory

        def _ram_watchdog():                                       # never let a smoke test starve the host
            while True:
                if C.free_ram_gb() < 1.2:
                    print("[smoke] free RAM < 1.2 GB -> aborting smoke test", flush=True); os._exit(99)
                time.sleep(2)
        import threading
        threading.Thread(target=_ram_watchdog, daemon=True).start()
    final_epoch = int(p["epochs"]) - 1
    ss = {"train": list(R["opt"]), "val": list(R["mon"]), "test": list(R["extract"])}
    config = T.build_config(p, combined_manifest, ss, str(C.CACHE_ROOT), str(run_dir), R["name"])
    config["MODEL"]["NAME"] = "EfficientPhys"
    config["SYSTEM"]["PIN_MEMORY"] = False              # as the executed clean build
    if smoke is None:
        check_frozen(config, p, T)
        if final_epoch != FINAL_EPOCH:
            C.stop("final epoch index drifted")
    T.air_main.listify_datasets(config)
    datasets = T.air_main.get_split_datasets(config, {T.DATASET_NAME: T.PedRRDataset})
    for split, req in (("TRAIN", R["opt"]), ("VALID", R["mon"]), ("TEST", R["extract"])):
        got = loaded_subjects(datasets[split])
        C.assert_same_ids(req, list(got), f"{scope}: {split} dataset subjects")
        badn = {s: n for s, n in got.items() if n != C.CHUNKS_PER_CLIP}
        if badn:
            C.stop(f"{scope}: {split} chunk counts != {C.CHUNKS_PER_CLIP}: {list(badn.items())[:5]}")
    if C.sha256_file(C.CACHE_SUB / "meta.json") != meta_sha_before:
        C.stop(f"{scope}: cache meta.json changed during dataset construction (a clip was re-preprocessed)")
    train_loader, val_loader, test_loader = T.build_loaders(config, datasets, int(p["seed"]))
    model = air_infer.build_model(config, logger)
    trainer = BaseTrainer(model=model, config=config, train_loader=train_loader,
                          val_loader=val_loader, test_loader=test_loader)
    trainer.criterion[T.DATASET_NAME] = PSDMSE(high_pass=T.PEDRR_HIGH_HZ, low_pass=T.PEDRR_LOW_HZ)
    trainer.post_processor = T.PedRRPostProcessor(T.PEDRR_LOW_HZ, T.PEDRR_HIGH_HZ)
    if trainer.num_of_gpu != 1:
        if smoke is None:
            C.stop(f"expected exactly one CUDA device, found {trainer.num_of_gpu}")
        trainer.num_of_gpu, trainer.base_len = 1, trainer.frame_depth   # CPU smoke test only (air-400 assumes a GPU)

    train_hash, val_hash = C.id_hash(R["opt"]), C.id_hash(R["mon"])
    logger.info("[%s] training: opt=%d (%s) mon=%d (%s) extract=%d", scope, len(R["opt"]), train_hash[:12],
                len(R["mon"]), val_hash[:12], len(R["extract"]))
    t_train = time.time()
    if smoke is not None and a.smoke_skip_train:
        trainer._save_model(final_epoch)                 # smoke only: exercise everything after training on CPU
    else:
        trainer.train()
    train_s = time.time() - t_train
    mdir = run_dir / "model" / "EfficientPhys" / R["name"]
    ckpts = {p_.name: C.sha256_file(p_) for p_ in sorted(mdir.glob("*.pth"))}
    final = mdir / f"EfficientPhys_Epoch{final_epoch}.pth"
    if not final.is_file() or (mdir / f"EfficientPhys_Epoch{final_epoch + 1}.pth").exists():
        C.stop(f"{scope}: final-epoch checkpoint missing or unexpected extra epochs")
    state_sha = C.state_dict_sha256(trainer.model.state_dict())
    if state_sha != C.state_dict_sha256(torch.load(final, map_location="cpu", weights_only=True)):
        C.stop(f"{scope}: resident weights are not the final-epoch checkpoint")
    logger.info("[%s] final-epoch weights verified (state %s); best val epoch=%s (unused)", scope,
                state_sha[:12], trainer.best_epoch)

    t_ex = time.time()
    qc = extract(trainer, test_loader, R, ckpts[final.name], state_sha, train_hash, val_hash, logger)
    extract_s = time.time() - t_ex
    qc.to_csv(run_dir / "extractor_rr_qc.csv", index=False)
    vram = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0
    prov = {
        "scope": scope, "outer_fold": R["outer"], "inner_fold": R["inner"], "created_utc": C.now_utc(),
        "extractor_name": R["name"], "final_epoch_checkpoint": rel(final),
        "final_epoch_checkpoint_sha256": ckpts[final.name], "final_epoch_state_sha256": state_sha,
        "all_checkpoint_sha256": ckpts, "best_val_epoch_unused": int(trainer.best_epoch),
        "min_val_loss_unused": float(trainer.min_valid_loss) if trainer.min_valid_loss is not None else None,
        "optimisation_ids": R["opt"], "optimisation_ids_sha256": train_hash,
        "monitoring_ids": R["mon"], "monitoring_ids_sha256": val_hash,
        "extraction_ids": R["extract"], "extraction_ids_sha256": C.id_hash(R["extract"]),
        "normalization_fit_ids": "per_clip_only (no cross-child statistic exists)",
        "cache_hash": C.CACHE_HASH, "cache_meta_sha256": meta_sha_before, "cache_hit_status": "hit (no clip re-preprocessed)",
        "signal_dir": rel(R["sig_dir"]),
        "signal_sha256": dict(zip(qc["subject_id"], qc["signal_sha256"])),
        "config": json.loads(json.dumps(config, default=str)),
        "frozen_config_sha256": C.sha256_file(FROZEN),
        "git_head": C.git_info()["commit"], "script_sha256": C.sha256_file(Path(__file__)),
        "common_sha256": C.sha256_file(Path(C.__file__)),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "timing_s": {"train": round(train_s, 1), "extract": round(extract_s, 1), "total": round(time.time() - t_start, 1)},
        "max_vram_gb": round(vram, 2), "free_ram_gb_at_end": round(C.free_ram_gb(), 2),
    }
    C.write_new_json(run_dir / "provenance.json", prov)
    C.write_new_json(done, {"scope": scope, "finished_utc": C.now_utc(), "n_signals": int(len(qc)),
                            "provenance_sha256": C.sha256_file(run_dir / "provenance.json")})
    logger.info("[%s] DONE: %d signals, train %.0fs, extract %.0fs", scope, len(qc), train_s, extract_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
