"""P0 audit (handoff sections 1-2): immutable records, input inventory, legacy-artifact verification.

CPU only; reads, never modifies, every input.  Writes NEW files under outputs/rerun_cleanouter_v2/:

  git_commit.txt, environment.txt, run_metadata_p0.json
  input_inventory.csv              one row per input (aggregate hashes for large file sets)
  inventory/*.csv                  per-file SHA-256 for videos, preprocessing cache, v3 signals,
                                   legacy extractor checkpoints and legacy "clean" signals
  newborn_age_corrections.csv      the nine newborn age corrections, each value traced to a file
  outer_fold_manifest.csv          5 x 332 rows: fold, role, IDs, age, band, site, sex, RR, label
  outer_fold_summary.csv
  legacy_extractor_audit.csv       per legacy fold: weights / config / IDs / checksums / timeline
  cache_missing_audit.csv          cache coverage for every fold and role (and the legacy build)
  missingness_audit.csv            the 34 (n=298) and 35 (n=297) historical exclusions, with the
                                   recorded cause (file + line evidence), never a guessed one
"""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv2_common as C  # noqa: E402

ROOT = C.ROOT
INV = C.OUT / "inventory"
LEGACY_CLEAN_DIR = ROOT / "outputs" / "paper_runs" / "pedrr_effphys_clean"
LEGACY_CLEAN_SIG = ROOT / "data" / "pedrr_signals_learned_clean"
LEAKY_SIG = ROOT / "data" / "pedrr_signals_learned"
LEAKY_EXTRACT_LOG = ROOT / "outputs" / "paper_runs" / "learned_flow_extract.err.log"
SERIAL_EXTRACT3 = Path(r"C:\Users\rimon\serial_extract3.py")
CLEAN_BUILD_START = dt.datetime(2026, 8, 6, 23, 25, 11)   # mtime of pedrr_effphys_clean/fold0/model/.../effphys_clean_fold0 dir


def mtime_utc(p: Path) -> str:
    return dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def mtime_local(p: Path) -> dt.datetime:
    return dt.datetime.fromtimestamp(p.stat().st_mtime)


def hash_many(paths, workers: int = 6):
    paths = list(paths)
    with ThreadPoolExecutor(workers) as ex:
        return dict(zip(paths, ex.map(C.sha256_file, paths)))


def aggregate(rows: pd.DataFrame, name_col: str) -> str:
    return C.sha256_text("\n".join(f"{n}\t{h}" for n, h in sorted(zip(rows[name_col], rows["sha256"]))))


def run(cmd, **kw) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, **kw)
        return (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr.strip() else "")
    except Exception as e:
        return f"<failed: {cmd}: {e}>"


# --------------------------------------------------------------------------------------------- #
def write_git_and_env() -> dict:
    g = C.git_info()
    diff_stat = run(["git", "diff", "--stat", "HEAD"], cwd=str(ROOT))
    untracked = run(["git", "ls-files", "--others", "--exclude-standard"], cwd=str(ROOT))
    C.write_new(C.OUT / "git_commit.txt",
                f"captured_utc: {C.now_utc()}\nHEAD: {g['commit']}\nbranch: {g['branch']}\n"
                f"plan_reference_commit: 0489462cce656428d5d4740211d5977ff07b00bf\n"
                f"HEAD_equals_plan_reference: {g['commit'] == '0489462cce656428d5d4740211d5977ff07b00bf'}\n"
                f"\n--- git status --porcelain ---\n{g['status_porcelain']}\n"
                f"\n--- git diff --stat HEAD (tracked files) ---\n{diff_stat}\n"
                f"\n--- untracked files ---\n{untracked}\n")
    patch = run(["git", "diff", "HEAD"], cwd=str(ROOT))
    C.write_new(C.OUT / "logs" / "git_diff_HEAD_at_p0.patch", patch)

    probe = (
        "import sys, platform, torch, numpy, scipy, pandas, sklearn\n"
        "print('python', sys.version.replace(chr(10),' '))\nprint('executable', sys.executable)\n"
        "print('platform', platform.platform())\nprint('torch', torch.__version__)\n"
        "print('torch.version.cuda', torch.version.cuda)\nprint('cudnn', torch.backends.cudnn.version())\n"
        "print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__, 'sklearn', sklearn.__version__)\n"
    )
    smi = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv"])
    pip = run([str(C.PY), "-m", "pip", "freeze"])
    conda = run([r"C:\Users\rimon\anaconda3\Scripts\conda.exe", "list", "-n", "resp_env"])
    envyml = ROOT / "environment.yml"
    text = (
        f"captured_utc: {C.now_utc()}\n"
        f"host_platform: {platform.platform()}\ncpu: {platform.processor()} logical_cpus={os.cpu_count()}\n"
        f"ram_free_gb_at_capture: {C.free_ram_gb():.2f}\n"
        f"\n=== resp_env interpreter probe ({C.PY}) ===\n{run([str(C.PY), '-c', probe])}\n"
        f"=== nvidia-smi ===\n{smi}\n"
        f"=== deterministic settings used by the rerun ===\n"
        "CUBLAS_WORKSPACE_CONFIG=:4096:8 (set before CUDA init)\n"
        "EfficientPhys extractors: air-400 main.set_random_seeds(100) -> torch.use_deterministic_algorithms(True), "
        "cudnn.deterministic=True, cudnn.benchmark=False\n"
        "RespSalience: train_resp_salience_ssl.set_seed(seed, deterministic=True) -> manual_seed, cuda.manual_seed_all, "
        "cudnn.deterministic=True, cudnn.benchmark=False, use_deterministic_algorithms(True, warn_only=True)\n"
        "PRISM-Breath: train_prism_breath.seed_everything(42) (cudnn.deterministic, use_deterministic_algorithms warn_only)\n"
        f"\n=== environment.yml (authoritative spec) sha256={C.sha256_file(envyml) if envyml.exists() else 'MISSING'} ===\n"
        f"\n=== pip freeze (resp_env) ===\n{pip}\n=== conda list -n resp_env ===\n{conda}\n"
    )
    C.write_new(C.OUT / "environment.txt", text)
    return g


# --------------------------------------------------------------------------------------------- #
def inventory(cohort: pd.DataFrame) -> pd.DataFrame:
    INV.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(category, item, path, sha=None, n=None, notes=""):
        p = Path(path)
        rows.append({"category": category, "item": item, "abs_path": str(p.resolve()) if p.exists() else str(p),
                     "sha256": sha if sha is not None else (C.sha256_file(p) if p.is_file() else ""),
                     "size_bytes": p.stat().st_size if p.is_file() else "",
                     "mtime_utc": mtime_utc(p) if p.exists() else "MISSING", "n_records": n if n is not None else "",
                     "notes": notes})

    add("clinical_metadata", "Mendeley 72dd3rkttf v2 Stata file", C.DTA, n=332,
        notes="DOI 10.17632/72dd3rkttf.2; ages/RR/site/sex authoritative")
    for p in C.INDIST:
        add("manifest", p.name, p, n=len(json.load(open(p, encoding="utf-8"))))
    for k in range(C.N_FOLDS):
        for role in ("train", "val", "test"):
            p = C.KF / f"fold{k}" / f"{role}.json"
            add("outer_fold_manifest", f"kfold_learned/fold{k}/{role}.json", p,
                n=len(json.load(open(p, encoding="utf-8"))), notes="EXISTING outer fold (make_kfold_manifests.py seed 100)")
    for nm in ("pretrain_train.json", "pretrain_val.json"):
        add("manifest", f"kfold_learned/{nm}", C.KF / nm, n=len(json.load(open(C.KF / nm, encoding="utf-8"))),
            notes="legacy shared SSL manifest; NOT used by the rerun")
    add("manifest", "pedrr_combined_manifest.json", C.COMBINED_MANIFEST,
        n=len(json.load(open(C.COMBINED_MANIFEST, encoding="utf-8"))), notes="per-clip fps (all 25) used by PedRRDataset")

    # videos
    vids = []
    for r in cohort.itertuples():
        p = Path(r.full_path)
        if not p.is_file():
            C.stop(f"source video missing for {r.subject_id}: {p}")
        vids.append(p)
    vh = hash_many(vids)
    vdf = pd.DataFrame([{"subject_id": r.subject_id, "video_id": r.video_id, "abs_path": str(Path(r.full_path)),
                         "size_bytes": Path(r.full_path).stat().st_size, "sha256": vh[Path(r.full_path)]}
                        for r in cohort.itertuples()])
    C.write_new_csv(INV / "video_files.csv", vdf)
    add("source_video", "332 Pediatric-RR mp4 clips (aggregate)", ROOT / "data" / "Video Dataset for Respiratory Rate Counting in Children" / "Video Files",
        sha=aggregate(vdf.assign(name=vdf["video_id"]), "name"), n=len(vdf), notes="per-file hashes: inventory/video_files.csv")

    # preprocessing cache
    files = sorted(p for p in C.CACHE_SUB.iterdir() if p.is_file())
    ch = hash_many(files)
    cdf = pd.DataFrame([{"file": p.name, "size_bytes": p.stat().st_size, "mtime_utc": mtime_utc(p), "sha256": ch[p]} for p in files])
    C.write_new_csv(INV / "cache_files.csv", cdf)
    add("preprocessing_cache", f"coarse2fine cache PEDRR/{C.CACHE_HASH[:12]}... (aggregate)", C.CACHE_SUB,
        sha=aggregate(cdf, "file"), n=len(cdf),
        notes="per-clip YOLO body crop + coarse2fine flow + per-clip standardisation; per-file hashes: inventory/cache_files.csv. "
              "ID-1322_100-4912 and ID-2186_100-5294 chunks were written 2026-09-05 by C:/Users/rimon/serial_extract3.py "
              "(pyflow sub-32px upscale guard); all other clips by the standard air-400 path (2026-07-14..2026-08-09).")
    add("preprocessing_cache", "cache meta.json", C.CACHE_SUB / "meta.json", n=332)
    if SERIAL_EXTRACT3.exists():
        add("code_external", "serial_extract3.py (produced cache for 2 clips)", SERIAL_EXTRACT3)

    # v3 signals (source of the copied depth/audio channels)
    v3 = []
    for r in cohort.itertuples():
        p = C.V3_DIR / C.signal_name(r.subject_id, r.video_id)
        if not p.is_file():
            C.stop(f"v3 signal missing for {r.subject_id}")
        v3.append(p)
    v3h = hash_many(v3)
    v3df = pd.DataFrame([{"file": p.name, "size_bytes": p.stat().st_size, "mtime_utc": mtime_utc(p), "sha256": v3h[p]} for p in v3])
    C.write_new_csv(INV / "v3_signal_files.csv", v3df)
    add("signal_source", "pedrr_signals_v3 (depth/audio source; aggregate)", C.V3_DIR, sha=aggregate(v3df, "file"), n=len(v3df),
        notes="non-learned depth (Depth-Anything-V2 pretrained) + audio placeholder; 9 newborn files age-patched 2026-08-11 22:52 "
              "(age_months 6->0) by an unrecorded script; flow channel is NOT used by the rerun")

    for nm in ("yolov8m.pt", "yolov8n-face.pt"):
        add("detector_weights", nm, ROOT / "data" / nm, notes="pretrained detector used by preprocessing only")

    code = ["scripts/train_learned_extractor_pedrr.py", "scripts/pedrr_learned/pedrr_dataset.py",
            "scripts/build_learned_flow_signals.py", "scripts/build_efficientphys_flow_cleanfold.py",
            "scripts/build_tscan_flow_signals.py", "scripts/train_resp_salience_ssl.py", "scripts/run_prism_kfold.py",
            "scripts/train_prism_breath.py", "scripts/pretrain_prism_breath.py", "scripts/evaluate_prism_breath.py",
            "src/core/respiratory_benchmark_dataset.py", "src/core/prism_breath_model.py",
            "scripts/compare_clinical_models.py", "scripts/acquisition_limit_probe.py",
            "scripts/distributional_triage.py", "scripts/operating_point_readout.py",
            "external/air-400/main.py", "external/air-400/infer.py", "external/air-400/trainers/base_trainer.py",
            "external/air-400/dataloaders/base_dataset.py", "external/air-400/processors/pre_processor.py",
            "external/air-400/processors/post_processor.py", "external/air-400/models/efficient_phys.py",
            "external/air-400/loss/psdmse.py"]
    for c in code:
        add("code", c, ROOT / c)
    for p in sorted((ROOT / "scripts" / "rerun_v2").glob("*.py")):
        add("code_rerun_v2", f"scripts/rerun_v2/{p.name}", p, notes="new rerun code (uncommitted at P0 unless stated in git_commit.txt)")

    # legacy artifacts (inventoried, NOT accepted as clean)
    lc = []
    for k in range(C.N_FOLDS):
        d = LEGACY_CLEAN_DIR / f"fold{k}"
        for p in sorted(d.rglob("*")):
            if p.is_file():
                lc.append({"fold": k, "file": str(p.relative_to(ROOT)), "size_bytes": p.stat().st_size,
                           "mtime_utc": mtime_utc(p), "sha256": C.sha256_file(p)})
    lcdf = pd.DataFrame(lc)
    C.write_new_csv(INV / "legacy_effphys_clean_files.csv", lcdf)
    add("legacy_artifact", "outputs/paper_runs/pedrr_effphys_clean (aggregate)", LEGACY_CLEAN_DIR,
        sha=aggregate(lcdf, "file"), n=len(lcdf), notes="legacy per-fold extractor weights; see legacy_extractor_audit.csv")
    ls = []
    for p in sorted(LEGACY_CLEAN_SIG.glob("Pediatric-RR_*.npz")):
        ls.append({"file": p.name, "subject_id": p.name.split("_")[1], "size_bytes": p.stat().st_size,
                   "mtime_local": mtime_local(p).isoformat(timespec="seconds"), "sha256": C.sha256_file(p)})
    lsdf = pd.DataFrame(ls)
    C.write_new_csv(INV / "legacy_clean_signal_files.csv", lsdf)
    add("legacy_artifact", "data/pedrr_signals_learned_clean Pediatric-RR (aggregate)", LEGACY_CLEAN_SIG,
        sha=aggregate(lsdf, "file"), n=len(lsdf), notes="legacy test-only clean signals (298); NOT accepted as clean")
    add("legacy_artifact", "scripts/build_efficientphys_flow_cleanfold.py", ROOT / "scripts/build_efficientphys_flow_cleanfold.py",
        notes="flawed builder: test-only extraction into one shared dir + `if subject_id in cached` filter")
    for run_name in ("pedrr_kfold_main332", "pedrr_kfold_learned_clean", "pedrr_kfold_agefix_clean_full",
                     *[f"pedrr_kfold_salience_nossl332det_seed{s}" for s in range(6)],
                     *[f"pedrr_kfold_salience_ssl332det_seed{s}" for s in range(6)],
                     *[f"pedrr_kfold_salience_ssl332_seed{s}" for s in range(3)]):
        rd = ROOT / "outputs" / "paper_runs" / run_name
        fl = sorted(p for p in rd.rglob("*") if p.is_file()) if rd.exists() else []
        if not fl:
            add("legacy_artifact", f"outputs/paper_runs/{run_name}", rd, sha="", n=0, notes="MISSING")
            continue
        sub = pd.DataFrame([{"file": str(p.relative_to(ROOT)), "sha256": C.sha256_file(p)} for p in fl])
        add("legacy_artifact", f"outputs/paper_runs/{run_name} (aggregate)", rd, sha=aggregate(sub, "file"), n=len(sub),
            notes="historical; inventoried only")
    leaky = sorted(LEAKY_SIG.glob("Pediatric-RR_*.npz"))
    lk = pd.DataFrame([{"file": p.name, "sha256": C.sha256_file(p)} for p in leaky])
    add("legacy_artifact", "data/pedrr_signals_learned (leaky full-split flow; aggregate)", LEAKY_SIG,
        sha=aggregate(lk, "file"), n=len(lk), notes="historical published-model input; extractor trained on pedrr_indist_train")

    inv = pd.DataFrame(rows)
    C.write_new_csv(C.OUT / "input_inventory.csv", inv)
    return inv


# --------------------------------------------------------------------------------------------- #
def newborn_corrections(cohort: pd.DataFrame) -> pd.DataFrame:
    """Each value is read from a file; nothing is typed in by hand."""
    stale_run = ROOT / "outputs" / "paper_runs" / "pedrr_kfold_flowonly"
    stale = {}
    for k in range(C.N_FOLDS):
        p = stale_run / f"fold{k}" / "test_eval" / "prism_breath_predictions.csv"
        d = pd.read_csv(p, dtype={"subject_id": str})
        for r in d.itertuples():
            stale[r.subject_id] = (float(r.age_months), float(r.threshold_bpm), int(r.gt_tachy), str(p.relative_to(ROOT)))
    newb = cohort[cohort["age_months"] == 0]
    rows = []
    for r in newb.itertuples():
        if r.subject_id not in stale:
            C.stop(f"no pre-correction record for newborn {r.subject_id}")
        a_old, t_old, y_old, src = stale[r.subject_id]
        v3p = C.V3_DIR / C.signal_name(r.subject_id, r.video_id)
        rows.append({
            "subject_id": r.subject_id, "video_id": r.video_id, "child_id": r.child_id,
            "gt_rr_bpm": r.gt_rr_bpm, "old_age_months": a_old, "corrected_age_months": float(r.age_months),
            "old_threshold_bpm": t_old, "new_threshold_bpm": r.threshold_bpm,
            "old_label": y_old, "new_label": int(r.gt_tachy), "label_changed": int(y_old != int(r.gt_tachy)),
            "old_age_source": f"{src} (written from the stale .npz age_months before the 2026-08-11 fix)",
            "corrected_age_source": "Stata age (DOI 10.17632/72dd3rkttf.2) == kfold_learned manifest age_months",
            "v3_npz_age_now": float(np.load(v3p, allow_pickle=True)["age_months"]),
            "v3_npz_mtime_local": mtime_local(v3p).isoformat(timespec="seconds"),
        })
    df = pd.DataFrame(rows).sort_values("subject_id")
    if len(df) != C.EXPECTED["newborn_corrections"]:
        C.stop(f"expected 9 newborn corrections, found {len(df)}")
    if not ((df["old_age_months"] == 6.0) & (df["corrected_age_months"] == 0.0)).all():
        C.stop("newborn correction values do not reconcile (expected stale 6 -> 0 for all nine)")
    if int(df["label_changed"].sum()) != 2:
        C.stop(f"expected 2 label changes from the age correction (86->84), found {int(df['label_changed'].sum())}")
    C.write_new_csv(C.OUT / "newborn_age_corrections.csv", df)
    return df


def outer_manifest(cohort: pd.DataFrame, outer) -> pd.DataFrame:
    lab = cohort.set_index("subject_id")
    rows = []
    for k in range(C.N_FOLDS):
        for role in ("train", "val", "test"):
            for s in outer[k][role]:
                r = lab.loc[s]
                rows.append({"outer_fold": k, "role": role, "subject_id": s, "video_id": r.video_id,
                             "age_months": int(r.age_months), "age_band": r.age_band, "site": r.site, "sex": r.sex,
                             "gt_rr_bpm": float(r.gt_rr_bpm), "threshold_bpm": float(r.threshold_bpm),
                             "gt_tachy": int(r.gt_tachy), "test_fold_of_subject": int(r.outer_fold)})
    man = pd.DataFrame(rows)
    C.write_new_csv(C.OUT / "outer_fold_manifest.csv", man)
    summ = []
    for (k, role), g in man.groupby(["outer_fold", "role"]):
        rec = {"outer_fold": k, "role": role, "n": len(g), "positives": int(g["gt_tachy"].sum()),
               "id_set_sha256": C.id_hash(g["subject_id"])}
        for b in C.BANDS:
            gb = g[g["age_band"] == b]
            rec[f"n_{b}"] = len(gb); rec[f"pos_{b}"] = int(gb["gt_tachy"].sum())
        summ.append(rec)
    C.write_new_csv(C.OUT / "outer_fold_summary.csv", pd.DataFrame(summ))
    return man


# --------------------------------------------------------------------------------------------- #
def legacy_extractor_audit(cohort: pd.DataFrame, outer) -> pd.DataFrame:
    import torch
    lab = cohort.set_index("subject_id")
    clean_files = {p.name.split("_")[1]: p for p in LEGACY_CLEAN_SIG.glob("Pediatric-RR_*.npz")}
    rows = []
    for k in range(C.N_FOLDS):
        mdir = LEGACY_CLEAN_DIR / f"fold{k}" / "model" / "EfficientPhys" / f"effphys_clean_fold{k}"
        epoch_files = {e: mdir / f"EfficientPhys_Epoch{e}.pth" for e in range(15)}
        best = mdir / "EfficientPhys_best.pth"
        present = {e: p.exists() for e, p in epoch_files.items()}
        sd_hash = {}
        for e, p in epoch_files.items():
            if p.exists():
                sd_hash[e] = C.state_dict_sha256(torch.load(p, map_location="cpu", weights_only=True))
        best_hash = C.state_dict_sha256(torch.load(best, map_location="cpu", weights_only=True)) if best.exists() else ""
        best_epoch = [e for e, h in sd_hash.items() if h == best_hash]
        side = [p.name for p in (LEGACY_CLEAN_DIR / f"fold{k}").rglob("*")
                if p.is_file() and p.suffix.lower() in (".json", ".yaml", ".yml", ".txt", ".csv", ".log")]
        te = outer[k]["test"]
        have = [s for s in te if s in clean_files]
        mt = sorted(mtime_local(clean_files[s]) for s in have)
        ck_final = mtime_local(epoch_files[14]) if present[14] else None
        ck_first = mtime_local(epoch_files[0]) if present[0] else None
        before = [s for s in have if ck_first and mtime_local(clean_files[s]) < ck_first]
        rewritten = [s for s in have if mtime_local(clean_files[s]).date() == dt.date(2026, 8, 11)]
        rows.append({
            "legacy_fold": k,
            "weights_present_epochs": f"{sum(present.values())}/15 + best={best.exists()}",
            "final_epoch_ckpt_sha256": C.sha256_file(epoch_files[14]) if present[14] else "",
            "final_epoch_state_sha256": sd_hash.get(14, ""),
            "best_pth_equals_epoch": ",".join(map(str, best_epoch)) or "none",
            "ckpt_mtime_epoch0_local": ck_first.isoformat(timespec="seconds") if ck_first else "",
            "ckpt_mtime_epoch14_local": ck_final.isoformat(timespec="seconds") if ck_final else "",
            "config_or_id_or_hash_records_found": ";".join(side) or "NONE",
            "test_subjects_in_fold": len(te), "legacy_test_signals_present": len(have),
            "legacy_test_signals_missing": len(te) - len(have),
            "legacy_signal_mtime_min": mt[0].isoformat(timespec="seconds") if mt else "",
            "legacy_signal_mtime_max": mt[-1].isoformat(timespec="seconds") if mt else "",
            "signals_written_BEFORE_ckpt_on_disk": len(before),
            "signals_rewritten_2026-08-11": len(rewritten),
            "train_val_signals_from_this_extractor": 0,
            "provenance_verdict": ("FAIL: signals predate the checkpoints on disk (weights that produced them were overwritten)"
                                   if before else "FAIL: no recorded train/val IDs, config or checksums") ,
        })
    df = pd.DataFrame(rows)
    C.write_new_csv(C.OUT / "legacy_extractor_audit.csv", df)
    return df


def cache_and_missingness(cohort: pd.DataFrame, outer, inner) -> None:
    meta = json.load(open(C.CACHE_SUB / "meta.json", encoding="utf-8"))
    if meta["HASH"] != C.CACHE_HASH:
        C.stop("cache meta.json hash mismatch")
    indices = set(meta["PREPROCESSED_INDICES"])
    vid = dict(zip(cohort["subject_id"], cohort["video_id"]))

    def cached_ok(s):
        idx = f"{s}_{vid[s]}"
        if idx not in indices:
            return False
        for i in range(C.CHUNKS_PER_CLIP):
            a = C.CACHE_SUB / f"{idx}_input_{i:03d}.npy"; b = C.CACHE_SUB / f"{idx}_label_{i:03d}.npy"
            if not (a.is_file() and b.is_file() and a.stat().st_size == C.INPUT_CHUNK_BYTES):
                return False
        if (C.CACHE_SUB / f"{idx}_input_{C.CHUNKS_PER_CLIP:03d}.npy").exists():
            return False
        return True

    ok = {s: cached_ok(s) for s in cohort["subject_id"]}
    rows = []

    def add(scope, role, ids):
        miss = sorted(s for s in ids if not ok[s])
        rows.append({"scope": scope, "role": role, "n_required": len(ids), "n_cache_complete": len(ids) - len(miss),
                     "n_missing": len(miss), "missing_ids": ";".join(miss), "id_set_sha256": C.id_hash(ids)})
    for k in range(C.N_FOLDS):
        for role in ("train", "val", "test"):
            add(f"outer{k}", role, outer[k][role])
    for k in range(C.N_FOLDS):
        for j in range(C.N_INNER):
            s = C.inner_sets(k, j, outer, inner)
            for role in ("extr_opt", "extr_mon", "extract", "iv", "model_train"):
                add(f"outer{k}_inner{j}", role, s[role])
    # legacy record: which subjects had cache entries when the legacy clean build started
    first_chunk = {s: mtime_local(C.CACHE_SUB / f"{s}_{vid[s]}_input_000.npy") for s in cohort["subject_id"]}
    late = sorted(s for s, t in first_chunk.items() if t > CLEAN_BUILD_START)
    rows.append({"scope": "LEGACY clean build 2026-08-06..09 (historical)", "role": "all",
                 "n_required": 332, "n_cache_complete": 332 - len(late), "n_missing": len(late),
                 "missing_ids": ";".join(late), "id_set_sha256": C.id_hash(cohort["subject_id"])})
    df = pd.DataFrame(rows)
    C.write_new_csv(C.OUT / "cache_missing_audit.csv", df)
    if df.loc[~df["scope"].str.startswith("LEGACY"), "n_missing"].sum() != 0:
        C.stop("current preprocessing cache is incomplete for a required fold/role (see cache_missing_audit.csv)")

    # historical exclusions with recorded causes
    clean298 = {p.name.split("_")[1] for p in LEGACY_CLEAN_SIG.glob("Pediatric-RR_*.npz")}
    lines = LEAKY_EXTRACT_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    flagged_line = next((i for i, ln in enumerate(lines) if "clips need to be preprocessed" in ln), None)
    flagged = set(re.findall(r"'(ID-\d+)_", lines[flagged_line + 1])) if flagged_line is not None else set()
    crash_line = next((i for i, ln in enumerate(lines) if "DuplicateHandle" in ln), None)
    f297 = ROOT / "outputs" / "signals_297_filelist.txt"
    s297 = {ln.split("_")[1] for ln in f297.read_text(encoding="utf-8").splitlines() if ln.startswith("Pediatric-RR_")}
    allids = set(cohort["subject_id"])
    m297, m298 = allids - s297, allids - clean298
    rows = []
    for s in sorted(m297 | m298):
        leaky = LEAKY_SIG / C.signal_name(s, vid[s])
        cause = []
        if s in flagged:
            cause.append(f"listed as needing coarse2fine preprocessing at the 2026-07-16 leaky extraction "
                         f"(learned_flow_extract.err.log:{flagged_line + 1}-{flagged_line + 2}); preprocessing crashed with a "
                         f"multiprocessing DuplicateHandle PermissionError (same log, line {crash_line + 1 if crash_line is not None else '?'})")
        if s in m298:
            cause.append(f"no cache entry when the legacy clean build started ({CLEAN_BUILD_START:%Y-%m-%d %H:%M}); "
                         f"build_efficientphys_flow_cleanfold.py filters `if subject_id in cached`; cache entry created "
                         f"{first_chunk[s]:%Y-%m-%d %H:%M}")
        if s in ("ID-1322", "ID-2186"):
            cause.append("pyflow segfault on a sub-24px ROI; cache produced 2026-09-05 by serial_extract3.py (upscale guard)")
        if s in m297 and s not in m298:
            cause.append(f"cached {first_chunk[s]:%Y-%m-%d %H:%M} (after the 2026-07-16 extraction, before the clean build) -> "
                         f"in the n=298 clean set but not in the n=297 leaky set")
        rows.append({"subject_id": s, "video_id": vid[s], "missing_from_n297": int(s in m297),
                     "missing_from_n298": int(s in m298), "in_pedrr_indist_val": int(s in flagged),
                     "cache_first_chunk_mtime_local": first_chunk[s].isoformat(timespec="seconds"),
                     "leaky_signal_mtime_local": mtime_local(leaky).isoformat(timespec="seconds") if leaky.exists() else "",
                     "recorded_cause": " | ".join(cause) if cause else "NO RECORDED CAUSE FOUND"})
    md = pd.DataFrame(rows)
    C.write_new_csv(C.OUT / "missingness_audit.csv", md)
    print(f"missingness: n297 missing={len(m297)}, n298 missing={len(m298)}, unexplained={int((md.recorded_cause == 'NO RECORDED CAUSE FOUND').sum())}")


# --------------------------------------------------------------------------------------------- #
def main() -> int:
    C.OUT.mkdir(parents=True, exist_ok=True)
    t0 = C.now_utc()
    g = write_git_and_env()
    cohort = C.load_cohort()
    outer = C.load_outer_folds(cohort)
    inner = C.load_inner_folds()
    newborn_corrections(cohort)
    outer_manifest(cohort, outer)
    cache_and_missingness(cohort, outer, inner)
    legacy = legacy_extractor_audit(cohort, outer)
    inv = inventory(cohort)
    C.write_new_json(C.OUT / "run_metadata_p0.json", {
        "stage": "P0 audit (pre-training)", "started_utc": t0, "finished_utc": C.now_utc(),
        "git_head": g["commit"], "script": "scripts/rerun_v2/rv2_p0_audit.py",
        "script_sha256": C.sha256_file(Path(__file__)), "common_sha256": C.sha256_file(Path(C.__file__)),
        "cohort_check": C.check_cohort_expected(cohort),
        "legacy_extractor_verdict": "NOT REUSABLE -> retrain all five outer extractors",
        "n_inventory_rows": len(inv),
    })
    print(legacy.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
