"""Addendum A20 (analysis_protocol_addendum_A20.yaml, deviation D34) -- POST HOC: PRISM-Breath on RespSalience's input.

The registered PRISM-Breath comparator (prism_config_frozen.yaml, rv2_prism.py) retrained with three changes that
match RespSalience's primary role:
  (1) the full 57.6-s signal: seq_len 1440 instead of the central 300 samples (12 s);
  (2) the same training children: the outer-training population of fold k (train.json + val.json, 265-266);
  (3) six seeds, 42-47 (PRISM's registered seeds), each passed to pretraining and training.
No validation children remain, so both stages keep their final-epoch weights (RespSalience's rule). The pretraining
and training loops below replicate scripts/pretrain_prism_breath.py and scripts/train_prism_breath.py main()
statement for statement, read those scripts' own argparse defaults at run time and call their run_epoch functions
unchanged; evaluation is scripts/evaluate_prism_breath.py unchanged.

    python scripts/rerun_v2/rv2_addendum_a20.py check --out <scratch dir>   # pre-freeze tests (scratch only)
    python scripts/rerun_v2/rv2_addendum_a20.py gate                        # G1-G3 on this machine, before any fit
    python scripts/rerun_v2/rv2_addendum_a20.py fit [--seeds 42,43] [--folds 0,1]
    python scripts/rerun_v2/rv2_addendum_a20.py analyze
Internal: `_stage <spec.json>` runs one pretraining or training stage; `_frozen <script> <args...>` runs a frozen
script with deterministic kernels (gate G1 only).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import rv2_common as C        # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A20.yaml"
SEED = 20261125
SEEDS = (42, 43, 44, 45, 46, 47)
SEQ_FULL, SEQ_REG = 1440, 300
EPOCHS, PRETRAIN_EPOCHS, FREEZE = 100, 100, 2          # prism_config_frozen.yaml
G1_PRE, G1_TRAIN = 2, 3                                # gate G1 epochs (registered inputs, seq_len 300)
G3_PRE, G3_TRAIN = 1, 3                                # gate G3 epochs (seq_len 1440, run twice)
MIN_FREE_RAM_START, KILL_RAM_GB, KILL_AFTER_S, MAX_RETRIES, MAX_WAIT_H = 2.5, 1.0, 60, 5, 96
N_BOOT = 2000
REGISTERED_AUROC = {"E": 0.9608294930875576, "P6": 0.8872407834101381, "R0": 0.943068356374808}
TOL_REG = 1e-12
PRED = C.OUT / "predictions"
A1P = C.OUT / "addendum_A1" / "predictions"
FILES = {"E": PRED / "primary_ensemble" / "primary_ensemble.csv", "P": PRED / "prism_clean" / "prism_clean.csv",
         "P6": A1P / "prism6_ensemble.csv", "P_seeds": A1P / "prism_seeds.csv", "R0": A1P / "reghead_ensemble.csv",
         "W12": C.OUT / "addendum_A18" / "window12_ensemble.csv"}
PRISM_FROZEN_YAML = C.OUT / "prism_config_frozen.yaml"
EXPECTED_MODEL_CONFIG = json.load(open(C.ROOT / "outputs" / "paper_runs" / "pedrr_kfold_main332" / "fold0" / "run"
                                       / "training_history.json", encoding="utf-8"))["model_config"]
SCRIPT_PRE = C.ROOT / "scripts" / "pretrain_prism_breath.py"
SCRIPT_TRAIN = C.ROOT / "scripts" / "train_prism_breath.py"
SCRIPT_EVAL = C.ROOT / "scripts" / "evaluate_prism_breath.py"


class LowRam(RuntimeError):
    """Own child killed because host RAM stayed below the floor; the fit is retried from scratch."""


# --------------------------------------------------------------------------------------------- helpers
def adir(out: Path) -> Path:
    return out / "addendum_A20"


def fit_dir(root: Path, seed: int, k: int) -> Path:
    return root / f"seed{seed}" / f"fold{k}"


def host() -> str:
    """A stable, non-identifying machine label (hash of the machine name) for gate and fit records."""
    return "host-" + C.sha256_text(platform.node() or "unknown")[:10]


def record_protocol(out: Path) -> str:
    d = adir(out); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A20.yaml differs from the copy used for earlier A20 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(s: str) -> None:
        line = f"{C.now_utc()} {s}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def frozen_defaults(module) -> dict:
    """The frozen script's own argparse defaults: run its main() up to parse_args, parse an empty argv, stop."""
    import argparse as ap

    class _Got(Exception):
        pass
    got = {}
    orig = ap.ArgumentParser.parse_args

    def fake(self, args=None, namespace=None):
        got.update(vars(orig(self, [])))
        raise _Got
    ap.ArgumentParser.parse_args = fake
    try:
        module.main()
    except _Got:
        pass
    finally:
        ap.ArgumentParser.parse_args = orig
    if not got:
        C.stop(f"could not read the argparse defaults of {module.__name__}")
    return got


def check_defaults_against_frozen_yaml(pre: dict, train: dict) -> None:
    """The listed defaults in prism_config_frozen.yaml must equal the scripts' current argparse defaults."""
    import yaml
    y = yaml.safe_load(open(PRISM_FROZEN_YAML, encoding="utf-8"))["per_fold_stages"]
    for name, listed, got in (("pretrain", y["pretrain_defaults"], pre), ("train", y["train_defaults"], train)):
        for key, val in listed.items():
            if key not in got or got[key] != val:
                C.stop(f"A20: {name} default {key} is {got.get(key)!r}, prism_config_frozen.yaml lists {val!r}")


def hist_equal(a, b, ctx: str) -> None:
    """Exact equality of two JSON histories (floats compared exactly; NaN equals NaN)."""
    def eq(x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            return x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
        if isinstance(x, list) and isinstance(y, list):
            return len(x) == len(y) and all(eq(p, q) for p, q in zip(x, y))
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            return True
        return type(x) == type(y) and x == y
    if not eq(a, b):
        C.stop(f"A20 {ctx}: histories differ")


def outer_train_manifest(fd: Path, k: int, outer) -> Path:
    """train.json entries followed by val.json entries = the outer-training population (RespSalience's children)."""
    entries = []
    for role in ("train", "val"):
        entries += json.load(open(C.KF / f"fold{k}" / f"{role}.json", encoding="utf-8"))
    ids = [str(e["subject_id"]) for e in entries]
    C.assert_same_ids(outer[k]["outer_train"], ids, f"A20 outer{k}: outer-train manifest")
    C.assert_disjoint(outer[k]["test"], ids, f"A20 outer{k}: test child in the outer-train manifest")
    fd.mkdir(parents=True, exist_ok=True)
    p = fd / "outer_train_manifest.json"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(entries, f, indent=1)
    return p


def run_watched(cmd, log_path: Path, ctx: str) -> int:
    """Run one stage; kill only this child if free host RAM stays below KILL_RAM_GB for KILL_AFTER_S seconds.
    Returns the child's peak resident memory in bytes."""
    import psutil
    env = dict(os.environ, PRISM_STRICT_SIGNALS="1", PYTHONUNBUFFERED="1")
    peak, low_since = 0, None
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n+ {' '.join(map(str, cmd))}\n"); f.flush()
        p = subprocess.Popen([str(c) for c in cmd], cwd=str(C.ROOT), stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=env)
        while True:
            try:
                rc = p.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                pass
            try:
                peak = max(peak, psutil.Process(p.pid).memory_info().rss)
            except psutil.Error:
                pass
            ram = C.free_ram_gb()
            if ram < KILL_RAM_GB:
                low_since = low_since or time.time()
                if time.time() - low_since >= KILL_AFTER_S:
                    p.kill(); p.wait()
                    raise LowRam(f"{ctx}: free RAM {ram:.2f} GB < {KILL_RAM_GB} GB for {KILL_AFTER_S} s; killed own child {p.pid}")
            else:
                low_since = None
    if rc != 0:
        C.stop(f"A20 {ctx}: command failed (exit {rc}) -- see {log_path}")
    return peak


def stage_cmd(spec: dict, spec_path: Path):
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    with open(spec_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in spec.items()}, f, indent=1)
    return [C.PY, Path(__file__), "_stage", spec_path]


# --------------------------------------------------------------------------------------------- stages (subprocess)
def stage_pretrain(spec: dict) -> None:
    """pretrain_prism_breath.main() statement for statement; optional validation pass (G1 only); final epoch saved."""
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    import pretrain_prism_breath as PP
    import train_prism_breath as TP
    from src.core.prism_breath_model import PrismBreathConfig
    from src.core.prism_breath_pretraining import PrismBreathPretrainer
    from src.core.respiratory_benchmark_dataset import RespiratoryBenchmarkDataset
    a = argparse.Namespace(**{**frozen_defaults(PP), **spec["overrides"]})
    val_manifest = spec.get("val_manifest") or ""
    TP.seed_everything(a.seed)            # PP.seed_everything's seeding calls + deterministic kernels
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PrismBreathConfig.from_variant(model_variant=a.model_variant, seq_len=a.seq_len, d_model=a.d_model)
    train_ds = RespiratoryBenchmarkDataset(signal_dir=a.signal_dir, manifest_path=a.train_manifest, seq_len=a.seq_len)
    val_ds = (RespiratoryBenchmarkDataset(signal_dir=a.signal_dir, manifest_path=val_manifest, seq_len=a.seq_len)
              if val_manifest else None)
    train_sampler = None
    if not a.disable_source_balanced_sampling:
        sample_weights = train_ds.source_balanced_sample_weights(power=1.0, source_boosts={"AIR-125": a.air125_sampling_boost})
        train_sampler = WeightedRandomSampler(weights=torch.as_tensor(sample_weights, dtype=torch.double),
                                              num_samples=len(sample_weights), replacement=True,
                                              generator=torch.Generator().manual_seed(a.seed))
    print(f"[Pretrain Split] dataset counts: {train_ds.dataset_counts()}", flush=True)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=train_sampler is None, sampler=train_sampler,
                              num_workers=a.num_workers)
    val_loader = (DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
                  if val_ds is not None else None)
    model = PrismBreathPretrainer(config=config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    out = Path(spec["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    history, t0 = [], time.time()
    for epoch in range(1, a.epochs + 1):
        tr = PP.run_epoch(model, train_loader, device=device, optimizer=optimizer, mask_ratio=a.mask_ratio,
                          block_size=a.block_size, contrastive_weight=a.contrastive_weight)
        rec = {"epoch": epoch, "train": tr}
        if val_loader is not None:
            with torch.no_grad():
                rec["val"] = PP.run_epoch(model, val_loader, device=device, optimizer=None, mask_ratio=a.mask_ratio,
                                          block_size=a.block_size, contrastive_weight=a.contrastive_weight)
        history.append(rec)
        print(f"[Epoch {epoch:02d}] train_recon={tr['reconstruction_loss']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"branch_state_dict": model.export_branch_state(), "state_dict": model.state_dict(),
                "config": config.to_dict(), "best_score": None, "weights": "final_epoch", "epochs": a.epochs,
                "seed": a.seed, "addendum": "A20"}, out / "prism_breath_pretrained_final.pt")
    with open(out / "pretraining_history.json", "w", encoding="utf-8") as f:
        json.dump({"history": history, "best_score": None, "weights": "final_epoch", "args": vars(a),
                   "seconds": round(time.time() - t0, 1), "device": str(device),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                   "torch": torch.__version__}, f, indent=2)


def stage_train(spec: dict) -> None:
    """train_prism_breath.main() statement for statement; optional validation pass (G1 only); final epoch saved."""
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    import train_prism_breath as TP
    from src.core.prism_breath_model import (PrismBreathConfig, PrismBreathLoss, build_prism_breath_model_from_config,
                                             load_encoder_pretraining)
    from src.core.respiratory_benchmark_dataset import RespiratoryBenchmarkDataset
    a = argparse.Namespace(**{**frozen_defaults(TP), **spec["overrides"]})
    val_manifest = spec.get("val_manifest") or ""
    TP.seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = RespiratoryBenchmarkDataset(
        signal_dir=a.signal_dir, manifest_path=a.train_manifest, seq_len=a.seq_len, file_glob=a.file_glob,
        training=True, enable_augmentation=not a.disable_air125_augmentation,
        general_augment_prob=a.general_augment_prob, air125_augment_prob=a.air125_augment_prob,
        air125_augment_strength=a.air125_augment_strength, enable_event_augmentation=a.enable_event_augmentation,
        apnea_prob=a.apnea_prob, motion_prob=a.motion_prob, synth_highrr_prob=a.synth_highrr_prob)
    val_ds = (RespiratoryBenchmarkDataset(signal_dir=a.signal_dir, manifest_path=val_manifest, seq_len=a.seq_len,
                                          file_glob=a.file_glob) if val_manifest else None)
    train_sampler = None
    if not a.disable_source_balanced_sampling:
        sample_weights = train_ds.source_balanced_sample_weights(power=1.0, source_boosts={"AIR-125": a.air125_sampling_boost})
        train_sampler = WeightedRandomSampler(weights=torch.as_tensor(sample_weights, dtype=torch.double),
                                              num_samples=len(sample_weights), replacement=True,
                                              generator=torch.Generator().manual_seed(a.seed))
    print(f"[Train Split] dataset counts: {train_ds.dataset_counts()}", flush=True)
    loader_gen = torch.Generator()
    loader_gen.manual_seed(a.seed)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=train_sampler is None, sampler=train_sampler,
                              num_workers=a.num_workers, worker_init_fn=TP.seed_worker, generator=loader_gen)
    val_loader = (DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers,
                             worker_init_fn=TP.seed_worker) if val_ds is not None else None)
    model_config = PrismBreathConfig.from_variant(
        model_variant=a.model_variant, seq_len=a.seq_len, d_model=a.d_model, num_experts=a.num_experts,
        num_prototypes=a.num_prototypes, codebook_size=a.codebook_size, use_freq_forward_fusion=a.use_freq_forward_fusion,
        use_snr_fusion=a.use_snr_fusion, freq_forward_gamma=a.freq_forward_gamma, freq_forward_temp=a.freq_forward_temp,
        use_heteroscedastic=(a.het_weight > 0.0),
        use_domain_adapter=None if a.model_variant in ("airflow_compact", "cliffphys", "mamba") else (not a.disable_domain_adapter))
    model = build_prism_breath_model_from_config(model_config.to_dict()).to(device)
    criterion = PrismBreathLoss(apnea_weight=a.apnea_loss_weight, motion_weight=a.motion_loss_weight,
                                het_weight=a.het_weight, decision_weight=a.decision_loss_weight,
                                decision_refer_cost=a.decision_refer_cost)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    pretrain_info = load_encoder_pretraining(model, a.encoder_pretrained, map_location=device)
    print(f"[Pretraining] loaded encoder weights: {pretrain_info}", flush=True)
    out = Path(spec["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    history, t0 = [], time.time()
    for epoch in range(1, a.epochs + 1):
        freeze_encoder = epoch <= int(a.freeze_encoder_epochs)
        for param_name, param in model.named_parameters():
            if param_name.startswith("branches."):
                param.requires_grad = not freeze_encoder
        tm = TP.run_epoch(model, train_loader, criterion, device, optimizer=optimizer,
                          modality_dropout_prob=a.modality_dropout_prob, air125_loss_weight=a.air125_loss_weight,
                          supervise_events=a.enable_event_augmentation)
        row = {"epoch": epoch, "train_loss": tm["loss"], "train_mae": tm["mae"]}
        if val_loader is not None:
            with torch.no_grad():
                vm = TP.run_epoch(model, val_loader, criterion, device, optimizer=None, modality_dropout_prob=0.0,
                                  air125_loss_weight=a.air125_loss_weight, supervise_events=a.enable_event_augmentation)
            val_auroc = float(vm.get("auroc", float("nan")))
            if a.selection_metric == "mae" or not np.isfinite(val_auroc):
                composite = float(vm["mae"]) + 5.0 * float(vm["review_rate"])
            elif a.selection_metric == "auroc":
                composite = (1.0 - val_auroc) + 0.5 * float(vm["review_rate"])
            else:
                composite = (1.0 - val_auroc) + 0.02 * float(vm["mae"]) + 0.5 * float(vm["review_rate"])
            row.update({"val_loss": vm["loss"], "val_mae": vm["mae"], "val_rmse": vm["rmse"],
                        "val_sensitivity": vm["sensitivity"], "val_specificity": vm["specificity"],
                        "val_review_rate": vm["review_rate"], "selection_score": composite,
                        "selection_metric": a.selection_metric, "val_auroc": val_auroc})
        row["freeze_encoder"] = freeze_encoder
        history.append(row)
        print(f"[Epoch {epoch:02d}] train_loss={tm['loss']:.4f} train_mae={tm['mae']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {**vars(a), "model_name": model.model_name(), "model_config": model.export_config(),
                           "pretraining": pretrain_info, "weights": "final_epoch", "addendum": "A20"},
                "best_score": None}, out / "prism_breath_final.pt")
    with open(out / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({"history": history, "best_score": None, "weights": "final_epoch", "model_config": model.export_config(),
                   "pretraining": pretrain_info, "args": vars(a), "seconds": round(time.time() - t0, 1),
                   "device": str(device), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                   "torch": torch.__version__}, f, indent=2)


def run_frozen(script: str, argv) -> None:
    """Run a frozen script unchanged, with deterministic kernels switched on before it starts (gate G1)."""
    import runpy
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    sys.argv = [script] + list(argv)
    runpy.run_path(script, run_name="__main__")


# --------------------------------------------------------------------------------------------- gates
def pre_spec(sig, train_manifest, out_dir, seq_len, epochs, seed, val_manifest=""):
    return {"stage": "pretrain", "out_dir": out_dir, "val_manifest": str(val_manifest),
            "overrides": {"signal_dir": str(sig), "train_manifest": str(train_manifest), "seq_len": seq_len,
                          "epochs": epochs, "seed": seed}}


def train_spec(sig, train_manifest, out_dir, seq_len, epochs, seed, pretrained, val_manifest=""):
    return {"stage": "train", "out_dir": out_dir, "val_manifest": str(val_manifest),
            "overrides": {"signal_dir": str(sig), "train_manifest": str(train_manifest), "seq_len": seq_len,
                          "epochs": epochs, "seed": seed, "freeze_encoder_epochs": FREEZE,
                          "encoder_pretrained": str(pretrained)}}


def expected_config(seq_len: int) -> dict:
    return {**EXPECTED_MODEL_CONFIG, "seq_len": seq_len}


def gate_g1(gd: Path, log) -> dict:
    """Code path: A20 stages with a validation pass == the frozen scripts on the registered inputs (seq_len 300)."""
    sig, man = C.OUTER_SIG_ROOT / "fold0", C.KF / "fold0"
    lg = gd / "g1.log"
    fz_pre, fz_tr = gd / "g1_frozen_pretrain", gd / "g1_frozen_train"
    run_watched([C.PY, Path(__file__), "_frozen", SCRIPT_PRE, "--signal-dir", sig, "--train-manifest", man / "train.json",
                 "--val-manifest", man / "val.json", "--output-dir", fz_pre, "--epochs", G1_PRE], lg, "G1 frozen pretrain")
    fz_ck = fz_pre / "prism_breath_pretrained.pt"
    run_watched([C.PY, Path(__file__), "_frozen", SCRIPT_TRAIN, "--signal-dir", sig, "--train-manifest", man / "train.json",
                 "--val-manifest", man / "val.json", "--output-dir", fz_tr, "--epochs", G1_TRAIN,
                 "--freeze-encoder-epochs", FREEZE, "--encoder-pretrained", fz_ck], lg, "G1 frozen train")
    a_pre, a_tr, a_trnv = gd / "g1_a20_pretrain", gd / "g1_a20_train", gd / "g1_a20_train_noval"
    run_watched(stage_cmd(pre_spec(sig, man / "train.json", a_pre, SEQ_REG, G1_PRE, 42, man / "val.json"),
                          gd / "g1_a20_pretrain.json"), lg, "G1 A20 pretrain")
    run_watched(stage_cmd(train_spec(sig, man / "train.json", a_tr, SEQ_REG, G1_TRAIN, 42, fz_ck, man / "val.json"),
                          gd / "g1_a20_train.json"), lg, "G1 A20 train")
    run_watched(stage_cmd(train_spec(sig, man / "train.json", a_trnv, SEQ_REG, G1_TRAIN, 42, fz_ck),
                          gd / "g1_a20_train_noval.json"), lg, "G1 A20 train without validation")
    J = lambda p: json.load(open(p, encoding="utf-8"))
    hist_equal(J(fz_pre / "pretraining_history.json")["history"], J(a_pre / "pretraining_history.json")["history"],
               "G1 pretraining (frozen vs A20)")
    ft, at = J(fz_tr / "training_history.json"), J(a_tr / "training_history.json")
    hist_equal(ft["history"], at["history"], "G1 training (frozen vs A20)")
    nv = J(a_trnv / "training_history.json")["history"]
    hist_equal([{k: r[k] for k in ("epoch", "train_loss", "train_mae", "freeze_encoder")} for r in at["history"]], nv,
               "G1 training with vs without the validation pass")
    if ft["model_config"] != EXPECTED_MODEL_CONFIG or at["model_config"] != EXPECTED_MODEL_CONFIG:
        C.stop("A20 G1: seq_len-300 model_config differs from the registered expected_model_config")
    res = {"G1_passed": True, "G1_pretrain_epochs": G1_PRE, "G1_train_epochs": G1_TRAIN,
           "G1_last_train_loss": at["history"][-1]["train_loss"], "G1_pretrain_load_info_300": at["pretraining"]}
    log(f"[A20 G1] code path identical to the frozen scripts ({G1_PRE} pretraining + {G1_TRAIN} training epochs, "
        f"with and without the validation pass)")
    return res


def gate_g2(outer, log) -> dict:
    """Training children == RespSalience primary (and R0) for every fold, by ID set and recorded hash."""
    res = {}
    for k in range(C.N_FOLDS):
        ids = []
        for role in ("train", "val"):
            ids += [str(e["subject_id"]) for e in json.load(open(C.KF / f"fold{k}" / f"{role}.json", encoding="utf-8"))]
        C.assert_same_ids(outer[k]["outer_train"], ids, f"A20 G2 outer{k}")
        C.assert_disjoint(outer[k]["test"], ids, f"A20 G2 outer{k} test")
        h = C.id_hash(ids)
        for role in ("primary", "reghead"):
            for s in range(6):
                f = C.OUT / "models" / role / f"outer{k}" / f"seed{s}" / "predictions.csv"
                d = pd.read_csv(f, dtype={"subject_id": str})
                if set(d["model_train_ids_sha256"]) != {h} or set(d["n_train"]) != {len(ids)}:
                    C.stop(f"A20 G2 outer{k}: training children differ from {role} seed {s}")
        if not 265 <= len(ids) <= 266:
            C.stop(f"A20 G2 outer{k}: {len(ids)} training children")
        res[f"outer{k}"] = {"n_train": len(ids), "train_ids_sha256": h}
    log("[A20 G2] training children equal RespSalience's primary and R0 fits in all five folds")
    return {"G2_passed": True, "G2_folds": res}


def gate_g3_inputs(cohort, outer, log) -> dict:
    coh = cohort.set_index("subject_id")
    n = 0
    for k in range(C.N_FOLDS):
        for s in coh.index:
            z = np.load(C.OUTER_SIG_ROOT / f"fold{k}" / C.signal_name(s, coh.at[s, "video_id"]), allow_pickle=False)
            fl, dp, au = (np.asarray(z[c], float) for c in ("flow", "depth", "audio"))
            if fl.shape != (SEQ_FULL,) or dp.shape != (1400,) or not (np.all(np.isfinite(fl)) and np.all(np.isfinite(dp))):
                C.stop(f"A20 G3 fold{k} {s}: flow {fl.shape} intensity {dp.shape} (expected 1440 / 1400, finite)")
            if au.size and np.any(au != 0):
                C.stop(f"A20 G3 fold{k} {s}: audio channel is not all zero")
            n += 1
    log(f"[A20 G3] inputs: {n} signals with 1,440 flow and 1,400 intensity samples and zero audio")
    return {"G3_signals_checked": n}


def gate_g3_determinism(gd: Path, outer, log) -> dict:
    import torch
    sig = C.OUTER_SIG_ROOT / "fold0"
    res, hashes = {}, []
    for rep in (1, 2):
        rd_ = gd / f"g3_rep{rep}"
        man = outer_train_manifest(rd_, 0, outer)
        t0 = time.time()
        peak1 = run_watched(stage_cmd(pre_spec(sig, man, rd_ / "pretrain", SEQ_FULL, G3_PRE, 42), rd_ / "pre.json"),
                            gd / "g3.log", f"G3 rep{rep} pretrain")
        t1 = time.time()
        peak2 = run_watched(stage_cmd(train_spec(sig, man, rd_ / "run", SEQ_FULL, G3_TRAIN, 42,
                                                 rd_ / "pretrain" / "prism_breath_pretrained_final.pt"), rd_ / "train.json"),
                            gd / "g3.log", f"G3 rep{rep} train")
        t2 = time.time()
        pre = torch.load(rd_ / "pretrain" / "prism_breath_pretrained_final.pt", map_location="cpu")
        tr = torch.load(rd_ / "run" / "prism_breath_final.pt", map_location="cpu")
        hashes.append((C.state_dict_sha256(pre["state_dict"]), C.state_dict_sha256(tr["state_dict"])))
        h = json.load(open(rd_ / "run" / "training_history.json", encoding="utf-8"))
        if h["model_config"] != expected_config(SEQ_FULL):
            C.stop(f"A20 G3: seq_len-1440 model_config differs from the registered one beyond seq_len: {h['model_config']}")
        res[f"rep{rep}"] = {"pretrain_seconds_per_epoch": round((t1 - t0) / G3_PRE, 1),
                            "train_seconds_per_epoch": round((t2 - t1) / G3_TRAIN, 1),
                            "peak_rss_gb": round(max(peak1, peak2) / 1024 ** 3, 2), "pretraining_load": h["pretraining"]}
    if hashes[0] != hashes[1]:
        C.stop(f"A20 G3: two identical seq_len-1440 runs differ (state hashes {hashes})")
    lr300 = None
    g1 = gd / "g1_a20_train" / "training_history.json"
    if g1.is_file():
        lr300 = json.load(open(g1, encoding="utf-8"))["pretraining"]
        if lr300 != res["rep1"]["pretraining_load"]:
            C.stop(f"A20 G3: pretrained encoder loads differently at 1440 ({res['rep1']['pretraining_load']}) and 300 ({lr300})")
    log(f"[A20 G3] determinism at seq_len 1440: identical state hashes; timing {res['rep1']}")
    return {"G3_passed": True, "G3_runs": res, "G3_state_hashes": hashes[0]}


def run_gates(out: Path, cohort, outer, log, real: bool) -> dict:
    gd = adir(out) / "gate" / host()
    if gd.exists():
        dest = gd.parent / "_failed_attempts" / f"{host()}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True); os.replace(gd, dest)
    gd.mkdir(parents=True)
    import pretrain_prism_breath as PP
    import train_prism_breath as TP
    check_defaults_against_frozen_yaml(frozen_defaults(PP), frozen_defaults(TP))
    res = {"host": host(), "started_utc": C.now_utc(), "addendum_sha256": C.sha256_file(ADDENDUM),
           "script_sha256": C.sha256_file(Path(__file__)), "git": C.git_info()}
    res.update(gate_g2(outer, log))
    res.update(gate_g3_inputs(cohort, outer, log))
    res.update(gate_g1(gd, log))
    res.update(gate_g3_determinism(gd, outer, log))
    res["all_passed"] = True
    res["finished_utc"] = C.now_utc()
    C.write_new_json(adir(out) / "gate" / f"gate_checks_{host()}_{time.strftime('%Y%m%d-%H%M%S')}.json", res)
    return res


def gates_passed_here(out: Path) -> bool:
    for f in sorted((adir(out) / "gate").glob(f"gate_checks_{host()}_*.json")):
        g = json.load(open(f, encoding="utf-8"))
        if g.get("all_passed") and g.get("script_sha256") == C.sha256_file(Path(__file__)) \
                and g.get("addendum_sha256") == C.sha256_file(ADDENDUM):
            return True
    return False


# --------------------------------------------------------------------------------------------- fits
def wait_to_start(ad: Path, ctx: str, log) -> None:
    import rv2_runner as RN               # foreign_gpu_work, imported unchanged
    t0, last = time.time(), ""
    while True:
        if (ad / "STOP").exists():
            C.stop(f"A20: STOP file present; halted before {ctx}")
        busy, ram = RN.foreign_gpu_work([]), C.free_ram_gb()
        if not busy and ram >= MIN_FREE_RAM_START:
            return
        msg = f"waiting before {ctx}: " + ("; ".join(busy[:3]) if busy else f"free RAM {ram:.1f} GB < {MIN_FREE_RAM_START} GB")
        if msg != last:
            log(msg); last = msg
        if time.time() - t0 > MAX_WAIT_H * 3600:
            C.stop(f"A20: waited {MAX_WAIT_H} h before {ctx}")
        time.sleep(60)


def one_fit(root: Path, k: int, seed: int, cohort, outer, log, pre_epochs=PRETRAIN_EPOCHS, train_epochs=EPOCHS) -> None:
    fd = fit_dir(root, seed, k)
    if (fd / "DONE.json").exists():
        log(f"[skip] A20 seed{seed} fold{k} (done)"); return
    if fd.exists():
        dest = root / "_failed_attempts" / f"seed{seed}_fold{k}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True); os.replace(fd, dest)
    sig = C.OUTER_SIG_ROOT / f"fold{k}"
    vid = dict(zip(cohort["subject_id"], cohort["video_id"]))
    for s in outer[k]["outer_train"] + outer[k]["test"]:
        if not (sig / C.signal_name(s, vid[s])).is_file():
            C.stop(f"A20 fold{k}: missing signal for {s}")
    t0 = time.time()
    man = outer_train_manifest(fd, k, outer)
    lg = fd / "fit.log"
    peak = run_watched(stage_cmd(pre_spec(sig, man, fd / "pretrain", SEQ_FULL, pre_epochs, seed), fd / "pretrain_spec.json"),
                       lg, f"seed{seed} fold{k} pretrain")
    peak = max(peak, run_watched(stage_cmd(train_spec(sig, man, fd / "run", SEQ_FULL, train_epochs, seed,
                                                      fd / "pretrain" / "prism_breath_pretrained_final.pt"),
                                           fd / "train_spec.json"), lg, f"seed{seed} fold{k} train"))
    hist = json.load(open(fd / "run" / "training_history.json", encoding="utf-8"))
    if hist["model_config"] != expected_config(SEQ_FULL):
        C.stop(f"A20 seed{seed} fold{k}: model_config drifted: {hist['model_config']}")
    peak = max(peak, run_watched([C.PY, SCRIPT_EVAL, "--signal-dir", sig, "--manifest", C.KF / f"fold{k}" / "test.json",
                                  "--checkpoint", fd / "run" / "prism_breath_final.pt", "--output-dir", fd / "test_eval"],
                                 lg, f"seed{seed} fold{k} evaluate"))
    if "[load] missing=" in open(lg, encoding="utf-8").read():
        C.stop(f"A20 seed{seed} fold{k}: evaluation loaded the checkpoint with missing or unexpected keys")
    d = pd.read_csv(fd / "test_eval" / "prism_breath_predictions.csv", dtype={"subject_id": str})
    C.assert_same_ids(outer[k]["test"], d["subject_id"].tolist(), f"A20 seed{seed} fold{k} predictions")
    coh = cohort.set_index("subject_id")
    d = d.set_index("subject_id").loc[outer[k]["test"]].reset_index()
    for col in ("gt_rr_bpm", "threshold_bpm", "gt_tachy", "age_months"):
        if not np.allclose(d[col].to_numpy(float), coh.loc[d["subject_id"], col].to_numpy(float)):
            C.stop(f"A20 seed{seed} fold{k}: {col} disagrees with the corrected cohort")
    if not (np.all(np.isfinite(d["tachy_prob"])) and np.all(np.isfinite(d["pred_rr_bpm"]))):
        C.stop(f"A20 seed{seed} fold{k}: non-finite predictions")
    ck_sha = C.sha256_file(fd / "run" / "prism_breath_final.pt")
    std = pd.DataFrame({
        "subject_id": d["subject_id"], "video_id": coh.loc[d["subject_id"], "video_id"].to_numpy(), "fold": k,
        "age_months": d["age_months"], "site": coh.loc[d["subject_id"], "site"].to_numpy(),
        "threshold_bpm": d["threshold_bpm"], "gt_rr_bpm": d["gt_rr_bpm"], "gt_tachy": d["gt_tachy"],
        "pred_rr_bpm": d["pred_rr_bpm"], "tachy_score": d["tachy_prob"], "model_seed": seed,
        "extractor_fold": f"outer{k}",
        "extractor_checkpoint_hash": json.load(open(C.EXTRACTOR_ROOT / f"outer{k}" / "provenance.json",
                                                    encoding="utf-8"))["final_epoch_checkpoint_sha256"],
        "model_checkpoint_hash": ck_sha, "signal_path": d["signal_path"], "role": f"a20_prism_full_seed{seed}",
        "inner_fold": "", "age_band": coh.loc[d["subject_id"], "age_band"].to_numpy(),
        "sex": coh.loc[d["subject_id"], "sex"].to_numpy(), "model_train_ids_sha256": C.id_hash(outer[k]["outer_train"]),
        "n_train": len(outer[k]["outer_train"])})
    std.to_csv(fd / "predictions_standard.csv", index=False)
    pre_h = json.load(open(fd / "pretrain" / "pretraining_history.json", encoding="utf-8"))
    C.write_new_json(fd / "DONE.json", {
        "addendum": "A20", "fold": k, "seed": seed, "seq_len": SEQ_FULL, "n_train": len(outer[k]["outer_train"]),
        "pretrain_epochs": pre_epochs, "train_epochs": train_epochs, "weights": "final_epoch",
        "seconds": round(time.time() - t0, 1), "pretrain_seconds": pre_h["seconds"], "train_seconds": hist["seconds"],
        "peak_child_rss_gb": round(peak / 1024 ** 3, 2), "finished_utc": C.now_utc(), "host": host(),
        "gpu": hist["gpu"], "torch": hist["torch"], "checkpoint_sha256": ck_sha,
        "pretrain_checkpoint_sha256": C.sha256_file(fd / "pretrain" / "prism_breath_pretrained_final.pt"),
        "manifest_sha256": C.sha256_file(man), "final_train_loss": hist["history"][-1]["train_loss"],
        "final_train_mae": hist["history"][-1]["train_mae"], "script_sha256": C.sha256_file(Path(__file__)),
        "addendum_sha256": C.sha256_file(ADDENDUM), "git_head": C.git_info()["commit"]})
    log(f"[A20] seed{seed} fold{k} done in {(time.time() - t0) / 60:.1f} min (peak child RSS {peak / 1024 ** 3:.2f} GB)")


def run_fits(out: Path, cohort, outer, log, seeds, folds) -> None:
    ad = adir(out)
    root = ad / "prism_full"
    for seed in seeds:
        for k in folds:
            if (fit_dir(root, seed, k) / "DONE.json").exists():
                log(f"[skip] A20 seed{seed} fold{k} (done)"); continue
            for attempt in range(MAX_RETRIES + 1):
                wait_to_start(ad, f"seed{seed} fold{k}", log)
                try:
                    one_fit(root, k, seed, cohort, outer, log)
                    break
                except LowRam as e:
                    log(f"[A20] {e} (attempt {attempt + 1} of {MAX_RETRIES + 1})")
                    if attempt == MAX_RETRIES:
                        C.stop(f"A20 seed{seed} fold{k}: killed for low RAM {MAX_RETRIES + 1} times")
    log("[A20] requested fits finished")


# --------------------------------------------------------------------------------------------- analysis
def analyze(out: Path, cohort, outer, log, stand_in: bool = False) -> None:
    import rv2_analyze as A
    import rv2_addendum_a18 as A18                       # rd, auroc, sp_at_se90, bh, cohort_aligned, boot_ci
    from compare_clinical_models import delong_test      # frozen arithmetic
    ad = adir(out)
    coh = cohort.set_index("subject_id")
    parts, fits = [], []
    for s in SEEDS:
        root = ad / "prism_full" / f"seed{s}"
        if not stand_in:
            for k in range(C.N_FOLDS):
                dj = fit_dir(ad / "prism_full", s, k) / "DONE.json"
                if not dj.is_file():
                    C.stop(f"A20 analysis: fit seed{s} fold{k} is not done")
                fits.append(json.load(open(dj, encoding="utf-8")))
        d = A.load_prism(root, cohort, outer)
        if not (d["model_seed"].astype(int) == s).all():
            C.stop(f"A20 analysis: predictions under {root} are not all seed {s}")
        parts.append(d)
    PF = pd.concat(parts, ignore_index=True)
    PF6 = A.ensemble(PF, list(SEEDS), "A20 PRISM full-window 6-seed")
    C.write_new_csv(ad / "prism_full_seeds.csv", PF)
    C.write_new_csv(ad / "prism_full6_ensemble.csv", PF6)
    y = coh.gt_tachy.to_numpy(int); thr = coh.threshold_bpm.to_numpy(float); gt = coh.gt_rr_bpm.to_numpy(float)
    band = coh.age_band.to_numpy(str)
    S = {key: A18.cohort_aligned(A18.rd(FILES[key]), coh, key) for key in ("E", "P", "P6", "R0", "W12")}
    S["PF6"] = A18.cohort_aligned(PF6.copy(), coh, "A20 PF6")
    sc = {"E": S["E"].tachy_score.to_numpy(float), "PF6": S["PF6"].tachy_score.to_numpy(float),
          "P6": S["P6"].tachy_score.to_numpy(float), "R0": S["R0"].tachy_score.to_numpy(float),
          "P1": S["P"].tachy_score.to_numpy(float), "W12": S["W12"].tachy_score.to_numpy(float),
          "PF6_margin": S["PF6"].pred_rr_bpm.to_numpy(float) - thr}
    checks = {"stand_in": stand_in, "addendum_sha256": C.sha256_file(ADDENDUM), "git": C.git_info()}
    for key, ref in REGISTERED_AUROC.items():
        got = A18.auroc(y, sc[key]); checks[f"registered_auroc_{key}"] = got
        if abs(got - ref) > TOL_REG:
            C.stop(f"A20 analysis: registered {key} AUROC {got!r} does not reproduce {ref!r}")
    if np.max(np.abs(sc["R0"] - (S["R0"].pred_rr_bpm.to_numpy(float) - thr))) > 1e-9:
        C.stop("A20 analysis: R0 score is not its rate margin")
    H = [("H20a", "E", "PF6", "RespSalience six-seed vs PRISM-Breath 57.6-s six-seed, same children (primary)"),
         ("H20b", "PF6", "P6", "PRISM-Breath 57.6-s / outer-training children vs registered 12-s, both six-seed"),
         ("H20c", "R0", "PF6", "regression on RespSalience's encoder vs PRISM-Breath, same 57.6-s input and children")]
    chain = [("P6", "P1"), ("E", "R0")]
    rng = np.random.default_rng([SEED, 20, 1])
    ci = A18.boot_ci(y, sc, [(a, b) for _, a, b, _ in H] + chain, rng, N_BOOT)
    rows = []
    for hid, a, b, desc in H + [("chain", a, b, f"{a} vs {b} (descriptive)") for a, b in chain]:
        aa, ab, p = delong_test(y, sc[a], sc[b])
        lo, hi, nb = ci[f"{a}-{b}"]
        rows.append({"hypothesis": hid, "contrast": desc, "system_a": a, "system_b": b, "auroc_a": aa, "auroc_b": ab,
                     "delta": aa - ab, "delta_ci_low": lo, "delta_ci_high": hi, "n_boot_used": nb, "paired_delong_p": p})
    Ht = pd.DataFrame(rows)
    fam = Ht.hypothesis.str.startswith("H20")
    Ht["bh_q"] = np.nan
    Ht.loc[fam, "bh_q"] = A18.bh(Ht.loc[fam, "paired_delong_p"].to_numpy(float))
    Ht["significant_q_lt_0.05"] = Ht.bh_q < 0.05
    C.write_new_csv(ad / "hypotheses.csv", Ht)
    labels = {"E": "RespSalience six-seed (registered)", "PF6": "PRISM-Breath 57.6-s six-seed (A20)",
              "P6": "PRISM-Breath 12-s six-seed (registered A1.6)", "R0": "Regression rung R0 six-seed (registered A1.5)",
              "P1": "PRISM-Breath 12-s seed 42 (registered)", "W12": "RespSalience 12-s six-seed (A18 Part 2)",
              "PF6_margin": "PRISM-Breath 57.6-s six-seed scored by its rate margin (A20, descriptive)"}
    rate = {"E": "E", "PF6": "PF6", "P6": "P6", "R0": "R0", "P1": "P", "W12": "W12", "PF6_margin": "PF6"}
    met = []
    for key in ("E", "PF6", "P6", "R0", "P1", "W12", "PF6_margin"):
        r = S[rate[key]].pred_rr_bpm.to_numpy(float); alert = r >= thr; lo, hi, _ = ci[key]
        rec = {"system": labels[key], "key": key, "auroc": A18.auroc(y, sc[key]), "auroc_ci_low": lo, "auroc_ci_high": hi,
               "rate_mae": float(np.abs(r - gt).mean()), "who_rule_sens": float(alert[y == 1].mean()),
               "who_rule_spec": float((~alert[y == 0]).mean()), "sp_at_se90": A18.sp_at_se90(y, sc[key])}
        for bnd in C.BANDS:
            mb = band == bnd
            rec[f"auroc_{bnd}"] = A18.auroc(y[mb], sc[key][mb])
        met.append(rec)
    C.write_new_csv(ad / "metrics.csv", pd.DataFrame(met))
    Ps = A18.rd(FILES["P_seeds"])
    srows = []
    for name, D in (("A20 57.6-s", PF), ("registered 12-s", Ps)):
        for s in SEEDS:
            g = A18.cohort_aligned(D[D.model_seed.astype(int) == s].reset_index(drop=True), coh, f"{name} seed {s}")
            srows.append({"system": f"PRISM-Breath {name}", "seed": s, "auroc": A18.auroc(y, g.tachy_score.to_numpy(float)),
                          "rate_mae": float(np.abs(g.pred_rr_bpm.to_numpy(float) - gt).mean())})
    Sd = pd.DataFrame(srows)
    summ = Sd.groupby("system").agg(auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"), auroc_min=("auroc", "min"),
                                    auroc_max=("auroc", "max"), mae_mean=("rate_mae", "mean"), mae_sd=("rate_mae", "std"),
                                    mae_min=("rate_mae", "min"), mae_max=("rate_mae", "max")).reset_index()
    C.write_new_csv(ad / "seed_metrics.csv", Sd)
    C.write_new_csv(ad / "seed_summary.csv", summ)
    if fits:
        C.write_new_csv(ad / "fit_summary.csv", pd.DataFrame(fits))
        checks["hosts"] = sorted({f["host"] for f in fits}); checks["gpus"] = sorted({f["gpu"] for f in fits})
    checks["n_boot"] = N_BOOT
    C.write_new_json(ad / "analysis_checks.json", checks)
    for _, r in Ht.iterrows():
        log(f"[A20] {r.hypothesis} {r.system_a} {r.auroc_a:.4f} vs {r.system_b} {r.auroc_b:.4f}: "
            f"delta {r.delta:+.4f} [{r.delta_ci_low:+.4f}, {r.delta_ci_high:+.4f}] p {r.paired_delong_p:.3g} q {r.bh_q:.3g}")


# --------------------------------------------------------------------------------------------- check (pre-freeze)
def check(out: Path, cohort, outer, log) -> None:
    """Pre-freeze tests into a scratch directory: the gates, a one-epoch fit, and the analysis on STAND-INS
    (the registered 12-s PRISM seeds copied in place of the 30 A20 fits, so every number is a registered value)."""
    run_gates(out, cohort, outer, log, real=False)
    one_fit(adir(out) / "smoke", 0, 42, cohort, outer, log, pre_epochs=1, train_epochs=1)
    w = pd.read_csv(fit_dir(adir(out) / "smoke", 42, 0) / "predictions_standard.csv", dtype={"subject_id": str})
    log(f"[A20 check] smoke fit wrote {len(w)} rows, finite {bool(np.all(np.isfinite(w.tachy_score)))}")
    for s in SEEDS:
        src = C.OUT / ("prism_clean" if s == 42 else f"prism_clean_seeds/seed{s}")
        for k in range(C.N_FOLDS):
            dst = fit_dir(adir(out) / "prism_full", s, k); dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / f"fold{k}" / "predictions_standard.csv", dst / "predictions_standard.csv")
    analyze(out, cohort, outer, log, stand_in=True)


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "_frozen":
        run_frozen(sys.argv[2], sys.argv[3:]); return 0
    if len(sys.argv) == 3 and sys.argv[1] == "_stage":
        spec = json.load(open(sys.argv[2], encoding="utf-8"))
        {"pretrain": stage_pretrain, "train": stage_train}[spec["stage"]](spec); return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("check", "gate", "fit", "analyze"))
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    real = out == C.OUT.resolve()
    if a.part == "check" and real:
        C.stop("check writes to a scratch directory only (pass --out)")
    if a.part != "check" and not real:
        C.stop("gate, fit and analyze write the registered outputs only")
    record_protocol(out)
    log = logger(adir(out) / "a20.log")
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    t0 = time.time()
    if a.part == "check":
        check(out, cohort, outer, log)
    elif a.part == "gate":
        run_gates(out, cohort, outer, log, real=True)
    elif a.part == "fit":
        if not gates_passed_here(out):
            C.stop(f"A20: no passing gate record for host {host()} with this script and addendum; run the gate first")
        seeds = [int(s) for s in a.seeds.split(",")]
        if any(s not in SEEDS for s in seeds):
            C.stop(f"A20: seeds must come from {SEEDS}")
        run_fits(out, cohort, outer, log, seeds, [int(k) for k in a.folds.split(",")])
    else:
        analyze(out, cohort, outer, log)
    log(f"[A20] {a.part} finished ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
