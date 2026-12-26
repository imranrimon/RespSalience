"""Addendum A21 (analysis_protocol_addendum_A21.yaml, deviation D35) -- POST HOC ablations and comparators that a
review of the JBHI manuscript is likely to request. Every fit uses the registered primary role's children, fold-specific
learned flow, encoder, optimiser, batch size, 70 epochs, per-fit seeding and final-epoch weights (seeds 0-5); each role
changes one stated element.

Part 1 (GPU) comparators on RespSalience's encoder, input and children
  a21_lds      R0 (A1.5 regression rung) with LDS-weighted L1: sqrt-inverse label density smoothed by a Gaussian
               kernel (Yang et al., ICML 2021), weights from each fit's own training children
  a21_gauss    R0's encoder with a heteroscedastic Gaussian head (mean, variance) trained by Gaussian NLL; read by its
               mean margin and by its exceedance probability P(r >= tau)
Part 2 (GPU) salience design sensitivity
  a21_sig1, a21_sig4   Gaussian target SD 1 or 4 breaths/min instead of 2
  a21_grid120          rate grid 6-120 breaths/min (229 bins) instead of 6-90 (169)
Part 3 (GPU) recording duration: the centre 300/600/900/1200 of the 1,440 samples (A18's crop rule)
  a21_sal_w24, a21_sal_w36, a21_sal_w48     RespSalience
  a21_reg_w12, a21_reg_w24, a21_reg_w36, a21_reg_w48     R0
Part 4 (CPU) recalibration of the registered threshold mass fitted on inner out-of-fold predictions only

    python scripts/rerun_v2/rv2_addendum_a21.py check --out <scratch dir>   # gates, smoke fits, stand-in analysis
    python scripts/rerun_v2/rv2_addendum_a21.py fit                          # gates, then 12 roles x 5 folds x 6 seeds
    python scripts/rerun_v2/rv2_addendum_a21.py analyze                      # Parts 1-4 (needs all 360 fits)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import numpy as np                          # noqa: E402
import pandas as pd                         # noqa: E402
from scipy.ndimage import convolve1d, gaussian_filter1d  # noqa: E402
from scipy.stats import norm, spearmanr     # noqa: E402
from sklearn.isotonic import IsotonicRegression          # noqa: E402
from sklearn.linear_model import LogisticRegression     # noqa: E402
import rv2_common as C                      # noqa: E402
import rv2_stats as S                       # noqa: E402  (ece, brier, calibration_intercept_slope, logit_clip)
import rv2_train_salience as T              # noqa: E402  (fit_plan, EPOCHS, BATCH, LR, WD, PRED_COLS)
import rv2_train_reghead as R               # noqa: E402  (make_head: the registered R0 head)
import rv2_addendum_a18 as A18              # noqa: E402  (prep_core, rd, auroc, sp_at_se90, bh, cohort_aligned, seeds_aligned)
from rv2_signal_gate import require_gate    # noqa: E402
import train_resp_salience_ssl as RS        # noqa: E402  (Encoder, SalHead, gauss, prep, set_seed, BINS, FS, N, DEV)
from compare_clinical_models import delong_test  # noqa: E402  (frozen arithmetic)

ADDENDUM = HERE / "analysis_protocol_addendum_A21.yaml"
SEED = 20261125
SEEDS = (0, 1, 2, 3, 4, 5)
N_BOOT = 2000
BANDS = ("<2mo", "2-12mo", "12-60mo")
TOL_REPRO, TOL_REG = 1e-6, 1e-12
MIN_FREE_RAM_START, MIN_FREE_RAM_FIT, RAM_WAIT_S = 2.5, 1.0, 600
LDS_MAX_TARGET, LDS_KS, LDS_SIGMA = 100, 5, 2.0
GAUSS_VAR_EPS = 1e-6
PT_GRID = np.round(np.arange(0.05, 0.20 + 1e-9, 0.01), 2)      # the paper's pre-specified decision-curve range
PLATT_C = 1.0
PRED = C.OUT / "predictions"
FILES = {"E": PRED / "primary_ensemble" / "primary_ensemble.csv",
         "R0": C.OUT / "addendum_A1" / "predictions" / "reghead_ensemble.csv",
         "W12": C.OUT / "addendum_A18" / "window12_ensemble.csv",
         "inner": PRED / "inner_oof" / "inner_oof_ensemble_full_6seed.csv",
         "metrics": C.OUT / "primary_metrics.csv"}
REGISTERED_AUROC = {"E": 0.9608294930875576, "R1": 0.9136424731182796, "R0": 0.943068356374808}
REG_SYSTEM = "RespSalience_clean_6seed_ensemble"

# role -> design. kind 'sal': salience head (sigma = target SD in breaths/min, top = grid upper end);
# kind 'reg': R0 encoder with a scalar ('l1', 'lds') or Gaussian ('gauss') head. win = input samples (centre crop).
ROLES = {
    "a21_lds":     {"part": 1, "kind": "reg", "loss": "lds",   "win": 1440},
    "a21_gauss":   {"part": 1, "kind": "reg", "loss": "gauss", "win": 1440},
    "a21_sig1":    {"part": 2, "kind": "sal", "sigma": 1.0, "top": 90.0,  "win": 1440},
    "a21_sig4":    {"part": 2, "kind": "sal", "sigma": 4.0, "top": 90.0,  "win": 1440},
    "a21_grid120": {"part": 2, "kind": "sal", "sigma": 2.0, "top": 120.0, "win": 1440},
    "a21_sal_w24": {"part": 3, "kind": "sal", "sigma": 2.0, "top": 90.0,  "win": 600},
    "a21_sal_w36": {"part": 3, "kind": "sal", "sigma": 2.0, "top": 90.0,  "win": 900},
    "a21_sal_w48": {"part": 3, "kind": "sal", "sigma": 2.0, "top": 90.0,  "win": 1200},
    "a21_reg_w12": {"part": 3, "kind": "reg", "loss": "l1",    "win": 300},
    "a21_reg_w24": {"part": 3, "kind": "reg", "loss": "l1",    "win": 600},
    "a21_reg_w36": {"part": 3, "kind": "reg", "loss": "l1",    "win": 900},
    "a21_reg_w48": {"part": 3, "kind": "reg", "loss": "l1",    "win": 1200},
}
DURATION_S = {300: 12.0, 600: 24.0, 900: 36.0, 1200: 48.0, 1440: 57.6}


# --------------------------------------------------------------------------------------------- helpers
def adir(out: Path) -> Path:
    return out / "addendum_A21"


def record_protocol(out: Path) -> str:
    d = adir(out); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A21.yaml differs from the copy used for earlier A21 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def grid_bins(top: float) -> np.ndarray:
    return np.arange(6.0, top + 1e-6, 0.5)


def targets(rates, bins: np.ndarray, sigma: float) -> np.ndarray:
    """RS.gauss's expression with the grid and SD as arguments (identical to RS.gauss for RS.BINS and SD 2)."""
    return np.stack([np.exp(-0.5 * ((bins - float(r)) / sigma) ** 2).astype(np.float32) for r in rates])


def lds_weights(rates) -> np.ndarray:
    """Yang et al. (2021) label-distribution smoothing, sqrt-inverse reweighting: 1-breath/min bins (int(rate)), square
    root of the bin counts, convolved with a Gaussian kernel window (size 5, SD 2 bins, scaled to peak 1, zero padding);
    weight = 1 / smoothed value at the child's bin, rescaled to mean 1 over the training children."""
    rates = np.asarray(rates, float)
    counts = np.zeros(LDS_MAX_TARGET)
    for r in rates:
        counts[min(LDS_MAX_TARGET - 1, int(r))] += 1
    counts = np.sqrt(counts)
    half = (LDS_KS - 1) // 2
    base = np.zeros(LDS_KS); base[half] = 1.0
    kern = gaussian_filter1d(base, sigma=LDS_SIGMA); kern = kern / kern.max()
    smooth = convolve1d(counts, weights=kern, mode="constant")
    eff = np.array([smooth[min(LDS_MAX_TARGET - 1, int(r))] for r in rates])
    if not np.all(eff > 0):
        C.stop("A21: LDS smoothed density is not positive at a training rate")
    w = 1.0 / eff
    return (w * len(w) / w.sum()).astype(np.float32)


def gauss_head():
    import torch.nn as nn

    class GaussHead(nn.Module):
        def __init__(s):
            super().__init__(); s.pool = nn.AdaptiveAvgPool1d(1); s.fc = nn.Linear(128, 2)

        def forward(s, z):
            return s.fc(s.pool(z).squeeze(-1))
    return GaussHead()


def load_raw(ids, sig_dir, scope, cohort):
    """T.load_signals' checks (file, shape, finiteness, extractor id, reference rate) on the raw 1,440-sample flow;
    also checks that A18.prep_core on the full signal equals RS.prep bit for bit."""
    coh = cohort.set_index("subject_id"); F, meta = [], []
    for s in ids:
        f = sig_dir / C.signal_name(s, coh.at[s, "video_id"])
        if not f.is_file():
            C.stop(f"{scope}: signal file missing for {s} ({f})")
        z = np.load(f, allow_pickle=False)
        fl = np.asarray(z["flow"], dtype=float)
        if fl.shape != (C.SIGNAL_LEN,) or not np.all(np.isfinite(fl)):
            C.stop(f"{scope}: invalid flow for {s}")
        if str(z["rv2_extractor_id"]) != scope:
            C.stop(f"{s}: signal from extractor {z['rv2_extractor_id']} used for {scope}")
        if abs(float(z["gt"]) - float(coh.at[s, "gt_rr_bpm"])) > 1e-6:
            C.stop(f"{s}: signal gt disagrees with cohort")
        if not np.array_equal(A18.prep_core(fl), RS.prep(fl)):
            C.stop(f"{s}: prep_core differs from RS.prep on the full signal")
        F.append(fl)
        meta.append({"subject_id": s, "signal_path": str(f.relative_to(C.ROOT)),
                     "extractor_checkpoint_hash": str(z["rv2_extractor_ckpt_sha256"])})
    return np.stack(F), pd.DataFrame(meta)


def window_inputs(F: np.ndarray, win: int) -> np.ndarray:
    """Full signal: RS.prep (checked equal to prep_core). Shorter: prep_core on the centre crop (A18's rule)."""
    if win == C.SIGNAL_LEN:
        X = np.stack([RS.prep(f) for f in F])
    else:
        st = (C.SIGNAL_LEN - win) // 2
        X = np.stack([A18.prep_core(f[st:st + win]) for f in F])
    if X.shape[1] != win or not np.all(np.isfinite(X)):
        C.stop(f"A21: invalid preprocessed inputs for window {win}")
    return X.astype(np.float32)


def fold_raw(k, cohort, outer):
    plan = T.fit_plan("primary", k, None, cohort, outer, None)        # identical subject sets to the primary role
    require_gate(plan["gate"], plan["scope"])
    Ftr, _ = load_raw(plan["train"], plan["sig_dir"], plan["scope"], cohort)
    Fte, mte = load_raw(plan["pred"], plan["sig_dir"], plan["scope"], cohort)
    coh = cohort.set_index("subject_id")
    rtr = coh.loc[plan["train"], "gt_rr_bpm"].to_numpy(float)
    thr = coh.loc[plan["pred"], "threshold_bpm"].to_numpy(float)
    return {"plan": plan, "Ftr": Ftr, "Fte": Fte, "mte": mte, "rtr": rtr, "thr": thr}


# --------------------------------------------------------------------------------------------- fits
def fit_sal(Xtr, Ytr, Xte, thr, seed, bins, epochs=T.EPOCHS):
    """The primary role's fit (rv2_train_salience.one_fit / A18.fit_predict), statement for statement, with the grid
    as an argument."""
    import torch
    import torch.nn as nn
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)
    enc, head = RS.Encoder().to(dev), RS.SalHead(nb=len(bins)).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    idx = np.arange(len(Xtr_t))
    for ep in range(epochs):
        enc.train(); head.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]; opt.zero_grad(); lf(head(enc(Xtr_t[b].unsqueeze(1))), Ytr_t[b]).backward(); opt.step()
    enc.eval(); head.eval()
    binsT = torch.tensor(bins, device=dev)
    with torch.no_grad():
        sal = head(enc(Xte_t.unsqueeze(1))); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
        pr = (saln * binsT).sum(1).cpu().numpy()
        thr_t = torch.tensor(np.asarray(thr, float), device=dev)
        pb = torch.stack([saln[q, binsT >= thr_t[q]].sum() for q in range(len(saln))]).cpu().numpy()
        saln_np = saln.cpu().numpy().astype(np.float32)
    state = ({kk: v.cpu() for kk, v in enc.state_dict().items()}, {kk: v.cpu() for kk, v in head.state_dict().items()})
    del enc, head, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()
    return {"pred_rr_bpm": pr, "tachy_score": pb, "saln": saln_np, "state": state}


def fit_reg(Xtr, rtr, Xte, thr, seed, loss, epochs=T.EPOCHS):
    """The registered R0 fit (rv2_train_reghead.one_fit), statement for statement for loss 'l1'; 'lds' multiplies each
    child's L1 term by its LDS weight; 'gauss' replaces the scalar head by a (mean, variance) head and the loss by
    Gaussian NLL (variance = softplus + 1e-6), all on the same z-scored target."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    mu, sd = float(rtr.mean()), float(rtr.std())
    if not (np.isfinite(mu) and sd > 0):
        C.stop(f"A21: degenerate training target (mean {mu}, sd {sd})")
    ztr = ((rtr - mu) / sd).astype(np.float32)
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)
    enc = RS.Encoder().to(dev)
    head = (gauss_head() if loss == "gauss" else R.make_head()).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    l1 = nn.L1Loss(); gnll = nn.GaussianNLLLoss(full=False, eps=GAUSS_VAR_EPS, reduction="mean")
    Xtr_t, Ztr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(ztr, device=dev), torch.tensor(Xte, device=dev))
    W_t = torch.tensor(lds_weights(rtr), device=dev) if loss == "lds" else None
    idx = np.arange(len(Xtr_t))
    for ep in range(epochs):
        enc.train(); head.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]; opt.zero_grad()
            o = head(enc(Xtr_t[b].unsqueeze(1)))
            if loss == "l1":
                lv = l1(o, Ztr_t[b])
            elif loss == "lds":
                lv = (W_t[b] * (o - Ztr_t[b]).abs()).mean()
            else:
                lv = gnll(o[:, 0], Ztr_t[b], Fn.softplus(o[:, 1]) + GAUSS_VAR_EPS)
            lv.backward(); opt.step()
    enc.eval(); head.eval()
    with torch.no_grad():
        o = head(enc(Xte_t.unsqueeze(1)))
        if loss == "gauss":
            m = o[:, 0].cpu().numpy().astype(float); v = (Fn.softplus(o[:, 1]) + GAUSS_VAR_EPS).cpu().numpy().astype(float)
        else:
            m = o.cpu().numpy().astype(float); v = None
    pr = m * sd + mu
    res = {"pred_rr_bpm": pr, "target_mean_bpm": mu, "target_sd_bpm": sd}
    if loss == "gauss":
        psd = np.sqrt(v) * sd
        res["pred_sd_bpm"] = psd
        res["tachy_score"] = norm.sf((np.asarray(thr, float) - pr) / psd)    # P(r >= tau) under the predicted Gaussian
    else:
        res["tachy_score"] = pr - np.asarray(thr, float)                     # the registered R0 score: the rate margin
    res["state"] = ({kk: vv.cpu() for kk, vv in enc.state_dict().items()},
                    {kk: vv.cpu() for kk, vv in head.state_dict().items()})
    del enc, head, Xtr_t, Ztr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()
    return res


def run_role_fit(role, spec, fd, seed, epochs=T.EPOCHS):
    Xtr = window_inputs(fd["Ftr"], spec["win"]); Xte = window_inputs(fd["Fte"], spec["win"])
    if spec["kind"] == "sal":
        bins = grid_bins(spec["top"])
        return fit_sal(Xtr, targets(fd["rtr"], bins, spec["sigma"]), Xte, fd["thr"], seed, bins, epochs), bins
    return fit_reg(Xtr, fd["rtr"], Xte, fd["thr"], seed, spec["loss"], epochs), None


def wait_ram(log):
    t0 = time.time()
    while C.free_ram_gb() < MIN_FREE_RAM_FIT:
        if time.time() - t0 > RAM_WAIT_S:
            C.stop(f"A21: host RAM below {MIN_FREE_RAM_FIT} GB for {RAM_WAIT_S} s")
        log(f"[A21] waiting for RAM ({C.free_ram_gb():.1f} GB free)"); time.sleep(30)


def save_fit(od: Path, role, spec, fd, seed, res, bins, k, t0, smoke):
    import torch
    plan, coh = fd["plan"], fd["coh"]
    od.mkdir(parents=True)
    ck = od / f"{role}_final.pt"
    cfg = {"role": role, "design": spec, "fs_hz": RS.FS, "window_samples": spec["win"],
           "window_start_sample": (C.SIGNAL_LEN - spec["win"]) // 2, "channel": "flow", "bandpass_hz": [0.1, 1.7],
           "epochs": 1 if smoke else T.EPOCHS, "batch": T.BATCH, "lr": T.LR, "weight_decay": T.WD, "seed": seed,
           "scope": plan["scope"], "outer_fold": k, "train_ids_sha256": C.id_hash(plan["train"]),
           "n_train_signals": len(plan["train"]), "signal_dir": str(plan["sig_dir"].relative_to(C.ROOT)),
           "weights": "final_epoch"}
    if bins is not None:
        cfg["bins_bpm"] = bins.tolist()
    else:
        cfg.update({"target_mean_bpm": res["target_mean_bpm"], "target_sd_bpm": res["target_sd_bpm"]})
    torch.save({"format_version": RS.CKPT_FORMAT, "model": f"addendum A21 {role}", "encoder_state_dict": res["state"][0],
                "head_state_dict": res["state"][1], "config": cfg}, ck)
    ck_sha = C.sha256_file(ck)
    P = coh.loc[plan["pred"]].reset_index()
    df = pd.DataFrame({
        "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
        "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"],
        "pred_rr_bpm": res["pred_rr_bpm"], "tachy_score": res["tachy_score"], "model_seed": seed,
        "extractor_fold": plan["scope"], "extractor_checkpoint_hash": fd["mte"]["extractor_checkpoint_hash"].to_numpy(),
        "model_checkpoint_hash": ck_sha, "signal_path": fd["mte"]["signal_path"].to_numpy(), "role": role,
        "inner_fold": "", "age_band": P["age_band"], "sex": P["sex"], "model_train_ids_sha256": C.id_hash(plan["train"]),
        "n_train": len(plan["train"])})[T.PRED_COLS]
    if "pred_sd_bpm" in res:
        df["pred_sd_bpm"] = res["pred_sd_bpm"]
    df.to_csv(od / "predictions.csv", index=False)
    if "saln" in res:
        np.savez_compressed(od / "salience_distributions.npz", subject_id=np.array(plan["pred"]), bins_bpm=bins,
                            saln=res["saln"])
    C.write_new_json(od / "DONE.json", {"role": role, "design": spec, "scope": plan["scope"], "seed": seed,
                                        "n_train": len(plan["train"]), "n_pred": len(plan["pred"]),
                                        "model_checkpoint_sha256": ck_sha,
                                        "predictions_sha256": C.sha256_file(od / "predictions.csv"),
                                        "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                        "script_sha256": C.sha256_file(Path(__file__)),
                                        "addendum_sha256": C.sha256_file(ADDENDUM),
                                        "trainer_source_sha256": C.sha256_file(Path(RS.__file__)),
                                        "git_head": C.git_info()["commit"], "torch": torch.__version__, "smoke": smoke})


def run_fits(out: Path, cohort, outer, log, roles, folds, seeds, smoke=False):
    coh = cohort.set_index("subject_id")
    for k in folds:
        todo = [(r, s) for r in roles for s in seeds if not (out / "models" / r / f"outer{k}" / f"seed{s}" / "DONE.json").exists()]
        if not todo:
            log(f"[skip] outer{k}: all requested fits done"); continue
        fd = fold_raw(k, cohort, outer); fd["coh"] = coh
        for role, seed in todo:
            od = out / "models" / role / f"outer{k}" / f"seed{seed}"
            if od.exists():
                dest = od.parent / "_failed_attempts" / f"{od.name}_{time.strftime('%Y%m%d-%H%M%S')}"
                dest.parent.mkdir(parents=True, exist_ok=True); os.replace(od, dest)
            wait_ram(log)
            t0 = time.time()
            res, bins = run_role_fit(role, ROLES[role], fd, seed, epochs=1 if smoke else T.EPOCHS)
            if not (np.all(np.isfinite(res["pred_rr_bpm"])) and np.all(np.isfinite(res["tachy_score"]))):
                C.stop(f"A21 {role} outer{k} seed{seed}: non-finite predictions")
            save_fit(od, role, ROLES[role], fd, seed, res, bins, k, t0, smoke)
            log(f"[{role}] outer{k} seed{seed}: n_train={len(fd['plan']['train'])} n_pred={len(fd['plan']['pred'])} "
                f"{time.time() - t0:.1f}s")


# --------------------------------------------------------------------------------------------- gates
def gates(cohort, outer, log) -> dict:
    """G1 code paths reproduce registered fits; G2 children; G3 target identity and LDS weights; G4 registered AUROCs."""
    g = {}
    # G3 target and grid identity
    if not np.array_equal(grid_bins(90.0), RS.BINS):
        C.stop("A21 G3: grid_bins(90) differs from RS.BINS")
    coh = cohort.set_index("subject_id")
    rr = coh.gt_rr_bpm.to_numpy(float)
    if not np.array_equal(targets(rr, RS.BINS, 2.0), np.stack([RS.gauss(float(r)) for r in rr])):
        C.stop("A21 G3: targets() differs from RS.gauss for the registered grid and SD")
    if len(grid_bins(120.0)) != 229 or grid_bins(120.0)[-1] != 120.0:
        C.stop("A21 G3: the 6-120 grid is not 229 bins ending at 120")
    # G1 code paths on registered outer0/seed0
    fd = fold_raw(0, cohort, outer); fd["coh"] = coh
    reg_p = A18.rd(C.OUT / "models" / "primary" / "outer0" / "seed0" / "predictions.csv")
    reg_r = A18.rd(C.OUT / "models" / "reghead" / "outer0" / "seed0" / "predictions.csv")
    reg_w = A18.rd(C.OUT / "models" / "a18_window12" / "outer0" / "seed0" / "predictions.csv")
    for d, nm in ((reg_p, "primary"), (reg_r, "reghead"), (reg_w, "a18_window12")):
        if list(d.subject_id) != fd["plan"]["pred"]:
            C.stop(f"A21 G1: registered {nm} outer0/seed0 predictions are not in plan order")
    sal = {"kind": "sal", "sigma": 2.0, "top": 90.0}
    r1, _ = run_role_fit("g1_primary", dict(sal, win=1440), fd, 0)
    r2, _ = run_role_fit("g1_reghead", {"kind": "reg", "loss": "l1", "win": 1440}, fd, 0)
    r3, _ = run_role_fit("g1_window12", dict(sal, win=300), fd, 0)
    g["G1_primary_max_abs_rate_diff"] = float(np.max(np.abs(r1["pred_rr_bpm"] - reg_p.pred_rr_bpm.to_numpy(float))))
    g["G1_primary_max_abs_score_diff"] = float(np.max(np.abs(r1["tachy_score"] - reg_p.tachy_score.to_numpy(float))))
    g["G1_reghead_max_abs_rate_diff"] = float(np.max(np.abs(r2["pred_rr_bpm"] - reg_r.pred_rr_bpm.to_numpy(float))))
    g["G1_window12_max_abs_rate_diff"] = float(np.max(np.abs(r3["pred_rr_bpm"] - reg_w.pred_rr_bpm.to_numpy(float))))
    g["G1_window12_max_abs_score_diff"] = float(np.max(np.abs(r3["tachy_score"] - reg_w.tachy_score.to_numpy(float))))
    log("[A21 G1] code paths vs registered outer0/seed0: " + ", ".join(f"{k} {v:.2e}" for k, v in g.items()))
    if max(g.values()) > TOL_REPRO:
        C.stop("A21 G1: an A21 code path does not reproduce its registered fit")
    # G2 children: every fold's training set equals the registered primary and R0 fits'
    n_tr = []
    for k in range(C.N_FOLDS):
        plan = T.fit_plan("primary", k, None, cohort, outer, None)
        h = C.id_hash(plan["train"])
        for role in ("primary", "reghead"):
            for s in SEEDS:
                d = A18.rd(C.OUT / "models" / role / f"outer{k}" / f"seed{s}" / "predictions.csv")
                if set(d.model_train_ids_sha256.astype(str)) != {h} or list(d.subject_id) != plan["pred"]:
                    C.stop(f"A21 G2: outer{k} {role} seed{s} trained or predicted on different children")
        n_tr.append(len(plan["train"]))
    g["G2_n_train"] = n_tr
    log(f"[A21 G2] training children per fold {n_tr}, equal to all six primary and all six R0 fits")
    # G3 LDS weights on fold 0's training children
    w = lds_weights(fd["rtr"])
    dens = np.array([np.sum(np.abs(fd["rtr"] - r) <= 2.0) for r in fd["rtr"]])
    rho = float(spearmanr(dens, w).correlation)
    g.update({"G3_lds_mean_weight": float(w.mean()), "G3_lds_min": float(w.min()), "G3_lds_max": float(w.max()),
              "G3_lds_spearman_local_density_vs_weight": rho})
    if not (abs(w.mean() - 1) < 1e-5 and np.all(np.isfinite(w)) and rho < 0):
        C.stop("A21 G3: LDS weights are not finite, mean 1 and decreasing in local label density")
    log(f"[A21 G3] LDS weights fold 0: mean {w.mean():.6f}, range {w.min():.3f}-{w.max():.3f}, "
        f"Spearman(local density, weight) {rho:.3f}")
    # G4 registered AUROCs
    y = coh.gt_tachy.to_numpy(int); thr = coh.threshold_bpm.to_numpy(float)
    E = A18.cohort_aligned(A18.rd(FILES["E"]), coh, "primary_ensemble")
    R0 = A18.cohort_aligned(A18.rd(FILES["R0"]), coh, "reghead_ensemble")
    got = {"E": A18.auroc(y, E.tachy_score), "R1": A18.auroc(y, E.pred_rr_bpm.to_numpy(float) - thr),
           "R0": A18.auroc(y, R0.pred_rr_bpm.to_numpy(float) - thr)}
    for kk, v in got.items():
        if abs(v - REGISTERED_AUROC[kk]) > TOL_REG:
            C.stop(f"A21 G4: registered AUROC {kk} {v!r} != {REGISTERED_AUROC[kk]!r}")
    W = A18.cohort_aligned(A18.rd(FILES["W12"]), coh, "window12_ensemble")
    h18 = A18.rd(C.OUT / "addendum_A18" / "part2_hypotheses.csv").set_index("hypothesis")
    w12 = {"W12": A18.auroc(y, W.tachy_score), "W12_mean": A18.auroc(y, W.pred_rr_bpm.to_numpy(float) - thr)}
    if abs(w12["W12"] - h18.at["H18d", "auroc_a"]) > TOL_REG or abs(w12["W12_mean"] - h18.at["H18d", "auroc_b"]) > TOL_REG:
        C.stop("A21 G4: A18's 12-s AUROCs do not reproduce")
    g["G4_registered_aurocs"] = {**got, **w12}
    log("[A21 G4] registered AUROCs reproduced to 1e-12: " + ", ".join(f"{k} {v:.6f}" for k, v in g["G4_registered_aurocs"].items()))
    return g


# --------------------------------------------------------------------------------------------- analysis
def load_role(out: Path, role: str, coh: pd.DataFrame, cohort, outer):
    fs = sorted((out / "models" / role).glob("outer*/seed*/predictions.csv"))
    if len(fs) != 30:
        C.stop(f"A21: {role}: {len(fs)} fits found, expected 30")
    for k in range(C.N_FOLDS):
        plan = T.fit_plan("primary", k, None, cohort, outer, None)
        for s in SEEDS:
            dj = out / "models" / role / f"outer{k}" / f"seed{s}" / "DONE.json"
            if not dj.exists():
                C.stop(f"A21: {role} outer{k} seed{s} has no DONE.json")
            d = A18.rd(dj.parent / "predictions.csv")
            if list(d.subject_id) != plan["pred"] or set(d.model_train_ids_sha256.astype(str)) != {C.id_hash(plan["train"])}:
                C.stop(f"A21: {role} outer{k} seed{s}: children differ from the primary role")
    D = pd.concat([A18.rd(f) for f in fs], ignore_index=True)
    return A18.seeds_aligned(D, coh, role)


def ens(seeds: dict, col: str) -> np.ndarray:
    return np.mean([seeds[s][col].to_numpy(float) for s in SEEDS], axis=0)


def boot_ci(y, scores: dict, contrasts, rng, n_boot=N_BOOT):
    return A18.boot_ci(y, scores, contrasts, rng, n_boot)


def hyp_table(y, sc, H, rng):
    ci = boot_ci(y, sc, [(a, b) for _, a, b, _ in H], rng)
    rows = []
    for hid, a, b, desc in H:
        aa, ab, p = delong_test(y, sc[a], sc[b])
        lo, hi, nb = ci[f"{a}-{b}"]
        rows.append({"hypothesis": hid, "contrast": desc, "score_a": a, "score_b": b, "auroc_a": aa, "auroc_b": ab,
                     "delta": aa - ab, "delta_ci_low": lo, "delta_ci_high": hi, "n_boot_used": nb, "paired_delong_p": p})
    Ht = pd.DataFrame(rows); Ht["bh_q"] = A18.bh(Ht.paired_delong_p); Ht["significant_q_lt_0.05"] = Ht.bh_q < 0.05
    return Ht, ci


def metric_rows(y, thr, gt, band, systems: dict, ci: dict):
    """systems: key -> (label, score, rate or None)."""
    rows = []
    for key, (lab, s, r) in systems.items():
        lo, hi, _ = ci.get(key, (np.nan, np.nan, 0))
        rec = {"key": key, "system": lab, "auroc": A18.auroc(y, s), "auroc_ci_low": lo, "auroc_ci_high": hi,
               "sp_at_se90": A18.sp_at_se90(y, s)}
        for b in BANDS:
            m = band == b
            rec[f"auroc_{b}"] = A18.auroc(y[m], s[m])
        if r is not None:
            alert = r >= thr; hi_rate = gt >= 60
            rec.update({"rate_mae": float(np.abs(r - gt).mean()), "who_rule_sens": float(alert[y == 1].mean()),
                        "who_rule_spec": float((~alert[y == 0]).mean()),
                        "bias_ref_ge60": float((r - gt)[hi_rate].mean()), "mae_ref_ge60": float(np.abs(r - gt)[hi_rate].mean()),
                        "n_ref_ge60": int(hi_rate.sum())})
        rows.append(rec)
    return pd.DataFrame(rows)


def seed_rows(y, gt, thr, seeds: dict, key: str, score: str):
    rows = []
    for s in SEEDS:
        d = seeds[s]
        sc = d.tachy_score.to_numpy(float) if score == "tachy_score" else d.pred_rr_bpm.to_numpy(float) - thr
        rows.append({"key": key, "seed": s, "auroc": A18.auroc(y, sc),
                     "rate_mae": float(np.abs(d.pred_rr_bpm.to_numpy(float) - gt).mean())})
    return rows


def part4_recal(E_mass, y, folds, inner, coh_metrics_row, rng, log):
    """Platt (L2 C = 1 logistic on logit of the mass) and isotonic, fitted per outer fold on its inner-OOF ensemble."""
    platt = np.full(len(y), np.nan); iso = np.full(len(y), np.nan); cells = []
    for k in range(C.N_FOLDS):
        cal = inner[inner.outer_fold == k]
        xi, yi = cal.tachy_score.to_numpy(float), cal.gt_tachy.to_numpy(int)
        m = folds == k
        lr = LogisticRegression(C=PLATT_C, solver="lbfgs", max_iter=1000).fit(S.logit_clip(xi)[:, None], yi)
        platt[m] = lr.predict_proba(S.logit_clip(E_mass[m])[:, None])[:, 1]
        ir = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(xi, yi)
        iso[m] = ir.predict(E_mass[m])
        cells.append({"outer_fold": k, "n_cal": len(cal), "n_cal_pos": int(yi.sum()), "platt_intercept": float(lr.intercept_[0]),
                      "platt_slope": float(lr.coef_[0, 0]), "isotonic_n_steps": int(len(ir.X_thresholds_))})
    if not (np.all(np.isfinite(platt)) and np.all(np.isfinite(iso))):
        C.stop("A21 P4: non-finite recalibrated scores")
    sc = {"raw": E_mass, "platt": platt, "isotonic": iso}

    def mets(yv, s):
        a, b = S.calibration_intercept_slope(yv, s)
        return {"auroc": A18.auroc(yv, s), "brier": S.brier(yv, s), "ece": S.ece(yv, s)[0], "cal_intercept": a, "cal_slope": b}
    pt = {k: mets(y, v) for k, v in sc.items()}
    if coh_metrics_row is not None:
        for kk in ("brier", "ece", "cal_intercept", "cal_slope"):
            if abs(pt["raw"][kk] - float(coh_metrics_row[kk])) > 1e-9:
                C.stop(f"A21 P4 gate: raw {kk} {pt['raw'][kk]!r} != registered {coh_metrics_row[kk]!r}")
        log("[A21 P4 gate] raw Brier, ECE and calibration intercept/slope reproduce primary_metrics.csv to 1e-9")
    n = len(y); acc = {f"{k}_{m}": [] for k in sc for m in ("brier", "ece", "cal_slope", "cal_intercept")}
    nb_keys = [f"{k}_nb_{p:.2f}" for k in list(sc) + ["treat_all"] for p in PT_GRID]
    acc.update({k: [] for k in nb_keys})

    def nbf(yv, s, p):
        al = s >= p; nn_ = len(yv)
        return (al & (yv == 1)).sum() / nn_ - (al & (yv == 0)).sum() / nn_ * p / (1 - p)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].sum() in (0, n):
            continue
        for k, v in sc.items():
            a, b = S.calibration_intercept_slope(y[i], v[i])
            acc[f"{k}_brier"].append(S.brier(y[i], v[i])); acc[f"{k}_ece"].append(S.ece(y[i], v[i])[0])
            acc[f"{k}_cal_slope"].append(b); acc[f"{k}_cal_intercept"].append(a)
            for p in PT_GRID:
                acc[f"{k}_nb_{p:.2f}"].append(nbf(y[i], v[i], p))
        prev = y[i].mean()
        for p in PT_GRID:
            acc[f"treat_all_nb_{p:.2f}"].append(prev - (1 - prev) * p / (1 - p))
    A = {k: np.asarray(v, float) for k, v in acc.items()}

    def ci(v):
        v = v[np.isfinite(v)]
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(len(v))) if len(v) else (np.nan, np.nan, 0)
    rows = []
    for k in sc:
        rec = {"score": k, **pt[k]}
        for m in ("brier", "ece", "cal_slope", "cal_intercept"):
            rec[f"{m}_ci_low"], rec[f"{m}_ci_high"], rec[f"{m}_n_boot"] = ci(A[f"{k}_{m}"])
            if k != "raw":
                rec[f"{m}_minus_raw"] = pt[k][m] - pt["raw"][m]
                rec[f"{m}_minus_raw_ci_low"], rec[f"{m}_minus_raw_ci_high"], _ = ci(A[f"{k}_{m}"] - A[f"raw_{m}"])
        rows.append(rec)
    metrics = pd.DataFrame(rows)
    dc = []
    for p in PT_GRID:
        rec = {"p_t": p, "nb_treat_all": y.mean() - (1 - y.mean()) * p / (1 - p), "nb_treat_none": 0.0}
        for k in sc:
            rec[f"nb_{k}"] = nbf(y, sc[k], p)
            rec[f"nb_{k}_ci_low"], rec[f"nb_{k}_ci_high"], _ = ci(A[f"{k}_nb_{p:.2f}"])
            if k != "raw":
                rec[f"nb_{k}_minus_raw"] = rec[f"nb_{k}"] - nbf(y, sc["raw"], p)
                rec[f"nb_{k}_minus_raw_ci_low"], rec[f"nb_{k}_minus_raw_ci_high"], _ = ci(A[f"{k}_nb_{p:.2f}"] - A[f"raw_nb_{p:.2f}"])
            rec[f"nb_{k}_minus_treat_all"] = rec[f"nb_{k}"] - rec["nb_treat_all"]
            rec[f"nb_{k}_minus_treat_all_ci_low"], rec[f"nb_{k}_minus_treat_all_ci_high"], _ = ci(
                A[f"{k}_nb_{p:.2f}"] - A[f"treat_all_nb_{p:.2f}"])
        dc.append(rec)
    bins = []
    for k, v in sc.items():
        for r in S.ece(y, v)[1]:
            bins.append({"score": k, **r})
    return metrics, pd.DataFrame(dc), pd.DataFrame(cells), pd.DataFrame(bins), sc


def check_inner(inner: pd.DataFrame, coh: pd.DataFrame, outer, log):
    for k in range(C.N_FOLDS):
        ik = inner[inner.outer_fold == k]
        if ik.subject_id.duplicated().any():
            C.stop(f"A21 P4: inner file holds a child twice in outer fold {k}")
        C.assert_same_ids(outer[k]["outer_train"], ik.subject_id.tolist(), f"A21 P4 inner outer{k} = outer-training set")
        C.assert_disjoint(ik.subject_id, outer[k]["test"], f"A21 P4 inner outer{k} vs outer test")
        cc = coh.loc[ik.subject_id]
        if not np.array_equal(cc.gt_tachy.to_numpy(int), ik.gt_tachy.to_numpy(int)):
            C.stop(f"A21 P4: inner outer{k}: labels differ from the cohort table")
    log(f"[A21 P4 gate] inner-OOF file: {len(inner)} rows = each outer fold's training children once, none from its test fold")


def analyze(out: Path, cohort, outer, log, stand_in: bool = False) -> dict:
    od = adir(out); coh = cohort.set_index("subject_id")
    y = coh.gt_tachy.to_numpy(int); thr = coh.threshold_bpm.to_numpy(float); gt = coh.gt_rr_bpm.to_numpy(float)
    band = coh.age_band.to_numpy(str)
    E = A18.cohort_aligned(A18.rd(FILES["E"]), coh, "primary_ensemble")
    R0 = A18.cohort_aligned(A18.rd(FILES["R0"]), coh, "reghead_ensemble")
    W = A18.cohort_aligned(A18.rd(FILES["W12"]), coh, "window12_ensemble")
    folds = E.fold.to_numpy(int)
    base = {"R2": E.tachy_score.to_numpy(float), "R1": E.pred_rr_bpm.to_numpy(float) - thr,
            "R0": R0.pred_rr_bpm.to_numpy(float) - thr}
    for kk, v in (("E", base["R2"]), ("R1", base["R1"]), ("R0", base["R0"])):
        if abs(A18.auroc(y, v) - REGISTERED_AUROC[kk]) > TOL_REG:
            C.stop(f"A21 analysis: registered AUROC {kk} does not reproduce")
    L = {r: load_role(out, r, coh, cohort, outer) for r in ROLES}
    rates = {r: ens(L[r], "pred_rr_bpm") for r in ROLES}
    scores = {r: ens(L[r], "tachy_score") for r in ROLES}
    checks = {"stand_in": stand_in}
    seed_tab = []

    # ---------------- Part 1
    sc1 = {"R2": base["R2"], "R0": base["R0"], "LDS": rates["a21_lds"] - thr,
           "G_exc": scores["a21_gauss"], "G_margin": rates["a21_gauss"] - thr}
    H1 = [("H21a", "R2", "LDS", "threshold mass (registered) vs LDS-weighted regressor, rate margin"),
          ("H21b", "LDS", "R0", "LDS-weighted regressor vs registered regressor R0, both rate margin"),
          ("H21c", "G_exc", "G_margin", "Gaussian head: exceedance probability P(r >= tau) vs mean margin, same weights"),
          ("H21d", "R2", "G_exc", "threshold mass (registered) vs Gaussian-head exceedance probability")]
    gsd = ens(L["a21_gauss"], "pred_sd_bpm") if "pred_sd_bpm" in L["a21_gauss"][0] else np.full(len(y), np.nan)
    # descriptive control (not a hypothesis): exceedance from the seed-averaged mean and SD, separating the effect of
    # averaging per-seed probabilities from the per-child predicted spread
    sc1x = dict(sc1, G_exc_params=norm.sf((thr - rates["a21_gauss"]) / gsd))
    Ht1, ci1 = hyp_table(y, sc1x, H1, np.random.default_rng([SEED, 21, 1]))
    m1 = metric_rows(y, thr, gt, band, {
        "R2": ("RespSalience threshold mass (registered)", sc1["R2"], E.pred_rr_bpm.to_numpy(float)),
        "R0": ("R0 regressor, L1 (registered)", sc1["R0"], R0.pred_rr_bpm.to_numpy(float)),
        "LDS": ("R0 + LDS-weighted L1", sc1["LDS"], rates["a21_lds"]),
        "G_exc": ("Gaussian head, P(r >= tau), mean of per-seed probabilities", sc1["G_exc"], rates["a21_gauss"]),
        "G_exc_params": ("Gaussian head, P(r >= tau) from seed-averaged mean and SD (descriptive)", sc1x["G_exc_params"], None),
        "G_margin": ("Gaussian head, mean margin", sc1["G_margin"], None)}, ci1)
    m1["note"] = ""
    m1.loc[m1.key == "G_exc", "note"] = (f"ensemble predicted SD median {np.nanmedian(gsd):.2f} breaths/min "
                                         f"(IQR {np.nanpercentile(gsd, 25):.2f}-{np.nanpercentile(gsd, 75):.2f}); "
                                         f"Spearman(SD, |error|) {spearmanr(gsd, np.abs(rates['a21_gauss'] - gt)).correlation:.3f}"
                                         if np.all(np.isfinite(gsd)) else "")
    seed_tab += seed_rows(y, gt, thr, L["a21_lds"], "LDS", "margin") + seed_rows(y, gt, thr, L["a21_gauss"], "G_exc", "tachy_score") \
        + seed_rows(y, gt, thr, L["a21_gauss"], "G_margin", "margin")

    # ---------------- Part 2
    sc2 = {"R2": base["R2"]}
    for r, kk in (("a21_sig1", "S1"), ("a21_sig4", "S4"), ("a21_grid120", "G120")):
        sc2[f"{kk}_mass"] = scores[r]; sc2[f"{kk}_mean"] = rates[r] - thr
        seed_tab += seed_rows(y, gt, thr, L[r], f"{kk}_mass", "tachy_score")
    H2 = [("H21e", "S1_mass", "S1_mean", "target SD 1: threshold mass vs mean margin, same weights"),
          ("H21f", "S4_mass", "S4_mean", "target SD 4: threshold mass vs mean margin, same weights"),
          ("H21g", "G120_mass", "G120_mean", "grid 6-120: threshold mass vs mean margin, same weights"),
          ("H21h", "S1_mass", "R2", "target SD 1 vs registered SD 2, threshold mass"),
          ("H21i", "S4_mass", "R2", "target SD 4 vs registered SD 2, threshold mass"),
          ("H21j", "G120_mass", "R2", "grid 6-120 vs registered 6-90, threshold mass")]
    Ht2, ci2 = hyp_table(y, sc2, H2, np.random.default_rng([SEED, 21, 2]))
    sys2 = {"R2": ("registered: SD 2, grid 6-90, mass", sc2["R2"], E.pred_rr_bpm.to_numpy(float))}
    for r, kk, lab in (("a21_sig1", "S1", "SD 1"), ("a21_sig4", "S4", "SD 4"), ("a21_grid120", "G120", "grid 6-120")):
        sys2[f"{kk}_mass"] = (f"{lab}, threshold mass", sc2[f"{kk}_mass"], rates[r])
        sys2[f"{kk}_mean"] = (f"{lab}, mean margin", sc2[f"{kk}_mean"], None)
    m2 = metric_rows(y, thr, gt, band, sys2, ci2)
    above = np.flatnonzero(gt > 90)
    checks["P2_above_grid_children"] = [{"subject_id": coh.index[i], "gt_rr_bpm": float(gt[i]),
                                         "registered_pred": float(E.pred_rr_bpm.iloc[i]),
                                         "grid120_pred": float(rates["a21_grid120"][i])} for i in above]

    # ---------------- Part 3 (descriptive)
    sc3, sys3 = {}, {}
    dur = [(300, W.tachy_score.to_numpy(float), W.pred_rr_bpm.to_numpy(float), "a21_reg_w12", "A18 registered")]
    for win, r_sal, r_reg in ((600, "a21_sal_w24", "a21_reg_w24"), (900, "a21_sal_w36", "a21_reg_w36"),
                              (1200, "a21_sal_w48", "a21_reg_w48")):
        dur.append((win, scores[r_sal], rates[r_sal], r_reg, "A21"))
    rows3 = []
    for win, mass, rate, rreg, src in dur + [(1440, base["R2"], E.pred_rr_bpm.to_numpy(float), None, "registered")]:
        t = DURATION_S[win]; rr0 = rates[rreg] if rreg else R0.pred_rr_bpm.to_numpy(float)
        sc3[f"mass_{t:g}"] = mass; sc3[f"mean_{t:g}"] = rate - thr; sc3[f"R0_{t:g}"] = rr0 - thr
        sys3[f"mass_{t:g}"] = (f"{t:g} s, RespSalience threshold mass ({src})", mass, rate)
        sys3[f"mean_{t:g}"] = (f"{t:g} s, RespSalience mean margin", rate - thr, None)
        sys3[f"R0_{t:g}"] = (f"{t:g} s, R0 regressor margin ({'registered' if rreg is None else 'A21'})", rr0 - thr, rr0)
    for rr_ in ("a21_sal_w24", "a21_sal_w36", "a21_sal_w48"):
        seed_tab += seed_rows(y, gt, thr, L[rr_], rr_, "tachy_score")
    for rr_ in ("a21_reg_w12", "a21_reg_w24", "a21_reg_w36", "a21_reg_w48"):
        seed_tab += seed_rows(y, gt, thr, L[rr_], rr_, "margin")
    contr = []
    for win in DURATION_S:
        t = f"{DURATION_S[win]:g}"
        contr += [(f"mass_{t}", f"mean_{t}"), (f"mass_{t}", f"R0_{t}")]
        if win != 1440:
            contr += [(f"mass_{t}", "mass_57.6"), (f"R0_{t}", "R0_57.6")]
    ci3 = boot_ci(y, sc3, contr, np.random.default_rng([SEED, 21, 3]))
    m3 = metric_rows(y, thr, gt, band, sys3, ci3)
    for a, b in contr:
        lo, hi, nb = ci3[f"{a}-{b}"]
        rows3.append({"contrast": f"{a} - {b}", "delta": A18.auroc(y, sc3[a]) - A18.auroc(y, sc3[b]),
                      "delta_ci_low": lo, "delta_ci_high": hi, "n_boot_used": nb})
    c3 = pd.DataFrame(rows3)

    # ---------------- Part 4 (descriptive). On stand-ins (check) only the gate runs on registered data: the estimation
    # path is exercised by synthetic_p4, so no recalibrated estimate of the registered score exists before the freeze.
    inner = A18.rd(FILES["inner"])
    check_inner(inner, coh, outer, log)
    reg = pd.read_csv(FILES["metrics"])
    reg_row = reg[(reg.system == REG_SYSTEM) & (reg.age_band == "pooled")].iloc[0]
    if stand_in:
        raw = base["R2"]; a_, b_ = S.calibration_intercept_slope(y, raw)
        got = {"brier": S.brier(y, raw), "ece": S.ece(y, raw)[0], "cal_intercept": a_, "cal_slope": b_}
        for kk, v in got.items():
            if abs(v - float(reg_row[kk])) > 1e-9:
                C.stop(f"A21 P4 gate: raw {kk} {v!r} != registered {reg_row[kk]!r}")
        log("[A21 P4 gate] raw Brier, ECE and calibration intercept/slope reproduce primary_metrics.csv to 1e-9 "
            "(check: no recalibration fitted on registered data)")
        p4 = ()
    else:
        m4, dc4, cells4, bins4, sc4 = part4_recal(base["R2"], y, folds, inner, reg_row, np.random.default_rng([SEED, 21, 4]), log)
        p4 = (("p4_metrics.csv", m4), ("p4_decision_curve.csv", dc4), ("p4_cells.csv", cells4),
              ("p4_reliability_bins.csv", bins4))

    # ---------------- write
    od.mkdir(parents=True, exist_ok=True)
    for name, df in (("p1_hypotheses.csv", Ht1), ("p1_metrics.csv", m1), ("p2_hypotheses.csv", Ht2), ("p2_metrics.csv", m2),
                     ("p3_metrics.csv", m3), ("p3_contrasts.csv", c3), ("seed_metrics.csv", pd.DataFrame(seed_tab))) + p4:
        C.write_new_csv(od / name, df)
    per_child = pd.DataFrame({"subject_id": coh.index, "fold": folds, "age_band": band, "threshold_bpm": thr,
                              "gt_rr_bpm": gt, "gt_tachy": y, **{f"p1_{k}": v for k, v in sc1x.items()},
                              **{f"p2_{k}": v for k, v in sc2.items() if k != "R2"},
                              **{f"p3_{k}": v for k, v in sc3.items()}})
    if not stand_in:
        per_child["p4_platt"] = sc4["platt"]; per_child["p4_isotonic"] = sc4["isotonic"]
    C.write_new_csv(od / "a21_scores.csv", per_child)
    return checks


def determinism_repeat(out: Path, cohort, outer, log) -> dict:
    """Refit outer0/seed0 of every role and compare with the saved fit."""
    coh = cohort.set_index("subject_id"); fd = fold_raw(0, cohort, outer); fd["coh"] = coh; res = {}
    for role, spec in ROLES.items():
        r, _ = run_role_fit(role, spec, fd, 0)
        saved = A18.rd(out / "models" / role / "outer0" / "seed0" / "predictions.csv")
        res[role] = float(max(np.max(np.abs(r["pred_rr_bpm"] - saved.pred_rr_bpm.to_numpy(float))),
                              np.max(np.abs(r["tachy_score"] - saved.tachy_score.to_numpy(float)))))
    passed = max(res.values()) <= TOL_REPRO
    log(f"[A21] determinism repeat outer0/seed0, max |difference| over roles {max(res.values()):.2e}: "
        f"{'passes' if passed else 'FAILS'}")
    return {"repeat_max_abs_diff_by_role": res, "repeat_passes": passed}


# --------------------------------------------------------------------------------------------- stand-ins (check only)
def make_stand_ins(out: Path, log):
    """Registered fits copied in place of the 360 A21 fits so the analysis runs on known numbers: salience roles <- the
    primary seeds (the 12-s duration role is A18's own), regression roles <- the R0 seeds; the Gaussian role gets the
    R0 rates and a constant SD of 5 breaths/min."""
    for role, spec in ROLES.items():
        src_role = "primary" if spec["kind"] == "sal" else "reghead"
        for k in range(C.N_FOLDS):
            for s in SEEDS:
                d = A18.rd(C.OUT / "models" / src_role / f"outer{k}" / f"seed{s}" / "predictions.csv")
                od = out / "models" / role / f"outer{k}" / f"seed{s}"
                if od.exists():
                    shutil.rmtree(od)
                od.mkdir(parents=True)
                d = d.copy(); d["role"] = role
                if spec["kind"] == "reg":
                    thr = d.threshold_bpm.to_numpy(float); pr = d.pred_rr_bpm.to_numpy(float)
                    d["tachy_score"] = norm.sf((thr - pr) / 5.0) if spec["loss"] == "gauss" else pr - thr
                    if spec["loss"] == "gauss":
                        d["pred_sd_bpm"] = 5.0
                d.to_csv(od / "predictions.csv", index=False)
                C.write_new_json(od / "DONE.json", {"stand_in": True, "source_role": src_role})
    log("[A21 check] stand-ins written for 12 roles x 30 fits")


def synthetic_p4(log):
    """Positive control for Part 4: an under-dispersed score (true slope 1.6) must be pulled to a slope near 1."""
    rng = np.random.default_rng([SEED, 21, 99])
    n_out, n_in = 332, 1328
    def draw(n):
        Lt = rng.normal(-1.2, 2.0, n); yv = (rng.random(n) < 1 / (1 + np.exp(-Lt))).astype(int)
        return yv, 1 / (1 + np.exp(-(Lt / 1.6 - 0.1)))
    y, s = draw(n_out); folds = np.arange(n_out) % 5
    inner = []
    for k in range(5):
        yi, si = draw(n_in // 5 * 1)
        inner.append(pd.DataFrame({"outer_fold": k, "gt_tachy": yi, "tachy_score": si}))
    inner = pd.concat(inner, ignore_index=True)
    m4, dc4, cells, _, _ = part4_recal(s, y, folds, inner, None, np.random.default_rng([SEED, 21, 98]), log)
    log("[A21 check P4 synthetic] " + "; ".join(f"{r.score}: slope {r.cal_slope:.2f}, ECE {r.ece:.3f}, Brier {r.brier:.3f}"
                                                for r in m4.itertuples()))
    return m4


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("check", "fit", "analyze"))
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--roles", default=",".join(ROLES))
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    out = Path(a.out).resolve(); real = out == C.OUT.resolve()
    if a.part == "check" and real:
        C.stop("check writes to a scratch directory only (pass --out)")
    if a.part != "check" and not real:
        C.stop("fit and analyze write the registered outputs only")
    roles = [r for r in a.roles.split(",") if r]
    if not set(roles) <= set(ROLES):
        C.stop(f"unknown role(s): {sorted(set(roles) - set(ROLES))}")
    folds = [int(x) for x in a.folds.split(",")]
    logf = adir(out) / "a21.log"
    sha = record_protocol(out)

    def log(s):
        print(s, flush=True)
        with open(logf, "a", encoding="utf-8") as fh:
            fh.write(f"{C.now_utc()} {s}\n")
    t0 = time.time()
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    log(f"[A21] {a.part} start; addendum sha256 {sha}; git {C.git_info()['commit']}")
    if a.part in ("check", "fit"):
        if C.free_ram_gb() < MIN_FREE_RAM_START:
            C.stop(f"A21: only {C.free_ram_gb():.1f} GB host RAM free (need {MIN_FREE_RAM_START})")
        g = gates(cohort, outer, log)
        g.update({"addendum_sha256": sha, "script_sha256": C.sha256_file(Path(__file__)), "git": C.git_info()["commit"],
                  "finished_utc": C.now_utc()})
        gname = adir(out) / f"gates_{time.strftime('%Y%m%d-%H%M%S')}.json"
        C.write_new_json(gname, g)
    if a.part == "check":
        run_fits(out, cohort, outer, log, list(ROLES), [0], [0], smoke=True)
        for role in ROLES:
            d = A18.rd(out / "models" / role / "outer0" / "seed0" / "predictions.csv")
            log(f"[A21 check] smoke {role}: {len(d)} rows, finite {bool(np.all(np.isfinite(d.pred_rr_bpm)) and np.all(np.isfinite(d.tachy_score)))}")
        shutil.rmtree(out / "models")
        make_stand_ins(out, log)
        analyze(out, cohort, outer, log, stand_in=True)
        synthetic_p4(log)
    elif a.part == "fit":
        run_fits(out, cohort, outer, log, roles, folds, list(SEEDS))
    else:
        checks = analyze(out, cohort, outer, log)
        checks.update(determinism_repeat(out, cohort, outer, log))
        checks.update({"addendum_sha256": sha, "script_sha256": C.sha256_file(Path(__file__)),
                       "git": C.git_info()["commit"], "finished_utc": C.now_utc()})
        C.write_new_json(adir(out) / "analysis_checks.json", checks)
    log(f"[A21] {a.part} done ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
