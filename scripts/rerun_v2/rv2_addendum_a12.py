"""Addendum A12 (analysis_protocol_addendum_A12.yaml, deviation D26) -- SECONDARY, MECHANISM: when does a
decision-aware read-out beat regression-then-threshold?

Registered 2026-11-25, after the earlier NCHSDB comparisons were known (no advantage of the decision-aware read-out on
clean or uniformly degraded contact-belt signals; scripts/nchsdb_framing.py, scripts/nchsdb_headswap.py) and after a
pre-registration simulation of Part 1's model. Nothing in A12 touches a Pediatric-RR prediction, model or test result.

Part 1, theory (no data). Rate R, threshold t, measurement noise s per child. The ideal regression score is the
posterior mean m = E[R | data]; the decision-aware score is q = P(R >= t | data). When every child's posterior has the
same shape (same s), q is an increasing function of m, so the two scores rank children identically: equal ROC curves,
and only the alert cut-off can differ (shrinkage pulls m below t for fast breathers). When s varies between children,
q is the Neyman-Pearson-optimal ranking and m is not. Exact simulation over a pre-specified grid.
Part 2, reliability profile (descriptive). Spectral SNR at the reference rate of every Pediatric-RR camera waveform
(each child's clean flow from the outer extractor that never trained on that child) and of every NCHSDB belt window:
spread across subjects and Spearman correlation with the reference rate.
Part 3, dose-response (two pre-specified hypotheses). NCHSDB belt windows with controlled additive noise: uniform,
varying between infants at a matched mean, or rising with the true rate. Fixed ROCKET features and ONE estimator
(ridge) for both read-outs, so only the training target differs: the rate (score = estimated rate) or the indicator
rate >= 60 (score = estimated P(rate >= 60)); subject-disjoint folds; the paired difference in window-level AUROC,
with an infant-cluster bootstrap.

    python scripts/rerun_v2/rv2_addendum_a12.py                    # step S43; CPU only
    ... --out <dir> --synthetic --draws N --n-boot N --cells a,b   (pre-freeze tests only; real outputs refuse them)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only: never open a CUDA context beside the GPU jobs
import warnings

import numpy as np
import pandas as pd
from scipy import signal as ss
from scipy.linalg import LinAlgWarning
from scipy.stats import norm, rankdata, spearmanr

warnings.filterwarnings("ignore", category=LinAlgWarning)   # ill-conditioned ridge solves at the smallest penalties
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A12.yaml"
SEED = 20261125
NCH_FILE = C.ROOT / "outputs" / "nchsdb_waveforms.npz"
FS_BELT, FS_CAM = 32.0, 25.0
T_NEO = 60.0                                  # WHO cut-off for infants under 2 months (all NCHSDB windows)
N_BOOT = 2000

# Part 1 -- theory
TH_N, TH_MU, TH_TAU = 200_000, 45.0, 12.0     # neonatal-like rates: R ~ N(45, 12^2); P(R >= 60) ~ 0.11
TH_SCEN = (("homogeneous", "s = 3", "hom", 3.0, 0.0, 0.0), ("homogeneous", "s = 6", "hom", 6.0, 0.0, 0.0),
           ("homogeneous", "s = 10", "hom", 10.0, 0.0, 0.0),
           ("varies between children", "median s 6, log-SD 0.25", "het", 6.0, 0.25, 0.0),
           ("varies between children", "median s 6, log-SD 0.5", "het", 6.0, 0.5, 0.0),
           ("varies between children", "median s 6, log-SD 1.0", "het", 6.0, 1.0, 0.0),
           ("varies between children", "median s 6, log-SD 1.5", "het", 6.0, 1.5, 0.0),
           ("rises with rate", "s = 3 at 30/min, x2 per 30/min", "rate", 3.0, 0.0, np.log(2.0)),
           ("rises with rate", "s = 3 at 30/min, x3 per 30/min", "rate", 3.0, 0.0, np.log(3.0)),
           ("both", "x3 per 30/min and log-SD 0.5", "rate", 3.0, 0.5, np.log(3.0)))

# Part 2 -- reliability
BAND_HZ = (0.1, 1.7)                          # 6-102 breaths/min
PEAK_HW, EXCL_HW = 3.0, 6.0                   # breaths/min: peak window around the reference; excluded from the floor

# Part 3 -- dose-response: (name, mean noise multiplier, between-infant log-SD, rate slope per 30 breaths/min)
CELLS = (("clean", 0.0, 0.0, 0.0), ("uniform_0.5", 0.5, 0.0, 0.0), ("uniform_1.0", 1.0, 0.0, 0.0),
         ("uniform_2.0", 2.0, 0.0, 0.0), ("between_infant_0.5", 1.0, 0.5, 0.0),
         ("between_infant_1.0", 1.0, 1.0, 0.0), ("between_infant_1.5", 1.0, 1.5, 0.0),
         ("rate_x2", 1.0, 0.0, float(np.log(2.0))), ("rate_x3", 1.0, 0.0, float(np.log(3.0))),
         ("rate_x3_between_infant_1.0", 1.0, 1.0, float(np.log(3.0))))
REF_CELL = "uniform_1.0"
HYPOTHESES = (("H1", "between_infant_1.0", "reliability varying between infants raises the decision-aware advantage"),
              ("H2", "rate_x3", "reliability falling with the breathing rate raises the decision-aware advantage"))
N_DRAWS, N_FOLDS, MIN_POS_INFANTS = 5, 5, 5
ROCKET_GROUPS = ((9, 1), (9, 2), (9, 4), (11, 1), (11, 4), (7, 2), (5, 1), (13, 2))   # scripts/nchsdb_headswap.py
ROCKET_K = 96
RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-2, 5, 15))


def adir(a) -> Path:
    return Path(a.out) / "addendum_A12"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A12.yaml differs from the copy used for earlier A12 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC, ties counted 1/2."""
    y = np.asarray(y, bool); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


SPEC_FIXED = 0.90


def sens_at_spec(y, s, spec: float = SPEC_FIXED) -> float:
    """Sensitivity at the cut that gives the stated specificity (alert = score above the negatives' quantile)."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    return float(np.mean(s[y] > np.quantile(s[~y], spec)))


# --------------------------------------------------------------------------------------------- #
# Part 1: theory
# --------------------------------------------------------------------------------------------- #
def theory() -> pd.DataFrame:
    rng = np.random.default_rng([SEED, 1])
    R = rng.normal(TH_MU, TH_TAU, TH_N); D = R >= T_NEO
    z_noise, z_child = rng.standard_normal(TH_N), rng.standard_normal(TH_N)
    rows = []
    for family, label, kind, s0, logsd, slope in TH_SCEN:
        s = np.full(TH_N, s0)
        if logsd:
            s = s * np.exp(logsd * z_child)
        if kind == "rate":
            s = s * np.exp(slope * (R - 30.0) / 30.0)
        Y = R + s * z_noise
        w = TH_TAU ** 2 / (TH_TAU ** 2 + s ** 2)
        m = w * Y + (1 - w) * TH_MU                               # posterior mean: the ideal regression
        v = np.sqrt(TH_TAU ** 2 * s ** 2 / (TH_TAU ** 2 + s ** 2))
        logq = norm.logsf((T_NEO - m) / v)                        # log P(R >= t | data), no saturation ties
        am, aq = auroc(D, m), auroc(D, logq)
        # NB: m >= t is the same rule as q >= 0.5 here, so the two ROC curves meet at the WHO cut; they are compared
        # at a fixed clinical specificity instead
        rows.append({"family": family, "scenario": label, "auroc_regression": am, "auroc_decision": aq,
                     "delta": aq - am, "sens_regression_at_who_cut": float(np.mean(m[D] >= T_NEO)),
                     "spec_regression_at_who_cut": float(np.mean(m[~D] < T_NEO)),
                     "sens_regression_at_spec_0.90": sens_at_spec(D, m), "sens_decision_at_spec_0.90": sens_at_spec(D, logq),
                     "mean_shrinkage_bias_if_tachypneic": float(np.mean(m[D] - R[D])), "n": TH_N})
    T = pd.DataFrame(rows)
    hom = T[T.family == "homogeneous"]
    if np.max(np.abs(hom.delta)) > 1e-12:
        C.stop(f"A12 theory check: homogeneous noise must give identical ROC curves (max |delta| {hom.delta.abs().max():.2e})")
    return T


# --------------------------------------------------------------------------------------------- #
# Part 2: reliability profile
# --------------------------------------------------------------------------------------------- #
def snr_db(x: np.ndarray, fs: float, rr: float) -> float:
    """10*log10 of the PSD peak within +-3 breaths/min of the reference rate over the median PSD of the band outside
    +-6 breaths/min of the reference and of its second harmonic (Welch, 30-s Hann segments, 50% overlap)."""
    x = np.asarray(x, float) - np.mean(x)
    nper = int(min(len(x), round(30 * fs)))
    f, p = ss.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, detrend="constant")
    bpm = f * 60.0
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    pk = band & (np.abs(bpm - rr) <= PEAK_HW)
    floor = band & (np.abs(bpm - rr) > EXCL_HW) & (np.abs(bpm - 2 * rr) > EXCL_HW)
    if not pk.any() or floor.sum() < 3:
        return float("nan")
    return float(10 * np.log10(p[pk].max() / (np.median(p[floor]) + 1e-20)))


def load_camera(synthetic: bool):
    if synthetic:
        return synth_camera()
    rows, sigs = [], []
    for k in range(C.N_FOLDS):
        for f in sorted((C.OUTER_SIG_ROOT / f"fold{k}").glob("*.npz")):
            z = np.load(f, allow_pickle=False)
            if str(z["rv2_scope"]) != "test":
                continue
            rows.append({"subject": str(z["subject_id"]), "video": str(z["video_id"]), "fold": k,
                         "rr": float(z["gt"]), "age_months": int(z["age_months"])})
            sigs.append(np.asarray(z["flow"], float))
    D = pd.DataFrame(rows)
    if len(D) != 332 or D.duplicated(["subject", "video"]).any():
        C.stop(f"A12: expected 332 distinct Pediatric-RR test-scope waveforms, found {len(D)}")
    return D, sigs


def load_belt(synthetic: bool):
    if synthetic:
        return synth_belt()
    z = np.load(NCH_FILE, allow_pickle=True)
    X, rec, rr = np.asarray(z["X"], np.float32), z["record"].astype(str), z["gt_rr"].astype(float)
    if not (np.isfinite(X).all() and np.isfinite(rr).all()):
        C.stop("A12: NCHSDB windows contain non-finite values")
    return X, rec, rr


def reliability(cam, belt, n_boot: int):
    D, sigs = cam
    D = D.copy(); D["snr_db"] = [snr_db(x, FS_CAM, r) for x, r in zip(sigs, D.rr)]
    X, rec, rr = belt
    W = pd.DataFrame({"record": rec, "rr": rr, "snr_db": [snr_db(x, FS_BELT, r) for x, r in zip(X, rr)]})
    B = W.groupby("record").agg(rr=("rr", "mean"), snr_db=("snr_db", "median")).reset_index()
    if D.snr_db.isna().any() or W.snr_db.isna().any():
        C.stop("A12: an SNR is undefined")
    band = np.where(D.age_months < 2, "<2mo", np.where(D.age_months < 12, "2-12mo", "12-60mo"))
    rng = np.random.default_rng([SEED, 200])
    out = []
    for name, sub, unit in (("Pediatric-RR camera (clean outer flow)", D[["rr", "snr_db"]], "child"),
                            ("NCHSDB contact belt (infant median of windows)", B[["rr", "snr_db"]], "infant")):
        v, r = sub.snr_db.to_numpy(), sub.rr.to_numpy()
        bs_sd, bs_rho = [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(v), len(v))
            bs_sd.append(np.std(v[i], ddof=1)); bs_rho.append(spearmanr(v[i], r[i])[0])
        out.append({"signal": name, "unit": unit, "n": len(v), "median_snr_db": float(np.median(v)),
                    "iqr_snr_db": float(np.subtract(*np.percentile(v, [75, 25]))), "sd_snr_db": float(np.std(v, ddof=1)),
                    "sd_ci_low": float(np.percentile(bs_sd, 2.5)), "sd_ci_high": float(np.percentile(bs_sd, 97.5)),
                    "spearman_snr_vs_rate": float(spearmanr(v, r)[0]),
                    "rho_ci_low": float(np.nanpercentile(bs_rho, 2.5)), "rho_ci_high": float(np.nanpercentile(bs_rho, 97.5)),
                    "_boot_sd": np.array(bs_sd)})
    diff = out[0].pop("_boot_sd") - out[1].pop("_boot_sd")      # independent bootstraps of the two cohorts
    S = pd.DataFrame(out)
    S["sd_difference_camera_minus_belt"] = [float(S.sd_snr_db.iloc[0] - S.sd_snr_db.iloc[1]), np.nan]
    S["sd_difference_ci"] = [f"[{np.percentile(diff, 2.5):.2f}, {np.percentile(diff, 97.5):.2f}]", ""]
    bands = pd.DataFrame([{"age_band": b, "n": int((band == b).sum()), "median_snr_db": float(D.snr_db[band == b].median()),
                           "spearman_snr_vs_rate": float(spearmanr(D.snr_db[band == b], D.rr[band == b])[0])}
                          for b in ("<2mo", "2-12mo", "12-60mo")])
    D["age_band"] = band
    return D, W, S, bands


# --------------------------------------------------------------------------------------------- #
# Part 3: dose-response
# --------------------------------------------------------------------------------------------- #
def rocket(X: np.ndarray, batch: int = 128) -> np.ndarray:
    """Random convolutional kernels with PPV and max pooling, as scripts/nchsdb_headswap.py, on CPU in batches."""
    import torch
    g = torch.Generator().manual_seed(0)
    kern = [(torch.randn(ROCKET_K, 1, ks, generator=g), torch.randn(ROCKET_K, generator=g), ks, dil)
            for ks, dil in ROCKET_GROUPS]
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xt = torch.tensor(X[i:i + batch], dtype=torch.float32).unsqueeze(1)
            f = []
            for w, b, ks, dil in kern:
                c = torch.nn.functional.conv1d(xt, w, padding=(ks // 2) * dil, dilation=dil)
                f.append((c > b[None, :, None]).float().mean(-1).numpy()); f.append(c.max(-1).values.numpy())
            out.append(np.concatenate(f, 1))
    F = np.concatenate(out, 0)
    if not np.isfinite(F).all():
        C.stop("A12: non-finite ROCKET features")
    return F


def noise_levels(cell, rec, rr, draw: int) -> np.ndarray:
    name, mean, logsd, slope = cell
    s = np.ones(len(rec))
    rng = np.random.default_rng([SEED, 300 + [c[0] for c in CELLS].index(name), draw])
    if logsd:
        inf = np.unique(rec); mult = np.exp(logsd * rng.standard_normal(len(inf)))
        s = s * mult[np.searchsorted(inf, rec)]
    if slope:
        s = s * np.exp(slope * (rr - T_NEO) / 30.0)
    if mean == 0:
        return np.zeros(len(rec)), rng
    s = s * mean / s.mean()                                       # matched mean noise multiplier
    if abs(s.mean() - mean) > 1e-9:
        C.stop(f"A12: noise multiplier mean {s.mean()} != {mean} in {name}")
    return s, rng


def degrade(X, s, rng) -> np.ndarray:
    Y = X.astype(np.float64) + rng.standard_normal(X.shape) * (s[:, None] * X.std(axis=1, keepdims=True))
    return ((Y - Y.mean(1, keepdims=True)) / (Y.std(1, keepdims=True) + 1e-6)).astype(np.float32)


def folds_for(rec, y):
    inf = np.unique(rec); rng = np.random.default_rng([SEED, 400]); order = rng.permutation(len(inf))
    fold_of = {inf[j]: i % N_FOLDS for i, j in enumerate(order)}
    f = np.array([fold_of[r] for r in rec])
    for k in range(N_FOLDS):
        pos_inf = len(set(rec[(f != k) & y]))
        if pos_inf < MIN_POS_INFANTS:
            C.stop(f"A12: training folds without fold {k} have only {pos_inf} tachypneic infants")
        if set(rec[f == k]) & set(rec[f != k]):
            C.stop("A12: folds are not infant-disjoint")
    return f


def heads(F, rr, y, rec, folds):
    """The same estimator for both read-outs, so only the training target differs: ridge regression on the rate
    (an estimate of E[R | x], the regression read-out) and on the indicator R >= 60 (an estimate of P(R >= 60 | x),
    the decision-aware read-out). The ridge penalty of each is chosen on infant-grouped inner folds by its own
    squared error (R^2), from the same grid."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m, q = np.full(len(rr), np.nan), np.full(len(rr), np.nan)
    for k in range(N_FOLDS):
        te, tr = folds == k, folds != k
        inner = list(GroupKFold(3).split(F[tr], y[tr], rec[tr]))
        reg = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS, cv=inner)).fit(F[tr], rr[tr])
        dec = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS, cv=inner)).fit(F[tr], y[tr].astype(float))
        m[te] = reg.predict(F[te]); q[te] = dec.predict(F[te])
    return m, q


def dose_response(belt, cells, n_draws: int, n_boot: int, log):
    X, rec, rr = belt
    y = rr >= T_NEO
    folds = folds_for(rec, y)
    rows = []
    for cell in cells:
        for d in range(n_draws):
            t0 = time.time()
            s, rng = noise_levels(cell, rec, rr, d)
            F = rocket(degrade(X, s, rng))                        # clean: noise 0, the same per-window z-score
            m, q = heads(F, rr, y, rec, folds)
            rows.append(pd.DataFrame({"cell": cell[0], "draw": d, "window": np.arange(len(rr)), "record": rec, "rr": rr,
                                      "y": y.astype(int), "noise_multiplier": s, "score_regression": m,
                                      "score_decision": q}))
            log(f"[A12] {cell[0]} draw {d}: AUROC regression {auroc(y, m):.3f} decision {auroc(y, q):.3f} "
                f"({time.time() - t0:.0f} s)")
            if cell[1] == 0:                                      # the clean cell has no randomness
                break
    S = pd.concat(rows, ignore_index=True)
    # infant-cluster bootstrap: the same resamples of infants for every cell and draw (paired contrasts)
    inf = np.unique(rec); idx_of = {r: np.flatnonzero(rec == r) for r in inf}
    rng = np.random.default_rng([SEED, 900])
    boots = [np.concatenate([idx_of[r] for r in rng.choice(inf, len(inf), replace=True)]) for _ in range(n_boot)]
    by = {(c, d): (g.score_regression.to_numpy(), g.score_decision.to_numpy())
          for (c, d), g in S.groupby(["cell", "draw"])}
    names = [c[0] for c in cells]
    delta_b = {c: np.zeros(n_boot) for c in names}
    point = {}
    for c in names:
        draws = sorted(d for cc, d in by if cc == c)
        point[c] = float(np.mean([auroc(y, by[(c, d)][1]) - auroc(y, by[(c, d)][0]) for d in draws]))
        for b, ix in enumerate(boots):
            delta_b[c][b] = np.mean([auroc(y[ix], by[(c, d)][1][ix]) - auroc(y[ix], by[(c, d)][0][ix]) for d in draws])
    R = []
    for cell in cells:
        c = cell[0]; g = S[S.cell == c]
        am = float(np.mean([auroc(y, gg.score_regression) for _, gg in g.groupby("draw")]))
        aq = float(np.mean([auroc(y, gg.score_decision) for _, gg in g.groupby("draw")]))
        sens_m, spec_m, s90_m, s90_q = [], [], [], []
        for _, gg in g.groupby("draw"):
            mm, qq = gg.score_regression.to_numpy(), gg.score_decision.to_numpy()
            sens_m.append(np.mean(mm[y] >= T_NEO)); spec_m.append(np.mean(mm[~y] < T_NEO))
            s90_m.append(sens_at_spec(y, mm)); s90_q.append(sens_at_spec(y, qq))
        R.append({"cell": c, "mean_noise_multiplier": cell[1], "between_infant_log_sd": cell[2],
                  "rate_slope_per_30_bpm": cell[3], "n_draws": int(g.draw.nunique()), "auroc_regression": am,
                  "auroc_decision": aq, "delta": point[c], "ci_low": float(np.percentile(delta_b[c], 2.5)),
                  "ci_high": float(np.percentile(delta_b[c], 97.5)), "sens_regression_at_who_cut": float(np.mean(sens_m)),
                  "spec_regression_at_who_cut": float(np.mean(spec_m)),
                  "sens_regression_at_spec_0.90": float(np.mean(s90_m)), "sens_decision_at_spec_0.90": float(np.mean(s90_q))})
    R = pd.DataFrame(R)
    H = []
    if REF_CELL in names:
        for hid, c, text in HYPOTHESES:
            if c not in names:
                continue
            con = delta_b[c] - delta_b[REF_CELL]
            H.append({"hypothesis": hid, "statement": text, "cell": c, "reference": REF_CELL,
                      "contrast": point[c] - point[REF_CELL], "ci_low": float(np.percentile(con, 2.5)),
                      "ci_high": float(np.percentile(con, 97.5)),
                      "p_one_sided": float((1 + np.sum(con <= 0)) / (1 + n_boot))})
        H = pd.DataFrame(H)
        if len(H):                                                # Holm over the pre-specified hypotheses
            order = np.argsort(H.p_one_sided.to_numpy()); k = len(H); adj = np.zeros(k); run = 0.0
            for rank, i in enumerate(order):
                run = max(run, min(1.0, (k - rank) * H.p_one_sided.iloc[i])); adj[i] = run
            H["p_holm"] = adj; H["supported_at_0.05"] = H.p_holm < 0.05
    else:
        H = pd.DataFrame()
    return S, R, H


# --------------------------------------------------------------------------------------------- #
# Synthetic stand-ins (pre-freeze tests only: the pipeline runs end to end without real data)
# --------------------------------------------------------------------------------------------- #
def _breath(rate, n, fs, rng):
    t = np.arange(n) / fs; f = rate / 60.0; ph = rng.uniform(0, 2 * np.pi)
    return np.sin(2 * np.pi * f * t + ph) + 0.3 * np.sin(4 * np.pi * f * t + 2 * ph) + 0.2 * rng.standard_normal(n)


def synth_belt():
    rng = np.random.default_rng(7); X, rec, rr = [], [], []
    for i in range(30):
        base = rng.normal(50, 12)
        for w in range(12):
            r = float(np.clip(base + rng.normal(0, 4), 15, 95))
            X.append(_breath(r, 1920, FS_BELT, rng)); rec.append(f"syn{i:02d}"); rr.append(r)
    return np.asarray(X, np.float32), np.asarray(rec), np.asarray(rr)


def synth_camera():
    rng = np.random.default_rng(8); rows, sigs = [], []
    for i in range(60):
        r = float(np.clip(rng.normal(40, 12), 15, 90))
        sigs.append(_breath(r, 1440, FS_CAM, rng) + rng.uniform(0, 2) * rng.standard_normal(1440))
        rows.append({"subject": f"c{i:02d}", "video": "v", "fold": i % 5, "rr": r, "age_months": int(rng.integers(0, 60))})
    return pd.DataFrame(rows), sigs


# --------------------------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--synthetic", action="store_true", help="pre-freeze tests only: synthetic stand-ins for the data")
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--cells", default="", help="pre-freeze tests only: comma list of Part 3 cells")
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.synthetic or a.draws != N_DRAWS or a.n_boot != N_BOOT or a.cells):
        C.stop("real outputs refuse every override (synthetic, draws, n-boot, cells)")
    t0 = time.time()
    sha = record_protocol(a)
    log = lambda s: print(s, flush=True)
    cells = [c for c in CELLS if not a.cells or c[0] in a.cells.split(",")]

    T = theory()
    C.write_new_csv(adir(a) / "theory_simulation.csv", T)
    log(f"[A12] part 1 done ({time.time() - t0:.0f} s)")

    cam, belt = load_camera(a.synthetic), load_belt(a.synthetic)
    D, W, S2, bands = reliability(cam, belt, a.n_boot)
    C.write_new_csv(adir(a) / "reliability_camera_children.csv", D)
    C.write_new_csv(adir(a) / "reliability_belt_windows.csv", W)
    C.write_new_csv(adir(a) / "reliability_summary.csv", S2)
    C.write_new_csv(adir(a) / "reliability_camera_by_age_band.csv", bands)
    log(f"[A12] part 2 done ({time.time() - t0:.0f} s)")

    S3, R3, H3 = dose_response(belt, cells, a.draws, a.n_boot, log)
    C.write_new_csv(adir(a) / "dose_response_window_scores.csv", S3)
    C.write_new_csv(adir(a) / "dose_response.csv", R3)
    C.write_new_csv(adir(a) / "hypotheses.csv", H3 if len(H3) else pd.DataFrame(columns=["hypothesis"]))
    X, rec, rr = belt
    C.write_new_json(adir(a) / "summary.json", {
        "theory": {"homogeneous_max_abs_delta": float(T[T.family == "homogeneous"].delta.abs().max()),
                   "max_delta": float(T.delta.max())},
        "reliability": S2.drop(columns=["sd_difference_ci"]).to_dict("records"),
        "dose_response": {"n_windows": int(len(rr)), "n_infants": int(len(set(rec))),
                          "tachypneic_windows": int((rr >= T_NEO).sum()),
                          "tachypneic_infants": int(len(set(rec[rr >= T_NEO]))),
                          "hypotheses": H3.to_dict("records") if len(H3) else []},
        "synthetic": bool(a.synthetic), "minutes": round((time.time() - t0) / 60, 1), "finished_utc": C.now_utc()})
    mf = [{"claim_id": f"A12|theory|{r.family}|{r.scenario}", "analysis": "addendum A12 theory (simulation)",
           "method": "posterior mean vs posterior exceedance probability, Gaussian model", "metric": "delta_auroc",
           "value": r.delta, "ci_low": np.nan, "ci_high": np.nan, "n": r.n, "p_value": np.nan,
           "source_table": "addendum_A12/theory_simulation.csv"} for r in T.itertuples()]
    mf += [{"claim_id": f"A12|reliability|{r.signal}", "analysis": "addendum A12 reliability profile (descriptive)",
            "method": "Welch SNR at the reference rate; SD across subjects", "metric": "sd_snr_db", "value": r.sd_snr_db,
            "ci_low": r.sd_ci_low, "ci_high": r.sd_ci_high, "n": r.n, "p_value": np.nan,
            "source_table": "addendum_A12/reliability_summary.csv"} for r in S2.itertuples()]
    mf += [{"claim_id": f"A12|dose_response|{r.cell}", "analysis": "addendum A12 dose-response on NCHSDB belt windows",
            "method": "ROCKET + ridge on rate vs on the indicator, infant-cluster bootstrap",
            "metric": "delta_auroc_decision_minus_regression",
            "value": r.delta, "ci_low": r.ci_low, "ci_high": r.ci_high, "n": len(rr), "p_value": np.nan,
            "source_table": "addendum_A12/dose_response.csv"} for r in R3.itertuples()]
    mf += [{"claim_id": f"A12|{r.hypothesis}|{r.cell}", "analysis": "addendum A12 pre-specified hypothesis",
            "method": f"contrast with {r.reference}; one-sided infant-cluster bootstrap, Holm", "metric": "delta_contrast",
            "value": r.contrast, "ci_low": r.ci_low, "ci_high": r.ci_high, "n": len(rr), "p_value": r.p_holm,
            "source_table": "addendum_A12/hypotheses.csv"} for r in (H3.itertuples() if len(H3) else [])]
    M = pd.DataFrame(mf)
    M["age_band"] = "n/a"; M["cohort"] = "simulation / Pediatric-RR + NCHSDB signals"
    M["script_commit"] = C.git_info()["commit"]; M["addendum_sha256"] = sha
    M["figure_or_table_target"] = "mechanism section (supplement)"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A12.csv", M)
    log(f"[A12] done ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
