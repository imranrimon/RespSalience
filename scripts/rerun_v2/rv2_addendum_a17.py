"""Addendum A17 (analysis_protocol_addendum_A17.yaml, deviation D31) -- SECONDARY, MECHANISM, POST HOC: a repaired
test of A12's H2 and a direct test of the misspecification reading of A12's clean-belt result.

POST HOC. Registered 2026-11-25 AFTER the results of A12 (step S43) and A14 (step S45) were known:
  * A12/A14's H2 cells added white noise whose SD was set by each window's true rate, so the noise level itself was a
    rate cue (one roughness statistic gave AUROC 0.92 for rate >= 60 on NCHSDB; the ETNA plethysmogram, at chance when
    clean, reached 0.99 under that noise): H2 did not test the mechanism (Failed checks, 2026-11-25).
  * A12's clean belt showed a decision-aware advantage of +0.104 [0.063, 0.159] (ridge on ROCKET features, window
    level), where the earlier head-swap (direct FFT rate 0.746 vs ROCKET + logistic 0.760, infant level) showed none.
    The reading tested here: the advantage appears when the regression read-out cannot represent the rate
    (misspecification), not because of the signal.
Nothing here changes a registered A12 or A14 result. Requested by the paper team on 2026-11-25 ("pre-register a properly
designed H2 retest or a direct test of the 'poor rate estimate' idea; both would be labelled as added after these
results").

Part 1 (H2R). Rate-dependent measurement error with no observable noise channel ("rate jitter"): every 60-s window is
band-passed (0.1-1.7 Hz), time-warped by f = exp(eps) and read over its central 30 s, so the read-out sees a clean
breathing waveform at the apparent rate f x true rate; eps ~ N(0, sigma^2) truncated at |eps| <= ln 2, with sigma the
same for every window or rising with the true rate at a matched mean. Nothing is added. Leak guards G1/G2, written
before the hypothesis table, decide whether a cohort's H2R can be read. NCHSDB belt (primary), ETNA capnogram
(replication).
Part 2 (M). Clean signals; A12's two ridge read-outs on three feature sets that make the rate progressively more
linearly available: F1 ROCKET (A12's own features; must reproduce A12's clean cell), F2 = F1 + the in-band log
spectrum, F3 = F2 + the spectral peak rate; F4 = log spectrum + peak rate without ROCKET (descriptive). A manipulation
check decides whether M1 can be read: F3 must lower the regression read-out's rate MAE by >= 10% vs F1. NCHSDB
(primary), ETNA capnogram and Pediatric-RR camera inner-fold waveforms (descriptive).

    python scripts/rerun_v2/rv2_addendum_a17.py                       # step S48; CPU only
    ... --out <dir> --synthetic --draws N --n-boot N --cohorts a,b     (pre-freeze tests only; real outputs refuse them)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only: never open a CUDA context beside the GPU jobs
import numpy as np
import pandas as pd
from scipy import signal as ss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C               # noqa: E402
import rv2_addendum_a12 as A12       # noqa: E402  frozen A12 (commit 0b0e213): ROCKET, ridge read-outs, folds, AUROC
import rv2_addendum_a14 as A14       # noqa: E402  frozen A14 (commit 124c2d0): the ETNA window builder
import rv2_addendum_a15 as A15       # noqa: E402  frozen A15 (commit 661ba8d): the frozen F6 spectral rule's arguments

ADDENDUM = HERE / "analysis_protocol_addendum_A17.yaml"
SEED = A12.SEED
T_NEO = A12.T_NEO
N_BOOT, N_DRAWS = A12.N_BOOT, A12.N_DRAWS
FS_BELT, FS_CAM = 32.0, 25.0
N_READ = 960                                   # Part 1 read-out input: 30 s at 32 Hz
SIGMA0 = 0.15                                  # SD of log(apparent / true rate), mean over windows
EPS_MAX = float(np.log(2.0))                   # warp factor f in [1/2, 2]: a 30-s read needs at most the 60-s window
# Part 1 cells: (name, mean sigma, rate slope per 30 breaths/min)
JITTER_CELLS = (("clean", 0.0, 0.0), ("jitter_uniform", SIGMA0, 0.0),
                ("jitter_rate_x2", SIGMA0, float(np.log(2.0))), ("jitter_rate_x3", SIGMA0, float(np.log(3.0))))
REF_CELL, TEST_CELL = "jitter_uniform", "jitter_rate_x3"
RATE_CELLS = ("jitter_rate_x2", "jitter_rate_x3")
G1_MARGIN, G2_MARGIN, M2_BOUND = 0.02, 0.05, 0.03
COHORTS = ("nchsdb", "etna_capnogram", "camera")
COHORT_LABEL = {"nchsdb": "NCHSDB contact belt (US neonates)", "etna_capnogram": "ETNA capnogram (Kenyan neonates)",
                "camera": "Pediatric-RR camera, inner-fold waveforms"}
BOOT_TAIL = {"nchsdb": 900, "etna_capnogram": 910, "camera": 920}
FEATURE_SETS = ("F1_rocket", "F2_rocket_logspectrum", "F3_rocket_logspectrum_peak", "F4_logspectrum_peak")
LOG_FLOOR = 1e-4                              # log10(normalised PSD + floor): no near-constant bins blow up on scaling
MANIP_MIN_GAIN = 0.10                         # M1 is read only if F3 lowers the regression rate MAE by >= 10% vs F1
A12_SCORES = C.OUT / "addendum_A12" / "dose_response_window_scores.csv"
A14_SCORES = C.OUT / "addendum_A14" / "window_scores_C_capnogram.csv"
REPRO_TOL = 1e-9
CAMERA_N = 332


def adir(a) -> Path:
    return Path(a.out) / "addendum_A17"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A17.yaml differs from the copy used for earlier A17 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def zscore(Y) -> np.ndarray:
    """Per-window z-score, the same expression as A12.degrade."""
    Y = np.asarray(Y, np.float64)
    return ((Y - Y.mean(1, keepdims=True)) / (Y.std(1, keepdims=True) + 1e-6)).astype(np.float32)


def make_boots(rec: np.ndarray, tail: int, n_boot: int):
    """Cluster bootstrap of subjects, generated exactly as A12.dose_response does (the same resamples for every cell,
    draw and feature set of a cohort, so contrasts are paired)."""
    inf = np.unique(rec); idx_of = {r: np.flatnonzero(rec == r) for r in inf}
    rng = np.random.default_rng([SEED, tail])
    return [np.concatenate([idx_of[r] for r in rng.choice(inf, len(inf), replace=True)]) for _ in range(n_boot)]


def boot_delta(y, pairs, boots):
    """pairs: list over draws of (regression score, decision score). Returns the point delta (mean over draws) and its
    bootstrap distribution."""
    point = float(np.mean([A12.auroc(y, q) - A12.auroc(y, m) for m, q in pairs]))
    b = np.array([np.mean([A12.auroc(y[ix], q[ix]) - A12.auroc(y[ix], m[ix]) for m, q in pairs]) for ix in boots])
    return point, b


def p_one_sided(con: np.ndarray) -> float:
    return float((1 + np.sum(con <= 0)) / (1 + len(con)))


# --------------------------------------------------------------------------------------------- #
# Part 1: rate jitter
# --------------------------------------------------------------------------------------------- #
def bandpass(X, fs: float) -> np.ndarray:
    b, a = ss.butter(3, [A12.BAND_HZ[0] / (fs / 2), A12.BAND_HZ[1] / (fs / 2)], btype="band")
    return ss.filtfilt(b, a, np.asarray(X, np.float64), axis=1)


def warp(xb: np.ndarray, f: float) -> np.ndarray:
    """The central 30 s of the window read at sample positions t0 + f*i (linear interpolation): the apparent rate is
    f x the true rate."""
    n = len(xb)
    pos = (n - 1 - (N_READ - 1) * f) / 2.0 + f * np.arange(N_READ)
    if pos[0] < -1e-9 or pos[-1] > n - 1 + 1e-9:
        C.stop(f"A17: warp factor {f:.4f} needs samples outside the {n}-sample window")
    return np.interp(pos, np.arange(n), xb)


def jitter_sigma(cell, rr: np.ndarray) -> np.ndarray:
    name, s0, slope = cell
    if s0 == 0:
        return np.zeros(len(rr))
    s = np.ones(len(rr)) if not slope else np.exp(slope * (rr - T_NEO) / 30.0)
    s = s * s0 / s.mean()                                          # matched mean sigma
    if abs(s.mean() - s0) > 1e-9:
        C.stop(f"A17: mean sigma {s.mean()} != {s0} in {name}")
    return s


def draw_eps(sig: np.ndarray, rng) -> np.ndarray:
    """eps ~ N(0, sig^2) truncated to |eps| <= ln 2 by redrawing the out-of-range values."""
    eps = rng.standard_normal(len(sig)) * sig
    for _ in range(100_000):
        bad = np.abs(eps) > EPS_MAX
        if not bad.any():
            return eps
        eps[bad] = rng.standard_normal(int(bad.sum())) * sig[bad]
    C.stop("A17: the truncated-normal draw did not converge")


def jitter_inputs(XB: np.ndarray, eps: np.ndarray) -> np.ndarray:
    return zscore(np.stack([warp(x, float(np.exp(e))) for x, e in zip(XB, eps)]))


def roughness(Z: np.ndarray) -> np.ndarray:
    """Variance of first differences of the z-scored read-out input (the post-hoc leak statistic of 2026-11-25)."""
    return np.var(np.diff(np.asarray(Z, np.float64), axis=1), axis=1)


def jitter_part(cohort: str, X, rec, rr, fs, boots, n_draws: int, log):
    y = rr >= T_NEO
    folds = A12.folds_for(rec, y)
    XB = bandpass(X, fs)
    rows, pairs, rough, mean_abs_eps = [], {}, {}, {}
    for ci, cell in enumerate(JITTER_CELLS):
        sig = jitter_sigma(cell, rr)
        for d in range(n_draws):
            t0 = time.time()
            rng = np.random.default_rng([SEED, 500 + ci, d])
            eps = draw_eps(sig, rng) if cell[1] else np.zeros(len(rr))
            Z = jitter_inputs(XB, eps)
            m, q = A12.heads(A12.rocket(Z), rr, y, rec, folds)
            rg = roughness(Z)
            pairs.setdefault(cell[0], []).append((m, q)); rough.setdefault(cell[0], []).append(rg)
            mean_abs_eps.setdefault(cell[0], []).append(float(np.mean(np.abs(eps))))
            rows.append(pd.DataFrame({"cell": cell[0], "draw": d, "window": np.arange(len(rr)), "record": rec, "rr": rr,
                                      "y": y.astype(int), "sigma": sig, "eps": eps, "warp_factor": np.exp(eps),
                                      "roughness": rg, "score_regression": m, "score_decision": q}))
            log(f"[A17] {cohort} {cell[0]} draw {d}: AUROC regression {A12.auroc(y, m):.3f} decision "
                f"{A12.auroc(y, q):.3f} ({time.time() - t0:.0f} s)")
            if not cell[1]:                                       # the clean cell has no randomness
                break
    S = pd.concat(rows, ignore_index=True)
    point, delta_b, R = {}, {}, []
    for cell in JITTER_CELLS:
        c = cell[0]; pr = pairs[c]
        point[c], delta_b[c] = boot_delta(y, pr, boots)
        R.append({"cohort": cohort, "cell": c, "mean_sigma": cell[1], "rate_slope_per_30_bpm": cell[2],
                  "n_draws": len(pr), "mean_abs_eps": float(np.mean(mean_abs_eps[c])),
                  "auroc_regression": float(np.mean([A12.auroc(y, m) for m, _ in pr])),
                  "auroc_decision": float(np.mean([A12.auroc(y, q) for _, q in pr])),
                  "delta": point[c], "ci_low": float(np.percentile(delta_b[c], 2.5)),
                  "ci_high": float(np.percentile(delta_b[c], 97.5)),
                  "sens_regression_at_who_cut": float(np.mean([np.mean(m[y] >= T_NEO) for m, _ in pr])),
                  "spec_regression_at_who_cut": float(np.mean([np.mean(m[~y] < T_NEO) for m, _ in pr])),
                  "sens_regression_at_spec_0.90": float(np.mean([A12.sens_at_spec(y, m) for m, _ in pr])),
                  "sens_decision_at_spec_0.90": float(np.mean([A12.sens_at_spec(y, q) for _, q in pr])),
                  "roughness_auroc": float(np.mean([A12.auroc(y, g) for g in rough[c]]))})
    R = pd.DataFrame(R)
    by = R.set_index("cell")
    G = []
    for c in RATE_CELLS:
        for ro in ("regression", "decision"):
            v = float(by.loc[c, f"auroc_{ro}"] - by.loc["clean", f"auroc_{ro}"])
            G.append({"cohort": cohort, "guard": "G1", "cell": c, "statistic": f"AUROC {ro} minus clean",
                      "value": v, "margin": G1_MARGIN, "passed": bool(v <= G1_MARGIN)})
    v = float(by.loc[TEST_CELL, "roughness_auroc"] - by.loc[REF_CELL, "roughness_auroc"])
    G.append({"cohort": cohort, "guard": "G2", "cell": TEST_CELL, "statistic": f"roughness AUROC minus {REF_CELL}",
              "value": v, "margin": G2_MARGIN, "passed": bool(v <= G2_MARGIN)})
    G = pd.DataFrame(G)
    con = delta_b[TEST_CELL] - delta_b[REF_CELL]
    h2r = {"contrast": point[TEST_CELL] - point[REF_CELL], "ci_low": float(np.percentile(con, 2.5)),
           "ci_high": float(np.percentile(con, 97.5)), "p_one_sided": p_one_sided(con),
           "guards_passed": bool(G.passed.all())}
    return S, R, G, h2r


# --------------------------------------------------------------------------------------------- #
# Part 2: specification
# --------------------------------------------------------------------------------------------- #
def spectrum_features(Z: np.ndarray, fs: float):
    """Normalised Welch PSD in 0.1-1.7 Hz (30-s Hann segments, 50% overlap, as A12.snr_db) and its peak rate."""
    spec, peak = [], []
    for x in Z:
        x = np.asarray(x, float) - np.mean(x)
        nper = int(min(len(x), round(30 * fs)))
        f, p = ss.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, detrend="constant")
        band = (f >= A12.BAND_HZ[0]) & (f <= A12.BAND_HZ[1])
        pb = p[band]
        if not (np.isfinite(pb).all() and pb.sum() > 0):
            C.stop("A17: undefined in-band spectrum")
        spec.append(pb / pb.sum()); peak.append(60.0 * float(f[band][int(np.argmax(pb))]))
    return np.asarray(spec), np.asarray(peak)


def specification_part(cohort: str, Z, rec, rr, y, cut, fs, boots, log, extra=None, peak=None, ref=None):
    """cut: per-subject alert cut-off (60 for the belts; the WHO band cut-off for the camera). The regression score is
    estimate - cut (a constant shift for the belts). extra: columns appended to every feature set (camera: age band)."""
    t0 = time.time()
    F1 = A12.rocket(Z)
    spec, own_peak = spectrum_features(Z, fs)
    peak = own_peak if peak is None else np.asarray(peak, float)
    if not np.isfinite(peak).all():
        C.stop(f"A17: non-finite spectral peak rate in {cohort}")
    logspec = np.log10(spec + LOG_FLOOR)
    sets = {"F1_rocket": F1, "F2_rocket_logspectrum": np.hstack([F1, logspec]),
            "F3_rocket_logspectrum_peak": np.hstack([F1, logspec, peak[:, None]]),
            "F4_logspectrum_peak": np.hstack([logspec, peak[:, None]])}
    if extra is not None:
        sets = {k: np.hstack([v, extra]) for k, v in sets.items()}
    folds = A12.folds_for(rec, y)
    rows, R, delta_b, repro = [], [], {}, np.nan
    spec_auc = A12.auroc(y, peak - cut)
    for name in FEATURE_SETS:
        m, q = A12.heads(sets[name], rr, y, rec, folds)
        if name == "F1_rocket" and ref is not None:
            if len(ref) != len(m) or not np.array_equal(ref.window.to_numpy(), np.arange(len(m))):
                C.stop(f"A17: the {cohort} clean-cell reference does not line up with the windows")
            repro = float(max(np.max(np.abs(m - ref.score_regression.to_numpy(float))),
                              np.max(np.abs(q - ref.score_decision.to_numpy(float)))))
            if not repro <= REPRO_TOL:
                C.stop(f"A17: F1 does not reproduce the registered clean cell for {cohort} (max |diff| {repro:.3e})")
            log(f"[A17] {cohort} F1 reproduces the registered clean cell (max |diff| {repro:.1e})")
        s_reg = m - cut
        point, delta_b[name] = boot_delta(y, [(s_reg, q)], boots)
        R.append({"cohort": cohort, "feature_set": name, "n_features": int(sets[name].shape[1]),
                  "auroc_regression": A12.auroc(y, s_reg), "auroc_decision": A12.auroc(y, q), "delta": point,
                  "ci_low": float(np.percentile(delta_b[name], 2.5)), "ci_high": float(np.percentile(delta_b[name], 97.5)),
                  "rate_mae_regression": float(np.mean(np.abs(m - rr))),
                  "sens_regression_at_who_cut": float(np.mean(s_reg[y] >= 0)),
                  "spec_regression_at_who_cut": float(np.mean(s_reg[~y] < 0)),
                  "sens_regression_at_spec_0.90": A12.sens_at_spec(y, s_reg),
                  "sens_decision_at_spec_0.90": A12.sens_at_spec(y, q),
                  "spectral_peak_rate_auroc": spec_auc,
                  "spectral_peak_rate_mae": float(np.mean(np.abs(peak - rr))),
                  "reproduction_max_abs_diff": repro if name == "F1_rocket" else np.nan})
        rows.append(pd.DataFrame({"feature_set": name, "window": np.arange(len(rr)), "record": rec, "rr": rr,
                                  "y": y.astype(int), "cut": cut, "spectral_peak_rate": peak,
                                  "estimate_regression": m, "score_decision": q}))
        log(f"[A17] {cohort} {name}: AUROC regression {A12.auroc(y, s_reg):.3f} decision {A12.auroc(y, q):.3f} "
            f"({time.time() - t0:.0f} s)")
    con = delta_b["F1_rocket"] - delta_b["F3_rocket_logspectrum_peak"]
    R = pd.DataFrame(R)
    by = R.set_index("feature_set")
    mae1, mae3 = float(by.loc["F1_rocket", "rate_mae_regression"]), float(by.loc["F3_rocket_logspectrum_peak", "rate_mae_regression"])
    m1 = {"contrast": float(by.loc["F1_rocket", "delta"] - by.loc["F3_rocket_logspectrum_peak", "delta"]),
          "ci_low": float(np.percentile(con, 2.5)), "ci_high": float(np.percentile(con, 97.5)),
          "p_one_sided": p_one_sided(con), "mae_F1": mae1, "mae_F3": mae3,
          "manipulation_passed": bool(mae3 <= (1 - MANIP_MIN_GAIN) * mae1)}
    return pd.concat(rows, ignore_index=True), R, m1


# --------------------------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------------------------- #
def clean_reference(path: Path, cell_rows: pd.DataFrame | None) -> pd.DataFrame:
    """The registered clean-cell window scores (real run), or those computed by A12 on the stand-in (tests)."""
    if cell_rows is not None:
        S = cell_rows
    else:
        if not path.exists():
            C.stop(f"A17: registered clean-cell scores missing: {path}")
        S = pd.read_csv(path)
    S = S[S.cell == "clean"].sort_values("window").reset_index(drop=True)
    if S.draw.nunique() != 1:
        C.stop(f"A17: the clean cell in {path.name} has more than one draw")
    return S


def load_camera_inner(sig_root: Path, cohort: pd.DataFrame, expected: int):
    """One inner_val flow waveform per child: the lowest outer fold k in which the child is inner_val (the inner
    extractor of that inner fold never trained on the child). Labels come from the registered cohort table. Only
    inner-fold directories are read; they hold no outer-test signal."""
    best = {}
    for k in range(C.N_FOLDS):
        seen = {}
        for j in range(C.N_INNER):
            for f in sorted((sig_root / f"outer{k}_inner{j}").glob("*.npz")):
                with np.load(f, allow_pickle=False) as z:
                    if str(z["rv2_scope"]) != "inner_val":
                        continue
                    key = (str(z["subject_id"]), str(z["video_id"]))
                if key in seen:
                    C.stop(f"A17: {key} is inner_val in two inner folds of outer fold {k}")
                seen[key] = (k, j, f)
        for key, v in seen.items():
            best.setdefault(key, v)                               # k ascending: the lowest outer fold wins
    keys = list(zip(cohort.subject_id.astype(str), cohort.video_id.astype(str)))
    missing = [k for k in keys if k not in best]
    extra = sorted(set(best) - set(keys))
    if missing or extra or len(keys) != expected:
        C.stop(f"A17: camera mapping: {len(keys)} children (expected {expected}), {len(missing)} without an inner_val "
               f"waveform, {len(extra)} waveforms outside the cohort")
    rows, flows = [], []
    for sid, vid in keys:
        k, j, f = best[(sid, vid)]
        with np.load(f, allow_pickle=False) as z:
            flow = np.asarray(z["flow"], float)
            if str(z["rv2_scope"]) != "inner_val":
                C.stop(f"A17: {f.name} is not inner_val")
        if len(flow) != C.SIGNAL_LEN or not np.isfinite(flow).all():
            C.stop(f"A17: {f.name}: flow of length {len(flow)} or non-finite")
        rows.append({"subject_id": sid, "video_id": vid, "outer_fold": k, "inner_fold": j, "file": f.name})
        flows.append(flow)
    return pd.DataFrame(rows), np.asarray(flows)


def synth_camera_root(base: Path, n: int = 60):
    """Pre-freeze tests only: inner-fold directories with inner_val and other-scope waveforms for n synthetic children."""
    rng = np.random.default_rng(11); root = base / "_synthetic_camera"; rows = []
    for i in range(n):
        sid, vid = f"ID-{9000 + i}", f"v{i:03d}"
        r = float(np.clip(rng.normal(42, 12), 15, 90)); age = int(rng.integers(0, 60))
        flow = A12._breath(r, C.SIGNAL_LEN, FS_CAM, rng) + rng.uniform(0, 2) * rng.standard_normal(C.SIGNAL_LEN)
        kt = i % C.N_FOLDS; j = (i // C.N_FOLDS) % C.N_INNER
        for k in range(C.N_FOLDS):
            if k == kt:
                continue
            for jj in range(C.N_INNER):
                d = root / f"outer{k}_inner{jj}"; d.mkdir(parents=True, exist_ok=True)
                scope = "inner_val" if jj == j else "extr_opt"
                np.savez(d / f"Pediatric-RR_{sid}_{vid}.npz", flow=flow + 0.01 * k, gt=r, age_months=age,
                         subject_id=sid, video_id=vid, rv2_scope=scope)
        thr = C.who_threshold(age)
        rows.append({"subject_id": sid, "video_id": vid, "gt_rr_bpm": r, "age_months": age, "threshold_bpm": thr,
                     "age_band": C.age_band(age), "gt_tachy": int(r >= thr)})
    return root, pd.DataFrame(rows)


def holm(ps):
    order = np.argsort(ps); k = len(ps); adj = np.zeros(k); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (k - rank) * ps[i])); adj[i] = run
    return adj


# --------------------------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--synthetic", action="store_true", help="pre-freeze tests only: synthetic stand-ins for the data")
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--cohorts", default="", help="pre-freeze tests only: comma list of " + ", ".join(COHORTS))
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.synthetic or a.draws != N_DRAWS or a.n_boot != N_BOOT or a.cohorts):
        C.stop("real outputs refuse every override (synthetic, draws, n-boot, cohorts)")
    cohorts = [c for c in COHORTS if not a.cohorts or c in a.cohorts.split(",")]
    unknown = set(a.cohorts.split(",")) - set(COHORTS) if a.cohorts else set()
    if unknown:
        C.stop(f"unknown cohorts {sorted(unknown)}")
    t0 = time.time(); log = lambda s: print(s, flush=True)
    sha = record_protocol(a)
    od = adir(a)
    H, jitter, spec, info, mf = {}, {}, {}, {}, []

    def part1(cohort, X, rec, rr, fs):
        S, R, G, h = jitter_part(cohort, X, rec, rr, fs, boots, a.draws, log)
        C.write_new_csv(od / f"jitter_window_scores_{cohort}.csv", S)
        C.write_new_csv(od / f"jitter_cells_{cohort}.csv", R)
        C.write_new_csv(od / f"leak_guard_{cohort}.csv", G)          # written before the hypothesis table
        log(f"[A17] {cohort} leak guards: {'PASS' if G.passed.all() else 'FAIL'} "
            f"({', '.join(f'{g.guard} {g.cell} {g.value:+.3f}' for g in G.itertuples())})")
        jitter[cohort] = (R, G); H[("H2R", cohort)] = h

    def part2(cohort, *args, **kw):
        S, R, m1 = specification_part(cohort, *args, **kw)
        C.write_new_csv(od / f"specification_window_scores_{cohort}.csv", S)
        C.write_new_csv(od / f"specification_{cohort}.csv", R)
        spec[cohort] = R; H[("M1", cohort)] = m1

    if "nchsdb" in cohorts:
        X, rec, rr = A12.synth_belt() if a.synthetic else A12.load_belt(False)
        rec = np.asarray(rec).astype(str); rr = np.asarray(rr, float)
        info["nchsdb"] = {"windows": int(len(rr)), "subjects": int(len(set(rec))),
                          "tachypneic_windows": int((rr >= T_NEO).sum()), "tachypneic_subjects": int(len(set(rec[rr >= T_NEO])))}
        boots = make_boots(rec, BOOT_TAIL["nchsdb"], a.n_boot)
        ref = clean_reference(A12_SCORES, A12.dose_response((X, rec, rr), [A12.CELLS[0]], 1, 2, lambda s: None)[0]
                              if a.synthetic else None)
        part1("nchsdb", X, rec, rr, FS_BELT)
        Z60 = A12.degrade(X, np.zeros(len(rr)), np.random.default_rng(0))   # A12's clean-cell input, exactly
        part2("nchsdb", Z60, rec, rr, rr >= T_NEO, np.full(len(rr), T_NEO), FS_BELT, boots, log, ref=ref)
    if "etna_capnogram" in cohorts:
        used, Xc, _, _ = A14.synth(log) if a.synthetic else A14.build(log)
        rec = used.ptid.astype(str).to_numpy(); rr = used.rr_reference.to_numpy(float)
        if not np.isfinite(Xc).all():
            C.stop("A17: non-finite ETNA capnogram windows")
        info["etna_capnogram"] = {"windows": int(len(rr)), "subjects": int(len(set(rec))),
                                  "tachypneic_windows": int((rr >= T_NEO).sum()),
                                  "tachypneic_subjects": int(len(set(rec[rr >= T_NEO])))}
        boots = make_boots(rec, BOOT_TAIL["etna_capnogram"], a.n_boot)
        ref = clean_reference(A14_SCORES, A12.dose_response((Xc, rec, rr), [A12.CELLS[0]], 1, 2, lambda s: None)[0]
                              if a.synthetic else None)
        part1("etna_capnogram", Xc, rec, rr, FS_BELT)
        Z60 = A12.degrade(Xc, np.zeros(len(rr)), np.random.default_rng(0))
        part2("etna_capnogram", Z60, rec, rr, rr >= T_NEO, np.full(len(rr), T_NEO), FS_BELT, boots, log, ref=ref)
    if "camera" in cohorts:
        if a.synthetic:
            root, coh = synth_camera_root(od)
            expected = len(coh)
        else:
            root, coh, expected = C.INNER_SIG_ROOT, C.load_cohort(), CAMERA_N
        Mp, flows = load_camera_inner(root, coh, expected)
        C.write_new_csv(od / "camera_waveform_map.csv", Mp)
        rec = coh.subject_id.astype(str).to_numpy(); rr = coh.gt_rr_bpm.to_numpy(float)
        y = coh.gt_tachy.to_numpy().astype(bool); cut = coh.threshold_bpm.to_numpy(float)
        if not np.array_equal(cut, np.array([C.who_threshold(v) for v in coh.age_months])):
            C.stop("A17: camera cut-offs differ from the WHO age bands")
        onehot = np.stack([(coh.age_band == b).to_numpy(float) for b in C.BANDS], axis=1)
        import acquisition_limit_probe as AL          # frozen F6 rule (imported, not copied), as rv2_addendum_a15
        peak = np.array([AL.analyse_signal(fl, 0.0, *A15.FFT_ARGS).get("argmax_bpm", np.nan) for fl in flows])
        info["camera"] = {"children": int(len(rr)), "tachypneic": int(y.sum()),
                          "by_band": {b: int((coh.age_band == b).sum()) for b in C.BANDS},
                          "outer_fold_used": {int(k): int(v) for k, v in Mp.outer_fold.value_counts().sort_index().items()}}
        boots = make_boots(rec, BOOT_TAIL["camera"], a.n_boot)
        part2("camera", zscore(flows), rec, rr, y, cut, FS_CAM, boots, log, extra=onehot, peak=peak)

    # hypotheses: confirmatory H2R and M1 on NCHSDB (Holm over the two), replication H2R on ETNA, descriptive bound M2
    Hrows = []
    if ("H2R", "nchsdb") in H and ("M1", "nchsdb") in H:
        h, m1 = H[("H2R", "nchsdb")], H[("M1", "nchsdb")]
        adj = holm(np.array([h["p_one_sided"], m1["p_one_sided"]]))
        Hrows.append({"hypothesis": "H2R", "cohort": "nchsdb", "role": "confirmatory",
                      "statement": "measurement error growing with the rate raises the decision-aware advantage "
                                   f"(delta({TEST_CELL}) - delta({REF_CELL}) > 0)",
                      "estimate": h["contrast"], "ci_low": h["ci_low"], "ci_high": h["ci_high"],
                      "p_one_sided": h["p_one_sided"], "p_holm": adj[0], "guards_passed": h["guards_passed"],
                      "interpretable": h["guards_passed"], "supported": bool(h["guards_passed"] and adj[0] < 0.05)})
        Hrows.append({"hypothesis": "M1", "cohort": "nchsdb", "role": "confirmatory",
                      "statement": "the decision-aware advantage shrinks when the rate is linearly available "
                                   "(delta(F1) - delta(F3) > 0)",
                      "estimate": m1["contrast"], "ci_low": m1["ci_low"], "ci_high": m1["ci_high"],
                      "p_one_sided": m1["p_one_sided"], "p_holm": adj[1], "guards_passed": np.nan,
                      "manipulation_mae_F1": m1["mae_F1"], "manipulation_mae_F3": m1["mae_F3"],
                      "manipulation_passed": m1["manipulation_passed"], "interpretable": m1["manipulation_passed"],
                      "supported": bool(m1["manipulation_passed"] and adj[1] < 0.05)})
    if ("H2R", "etna_capnogram") in H:
        h = H[("H2R", "etna_capnogram")]
        nch_ok = bool(Hrows and Hrows[0]["supported"])
        Hrows.append({"hypothesis": "H2R", "cohort": "etna_capnogram", "role": "replication",
                      "statement": f"as H2R, on the ETNA capnogram; read only if NCHSDB's H2R holds and ETNA's guards pass",
                      "estimate": h["contrast"], "ci_low": h["ci_low"], "ci_high": h["ci_high"],
                      "p_one_sided": h["p_one_sided"], "p_holm": np.nan, "guards_passed": h["guards_passed"],
                      "interpretable": bool(nch_ok and h["guards_passed"]),
                      "supported": bool(nch_ok and h["guards_passed"] and h["p_one_sided"] < 0.05)})
    if "nchsdb" in spec:
        r3 = spec["nchsdb"].set_index("feature_set").loc["F3_rocket_logspectrum_peak"]
        manip = bool(H[("M1", "nchsdb")]["manipulation_passed"])
        Hrows.append({"hypothesis": "M2", "cohort": "nchsdb", "role": "descriptive bound",
                      "statement": f"the advantage vanishes when the rate is linearly available (upper 95% bound of "
                                   f"delta(F3) < {M2_BOUND})",
                      "estimate": float(r3.delta), "ci_low": float(r3.ci_low), "ci_high": float(r3.ci_high),
                      "p_one_sided": np.nan, "p_holm": np.nan, "guards_passed": np.nan,
                      "manipulation_passed": manip, "interpretable": manip,
                      "supported": bool(manip and r3.ci_high < M2_BOUND)})
    Ht = pd.DataFrame(Hrows) if Hrows else pd.DataFrame(columns=["hypothesis"])
    C.write_new_csv(od / "hypotheses.csv", Ht)

    for cohort, (R, G) in jitter.items():
        mf += [{"claim_id": f"A17|H2R-cells|{cohort}|{r.cell}", "analysis": "addendum A17 rate jitter (post hoc)",
                "method": "band-pass, time warp f = exp(eps), central 30 s; ROCKET + ridge on rate vs indicator; "
                          "subject-cluster bootstrap", "metric": "delta_auroc_decision_minus_regression", "value": r.delta,
                "ci_low": r.ci_low, "ci_high": r.ci_high, "n": info[cohort]["windows"], "p_value": np.nan,
                "source_table": f"addendum_A17/jitter_cells_{cohort}.csv", "cohort": COHORT_LABEL[cohort]}
               for r in R.itertuples()]
    for cohort, R in spec.items():
        n = info[cohort].get("windows", info[cohort].get("children"))
        mf += [{"claim_id": f"A17|M-features|{cohort}|{r.feature_set}", "analysis": "addendum A17 specification (post hoc)",
                "method": "ridge on rate vs indicator on ROCKET (+ spectrum, + spectral peak rate); subject-cluster "
                          "bootstrap", "metric": "delta_auroc_decision_minus_regression", "value": r.delta,
                "ci_low": r.ci_low, "ci_high": r.ci_high, "n": n, "p_value": np.nan,
                "source_table": f"addendum_A17/specification_{cohort}.csv", "cohort": COHORT_LABEL[cohort]}
               for r in R.itertuples()]
    mf += [{"claim_id": f"A17|{r.hypothesis}|{r.cohort}", "analysis": f"addendum A17 hypothesis ({r.role}, post hoc)",
            "method": "one-sided subject-cluster bootstrap; Holm over the two confirmatory tests", "metric": "contrast",
            "value": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
            "n": info[r.cohort].get("windows", info[r.cohort].get("children")),
            "p_value": r.p_holm if r.role == "confirmatory" else r.p_one_sided,
            "source_table": "addendum_A17/hypotheses.csv", "cohort": COHORT_LABEL[r.cohort]}
           for r in (Ht.itertuples() if len(Ht) and "role" in Ht else [])]
    C.write_new_json(od / "summary.json", {
        "post_hoc": True, "inputs": info,
        "leak_guards": {c: G.to_dict("records") for c, (R, G) in jitter.items()},
        "hypotheses": Ht.to_dict("records") if len(Ht) and "role" in Ht else [],
        "synthetic": bool(a.synthetic), "minutes": round((time.time() - t0) / 60, 1), "finished_utc": C.now_utc()})
    M = pd.DataFrame(mf)
    if len(M):
        M["age_band"] = ["all" if c.startswith("Pediatric") else "<2mo" for c in M.cohort]
        M["script_commit"] = C.git_info()["commit"]; M["addendum_sha256"] = sha
        M["figure_or_table_target"] = "mechanism section (supplement)"
        M = M[["claim_id", "analysis", "method", "metric", "value", "ci_low", "ci_high", "n", "p_value", "source_table",
               "age_band", "cohort", "script_commit", "addendum_sha256", "figure_or_table_target"]]
    C.write_new_csv(od / "results_manifest_addendum_A17.csv", M)
    log(f"[A17] done ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
