"""Addendum A19 (analysis_protocol_addendum_A19.yaml, deviation D33) -- POST HOC: does a rate margin put on one
scale across the three age bands reproduce the threshold mass's advantage over the distribution's mean?

Registered outputs only (CPU, about a minute). Five scores on the registered six-seed primary ensemble (n = 332):
  R2  threshold mass (registered tachy_score; A1 rung R2)
  R1  rate margin m = pred_rr_bpm - threshold_bpm (A1 rung R1; the WHO rule's ranking)
  Z   band-standardised margin m / q(k, b): q is the registered rate-interval half-width of the child's outer fold k
      and age band b (selected_thresholds.csv interval_q_bpm, the inner-OOF 80% absolute-error quantile of
      rv2_analyze.nested_for). The registered rate-interval triage is Z cut at -1 (clear) and +1 (alert)
  L   band-wise Platt scaling of m: per (k, b), an L2 logistic regression (C = 1) of the label on the inner-OOF margin
      standardised within (k, b); the score is the fitted linear predictor
  Q   relative margin m / threshold_bpm (no fitted parameter)
Z, L and Q are increasing in m within every (outer fold, band) cell, so they change only how children of different
cells are ordered. H19a R2 vs Z (primary); H19b Z vs R1; H19c R2 vs L; H19d R2 vs Q: two-sided paired DeLong,
Benjamini-Hochberg over the four.

    python scripts/rerun_v2/rv2_addendum_a19.py --part run
    python scripts/rerun_v2/rv2_addendum_a19.py --part check --out <scratch dir>   # registered gates + synthetic stand-ins
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402
from scipy.stats import norm, rankdata     # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
import rv2_common as C                     # noqa: E402
import rv2_stats as S                      # noqa: E402  (conformal_quantile, bh, percentile_ci)
from compare_clinical_models import delong_test  # noqa: E402  (frozen arithmetic)

ADDENDUM = HERE / "analysis_protocol_addendum_A19.yaml"
SEED = 20261125
PRED = C.OUT / "predictions"
FILES = {"outer": PRED / "primary_ensemble" / "primary_ensemble.csv",
         "inner": PRED / "inner_oof" / "inner_oof_ensemble_full_6seed.csv",
         "nested": PRED / "primary_ensemble" / "nested_decisions_full_6seed.csv",
         "thresholds": C.OUT / "selected_thresholds.csv"}
REGISTERED_AUROC = {"R2": 0.9608294930875576, "R1": 0.9136424731182796}   # A1 ladder_rungs.csv / paired tests
BANDS = C.BANDS
SCORES = ("R2", "R1", "Z", "L", "Q")
LABEL = {"R2": "threshold mass (registered R2)", "R1": "rate margin (registered R1)",
         "Z": "band-standardised margin m / q(k, b)", "L": "band-wise Platt-scaled margin",
         "Q": "relative margin m / threshold"}
HYP = (("H19a", "R2", "Z", "threshold mass vs band-standardised margin (primary)"),
       ("H19b", "Z", "R1", "band-standardised margin vs rate margin"),
       ("H19c", "R2", "L", "threshold mass vs band-wise Platt-scaled margin"),
       ("H19d", "R2", "Q", "threshold mass vs relative margin"))
N_BOOT = 10_000
ALPHA_INTERVAL = 0.20            # registered interval level (rv2_analyze.nested_for)
PLATT_C = 1.0
TOL_REG, TOL_Q, TOL_ID = 1e-12, 1e-9, 1e-12
SHARE_RULE = 0.5                 # reading rule (3)


# --------------------------------------------------------------------------------------------- helpers
def adir(out: Path) -> Path:
    return out / "addendum_A19"


def record_protocol(out: Path) -> str:
    d = adir(out); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A19.yaml differs from the copy used for earlier A19 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def rd(path: Path) -> pd.DataFrame:
    if not path.is_file():
        C.stop(f"A19: missing input {path}")
    return pd.read_csv(path, dtype={"subject_id": str})


def auroc(y, s) -> float:
    return float(roc_auc_score(np.asarray(y, int), np.asarray(s, float)))


def sp_at_se90(y, s) -> float:
    """Table S10's definition: max specificity over ROC vertices with sensitivity >= 0.90."""
    fpr, tpr, _ = roc_curve(np.asarray(y, int), np.asarray(s, float))
    return float((1 - fpr[tpr >= 0.90]).max())


def auc_fast(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (equal to roc_auc_score)."""
    m = int(y.sum()); n = len(y) - m
    if m == 0 or n == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - m * (m + 1) / 2) / (m * n))


def pair_split(y: np.ndarray, s: np.ndarray, band: np.ndarray):
    """Pooled AUROC and its split over tachypneic/non-tachypneic pairs from the same band and from different bands."""
    m = int(y.sum()); n = len(y) - m
    a = auc_fast(y, s)
    same_w = 0.0; same_p = 0
    for b in BANDS:
        mb = band == b; yb = y[mb]; mp = int(yb.sum()); mn = len(yb) - mp
        if mp and mn:
            same_w += auc_fast(yb, s[mb]) * mp * mn; same_p += mp * mn
    diff_p = m * n - same_p
    same = same_w / same_p if same_p else float("nan")
    diff = (a * m * n - same_w) / diff_p if diff_p else float("nan")
    return a, same, diff


# --------------------------------------------------------------------------------------------- registered inputs
def cohort_aligned(d: pd.DataFrame, coh: pd.DataFrame, name: str) -> pd.DataFrame:
    if len(d) != len(coh) or d.subject_id.duplicated().any() or set(d.subject_id) != set(coh.index):
        C.stop(f"A19: {name} does not hold the {len(coh)} registered children exactly once")
    d = d.set_index("subject_id").loc[coh.index]
    for col in ("gt_rr_bpm", "threshold_bpm"):
        if np.max(np.abs(d[col].to_numpy(float) - coh[col].to_numpy(float))) > 1e-9:
            C.stop(f"A19: {name}: {col} differs from the registered cohort table")
    if not np.array_equal(d.gt_tachy.to_numpy(int), coh.gt_tachy.to_numpy(int)):
        C.stop(f"A19: {name}: gt_tachy differs from the registered cohort table")
    if not np.array_equal(d.age_band.to_numpy(str), coh.age_band.to_numpy(str)):
        C.stop(f"A19: {name}: age_band differs from the registered cohort table")
    return d


def load_registered(cohort: pd.DataFrame, log) -> dict:
    """Gates G1-G3 on the registered files (no rescaled score is computed here)."""
    coh = cohort.set_index("subject_id")
    E = cohort_aligned(rd(FILES["outer"]), coh, "primary_ensemble")
    if not np.array_equal(E["fold"].to_numpy(int), coh["outer_fold"].to_numpy(int)):
        C.stop("A19 G1: primary_ensemble fold differs from the registered outer folds")
    y = E.gt_tachy.to_numpy(int)
    m = E.pred_rr_bpm.to_numpy(float) - E.threshold_bpm.to_numpy(float)
    g1 = {"R2": auroc(y, E.tachy_score.to_numpy(float)), "R1": auroc(y, m)}
    for k, v in REGISTERED_AUROC.items():
        if abs(g1[k] - v) > TOL_REG:
            C.stop(f"A19 G1: {k} AUROC {g1[k]!r} does not reproduce the registered {v!r}")
    log(f"[A19 G1] registered AUROCs reproduced: R2 {g1['R2']:.12f}, R1 {g1['R1']:.12f}")

    inner = rd(FILES["inner"])
    outer = C.load_outer_folds(cohort)
    for k in range(C.N_FOLDS):
        ik = inner[inner.outer_fold == k]
        if ik.subject_id.duplicated().any():
            C.stop(f"A19 G2: inner file holds a child twice in outer fold {k}")
        C.assert_same_ids(outer[k]["outer_train"], ik.subject_id.tolist(), f"A19 G2 inner outer{k} = outer-training set")
        C.assert_disjoint(ik.subject_id, outer[k]["test"], f"A19 G2 inner outer{k} vs outer test")
        ref = coh.loc[ik.subject_id]
        for col in ("gt_rr_bpm", "threshold_bpm"):
            if np.max(np.abs(ik[col].to_numpy(float) - ref[col].to_numpy(float))) > 1e-9:
                C.stop(f"A19 G2: inner outer{k}: {col} differs from the registered cohort table")
        if not (np.array_equal(ik.gt_tachy.to_numpy(int), ref.gt_tachy.to_numpy(int))
                and np.array_equal(ik.age_band.to_numpy(str), ref.age_band.to_numpy(str))):
            C.stop(f"A19 G2: inner outer{k}: label or band differs from the registered cohort table")
    if set(inner.outer_fold.unique()) != set(range(C.N_FOLDS)):
        C.stop("A19 G2: inner file does not cover the five outer folds")
    log(f"[A19 G2] inner-OOF file: {len(inner)} rows = each outer fold's training children once, none from its test fold")

    N = cohort_aligned(rd(FILES["nested"]), coh, "nested_decisions_full_6seed")
    for col in ("pred_rr_bpm", "tachy_score"):
        if np.max(np.abs(N[col].to_numpy(float) - E[col].to_numpy(float))) > TOL_REG:
            C.stop(f"A19 G3: nested_decisions {col} differs from primary_ensemble")
    T = rd(FILES["thresholds"]); T = T[T.ensemble == "full_6seed"]
    if len(T) != C.N_FOLDS * len(BANDS):
        C.stop(f"A19 G3: selected_thresholds holds {len(T)} full_6seed rows, expected {C.N_FOLDS * len(BANDS)}")
    qreg = {(int(r.outer_fold), str(r.age_band)): float(r.interval_q_bpm) for r in T.itertuples()}
    worst = 0.0
    for (k, b), qv in qreg.items():
        cal = inner[(inner.outer_fold == k) & (inner.age_band == b)]
        q = S.conformal_quantile((cal.pred_rr_bpm - cal.gt_rr_bpm).abs(), ALPHA_INTERVAL)
        if not np.isfinite(q) or abs(q - qv) > TOL_Q:
            C.stop(f"A19 G3: recomputed half-width {q!r} != registered {qv!r} (outer{k}, {b})")
        mk = (E["fold"].to_numpy(int) == k) & (E.age_band.to_numpy(str) == b)
        lo = E.pred_rr_bpm.to_numpy(float)[mk] - qv; hi = E.pred_rr_bpm.to_numpy(float)[mk] + qv
        worst = max(worst, float(np.max(np.abs(lo - N.interval_lo.to_numpy(float)[mk]), initial=0.0)),
                    float(np.max(np.abs(hi - N.interval_hi.to_numpy(float)[mk]), initial=0.0)))
    if worst > TOL_Q:
        C.stop(f"A19 G3: registered intervals not reproduced (max |difference| {worst:.3g})")
    log(f"[A19 G3] registered band-wise half-widths and all 332 intervals reproduced (max |difference| {worst:.2g})")
    return {"E": E, "inner": inner, "nested": N, "qreg": qreg, "g1": g1, "g3_max_interval_diff": worst}


# --------------------------------------------------------------------------------------------- scores
def fit_cells(inner: pd.DataFrame, qreg: dict | None) -> pd.DataFrame:
    """Per (outer fold, band): the interval half-width and the Platt coefficients, from inner-OOF children only."""
    rows = []
    for k in sorted(inner.outer_fold.unique()):
        for b in BANDS:
            cal = inner[(inner.outer_fold == k) & (inner.age_band == b)]
            q = S.conformal_quantile((cal.pred_rr_bpm - cal.gt_rr_bpm).abs(), ALPHA_INTERVAL)
            if qreg is not None:
                q = qreg[(int(k), b)]           # identical to the recomputed value (gate G3)
            mc = (cal.pred_rr_bpm - cal.threshold_bpm).to_numpy(float); yc = cal.gt_tachy.to_numpy(int)
            mu, sd = float(mc.mean()), float(mc.std())
            a = beta = float("nan")
            if 0 < yc.sum() < len(yc) and sd > 0:
                lr = LogisticRegression(C=PLATT_C, solver="lbfgs", max_iter=1000)
                lr.fit(((mc - mu) / sd).reshape(-1, 1), yc)
                a, beta = float(lr.intercept_[0]), float(lr.coef_[0, 0])
            rows.append({"outer_fold": int(k), "age_band": b, "calibration_n": len(cal),
                         "calibration_positives": int(yc.sum()), "interval_q_bpm": q,
                         "inner_rmse_bpm": float(np.sqrt(np.mean((cal.pred_rr_bpm - cal.gt_rr_bpm) ** 2))),
                         "margin_mean": mu, "margin_sd": sd, "platt_intercept": a, "platt_slope": beta})
    return pd.DataFrame(rows)


def make_scores(E: pd.DataFrame, cells: pd.DataFrame):
    m = E.pred_rr_bpm.to_numpy(float) - E.threshold_bpm.to_numpy(float)
    key = list(zip(E["fold"].to_numpy(int), E.age_band.to_numpy(str)))
    cl = cells.set_index(["outer_fold", "age_band"])
    q = np.array([cl.loc[kb, "interval_q_bpm"] for kb in key], float)
    mu = np.array([cl.loc[kb, "margin_mean"] for kb in key], float)
    sd = np.array([cl.loc[kb, "margin_sd"] for kb in key], float)
    a = np.array([cl.loc[kb, "platt_intercept"] for kb in key], float)
    be = np.array([cl.loc[kb, "platt_slope"] for kb in key], float)
    L_ok = bool(np.all(np.isfinite(cells.platt_slope)) and np.all(cells.platt_slope > 0))
    sc = {"R2": E.tachy_score.to_numpy(float), "R1": m, "Z": m / q,
          "L": a + be * (m - mu) / sd, "Q": m / E.threshold_bpm.to_numpy(float)}
    return sc, L_ok


def gate_cells(E: pd.DataFrame, sc: dict, L_ok: bool, log) -> int:
    """G5: within every (outer fold, band) cell with both classes, Z, L and Q rank exactly as R1."""
    y = E.gt_tachy.to_numpy(int); f = E["fold"].to_numpy(int); b = E.age_band.to_numpy(str); n_cells = 0
    for k in np.unique(f):
        for bb in BANDS:
            mk = (f == k) & (b == bb)
            if 0 < y[mk].sum() < mk.sum():
                n_cells += 1; base = auc_fast(y[mk], sc["R1"][mk])
                for s in ("Z", "Q") + (("L",) if L_ok else ()):
                    if abs(auc_fast(y[mk], sc[s][mk]) - base) > TOL_ID:
                        C.stop(f"A19 G5: {s} does not rank as R1 inside cell outer{k} {bb}")
    log(f"[A19 G5] Z, Q{' and L' if L_ok else ''} rank exactly as R1 inside all {n_cells} fold-by-band cells with both classes")
    return n_cells


def gate_triage(E: pd.DataFrame, N: pd.DataFrame, z: np.ndarray, log) -> dict:
    """G4: the registered rate-interval triage equals Z cut at -1 (clear) and +1 (alert)."""
    codes = np.where(z < -1, 0, np.where(z >= 1, 2, 1))
    reg = N.triage_rate.to_numpy(int)
    bad = np.flatnonzero(codes != reg)
    near = int(np.sum(np.minimum(np.abs(z[bad] + 1), np.abs(z[bad] - 1)) < 1e-9))
    if len(bad) != near:
        C.stop(f"A19 G4: {len(bad) - near} registered triage codes differ from Z cut at -1/+1")
    log(f"[A19 G4] registered rate-interval triage = Z cut at -1/+1 for all {len(z)} children ({len(bad)} boundary ties)")
    return {"g4_mismatches": int(len(bad)), "g4_boundary_ties": near}


# --------------------------------------------------------------------------------------------- estimates
def estimate(od: Path, E: pd.DataFrame, cells: pd.DataFrame, sc: dict, L_ok: bool, log, n_boot: int = N_BOOT,
             rng_key=(SEED, 19, 1)) -> dict:
    y = E.gt_tachy.to_numpy(int); band = E.age_band.to_numpy(str); n = len(y)
    use = [s for s in SCORES if s != "L" or L_ok]
    point = {s: pair_split(y, sc[s], band) for s in use}
    rng = np.random.default_rng(list(rng_key))
    idx = rng.integers(0, n, size=(n_boot, n))
    B = {s: np.full((n_boot, 3), np.nan) for s in use}; skipped = 0
    for i, row in enumerate(idx):
        yi = y[row]
        if yi.sum() in (0, n):
            skipped += 1; continue
        bi = band[row]
        for s in use:
            B[s][i] = pair_split(yi, sc[s][row], bi)
    hyp = []
    for hid, a, b, desc in HYP:
        if a not in use or b not in use:
            hyp.append({"hypothesis": hid, "contrast": desc, "auroc_a": np.nan, "auroc_b": np.nan, "delta": np.nan,
                        "delta_ci_low": np.nan, "delta_ci_high": np.nan, "paired_delong_p": np.nan,
                        "note": "not evaluable: a Platt slope was not positive or not estimable"})
            continue
        aa, ab, p = delong_test(y, sc[a], sc[b])
        lo, hi, nd = S.percentile_ci(B[a][:, 0] - B[b][:, 0])
        hyp.append({"hypothesis": hid, "contrast": desc, "auroc_a": aa, "auroc_b": ab, "delta": aa - ab,
                    "delta_ci_low": lo, "delta_ci_high": hi, "paired_delong_p": p, "note": ""})
    H = pd.DataFrame(hyp); H["bh_q"] = S.bh(H.paired_delong_p.to_numpy(float))
    H["significant_q_lt_0.05"] = H.bh_q < 0.05
    H["n_boot_used"] = n_boot - skipped
    gap = point["R2"][0] - point["R1"][0]
    den = B["R2"][:, 0] - B["R1"][:, 0]
    met = []
    for s in use:
        lo, hi, _ = S.percentile_ci(B[s][:, 0])
        rec = {"score": s, "description": LABEL[s], "auroc": point[s][0], "auroc_ci_low": lo, "auroc_ci_high": hi,
               "auroc_same_band_pairs": point[s][1], "auroc_different_band_pairs": point[s][2],
               "sp_at_se90": sp_at_se90(y, sc[s])}
        for bb in BANDS:
            mk = band == bb
            rec[f"auroc_{bb}"] = auroc(y[mk], sc[s][mk])
        if s in ("Z", "L", "Q"):
            ok = den > 0
            sh = np.where(ok, (B[s][:, 0] - B["R1"][:, 0]) / np.where(ok, den, 1.0), np.nan)
            slo, shi, _ = S.percentile_ci(sh)
            rec.update({"share_of_R2_minus_R1": (point[s][0] - point["R1"][0]) / gap if gap > 0 else np.nan,
                        "share_ci_low": slo, "share_ci_high": shi,
                        "share_resamples_nonpositive_gap": int(np.sum(~ok & np.isfinite(den)))})
        met.append(rec)
    M = pd.DataFrame(met)
    prs = []
    for s in use:
        if s == "R2":
            continue
        for j, lab in ((1, "same-band pairs"), (2, "different-band pairs")):
            lo, hi, _ = S.percentile_ci(B["R2"][:, j] - B[s][:, j])
            prs.append({"contrast": f"R2 minus {s}", "pairs": lab, "delta": point["R2"][j] - point[s][j],
                        "ci_low": lo, "ci_high": hi})
    P = pd.DataFrame(prs)
    od.mkdir(parents=True, exist_ok=True)
    C.write_new_csv(od / "a19_cells.csv", cells)
    C.write_new_csv(od / "a19_hypotheses.csv", H)
    C.write_new_csv(od / "a19_metrics.csv", M)
    C.write_new_csv(od / "a19_pair_split.csv", P)
    sco = E.reset_index()[["subject_id", "fold", "age_band", "threshold_bpm", "gt_rr_bpm", "gt_tachy", "pred_rr_bpm"]].copy()
    for s in use:
        sco[f"score_{s}"] = sc[s]
    C.write_new_csv(od / "a19_scores.csv", sco)
    reading = read_rule(H, M)
    log(f"[A19] estimates written to {od} ({n_boot - skipped} resamples used, {skipped} single-class skipped)")
    return {"H": H, "M": M, "P": P, "reading": reading, "skipped": skipped, "L_evaluable": L_ok}


def read_rule(H: pd.DataFrame, M: pd.DataFrame) -> str:
    """The frozen reading rule, applied mechanically."""
    h = H.set_index("hypothesis")
    a = h.loc["H19a"]; share = float(M.set_index("score").loc["Z", "share_of_R2_minus_R1"])
    higher = [r["hypothesis"] for _, r in H.iterrows()
              if r["hypothesis"] != "H19b" and r["bh_q"] < 0.05 and r["delta"] < 0]
    parts = []
    if a.bh_q < 0.05 and a.delta > 0:
        parts.append("(2) H19a holds: the mass beat the band-standardised margin; its advantage is not only cross-band scaling")
    elif a.bh_q < 0.05 and a.delta < 0:
        parts.append("(5) the band-standardised margin was significantly higher than the mass")
    elif share >= SHARE_RULE:
        parts.append(f"(3) H19a not significant and Z recovered {share:.2f} >= {SHARE_RULE} of R2 - R1: the read-out's "
                     "gain is mainly a matter of putting the age bands on one scale")
    else:
        parts.append(f"(4) H19a not significant and Z recovered {share:.2f} < {SHARE_RULE}: inconclusive")
    if higher:
        parts.append("(5) comparator significantly higher than the mass in: " + ", ".join(higher))
    return "; ".join(parts)


# --------------------------------------------------------------------------------------------- synthetic stand-ins
def synthetic(scenario: str, seed: int, n: int = 1000):
    """Stand-in cohort: band-level noise (A: the mass is exactly a band-scaled margin) or child-level noise
    (B: the mass knows each child's spread, a band-level scale does not). Same columns as the registered files."""
    rng = np.random.default_rng(seed)
    tau = {"<2mo": 60.0, "2-12mo": 50.0, "12-60mo": 40.0}
    sig = {"<2mo": 15.0, "2-12mo": 6.0, "12-60mo": 2.0}     # widened before the freeze (first draft 12/6/3 gave
    band = rng.choice(np.array(BANDS), size=n, p=[0.12, 0.40, 0.48])   # stand-in A an R2 - R1 gap of only 0.007)
    t = np.array([tau[b] for b in band]); s0 = np.array([sig[b] for b in band])
    sd = s0 if scenario == "A" else s0 * np.exp(rng.normal(0.0, 0.7, n))
    rr = t - 6.0 + rng.normal(0.0, 6.0, n)
    fold = rng.permutation(np.arange(n) % C.N_FOLDS)
    ids = np.array([f"SYN-{i:04d}" for i in range(n)])

    def frame(sel, pred, extra):
        d = pd.DataFrame({"subject_id": ids[sel], "fold": fold[sel], "age_band": band[sel], "threshold_bpm": t[sel],
                          "gt_rr_bpm": rr[sel], "gt_tachy": (rr[sel] >= t[sel]).astype(int), "pred_rr_bpm": pred,
                          "tachy_score": norm.cdf((pred - t[sel]) / sd[sel])})
        for k, v in extra.items():
            d[k] = v
        return d
    allsel = np.arange(n)
    E = frame(allsel, rr + rng.normal(0.0, sd), {}).set_index("subject_id")
    inner = pd.concat([frame(np.flatnonzero(fold != k), rr[fold != k] + rng.normal(0.0, sd[fold != k]), {"outer_fold": k})
                       for k in range(C.N_FOLDS)], ignore_index=True)
    return E, inner


def synthetic_checks(out: Path, log) -> dict:
    res = {}
    for scen, seed in (("A", 191), ("B", 192)):
        E, inner = synthetic(scen, seed)
        cells = fit_cells(inner, None)
        sc, L_ok = make_scores(E, cells)
        gate_cells(E, sc, L_ok, log)
        r = estimate(adir(out) / f"synthetic_{scen}", E, cells, sc, L_ok, log, n_boot=2000, rng_key=(SEED, 19, 99))
        M = r["M"].set_index("score"); H = r["H"].set_index("hypothesis")
        res[scen] = {"auroc": M.auroc.to_dict(), "share_Z": float(M.loc["Z", "share_of_R2_minus_R1"]),
                     "H19a_delta": float(H.loc["H19a", "delta"]), "H19a_q": float(H.loc["H19a", "bh_q"]),
                     "L_evaluable": L_ok, "reading": r["reading"]}
        log(f"[A19 check] synthetic {scen}: AUROC R2 {M.loc['R2', 'auroc']:.3f} R1 {M.loc['R1', 'auroc']:.3f} "
            f"Z {M.loc['Z', 'auroc']:.3f} L {M.loc['L', 'auroc']:.3f} Q {M.loc['Q', 'auroc']:.3f}; "
            f"share(Z) {res[scen]['share_Z']:.2f}; reading: {r['reading']}")
    ok_a = (res["A"]["auroc"]["R2"] - res["A"]["auroc"]["R1"] > 0.01 and abs(res["A"]["H19a_delta"]) < 0.01
            and res["A"]["share_Z"] > 0.8)
    ok_b = res["B"]["H19a_delta"] > 0.005
    res["expected_patterns"] = {"A_band_scale_recovers_mass": bool(ok_a), "B_mass_beats_band_scale": bool(ok_b)}
    log(f"[A19 check] expected synthetic patterns: A {ok_a}, B {ok_b}")
    if not (ok_a and ok_b):
        C.stop("A19 check: a synthetic stand-in did not show its built-in pattern")
    return res


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("run", "check"), required=True)
    ap.add_argument("--out", default=str(C.OUT))
    a = ap.parse_args()
    out = Path(a.out).resolve(); real = out == C.OUT.resolve()
    if a.part == "check" and real:
        C.stop("--part check writes to a scratch directory only (pass --out)")
    if a.part == "run" and not real:
        C.stop("--part run writes the registered outputs only")
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    sha = record_protocol(out)
    cohort = C.load_cohort()
    checks = {"addendum_sha256": sha, "script_sha256": C.sha256_file(Path(__file__)), "git": C.git_info(),
              "started_utc": C.now_utc(), "part": a.part}
    R = load_registered(cohort, log)
    E = R["E"]
    m = E.pred_rr_bpm.to_numpy(float) - E.threshold_bpm.to_numpy(float)
    z = m / np.array([R["qreg"][(int(k), b)] for k, b in zip(E["fold"], E.age_band)], float)
    checks.update(gate_triage(E, R["nested"], z, log))
    checks.update({"g1_registered_auroc": R["g1"], "g3_max_interval_diff": R["g3_max_interval_diff"]})
    if a.part == "check":
        # registered data: gates only. No Platt fit and no AUROC, pair split or Sp@Se90 of Z, L or Q is computed on
        # registered data before the freeze; the estimation path runs on synthetic stand-ins.
        checks["synthetic"] = synthetic_checks(out, log)
        C.write_new_json(adir(out) / "a19_check.json", checks)
    else:
        cells = fit_cells(R["inner"], R["qreg"])
        sc, L_ok = make_scores(E, cells)
        if np.max(np.abs(sc["Z"] - z)) > TOL_ID:
            C.stop("A19: Z from the fitted cells differs from Z from the registered half-widths")
        checks["g5_cells"] = gate_cells(E, sc, L_ok, log)
        r = estimate(adir(out), E, cells, sc, L_ok, log)
        checks.update({"L_evaluable": r["L_evaluable"], "reading": r["reading"], "single_class_resamples": r["skipped"],
                       "finished_utc": C.now_utc()})
        C.write_new_json(adir(out) / "a19_checks.json", checks)
        log("[A19] reading: " + r["reading"])
    log(f"[A19] part {a.part} done ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
