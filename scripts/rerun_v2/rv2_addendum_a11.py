"""Addendum A11 (analysis_protocol_addendum_A11.yaml, deviation D25): model check of A5.1 and a calibrated MDE80 for
every paired-DeLong AUROC test.

Registered 2026-11-25, AFTER A5.1's result (power outside 0.70-0.90 at the analytic MDE80 for 20 of 29 rows, below
0.70 for 12) and after a pre-registration diagnostic on the real predictions (no MDE search): A5.1's binormal model
gives a standard deviation of the AUROC difference up to 2.8 times the observed DeLong standard error for the
near-identical and near-ceiling pairs, while a model-free paired bootstrap matches the DeLong SE for all 48 tests.
A11 changes no test, p-value, interval, q-value, MDE80 or significance statement of any earlier analysis.

Part 1, model adequacy (all 48 tests): DeLong SE, paired class-stratified bootstrap SD and A5.1's binormal SD of the
AUROC difference; within-class rank agreement of the two systems; A5.1's power at the analytic MDE80 beside them.
Part 2, calibrated MDE80: resample the test's own children in pairs (positives and negatives separately) and plant a
difference by shifting each system's normal scores of the positive children so that the two AUROCs sit at
theta_bar +/- delta/2 in the resampled population; the calibrated MDE80 is the smallest delta that the frozen DeLong
test (p < 0.05) detects in 80% of resamples, in each direction.

    python scripts/rerun_v2/rv2_addendum_a11.py                     # step S42; CPU only
    ... --out <dir> --n-sim N --checks-only --rows i,j              (pre-freeze tests only; real outputs refuse them)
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
from scipy.stats import norm, rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402
import rv2_addendum as A1       # noqa: E402
import rv2_addendum_a2 as A2    # noqa: E402
import rv2_addendum_a5 as A5    # noqa: E402
import rv2_addendum_a6 as A6    # noqa: E402
from compare_clinical_models import delong_test  # noqa: E402  (frozen DeLong arithmetic)

ADDENDUM = HERE / "analysis_protocol_addendum_A11.yaml"
SEED = 20261124
N_SIM = 10000                    # bootstrap resamples per evaluated difference
CHUNK = 2000                     # resamples drawn per generator (common random numbers: the same resamples for every
                                 # difference and both directions of a test)
AUC_LO, AUC_HI = 0.501, 0.999    # planted AUROCs stay inside A5.1's bounds
D_MAX = AUC_HI - AUC_LO          # largest plantable difference, 0.498
N_BISECT = 14                    # final bracket width 0.498 / 2^14 = 3.0e-5
POWER, ALPHA = 0.80, 0.05
GRID_MULT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)   # descriptive power curve, multiples of the analytic MDE80
N_ADEQ = 2000                    # resamples / simulated data sets for the Part 1 standard deviations
ADEQ_BAND = (0.8, 1.25)          # descriptive: a standard deviation within 25% of the DeLong SE
SIZE_BAND = (0.025, 0.075)       # descriptive: rejection rate at delta = 0
N_CHECK_REPS = 200               # bootstrap resamples per test on which the batch DeLong must equal the frozen one
N_A51 = 10000                    # replicates per A5.1 agreement point
A51_SE = 4.0                     # agreement with A5.1: |rate difference| <= 4 combined Monte Carlo SEs
TOL_P = 1e-9


def adir(a) -> Path:
    return Path(a.out) / "addendum_A11"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A11.yaml differs from the copy used for earlier A11 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


# --------------------------------------------------------------------------------------------- #
# Scope: every paired-DeLong AUROC test that prints an analytic MDE80, rebuilt from saved predictions
# --------------------------------------------------------------------------------------------- #
def _rd(f: Path, key: str = "subject_id") -> pd.DataFrame:
    if not f.is_file():
        C.stop(f"A11: input missing: {f}")
    return pd.read_csv(f, dtype={key: str}).sort_values(key).reset_index(drop=True)


def _item(source, family, comparison, band, y, xa, xb, r, delta_key="delta", n_pos_key="n_positive"):
    return {"source_table": source, "family": family, "comparison": comparison, "age_band": band,
            "y": np.asarray(y, int), "xa": np.asarray(xa, float), "xb": np.asarray(xb, float),
            "n_table": int(r["n"]), "n_positive_table": int(r[n_pos_key]) if n_pos_key in r else None,
            "p_value": float(r["p_value"]), "q_value": float(r["q_value"]) if pd.notna(r.get("q_value", np.nan)) else np.nan,
            "observed_delta": float(r[delta_key]), "mde80_analytic": float(r["mde80"])}


def scope(out: Path) -> list:
    items = []
    # 1. A2.1 table: frozen F1/F2 and A1 rows, reconstructed exactly as A5.1 did
    src = "addendum_A2/mde80_all_tests.csv"
    mde = pd.read_csv(out / src)
    sy = A2.systems(argparse.Namespace(out=str(out)))
    for r in mde.to_dict("records"):
        if r["test"] != "paired DeLong" or not np.isfinite(r["mde80"]):
            continue
        sa, sb, subset = A2.AUROC_SPECS[(r["family"], r["comparison"])]
        A, B = sy[sa], sy[sb]
        keep = np.ones(len(A), bool)
        if subset == "borderline":
            keep &= (A["gt_rr_bpm"] - A["threshold_bpm"]).abs().to_numpy() > A1.BORDER_W
        if r["age_band"] != "pooled":
            keep &= A["age_band"].to_numpy() == r["age_band"]
        items.append(_item(src, r["family"], r["comparison"], r["age_band"], A.loc[keep, "gt_tachy"],
                           A.loc[keep, "tachy_score"], B.loc[keep, "tachy_score"], r, delta_key="observed_delta"))
    # 2. A3 leave-one-site-out: RespSalience LOSO ensemble (a) vs PRISM LOSO (b), pooled and per held-out site
    src = "addendum_A3/paired_tests_addendum_A3.csv"
    EL = _rd(out / "addendum_A3" / "predictions" / "loso_ensemble.csv")
    PL = _rd(out / "addendum_A3" / "predictions" / "prism_loso.csv")
    C.assert_same_ids(EL["subject_id"], PL["subject_id"], "A11/A3: LOSO ensemble vs PRISM LOSO children")
    for r in pd.read_csv(out / src).to_dict("records"):
        if r["test"] != "paired DeLong":
            continue
        m = np.ones(len(EL), bool) if r["age_band"] == "pooled" else EL["site"].to_numpy() == r["age_band"]
        items.append(_item(src, r["family"], r["comparison"], r["age_band"], EL.loc[m, "gt_tachy"],
                           EL.loc[m, "tachy_score"], PL.loc[m, "tachy_score"], r))
    # 3. A4: NCHSDB-pretrained ensemble (a) vs from-scratch primary ensemble (b), pooled and per band
    src = "addendum_A4/paired_tests_addendum_A4.csv"
    E = _rd(out / "predictions" / "primary_ensemble" / "primary_ensemble.csv")
    EP = _rd(out / "addendum_A4" / "predictions" / "pretrained_ensemble.csv")
    C.assert_same_ids(E["subject_id"], EP["subject_id"], "A11/A4: pretrained vs primary children")
    for r in pd.read_csv(out / src).to_dict("records"):
        if r["test"] != "paired DeLong":
            continue
        m = np.ones(len(E), bool) if r["age_band"] == "pooled" else E["age_band"].to_numpy() == r["age_band"]
        items.append(_item(src, r["family"], r["comparison"], r["age_band"], E.loc[m, "gt_tachy"],
                           EP.loc[m, "tachy_score"], E.loc[m, "tachy_score"], r))
    # 4. A5.5 heads on the clean frozen PRISM encoders: head h (a) vs L1 head (b), pooled
    src = "addendum_A5/paired_tests_addendum_A5_heads.csv"
    nh = out / "addendum_A5" / "ninehead"
    l1 = _rd(nh / "predictions_l1.csv", "subject")
    for r in pd.read_csv(out / src).to_dict("records"):
        if r["test"] != "paired DeLong":
            continue
        h = r["comparison"].split(" head vs L1 head")[0]
        ph = _rd(nh / f"predictions_{h}.csv", "subject")
        C.assert_same_ids(l1["subject"], ph["subject"], f"A11/A5.5: head {h} children")
        items.append(_item(src, r["family"], r["comparison"], r["age_band"], l1["gt_tachy"],
                           ph["tachy_score"], l1["tachy_score"], r))
    # 5. A6.2: RespSalience ensemble (a) vs PRISM clean (b) on the matched 298 set
    src = "addendum_A6/paired_tests_addendum_A6.csv"
    _, _, finite = A6.load_baselines()
    coh = C.load_cohort().set_index("subject_id")
    Ei = E.set_index("subject_id"); Pi = _rd(out / "predictions" / "prism_clean" / "prism_clean.csv").set_index("subject_id")
    for r in pd.read_csv(out / src).to_dict("records"):
        if r["test"] != "paired DeLong":
            continue
        items.append(_item(src, r["family"], r["comparison"], r["age_band"], coh.loc[finite, "gt_tachy"],
                           Ei.loc[finite, "tachy_score"], Pi.loc[finite, "tachy_score"], r))
    # 6. A7: extended ensemble (a) vs frozen RespSalience (T2) and vs the ROCKET-style classifier (T5)
    src = "addendum_A7/paired_tests_addendum_A7.csv"
    X = _rd(out / "addendum_A7" / "extended_ensemble_predictions.csv")
    C.assert_same_ids(X["subject_id"], E["subject_id"], "A11/A7: extended vs primary children")
    for r in pd.read_csv(out / src).to_dict("records"):
        if r["test"] != "paired DeLong":
            continue
        xb = {"T2": E["tachy_score"], "T5": X["rocket_score"]}.get(r["test_id"])
        if xb is None:
            C.stop(f"A11/A7: unexpected paired-DeLong test {r['test_id']}")
        r = dict(r, delta=r["value_a"] - r["value_b"])
        items.append(_item(src, r["family"], f"{r['test_id']} {r['comparison']}", "pooled", X["gt_tachy"],
                           X["tachy_score"], xb, r, n_pos_key="none"))
    return items


# --------------------------------------------------------------------------------------------- #
# Frozen DeLong arithmetic, batched over replicates (checked against compare_clinical_models.delong_test)
# --------------------------------------------------------------------------------------------- #
def _rowcov(P, Q):
    Pc = P - P.mean(1, keepdims=True); Qc = Q - Q.mean(1, keepdims=True)
    return (Pc * Qc).sum(1) / (P.shape[1] - 1)


def delong_p_batch(XA: np.ndarray, XB: np.ndarray, m: int) -> np.ndarray:
    """p-values of compare_clinical_models.delong_test for each row; the first m columns are the positives."""
    n = XA.shape[1] - m
    aucs, v01, v10 = [], [], []
    for X in (XA, XB):
        tz = rankdata(X, axis=1); tx = rankdata(X[:, :m], axis=1); ty = rankdata(X[:, m:], axis=1)
        aucs.append(tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n)
        v01.append((tz[:, :m] - tx) / n); v10.append(1.0 - (tz[:, m:] - ty) / m)
    var = ((_rowcov(v01[0], v01[0]) + _rowcov(v01[1], v01[1]) - 2 * _rowcov(v01[0], v01[1])) / m
           + (_rowcov(v10[0], v10[0]) + _rowcov(v10[1], v10[1]) - 2 * _rowcov(v10[0], v10[1])) / n)
    p = np.full(len(var), np.nan)
    ok = var > 0
    p[ok] = 2 * norm.sf(np.abs((aucs[0][ok] - aucs[1][ok]) / np.sqrt(var[ok])))
    return p


def auc_batch(X: np.ndarray, m: int) -> np.ndarray:
    n = X.shape[1] - m
    return rankdata(X, axis=1)[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n


# --------------------------------------------------------------------------------------------- #
# Part 2: the resampled population, planted differences, bootstrap rejection rates
# --------------------------------------------------------------------------------------------- #
def world(y, xa, xb) -> dict:
    """Each system's normal scores (A5.1's transform; AUROC unchanged), positives and negatives kept in pairs."""
    ua, ub = A5.normal_scores(xa), A5.normal_scores(xb)
    pos, neg = y == 1, y == 0
    w = {"ua1": ua[pos], "ua0": ua[neg], "ub1": ub[pos], "ub0": ub[neg], "n1": int(pos.sum()), "n0": int(neg.sum())}
    w["ua0s"], w["ub0s"] = np.sort(w["ua0"]), np.sort(w["ub0"])
    w["auc_a"], w["auc_b"] = auc_shift(w["ua1"], w["ua0s"], 0.0), auc_shift(w["ub1"], w["ub0s"], 0.0)
    w["tbar"] = (w["auc_a"] + w["auc_b"]) / 2
    return w


def auc_shift(u1: np.ndarray, u0_sorted: np.ndarray, s: float) -> float:
    """Empirical AUROC (ties 1/2) after adding s to every positive's normal score."""
    lo = np.searchsorted(u0_sorted, u1 + s, side="left"); hi = np.searchsorted(u0_sorted, u1 + s, side="right")
    return float((lo.sum() + 0.5 * (hi - lo).sum()) / (len(u1) * len(u0_sorted)))


def shift_for(u1, u0_sorted, target: float):
    """Smallest shift (to 1e-12) whose empirical AUROC reaches the target; AUROC(s) is a non-decreasing step function."""
    lo, hi = -40.0, 40.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if auc_shift(u1, u0_sorted, mid) < target else (lo, mid)
    return hi, auc_shift(u1, u0_sorted, hi)


def targets(tbar: float, delta: float):
    """Planted AUROCs (a, b) for a signed difference (> 0 favours a): centred on the pair's mean observed AUROC, the
    centre moved only as far as needed to keep both inside [0.501, 0.999]."""
    d = abs(delta)
    c = min(max(tbar, AUC_LO + d / 2), AUC_HI - d / 2)
    return (c + d / 2, c - d / 2) if delta >= 0 else (c - d / 2, c + d / 2)


def plant(w: dict, delta: float):
    ta, tb = targets(w["tbar"], delta)
    sa, ra = shift_for(w["ua1"], w["ua0s"], ta)
    sb, rb = shift_for(w["ub1"], w["ub0s"], tb)
    return sa, sb, ra, rb


def boot_rate(w: dict, sa: float, sb: float, row: int, n_sim: int) -> float:
    """Share of class-stratified paired resamples in which the frozen DeLong test rejects at p < 0.05."""
    n1, n0, rej = w["n1"], w["n0"], 0
    for c in range(-(-n_sim // CHUNK)):
        b = min(CHUNK, n_sim - c * CHUNK)
        g = np.random.default_rng([SEED, row, c])
        i1, i0 = g.integers(0, n1, (b, n1)), g.integers(0, n0, (b, n0))
        XA = np.concatenate([w["ua1"][i1] + sa, w["ua0"][i0]], 1)
        XB = np.concatenate([w["ub1"][i1] + sb, w["ub0"][i0]], 1)
        rej += int(np.sum(delong_p_batch(XA, XB, n1) < ALPHA))   # an undefined p (variance <= 0) is not a rejection
    return rej / n_sim


def search(w: dict, row: int, sign: int, n_sim: int) -> dict:
    """Smallest planted |difference| in [0, 0.498] with rejection rate >= 0.80 (bisection, common random numbers)."""
    cache = {}

    def f(d):
        if d not in cache:
            sa, sb, _, _ = plant(w, sign * d)
            cache[d] = boot_rate(w, sa, sb, row, n_sim)
        return cache[d]
    top = f(D_MAX)
    if top < POWER:
        return {"reached": False, "mde": np.nan, "mc_low": np.nan, "mc_high": np.nan, "power_at_mde": np.nan,
                "power_at_dmax": top, "realized_delta": np.nan, "n_eval": len(cache)}
    lo, hi = 0.0, D_MAX
    for _ in range(N_BISECT):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if f(mid) >= POWER else (mid, hi)
    d = hi
    lo_d, hi_d = max(d * 0.95, 0.0), min(d * 1.05, D_MAX)          # local slope -> Monte Carlo interval of the MDE80
    slope = (f(hi_d) - f(lo_d)) / (hi_d - lo_d) if hi_d > lo_d else np.nan
    half = 1.959964 * np.sqrt(POWER * (1 - POWER) / n_sim) / slope if slope and slope > 0 else np.nan
    _, _, ra, rb = plant(w, sign * d)
    return {"reached": True, "mde": d, "mc_low": d - half, "mc_high": d + half, "power_at_mde": f(d),
            "power_at_dmax": top, "realized_delta": ra - rb, "n_eval": len(cache)}


# --------------------------------------------------------------------------------------------- #
# Part 1: A5.1's binormal model (for the model check only) and the adequacy table
# --------------------------------------------------------------------------------------------- #
def binormal(y, xa, xb) -> dict:
    u = np.column_stack([A5.normal_scores(xa), A5.normal_scores(xb)])
    u1, u0 = u[y == 1], u[y == 0]
    m1, m0 = u1.mean(0), u0.mean(0)
    c1, c0 = np.cov(u1, rowvar=False), np.cov(u0, rowvar=False)
    th = [A5.binormal_auc(m1[j], m0[j], c1[j, j], c0[j, j]) for j in range(2)]
    return {"m0": m0, "c0": c0, "c1": c1, "n1": len(u1), "n0": len(u0), "theta": th, "tbar": float(np.mean(th)),
            "rho_pos": float(np.corrcoef(u1.T)[0, 1]), "rho_neg": float(np.corrcoef(u0.T)[0, 1])}


def _factor(cov):
    w, V = np.linalg.eigh(cov)
    return V * np.sqrt(np.clip(w, 0.0, None))


def binormal_draw(md: dict, ta: float, tb: float, g, b: int):
    mu1 = np.array([md["m0"][j] + norm.ppf(t) * np.sqrt(md["c1"][j, j] + md["c0"][j, j]) for j, t in enumerate((ta, tb))])
    x1 = mu1 + g.standard_normal((b, md["n1"], 2)) @ _factor(md["c1"]).T
    x0 = md["m0"] + g.standard_normal((b, md["n0"], 2)) @ _factor(md["c0"]).T
    return np.concatenate([x1[..., 0], x0[..., 0]], 1), np.concatenate([x1[..., 1], x0[..., 1]], 1)


def binormal_rate(md: dict, ta: float, tb: float, row: int, n_sim: int) -> float:
    rej = 0
    for c in range(-(-n_sim // CHUNK)):
        b = min(CHUNK, n_sim - c * CHUNK)
        XA, XB = binormal_draw(md, ta, tb, np.random.default_rng([SEED, 5000 + row, c]), b)
        rej += int(np.sum(delong_p_batch(XA, XB, md["n1"]) < ALPHA))
    return rej / n_sim


def adequacy(items: list, a51_power: dict) -> pd.DataFrame:
    rows = []
    for i, it in enumerate(items):
        y, xa, xb = it["y"], it["xa"], it["xb"]
        _, var = A2.delong_var(y, xa, xb)
        se = float(np.sqrt(var))
        w = world(y, xa, xb)
        g = np.random.default_rng([SEED, 7000, i])
        i1, i0 = g.integers(0, w["n1"], (N_ADEQ, w["n1"])), g.integers(0, w["n0"], (N_ADEQ, w["n0"]))
        XA = np.concatenate([w["ua1"][i1], w["ua0"][i0]], 1); XB = np.concatenate([w["ub1"][i1], w["ub0"][i0]], 1)
        sd_boot = float(np.std(auc_batch(XA, w["n1"]) - auc_batch(XB, w["n1"]), ddof=1))
        md = binormal(y, xa, xb)
        XA, XB = binormal_draw(md, md["theta"][0], md["theta"][1], np.random.default_rng([SEED, 8000, i]), N_ADEQ)
        sd_bin = float(np.std(auc_batch(XA, md["n1"]) - auc_batch(XB, md["n1"]), ddof=1))
        key = (it["family"], it["comparison"], it["age_band"])
        rows.append({"row": i, "source_table": it["source_table"], "family": it["family"], "comparison": it["comparison"],
                     "age_band": it["age_band"], "n": len(y), "n_positive": w["n1"],
                     "auroc_a": w["auc_a"], "auroc_b": w["auc_b"], "se_delong": se, "sd_bootstrap": sd_boot,
                     "sd_binormal_a51": sd_bin, "ratio_bootstrap_to_delong": sd_boot / se,
                     "ratio_binormal_to_delong": sd_bin / se,
                     "binormal_within_25pct": bool(ADEQ_BAND[0] <= sd_bin / se <= ADEQ_BAND[1]),
                     "bootstrap_within_25pct": bool(ADEQ_BAND[0] <= sd_boot / se <= ADEQ_BAND[1]),
                     "spearman_pos": float(spearmanr(xa[y == 1], xb[y == 1])[0]),
                     "spearman_neg": float(spearmanr(xa[y == 0], xb[y == 0])[0]),
                     "rho_pos_binormal": md["rho_pos"], "rho_neg_binormal": md["rho_neg"],
                     "a51_power_at_analytic_mde80": a51_power.get(key, np.nan)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- #
# Checks before anything is estimated
# --------------------------------------------------------------------------------------------- #
def check_inputs(items: list) -> pd.DataFrame:
    rows = []
    for i, it in enumerate(items):
        y, xa, xb = it["y"], it["xa"], it["xb"]
        if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
            C.stop(f"A11 row {i}: non-finite scores")
        aa, ab, p = delong_test(y, xa, xb)
        _, var = A2.delong_var(y, xa, xb)
        mde = A2.Z_MDE * np.sqrt(var)
        order = np.argsort(-y, kind="mergesort"); m = int(y.sum())
        pb = float(delong_p_batch(xa[order][None, :], xb[order][None, :], m)[0])
        rec = {"row": i, "source_table": it["source_table"], "family": it["family"], "comparison": it["comparison"],
               "age_band": it["age_band"], "n": len(y), "n_positive": m, "n_table": it["n_table"],
               "p_table": it["p_value"], "p_rederived": p, "p_batch": pb, "delta_table": it["observed_delta"],
               "delta_rederived": aa - ab, "mde80_table": it["mde80_analytic"], "mde80_rederived": mde}
        ok = (len(y) == it["n_table"] and (it["n_positive_table"] is None or m == it["n_positive_table"])
              and abs(p - it["p_value"]) <= 1e-12 + TOL_P * it["p_value"] and abs(pb - p) <= 1e-12 + TOL_P * p
              and abs((aa - ab) - it["observed_delta"]) <= 1e-9 and abs(mde - it["mde80_analytic"]) <= 1e-9 * max(1.0, mde))
        rec["ok"] = bool(ok)
        rows.append(rec)
        if not ok:
            C.stop(f"A11 row {i} ({it['family']} | {it['comparison']} | {it['age_band']}): the rebuilt inputs do not "
                   f"reproduce the source table (n {len(y)}/{it['n_table']}, p {p:.12g}/{it['p_value']:.12g}, "
                   f"delta {aa - ab:.12g}/{it['observed_delta']:.12g}, MDE80 {mde:.12g}/{it['mde80_analytic']:.12g})")
    return pd.DataFrame(rows)


def check_batch_delong(items: list) -> float:
    """On planted bootstrap resamples (duplicated children, so tied scores) the batch DeLong must equal the frozen test."""
    worst = 0.0
    for i, it in enumerate(items):
        w = world(it["y"], it["xa"], it["xb"])
        sa, sb, _, _ = plant(w, it["mde80_analytic"])
        g = np.random.default_rng([SEED, 9999, i])
        i1, i0 = g.integers(0, w["n1"], (N_CHECK_REPS, w["n1"])), g.integers(0, w["n0"], (N_CHECK_REPS, w["n0"]))
        XA = np.concatenate([w["ua1"][i1] + sa, w["ua0"][i0]], 1); XB = np.concatenate([w["ub1"][i1] + sb, w["ub0"][i0]], 1)
        pb = delong_p_batch(XA, XB, w["n1"])
        yy = np.r_[np.ones(w["n1"], int), np.zeros(w["n0"], int)]
        pf = np.array([delong_test(yy, XA[k], XB[k])[2] for k in range(N_CHECK_REPS)], float)
        if not np.array_equal(np.isnan(pb), np.isnan(pf)):
            C.stop(f"A11 row {i}: batch DeLong undefined where the frozen test is not (or vice versa)")
        d = float(np.nanmax(np.abs(pb - pf))) if np.any(np.isfinite(pf)) else 0.0
        if d > 1e-10 or not np.array_equal(pb < ALPHA, pf < ALPHA):
            C.stop(f"A11 row {i}: batch DeLong differs from the frozen test on bootstrap resamples (max |dp| {d:.3g})")
        worst = max(worst, d)
    return worst


def check_a51(items: list) -> tuple:
    """For the 29 rows A5.1 simulated: the binormal fit must be A5.1's, and A5.1's rejection rates at its own planted
    values (x0 and x1 the analytic MDE80) must be reproduced within Monte Carlo error. Returns (table, power at x1)."""
    a51 = pd.read_csv(C.OUT / "addendum_A5" / "power_simulation.csv")
    rows, power = [], {}
    for i, it in enumerate(items):
        if it["source_table"] != "addendum_A2/mde80_all_tests.csv":
            continue
        g = a51[(a51["family"] == it["family"]) & (a51["comparison"] == it["comparison"]) & (a51["age_band"] == it["age_band"])]
        if len(g) != len(A5.DELTA_MULT):
            C.stop(f"A11 row {i}: A5.1 has {len(g)} rows for this test")
        md = binormal(it["y"], it["xa"], it["xb"])
        if (abs(md["theta"][0] - g["binormal_auc_a_obs"].iloc[0]) > 1e-12 or abs(md["theta"][1] - g["binormal_auc_b_obs"].iloc[0]) > 1e-12
                or abs(md["rho_pos"] - g["rho_pos"].iloc[0]) > 1e-12 or abs(md["rho_neg"] - g["rho_neg"].iloc[0]) > 1e-12):
            C.stop(f"A11 row {i}: binormal fit differs from A5.1's")
        power[(it["family"], it["comparison"], it["age_band"])] = float(
            g.loc[g["delta_multiple_of_mde80"] == 1.0, "rejection_rate"].iloc[0])
        for mult in (0.0, 1.0):
            r = g[g["delta_multiple_of_mde80"] == mult].iloc[0]
            d = mult * it["mde80_analytic"]
            ta, tb = min(md["tbar"] + d / 2, AUC_HI), max(md["tbar"] - d / 2, AUC_LO)       # A5.1's planted values
            rate = binormal_rate(md, ta, tb, i, N_A51)
            pool = (r["rejections"] + rate * N_A51) / (r["n_sim"] + N_A51)
            se = np.sqrt(max(pool * (1 - pool), 1e-12) * (1 / r["n_sim"] + 1 / N_A51))
            ok = abs(rate - r["rejection_rate"]) <= A51_SE * se
            rows.append({"row": i, "family": it["family"], "comparison": it["comparison"], "age_band": it["age_band"],
                         "delta_multiple_of_mde80": mult, "rate_a51": r["rejection_rate"], "rate_a11_binormal": rate,
                         "combined_mc_se": se, "ok": bool(ok)})
            if not ok:
                C.stop(f"A11 row {i}: binormal rejection rate {rate:.4f} at A5.1's planted values (x{mult}) disagrees "
                       f"with A5.1's {r['rejection_rate']:.4f} (> {A51_SE} combined Monte Carlo SEs)")
    return pd.DataFrame(rows), power


# --------------------------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    ap.add_argument("--checks-only", action="store_true", help="pre-freeze test: input and arithmetic checks only")
    ap.add_argument("--rows", default="", help="pre-freeze tests only: comma-separated row indices")
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.n_sim != N_SIM or a.checks_only or a.rows):
        C.stop("real outputs refuse every override (resamples, checks-only, rows)")
    t0 = time.time()
    sha = record_protocol(a)
    items = scope(C.OUT)                                 # inputs always come from the real outputs (read only)
    if a.rows:
        items = [items[int(x)] for x in a.rows.split(",")]
    chk = check_inputs(items)
    C.write_new_csv(adir(a) / "input_checks.csv", chk)
    worst = check_batch_delong(items)
    a51, a51_power = check_a51(items)
    C.write_new_csv(adir(a) / "a51_agreement.csv", a51)
    print(f"A11 checks passed: {len(items)} tests rebuilt; batch DeLong on resamples max |dp| {worst:.2e}; "
          f"A5.1 agreement on {len(a51)} rates ({time.time() - t0:.0f} s)", flush=True)
    if a.checks_only:
        C.write_new_json(adir(a) / "checks_only.json", {"n_tests": len(items), "batch_delong_max_abs_dp": worst,
                                                        "a51_rates_checked": int(len(a51)), "finished_utc": C.now_utc()})
        return 0

    # Part 1: model adequacy
    Q = adequacy(items, a51_power)
    C.write_new_csv(adir(a) / "model_adequacy.csv", Q)
    q29 = Q.dropna(subset=["a51_power_at_analytic_mde80"])
    print(f"A11 part 1 done ({time.time() - t0:.0f} s)", flush=True)

    # Part 2: calibrated MDE80 by shifted paired bootstrap
    res, curve = [], []
    for i, it in enumerate(items):
        w = world(it["y"], it["xa"], it["xb"])
        sa, sb = search(w, i, +1, a.n_sim), search(w, i, -1, a.n_sim)
        for mult in GRID_MULT:
            for sign, lab in ((+1, "a better"), (-1, "b better")):
                if mult == 0.0 and sign < 0:
                    continue
                d = min(mult * it["mde80_analytic"], D_MAX)
                sha_, shb, ra, rb = plant(w, sign * d)
                curve.append({"row": i, "family": it["family"], "comparison": it["comparison"], "age_band": it["age_band"],
                              "direction": lab if mult else "none", "multiple_of_analytic_mde80": mult, "planted_delta": d,
                              "clipped_at_max_plantable": bool(mult * it["mde80_analytic"] > D_MAX),
                              "planted_auroc_a": ra, "planted_auroc_b": rb, "shift_a": sha_, "shift_b": shb,
                              "rejection_rate": boot_rate(w, sha_, shb, i, a.n_sim)})
        obs = sa if it["observed_delta"] >= 0 else sb
        size = next(c["rejection_rate"] for c in curve if c["row"] == i and c["multiple_of_analytic_mde80"] == 0.0)
        pw = {lab: next(c["rejection_rate"] for c in curve if c["row"] == i and c["multiple_of_analytic_mde80"] == 1.0
                        and c["direction"] == lab) for lab in ("a better", "b better")}
        mde_obs = obs["mde"]
        res.append({"row": i, "source_table": it["source_table"], "family": it["family"], "comparison": it["comparison"],
                    "age_band": it["age_band"], "n": len(it["y"]), "n_positive": w["n1"],
                    "observed_delta": it["observed_delta"], "p_value": it["p_value"], "q_value": it["q_value"],
                    "auroc_a": w["auc_a"], "auroc_b": w["auc_b"], "theta_bar": w["tbar"], "size_at_zero": size,
                    "size_outside_band": bool(not SIZE_BAND[0] <= size <= SIZE_BAND[1]),
                    "mde80_analytic": it["mde80_analytic"],
                    "power_at_analytic_mde80_a_better": pw["a better"], "power_at_analytic_mde80_b_better": pw["b better"],
                    "mde80_cal_a_better": sa["mde"], "mc_low_a_better": sa["mc_low"], "mc_high_a_better": sa["mc_high"],
                    "reached_a_better": sa["reached"], "mde80_cal_b_better": sb["mde"], "mc_low_b_better": sb["mc_low"],
                    "mc_high_b_better": sb["mc_high"], "reached_b_better": sb["reached"],
                    "observed_direction": "a better" if it["observed_delta"] >= 0 else "b better",
                    "mde80_calibrated": mde_obs, "mc_low": obs["mc_low"], "mc_high": obs["mc_high"],
                    "reached": obs["reached"], "power_at_max_plantable": obs["power_at_dmax"],
                    "ratio_calibrated_to_analytic": mde_obs / it["mde80_analytic"] if obs["reached"] else np.nan,
                    "underpowered_null_analytic": bool(it["p_value"] >= ALPHA and abs(it["observed_delta"]) < it["mde80_analytic"]),
                    "underpowered_null_calibrated": bool(it["p_value"] >= ALPHA
                                                         and (not obs["reached"] or abs(it["observed_delta"]) < mde_obs))})
        print(f"[A11] {i + 1}/{len(items)} {it['family']} | {it['comparison'][:50]} | {it['age_band']}: analytic "
              f"{it['mde80_analytic']:.4f} -> calibrated {mde_obs:.4f} ({time.time() - t0:.0f} s)", flush=True)
    R, P = pd.DataFrame(res), pd.DataFrame(curve)
    C.write_new_csv(adir(a) / "mde80_calibrated.csv", R)
    C.write_new_csv(adir(a) / "power_curves.csv", P)
    changed = R[R["underpowered_null_analytic"] != R["underpowered_null_calibrated"]]
    rho = spearmanr(q29["a51_power_at_analytic_mde80"], q29["ratio_binormal_to_delong"])[0] if len(q29) > 2 else np.nan
    C.write_new_json(adir(a) / "summary.json", {
        "n_tests": int(len(R)), "n_sim": a.n_sim, "seed": SEED, "bisection_steps": N_BISECT,
        "part1": {"ratio_binormal_to_delong": Q["ratio_binormal_to_delong"].describe()[["min", "50%", "max"]].to_dict(),
                  "ratio_bootstrap_to_delong": Q["ratio_bootstrap_to_delong"].describe()[["min", "50%", "max"]].to_dict(),
                  "binormal_outside_25pct": int((~Q["binormal_within_25pct"]).sum()),
                  "bootstrap_outside_25pct": int((~Q["bootstrap_within_25pct"]).sum()),
                  "a51_rows": int(len(q29)), "a51_low_power_rows": int((q29["a51_power_at_analytic_mde80"] < 0.70).sum()),
                  "a51_low_power_rows_binormal_sd_over_125pct": int(((q29["a51_power_at_analytic_mde80"] < 0.70)
                                                                     & (q29["ratio_binormal_to_delong"] > ADEQ_BAND[1])).sum()),
                  "spearman_a51_power_vs_binormal_ratio": float(rho)},
        "part2": {"reached": int(R["reached"].sum()), "not_reached": int((~R["reached"]).sum()),
                  "ratio_calibrated_to_analytic": R["ratio_calibrated_to_analytic"].describe()[["min", "50%", "max"]].to_dict(),
                  "size_outside_band": int(R["size_outside_band"].sum()),
                  "underpowered_null_analytic": int(R["underpowered_null_analytic"].sum()),
                  "underpowered_null_calibrated": int(R["underpowered_null_calibrated"].sum()),
                  "classification_changed": changed[["family", "comparison", "age_band"]].to_dict("records")},
        "batch_delong_max_abs_dp": worst, "a51_rates_checked": int(len(a51)),
        "minutes": round((time.time() - t0) / 60, 1), "finished_utc": C.now_utc()})
    mf = []
    for r in R.itertuples():
        mf.append({"claim_id": f"A11|mde80_calibrated|{r.family}|{r.comparison}|{r.age_band}",
                   "analysis": "addendum A11 calibrated MDE80 (descriptive)",
                   "method": f"shifted class-stratified paired bootstrap, {a.n_sim:,} resamples per difference, bisection, "
                             f"observed direction", "metric": "mde80_calibrated", "value": r.mde80_calibrated,
                   "ci_low": r.mc_low, "ci_high": r.mc_high, "n": r.n, "age_band": r.age_band, "p_value": r.p_value,
                   "q_value": r.q_value, "source_table": "addendum_A11/mde80_calibrated.csv"})
    for r in Q.itertuples():
        mf.append({"claim_id": f"A11|binormal_sd_ratio|{r.family}|{r.comparison}|{r.age_band}",
                   "analysis": "addendum A11 model check of A5.1 (descriptive)",
                   "method": f"A5.1 binormal SD / DeLong SE, {N_ADEQ:,} simulated data sets", "metric": "ratio_binormal_to_delong",
                   "value": r.ratio_binormal_to_delong, "ci_low": np.nan, "ci_high": np.nan, "n": r.n, "age_band": r.age_band,
                   "p_value": np.nan, "q_value": np.nan, "source_table": "addendum_A11/model_adequacy.csv"})
    mf = pd.DataFrame(mf); mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
    mf["figure_or_table_target"] = "MDE80 column / positive controls (supplement)"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A11.csv", mf)
    print(R[["family", "comparison", "age_band", "mde80_analytic", "mde80_calibrated", "mc_low", "mc_high", "size_at_zero"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
