"""Addendum A2 analyses (scripts/rerun_v2/analysis_protocol_addendum_A2.yaml).

Pre-registered and committed 2026-11-21 BEFORE any clean rerun prediction existed. Descriptive only: no new
p-values. Reads predictions, test tables and motion features; never trains; writes to <out>/addendum_A2/ with the
never-overwrite writer.

    python scripts/rerun_v2/rv2_addendum_a2.py motion   # A2.2, after rv2_motion_index.py and rv2_addendum.py outer
    python scripts/rerun_v2/rv2_addendum_a2.py mde      # A2.1, LAST: after every frozen and A1 test table exists
    ... --out <dir> --motion-csv <file> --n-boot N      (legacy stand-ins only)
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest, norm, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402
import rv2_stats as S           # noqa: E402
import rv2_addendum as A1       # noqa: E402
from compare_clinical_models import _midrank, delong_test  # noqa: E402  (frozen DeLong arithmetic)

ADDENDUM = HERE / "analysis_protocol_addendum_A2.yaml"
Z_MDE = float(norm.ppf(0.975) + norm.ppf(0.80))          # 2.8016
INDICES = ("motion_burst_fraction", "motion_energy")     # primary, secondary
MANIFEST: list = []
AUROC_SPECS = {   # (family, comparison) -> (system a, system b, subset); labels exactly as written by the test code
    ("F1_system_A", "RespSalience clean ensemble vs PRISM clean"): ("E", "P42", None),
    ("F2_matched_B", "matched85 ensemble vs PRISM clean"): ("E85", "P42", None),
    ("F2_matched_B", "matched85 ensemble vs RespSalience clean ensemble"): ("E85", "E", None),
    ("A1_readout", "R2 E tachy score vs R1 E rate margin (same weights)"): ("E", "Em", None),
    ("A1_ladder", "R1 E rate margin vs R0 regression-head rate margin"): ("Em", "R", None),
    ("A1_ladder", "R2 E tachy score vs R0 regression-head rate margin"): ("E", "R", None),
    ("A1_borderline", f"E vs P42 excluding |RR - threshold| <= {A1.BORDER_W:g} bpm"): ("E", "P42", "borderline"),
    ("A1_prism6", "E vs PRISM 6-seed ensemble"): ("E", "P6", None),
}
TEST_TABLES = ("paired_tests_outer.csv", "paired_tests_nested.csv", "paired_tests_spectral.csv",
               "addendum_A1/paired_tests_addendum_outer.csv", "addendum_A1/paired_tests_addendum_prism6.csv")


def adir(a) -> Path:
    return Path(a.out) / "addendum_A2"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A2.yaml differs from the copy used for earlier addendum outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def systems(a) -> dict:
    out = Path(a.out)
    rd = lambda f: pd.read_csv(f, dtype={"subject_id": str}).sort_values("subject_id").reset_index(drop=True)  # noqa: E731
    d = {"E": rd(out / "predictions" / "primary_ensemble" / "primary_ensemble.csv"),
         "E85": rd(out / "predictions" / "matched85" / "matched85_ensemble.csv"),
         "P42": rd(out / "predictions" / "prism_clean" / "prism_clean.csv"),
         "R": rd(out / "addendum_A1" / "predictions" / "reghead_ensemble.csv")}
    p6 = out / "addendum_A1" / "predictions" / "prism6_ensemble.csv"
    if p6.is_file():
        d["P6"] = rd(p6)
    d["Em"] = A1.as_margin(d["E"])
    ids = d["E"]["subject_id"].tolist()
    for k, v in d.items():
        if v["subject_id"].tolist() != ids:
            C.stop(f"system {k}: subjects differ from the primary ensemble")
    return d


# --------------------------------------------------------------------------------------------- #
# A2.1 minimum detectable effect
# --------------------------------------------------------------------------------------------- #
def delong_var(y, sa, sb):
    """compare_clinical_models.delong_test arithmetic, returning the AUROCs and Var(AUROC_a - AUROC_b)."""
    y = np.asarray(y, int)
    order = np.argsort(-y, kind="mergesort")
    preds = np.vstack([np.asarray(sa, float)[order], np.asarray(sb, float)[order]])
    m = int(y.sum()); n = len(y) - m
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.empty([2, m]); ty = np.empty([2, n]); tz = np.empty([2, m + n])
    for r in range(2):
        tx[r] = _midrank(pos[r]); ty[r] = _midrank(neg[r]); tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])


def mcnemar_mde(D: int, n: int, alpha: float = 0.05, power: float = 0.80):
    """Conditional exact MDE on the difference-in-proportions scale, |2 pi - 1| x D / n."""
    if D <= 0:
        return np.nan, "not detectable (no discordant pairs)"
    ks = np.arange(D + 1)
    rej = np.array([binomtest(int(min(k, D - k)), D, 0.5).pvalue <= alpha for k in ks])
    if not rej.any():
        return np.nan, f"not detectable (D={D}: empty rejection region)"

    def pw(pi):
        return float(binom.pmf(ks[rej], D, pi).sum())
    if pw(1.0) < power:
        return np.nan, f"not detectable (D={D})"
    lo, hi = 0.5, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if pw(mid) >= power else (mid, hi)
    return (2 * hi - 1) * D / n, "conditional exact McNemar, alpha 0.05, power 0.80"


def stage_mde(a, cohort):
    out = Path(a.out)
    missing = [t for t in TEST_TABLES if not (out / t).is_file()]
    if missing:
        C.stop(f"A2.1 runs after every test table exists; missing: {missing}")
    sy = systems(a)
    if "P6" not in sy:
        C.stop("A2.1 needs addendum_A1/predictions/prism6_ensemble.csv (rv2_addendum.py prism6)")
    rows = []
    for t in TEST_TABLES:
        for r in pd.read_csv(out / t).to_dict("records"):
            base = {"source_table": t, "family": r["family"], "comparison": r["comparison"], "age_band": r["age_band"],
                    "test": r["test"], "n": r["n"], "n_positive": r.get("n_positive", np.nan),
                    "p_value": r["p_value"], "q_value": r.get("q_value", np.nan)}
            if r["test"] == "paired DeLong":
                key = (r["family"], r["comparison"])
                if key not in AUROC_SPECS:
                    C.stop(f"A2.1: no system specification for DeLong test {key}")
                sa, sb, subset = AUROC_SPECS[key]
                A, B = sy[sa], sy[sb]
                keep = np.ones(len(A), bool)
                if subset == "borderline":
                    keep &= (A["gt_rr_bpm"] - A["threshold_bpm"]).abs().to_numpy() > A1.BORDER_W
                if r["age_band"] != "pooled":
                    keep &= A["age_band"].to_numpy() == r["age_band"]
                y = A.loc[keep, "gt_tachy"].to_numpy(int)
                xa, xb = A.loc[keep, "tachy_score"].to_numpy(float), B.loc[keep, "tachy_score"].to_numpy(float)
                aucs, var = delong_var(y, xa, xb)
                delta = float(aucs[0] - aucs[1]); se = float(np.sqrt(var)) if var > 0 else np.nan
                p_re = float(2 * norm.sf(abs(delta) / se)) if var > 0 else np.nan
                p_frozen = delong_test(y, xa, xb)[2]
                ok = (np.isnan(p_re) and np.isnan(r["p_value"])) or (
                    abs(p_re - r["p_value"]) <= 1e-9 + 1e-6 * abs(r["p_value"]) and abs(p_re - p_frozen) <= 1e-12 + 1e-9 * abs(p_frozen))
                if not ok or keep.sum() != r["n"] or abs(delta - r["delta"]) > 1e-12:
                    C.stop(f"A2.1: re-derived DeLong for {key} {r['age_band']} does not match the reported test "
                           f"(p {p_re} vs {r['p_value']}, delta {delta} vs {r['delta']}, n {keep.sum()} vs {r['n']})")
                mde = Z_MDE * se if var > 0 else np.nan
                rows.append({**base, "metric": "delta AUROC", "observed_delta": delta, "se": se, "mde80": mde,
                             "mde_method": "2.8016 x DeLong SE (re-derived p matched)"})
            elif r["test"] == "exact McNemar":
                if "discordant_fft_only" in r and pd.notna(r.get("discordant_fft_only")):
                    n10, n01 = int(r["discordant_fft_only"]), int(r["discordant_regression_only"])
                else:
                    n10, n01 = int(r["discordant_a_right"]), int(r["discordant_b_right"])
                mde, how = mcnemar_mde(n10 + n01, int(r["n"]))
                rows.append({**base, "metric": f"difference in proportions ({r.get('metric', 'decision')})",
                             "observed_delta": (n10 - n01) / int(r["n"]), "se": np.nan, "discordant": n10 + n01,
                             "mde80": mde, "mde_method": how})
            else:
                C.stop(f"A2.1: unknown test type {r['test']!r} in {t}")
    df = pd.DataFrame(rows)
    df["underpowered_null"] = (df["p_value"] >= 0.05) & (df["observed_delta"].abs() < df["mde80"])
    C.write_new_csv(adir(a) / "mde80_all_tests.csv", df)
    for r in df.itertuples():
        MANIFEST.append({"claim_id": f"A2.1|{r.family}|{r.comparison}|{r.age_band}|{r.metric}", "analysis": "addendum A2 (descriptive)",
                         "method": r.mde_method, "metric": "mde80", "value": r.mde80, "n": r.n, "age_band": r.age_band,
                         "p_value": r.p_value, "source_table": "addendum_A2/mde80_all_tests.csv"})
    print(df[["family", "comparison", "age_band", "observed_delta", "p_value", "mde80", "underpowered_null"]].to_string(index=False))


# --------------------------------------------------------------------------------------------- #
# A2.2 movement-leakage control
# --------------------------------------------------------------------------------------------- #
def strata_of(x_all: np.ndarray) -> np.ndarray:
    q1, q2 = np.quantile(x_all, [1 / 3, 2 / 3])
    return (x_all > q1).astype(int) + (x_all > q2).astype(int)        # coinciding cut points merge strata


def adjusted_auroc(y, s, st) -> float:
    num = den = 0.0
    for k in np.unique(st):
        m = st == k; n1 = int(y[m].sum()); n0 = int(m.sum()) - n1
        if n1 and n0:
            w = n1 * n0; num += w * S.auroc(y[m], s[m]); den += w
    return num / den if den else np.nan


def g_of(name: str, s: np.ndarray) -> np.ndarray:
    return s if name == "R" else S.logit_clip(s)


def residual(gv: np.ndarray, x: np.ndarray, coef=None):
    if coef is None:
        xm, gm = x.mean(), gv.mean(); vx = ((x - xm) ** 2).sum()
        b = ((x - xm) * (gv - gm)).sum() / vx if vx > 0 else 0.0
        coef = (gm - b * xm, b)
    return gv - coef[0] - coef[1] * x, coef


def stage_motion(a, cohort):
    sy = systems(a)
    mf = Path(a.motion_csv) if a.motion_csv else adir(a) / "motion_index.csv"
    if not mf.is_file():
        C.stop(f"{mf} missing: run rv2_motion_index.py first")
    mi = pd.read_csv(mf, dtype={"subject_id": str}).set_index("subject_id")
    E = sy["E"]; ids = E["subject_id"].tolist()
    C.assert_same_ids(ids, mi.index.tolist(), "motion index: 332 children")
    y_all = E["gt_tachy"].to_numpy(int); bands_all = E["age_band"].to_numpy()
    alone, leak = [], []
    for ix in INDICES:
        x_all = mi.loc[ids, ix].to_numpy(float)
        if not np.all(np.isfinite(x_all)):
            C.stop(f"{ix}: non-finite values")
        st_all = strata_of(x_all)
        for band in ("pooled",) + tuple(C.BANDS):
            sel = np.ones(len(ids), bool) if band == "pooled" else bands_all == band
            y, x = y_all[sel], x_all[sel]
            idx = S.boot_indices(int(sel.sum()), a.n_boot)
            lo, hi, nd = S.percentile_ci(S.auroc_rows(y[idx], x[idx]))
            alone.append({"index": ix, "primary_index": ix == INDICES[0], "age_band": band, "n": int(sel.sum()),
                          "n_positive": int(y.sum()), "auroc_index_alone": S.auroc(y, x), "ci_low": lo, "ci_high": hi,
                          "spearman_gt_rr": spearmanr(x, E.loc[sel, "gt_rr_bpm"]).statistic,
                          "spearman_E_tachy_score": spearmanr(x, E.loc[sel, "tachy_score"]).statistic,
                          "spearman_E_pred_rr": spearmanr(x, E.loc[sel, "pred_rr_bpm"]).statistic,
                          "stratum_sizes": "/".join(str(int((st_all[sel] == k).sum())) for k in range(3))})
            for name in ("E", "P42", "R"):
                s_all = sy[name]["tachy_score"].to_numpy(float)
                g_all = g_of(name, s_all)
                s, st, gv = s_all[sel], st_all[sel], g_all[sel]
                raw = S.auroc(y, s); adj = adjusted_auroc(y, s, st)
                if band == "pooled":                                   # residualisation refitted per replicate
                    res, _ = residual(gv, x)
                    X, G = x[idx], gv[idx]
                    xm, gm = X.mean(1, keepdims=True), G.mean(1, keepdims=True)
                    vx = ((X - xm) ** 2).sum(1, keepdims=True)
                    b = np.where(vx > 0, ((X - xm) * (G - gm)).sum(1, keepdims=True) / np.where(vx > 0, vx, 1), 0.0)
                    RES = G - gm - b * (X - xm)
                else:                                                  # coefficients fitted on all 332, held fixed
                    _, coef = residual(g_all, x_all)
                    res, _ = residual(gv, x, coef)
                    RES = res[idx]
                Y = y[idx]
                d_raw = S.auroc_rows(Y, s[idx]); d_res = S.auroc_rows(Y, RES)
                d_adj = np.array([adjusted_auroc(y[r], s[r], st[r]) for r in idx])
                cis = {k: S.percentile_ci(v)[:2] for k, v in (("raw", d_raw), ("adj", d_adj), ("res", d_res),
                                                             ("adj_minus_raw", d_adj - d_raw), ("res_minus_raw", d_res - d_raw))}
                leak.append({"index": ix, "primary_index": ix == INDICES[0], "system": name, "age_band": band,
                             "n": int(sel.sum()), "n_positive": int(y.sum()), "auroc_raw": raw,
                             "auroc_raw_ci_low": cis["raw"][0], "auroc_raw_ci_high": cis["raw"][1],
                             "auroc_adjusted": adj, "auroc_adjusted_ci_low": cis["adj"][0], "auroc_adjusted_ci_high": cis["adj"][1],
                             "adjusted_minus_raw": adj - raw, "adjusted_minus_raw_ci_low": cis["adj_minus_raw"][0],
                             "adjusted_minus_raw_ci_high": cis["adj_minus_raw"][1],
                             "auroc_residualised": S.auroc(y, res), "auroc_residualised_ci_low": cis["res"][0],
                             "auroc_residualised_ci_high": cis["res"][1], "residualised_minus_raw": S.auroc(y, res) - raw,
                             "residualised_minus_raw_ci_low": cis["res_minus_raw"][0],
                             "residualised_minus_raw_ci_high": cis["res_minus_raw"][1]})
    al, lk = pd.DataFrame(alone), pd.DataFrame(leak)
    pa = al[(al["primary_index"]) & (al["age_band"] == "pooled")].iloc[0]
    pe = lk[(lk["primary_index"]) & (lk["age_band"] == "pooled") & (lk["system"] == "E")].iloc[0]
    index_discriminates = not (pa["ci_low"] <= 0.5 <= pa["ci_high"])
    score_drops = (pe["adjusted_minus_raw_ci_high"] < 0) or (pe["residualised_minus_raw_ci_high"] < 0)
    verdict = ("leakage suggested" if index_discriminates and score_drops
               else "no evidence that movement explains the score")
    C.write_new_csv(adir(a) / "motion_index_alone.csv", al)
    C.write_new_csv(adir(a) / "motion_leakage.csv", lk)
    C.write_new_json(adir(a) / "motion_leakage_verdict.json", {
        "reading_rule": "leakage suggested only if the primary index alone discriminates tachypnea (AUROC CI excludes 0.5) AND "
                        "E's adjusted or residualised AUROC falls below its raw AUROC (paired CI excludes 0)",
        "primary_index": INDICES[0], "index_alone_auroc": float(pa["auroc_index_alone"]),
        "index_alone_ci": [float(pa["ci_low"]), float(pa["ci_high"])], "index_discriminates": bool(index_discriminates),
        "E_adjusted_minus_raw_ci": [float(pe["adjusted_minus_raw_ci_low"]), float(pe["adjusted_minus_raw_ci_high"])],
        "E_residualised_minus_raw_ci": [float(pe["residualised_minus_raw_ci_low"]), float(pe["residualised_minus_raw_ci_high"])],
        "verdict": verdict, "n_boot": a.n_boot})
    for r in lk[lk["age_band"] == "pooled"].itertuples():
        MANIFEST.append({"claim_id": f"A2.2|{r.index}|{r.system}", "analysis": "addendum A2 (descriptive)",
                         "method": "covariate-adjusted AUROC by motion tertile; residualised score", "metric": "auroc_adjusted",
                         "value": r.auroc_adjusted, "n": r.n, "age_band": "pooled", "p_value": np.nan,
                         "source_table": "addendum_A2/motion_leakage.csv"})
    print(al[al["age_band"] == "pooled"][["index", "auroc_index_alone", "ci_low", "ci_high", "spearman_gt_rr"]].to_string(index=False))
    print(lk[lk["age_band"] == "pooled"][["index", "system", "auroc_raw", "auroc_adjusted", "adjusted_minus_raw",
                                          "auroc_residualised", "residualised_minus_raw"]].to_string(index=False))
    print("verdict:", verdict)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["motion", "mde"])
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--motion-csv", default="")
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.n_boot != S.N_BOOT or a.motion_csv):
        C.stop("real outputs require 10000 replicates and the motion index written by rv2_motion_index.py")
    sha = record_protocol(a)
    cohort = C.load_cohort()
    {"motion": stage_motion, "mde": stage_mde}[a.stage](a, cohort)
    if MANIFEST:
        mf = pd.DataFrame(MANIFEST); mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
        C.write_new_csv(adir(a) / f"results_manifest_addendum_A2_{a.stage}.csv", mf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
