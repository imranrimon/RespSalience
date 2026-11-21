"""Clean-outer v2 analysis: every metric, paired test, nested threshold, triage rule, interval and
spectral check of analysis_protocol_frozen.yaml.  Written and committed BEFORE any clean prediction
existed; it reads predictions, never trains, and STOPs on any ID/label/seed inconsistency.

    python scripts/rerun_v2/rv2_analyze.py outer      # sections 3-4, 7 (needs primary/repeat/matched85/PRISM)
    python scripts/rerun_v2/rv2_analyze.py nested     # sections 5-6 (needs inner models too)
    python scripts/rerun_v2/rv2_analyze.py spectral   # section 7 spectral-peak test on the new flow
    python scripts/rerun_v2/rv2_analyze.py matched298 # secondary benchmark (published extractors)
    ... --out <dir> --models-root <dir> --prism-root <dir>   (testing against legacy stand-ins only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C   # noqa: E402
import rv2_stats as S    # noqa: E402

SEEDS = [0, 1, 2, 3, 4, 5]
HALVES = {"A_seeds0-2": [0, 1, 2], "B_seeds3-5": [3, 4, 5]}
MANIFEST_ROWS: list = []


# --------------------------------------------------------------------------------------------- #
# loading (fail-fast)
# --------------------------------------------------------------------------------------------- #
def _check_against_cohort(df: pd.DataFrame, cohort: pd.DataFrame, ctx: str) -> None:
    coh = cohort.set_index("subject_id")
    for col in ("gt_rr_bpm", "threshold_bpm", "gt_tachy", "age_months"):
        a = df[col].to_numpy(float); b = coh.loc[df["subject_id"], col].to_numpy(float)
        if not np.allclose(a, b):
            C.stop(f"{ctx}: {col} disagrees with the corrected cohort")
    for col in ("pred_rr_bpm", "tachy_score"):
        if not np.all(np.isfinite(df[col].to_numpy(float))):
            C.stop(f"{ctx}: non-finite {col}")


def load_outer_role(role: str, models_root: Path, cohort, outer, seeds=SEEDS) -> pd.DataFrame:
    rows = []
    for s in seeds:
        per_seed = []
        for k in range(C.N_FOLDS):
            f = models_root / role / f"outer{k}" / f"seed{s}" / "predictions.csv"
            if not f.is_file():
                C.stop(f"missing predictions {f}")
            d = pd.read_csv(f, dtype={"subject_id": str})
            C.assert_same_ids(outer[k]["test"], d["subject_id"].tolist(), f"{role} seed{s} outer{k}")
            per_seed.append(d)
        ds = pd.concat(per_seed, ignore_index=True)
        C.assert_same_ids(cohort["subject_id"], ds["subject_id"].tolist(), f"{role} seed{s}: 332 unique test subjects")
        _check_against_cohort(ds, cohort, f"{role} seed{s}")
        ds["model_seed"] = s
        rows.append(ds)
    return pd.concat(rows, ignore_index=True)


def ensemble(df: pd.DataFrame, seeds, ctx: str) -> pd.DataFrame:
    """Mean of per-seed pred_rr_bpm and, separately, of per-seed tachy_score (never of bin vectors)."""
    d = df[df["model_seed"].isin(seeds)]
    cnt = d.groupby("subject_id")["model_seed"].nunique()
    if (cnt != len(seeds)).any():
        C.stop(f"{ctx}: not every subject has all {len(seeds)} seeds")
    keep = ["subject_id", "video_id", "fold", "age_months", "age_band", "site", "sex", "threshold_bpm",
            "gt_rr_bpm", "gt_tachy"]
    meta = d.drop_duplicates("subject_id")[keep].set_index("subject_id")
    agg = d.groupby("subject_id").agg(pred_rr_bpm=("pred_rr_bpm", "mean"), tachy_score=("tachy_score", "mean"))
    return meta.join(agg).reset_index().sort_values("subject_id").reset_index(drop=True)


def load_prism(prism_root: Path, cohort, outer) -> pd.DataFrame:
    parts = []
    for k in range(C.N_FOLDS):
        f = prism_root / f"fold{k}" / "predictions_standard.csv"
        if not f.is_file():
            C.stop(f"missing PRISM predictions {f}")
        d = pd.read_csv(f, dtype={"subject_id": str})
        C.assert_same_ids(outer[k]["test"], d["subject_id"].tolist(), f"PRISM outer{k}")
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    C.assert_same_ids(cohort["subject_id"], d["subject_id"].tolist(), "PRISM 332")
    _check_against_cohort(d, cohort, "PRISM")
    return d.sort_values("subject_id").reset_index(drop=True)


def load_inner_oof(models_root: Path, cohort, outer, inner, seeds=SEEDS) -> pd.DataFrame:
    """Per outer fold k: one inner-OOF prediction per outer-training child per seed."""
    rows = []
    for k in range(C.N_FOLDS):
        for s in seeds:
            parts = []
            for j in range(C.N_INNER):
                f = models_root / "inner" / f"outer{k}_inner{j}" / f"seed{s}" / "predictions.csv"
                if not f.is_file():
                    C.stop(f"missing inner predictions {f}")
                d = pd.read_csv(f, dtype={"subject_id": str})
                C.assert_same_ids(C.inner_sets(k, j, outer, inner)["iv"], d["subject_id"].tolist(),
                                  f"inner outer{k}_inner{j} seed{s}")
                parts.append(d)
            ds = pd.concat(parts, ignore_index=True)
            C.assert_same_ids(outer[k]["outer_train"], ds["subject_id"].tolist(), f"inner OOF outer{k} seed{s}")
            _check_against_cohort(ds, cohort, f"inner OOF outer{k} seed{s}")
            ds["outer_fold"] = k; ds["model_seed"] = s
            rows.append(ds)
    return pd.concat(rows, ignore_index=True)


def inner_ensemble(oof: pd.DataFrame, seeds) -> pd.DataFrame:
    parts = []
    for k, g in oof.groupby("outer_fold"):
        e = ensemble(g, seeds, f"inner OOF outer{k}")
        e["outer_fold"] = k
        parts.append(e)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------------- #
# metric tables
# --------------------------------------------------------------------------------------------- #
def point_metrics(d: pd.DataFrame) -> dict:
    y = d["gt_tachy"].to_numpy(int); s = d["tachy_score"].to_numpy(float)
    rr = d["pred_rr_bpm"].to_numpy(float); gt = d["gt_rr_bpm"].to_numpy(float)
    rule = (rr >= d["threshold_bpm"].to_numpy(float)).astype(int)
    ci, cs = S.calibration_intercept_slope(y, s)
    e, _ = S.ece(y, s)
    out = {"n": len(d), "n_positive": int(y.sum()), "auroc": S.auroc(y, s), "auprc": S.auprc(y, s),
           "rr_mae": float(np.abs(rr - gt).mean()), "brier": S.brier(y, s), "ece": e,
           "cal_intercept": ci, "cal_slope": cs}
    out.update({f"rate_rule_{k}": v for k, v in S.confusion(y, rule).items()})
    return out


def boot_cis(d: pd.DataFrame, idx: np.ndarray) -> dict:
    y = d["gt_tachy"].to_numpy(int); s = d["tachy_score"].to_numpy(float)
    rr = d["pred_rr_bpm"].to_numpy(float); gt = d["gt_rr_bpm"].to_numpy(float)
    rule = (rr >= d["threshold_bpm"].to_numpy(float)).astype(int)
    Y, Sc = y[idx], s[idx]
    draws = {"auroc": S.auroc_rows(Y, Sc), "rr_mae": np.abs(rr - gt)[idx].mean(1),
             "brier": ((Sc - Y) ** 2).mean(1)}
    with np.errstate(invalid="ignore", divide="ignore"):
        R = rule[idx]
        draws["rate_rule_sens"] = (R * Y).sum(1) / Y.sum(1)
        draws["rate_rule_spec"] = ((1 - R) * (1 - Y)).sum(1) / (1 - Y).sum(1)
    draws["auprc"] = np.array([S.auprc(y[r], s[r]) for r in idx])
    draws["ece"] = np.array([S.ece(y[r], s[r])[0] for r in idx])
    cal = np.array([S.calibration_intercept_slope(y[r], s[r]) for r in idx])
    draws["cal_intercept"], draws["cal_slope"] = cal[:, 0], cal[:, 1]
    out = {}
    for k, v in draws.items():
        lo, hi, nd = S.percentile_ci(v)
        out[f"{k}_ci_low"], out[f"{k}_ci_high"], out[f"{k}_n_dropped"] = lo, hi, nd
    return out


def group_frames(d: pd.DataFrame):
    yield "pooled", d
    for b in C.BANDS:
        yield b, d[d["age_band"] == b]


def metrics_table(systems: dict, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled, banded = [], []
    for name, d in systems.items():
        d = d.sort_values("subject_id").reset_index(drop=True)
        idx_all = S.boot_indices(len(d), n_boot)
        rec = {"system": name, "age_band": "pooled", **point_metrics(d), **boot_cis(d, idx_all)}
        pooled.append(rec)
        for b in C.BANDS:
            db = d[d["age_band"] == b].reset_index(drop=True)
            idx_b = S.boot_indices(len(db), n_boot)
            banded.append({"system": name, "age_band": b, **point_metrics(db), **boot_cis(db, idx_b)})
    return pd.DataFrame(pooled), pd.DataFrame(banded)


def mcnemar_binary(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n10 + n01 == 0 else float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)
    return n10, n01, p


def paired_auroc_rows(family, label, A, B, n_boot):
    """DeLong p + paired bootstrap CI of AUROC(A)-AUROC(B), pooled and per band."""
    rows = []
    A = A.sort_values("subject_id").reset_index(drop=True); B = B.sort_values("subject_id").reset_index(drop=True)
    if (A["subject_id"].to_numpy() != B["subject_id"].to_numpy()).any():
        C.stop(f"{label}: paired systems have different subjects")
    for band, idxsel in [("pooled", np.arange(len(A)))] + [(b, np.flatnonzero(A["age_band"].to_numpy() == b)) for b in C.BANDS]:
        a, b = A.iloc[idxsel], B.iloc[idxsel]
        y = a["gt_tachy"].to_numpy(int)
        au_a, au_b, p = S.delong_test(y, a["tachy_score"].to_numpy(float), b["tachy_score"].to_numpy(float))
        idx = S.boot_indices(len(a), n_boot)
        d = S.auroc_rows(y[idx], a["tachy_score"].to_numpy(float)[idx]) - S.auroc_rows(y[idx], b["tachy_score"].to_numpy(float)[idx])
        lo, hi, nd = S.percentile_ci(d)
        mae_a = float((a["pred_rr_bpm"] - a["gt_rr_bpm"]).abs().mean()); mae_b = float((b["pred_rr_bpm"] - b["gt_rr_bpm"]).abs().mean())
        rows.append({"family": family, "comparison": label, "age_band": band, "n": len(a), "n_positive": int(y.sum()),
                     "metric": "auroc", "value_a": au_a, "value_b": au_b, "delta": au_a - au_b, "ci_low": lo,
                     "ci_high": hi, "n_boot_dropped": nd, "test": "paired DeLong", "p_value": p,
                     "mae_a": mae_a, "mae_b": mae_b})
    return rows


def paired_rule_rows(family, label, A, B):
    rows = []
    A = A.sort_values("subject_id").reset_index(drop=True); B = B.sort_values("subject_id").reset_index(drop=True)
    for band, sel in [("pooled", np.ones(len(A), bool))] + [(b, A["age_band"].to_numpy() == b) for b in C.BANDS]:
        a, b = A[sel], B[sel]
        y = a["gt_tachy"].to_numpy(int)
        ra = (a["pred_rr_bpm"] >= a["threshold_bpm"]).to_numpy(int); rb = (b["pred_rr_bpm"] >= b["threshold_bpm"]).to_numpy(int)
        n10, n01, p = S.mcnemar_exact(y, ra, rb)
        rows.append({"family": family, "comparison": label, "age_band": band, "n": int(sel.sum()), "n_positive": int(y.sum()),
                     "metric": "WHO rate-rule decision correctness", "value_a": float((ra == y).mean()),
                     "value_b": float((rb == y).mean()), "delta": float((ra == y).mean() - (rb == y).mean()),
                     "discordant_a_right": n10, "discordant_b_right": n01, "test": "exact McNemar", "p_value": p})
    return rows


def add_bh(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy(); df["q_value"] = np.nan
    for fam, g in df.groupby("family"):
        df.loc[g.index, "q_value"] = S.bh(g["p_value"].to_numpy(float))
    return df


def manifest(**kw):
    MANIFEST_ROWS.append(kw)


# --------------------------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------------------------- #
def stage_outer(a, cohort, outer):
    out = Path(a.out); mr, pr = Path(a.models_root), Path(a.prism_root)
    prim = load_outer_role("primary", mr, cohort, outer)
    rep = load_outer_role("repeat", mr, cohort, outer, seeds=[0])
    m85 = load_outer_role("matched85", mr, cohort, outer)
    prism = load_prism(pr, cohort, outer)
    E = ensemble(prim, SEEDS, "primary"); E85 = ensemble(m85, SEEDS, "matched85")
    pd_dir = out / "predictions"
    for sub, df in (("primary_seeds", prim), ("primary_ensemble", E), ("matched85", m85), ("prism_clean", prism)):
        C.write_new_csv(pd_dir / sub / f"{sub}.csv", df)
    C.write_new_csv(pd_dir / "matched85" / "matched85_ensemble.csv", E85)

    systems = {"RespSalience_clean_6seed_ensemble": E, "RespSalience_matched85_6seed_ensemble": E85,
               "PRISM_clean_seed42": prism}
    pooled, banded = metrics_table(systems, a.n_boot)
    C.write_new_csv(out / "primary_metrics.csv", pooled)
    C.write_new_csv(out / "age_band_metrics.csv", banded)
    for tab, frame in (("primary_metrics.csv", pooled), ("age_band_metrics.csv", banded)):
        for r in frame.itertuples():
            for metric in ("auroc", "rr_mae", "auprc", "rate_rule_sens", "rate_rule_spec", "brier", "ece"):
                manifest(claim_id=f"{r.system}|{r.age_band}|{metric}", analysis="outer test, 332 children",
                         method="subject bootstrap 10000 percentile CI", run_name=r.system, cohort="Pediatric-RR-332",
                         n=r.n, n_positive=r.n_positive, age_band=r.age_band,
                         seed_or_ensemble="6-seed ensemble" if "ensemble" in r.system else "single seed 42",
                         metric=metric, value=getattr(r, metric), ci_low=getattr(r, f"{metric}_ci_low", np.nan),
                         ci_high=getattr(r, f"{metric}_ci_high", np.nan), p_value=np.nan, q_value=np.nan,
                         prediction_file=f"predictions/...{r.system}", source_table=tab)

    # seed metrics, like-for-like vs PRISM, reproducibility
    seed_rows = []
    for s in SEEDS:
        d = prim[prim["model_seed"] == s]
        for band, g in group_frames(d):
            pm = point_metrics(g)
            seed_rows.append({"role": "primary", "seed": s, "age_band": band, "auroc": pm["auroc"], "rr_mae": pm["rr_mae"],
                              "auprc": pm["auprc"], "rate_rule_sens": pm["rate_rule_sens"], "rate_rule_spec": pm["rate_rule_spec"]})
        dd = d.sort_values("subject_id"); pp = prism.sort_values("subject_id")
        au_s, au_p, p = S.delong_test(dd["gt_tachy"].to_numpy(int), dd["tachy_score"].to_numpy(float), pp["tachy_score"].to_numpy(float))
        seed_rows.append({"role": "primary_vs_PRISM_seed42", "seed": s, "age_band": "pooled", "auroc": au_s,
                          "prism_auroc": au_p, "delta_auroc": au_s - au_p, "delong_p": p})
    for s in SEEDS:
        for band, g in group_frames(m85[m85["model_seed"] == s]):
            pm = point_metrics(g)
            seed_rows.append({"role": "matched85", "seed": s, "age_band": band, "auroc": pm["auroc"], "rr_mae": pm["rr_mae"],
                              "auprc": pm["auprc"], "rate_rule_sens": pm["rate_rule_sens"], "rate_rule_spec": pm["rate_rule_spec"]})
    sm = pd.DataFrame(seed_rows)
    summ = []
    for (role, band), g in sm[sm["role"].isin(["primary", "matched85"])].groupby(["role", "age_band"]):
        for metric in ("auroc", "rr_mae"):
            v = g[metric].to_numpy(float)
            summ.append({"role": role, "seed": "mean+-sd (6 seeds)", "age_band": band, f"{metric}_mean": v.mean(),
                         f"{metric}_sd": v.std(ddof=1), f"{metric}_min": v.min(), f"{metric}_max": v.max()})
    C.write_new_csv(out / "seed_metrics.csv", pd.concat([sm, pd.DataFrame(summ)], ignore_index=True))

    p0 = prim[prim["model_seed"] == 0].sort_values("subject_id").reset_index(drop=True)
    r0 = rep.sort_values("subject_id").reset_index(drop=True)
    dpr = np.abs(p0["pred_rr_bpm"].to_numpy() - r0["pred_rr_bpm"].to_numpy()); dts = np.abs(p0["tachy_score"].to_numpy() - r0["tachy_score"].to_numpy())
    C.write_new_csv(out / "reproducibility_check.csv", pd.DataFrame([{
        "comparison": "primary seed0 vs independent repeat seed0 (5 folds)", "n": len(p0),
        "bitwise_identical": bool((dpr == 0).all() and (dts == 0).all()),
        "max_abs_diff_pred_rr": float(dpr.max()), "max_abs_diff_tachy_score": float(dts.max()),
        "within_1e-7": bool(dpr.max() <= 1e-7 and dts.max() <= 1e-7)}]))

    # matched85: actual counts per fold
    cnt = m85.groupby("fold")["n_train"].first().reset_index().rename(columns={"n_train": "matched85_n_train"})
    cnt["primary_n_train"] = prim.groupby("fold")["n_train"].first().to_numpy()
    cnt["prism_optimisation_n"] = [len(outer[k]["train"]) for k in range(C.N_FOLDS)]
    cnt["prism_validation_n"] = [len(outer[k]["val"]) for k in range(C.N_FOLDS)]
    C.write_new_csv(out / "matched85_metrics.csv",
                    pd.concat([cnt, pooled[pooled.system.str.contains("matched85")], banded[banded.system.str.contains("matched85")]], ignore_index=True))

    # paired tests: F1 (Report A), F2 (Report B), F3 (rate rule)
    rows = paired_auroc_rows("F1_system_A", "RespSalience clean ensemble vs PRISM clean", E, prism, a.n_boot)
    rows += paired_auroc_rows("F2_matched_B", "matched85 ensemble vs PRISM clean", E85, prism, a.n_boot)
    rows += paired_auroc_rows("F2_matched_B", "matched85 ensemble vs RespSalience clean ensemble", E85, E, a.n_boot)
    rows += paired_rule_rows("F3_rate_rule", "RespSalience clean ensemble vs PRISM clean (WHO rate rule)", E, prism)
    pt = add_bh(pd.DataFrame(rows))
    C.write_new_csv(out / "paired_tests_outer.csv", pt)
    for r in pt.itertuples():
        manifest(claim_id=f"{r.family}|{r.comparison}|{r.age_band}", analysis="paired comparison", method=r.test,
                 run_name=r.comparison, cohort="Pediatric-RR-332", n=r.n, n_positive=r.n_positive, age_band=r.age_band,
                 seed_or_ensemble="ensemble vs single-seed PRISM" if "PRISM" in r.comparison else "ensemble vs ensemble",
                 metric=r.metric, value=r.delta, ci_low=getattr(r, "ci_low", np.nan), ci_high=getattr(r, "ci_high", np.nan),
                 p_value=r.p_value, q_value=r.q_value, prediction_file="predictions/", source_table="paired_tests_outer.csv")

    # calibration bins, site/sex, above-grid
    cb = []
    for name, d in systems.items():
        _, bins = S.ece(d["gt_tachy"].to_numpy(int), d["tachy_score"].to_numpy(float))
        for b in bins:
            cb.append({"system": name, **b})
    C.write_new_csv(out / "calibration_bins.csv", pd.DataFrame(cb))
    ss = []
    for name, d in systems.items():
        for col in ("site", "sex"):
            for v, g in d.groupby(col):
                g = g.reset_index(drop=True); y = g["gt_tachy"].to_numpy(int); s = g["tachy_score"].to_numpy(float)
                idx = S.boot_indices(len(g), a.n_boot)
                lo, hi, nd = S.percentile_ci(S.auroc_rows(y[idx], s[idx]))
                ss.append({"system": name, "subgroup": col, "level": v, "n": len(g), "n_positive": int(y.sum()),
                           "auroc": S.auroc(y, s), "ci_low": lo, "ci_high": hi, "n_boot_dropped": nd,
                           "rr_mae": float((g["pred_rr_bpm"] - g["gt_rr_bpm"]).abs().mean()),
                           "note": "descriptive subgroup audit; not site-held-out generalisation"})
    C.write_new_csv(out / "site_sex_metrics.csv", pd.DataFrame(ss))
    ag = []
    for name, d in systems.items():
        for r in d[d["gt_rr_bpm"] > 90].itertuples():
            ag.append({"system": name, "subject_id": r.subject_id, "gt_rr_bpm": r.gt_rr_bpm, "pred_rr_bpm": r.pred_rr_bpm,
                       "abs_error": abs(r.pred_rr_bpm - r.gt_rr_bpm), "note": "reference rate above the 6-90 grid"})
    C.write_new_csv(out / "above_grid_cases.csv", pd.DataFrame(ag))
    print(pooled[["system", "n", "n_positive", "auroc", "auroc_ci_low", "auroc_ci_high", "rr_mae"]].to_string(index=False))


def nested_for(E_outer: pd.DataFrame, oofE: pd.DataFrame, label: str):
    """Fit per-fold/per-band rules on inner-OOF ensemble scores; apply to the outer ensemble."""
    thr_rows, applied = [], []
    for k in range(C.N_FOLDS):
        cal = oofE[oofE["outer_fold"] == k]; test = E_outer[E_outer["fold"] == k].copy()
        pooled_cut = S.op_cutoff(cal["tachy_score"], cal["gt_tachy"])
        test["op_positive"] = 0; test["triage_salience"] = 1; test["triage_rate"] = 1
        test["interval_lo"] = np.nan; test["interval_hi"] = np.nan
        for b in C.BANDS:
            cb = cal[cal["age_band"] == b]; npos = int(cb["gt_tachy"].sum())
            fallback = int(npos < 5)
            cut = pooled_cut if fallback else S.op_cutoff(cb["tachy_score"], cb["gt_tachy"])
            tri = S.fit_triage(cb["tachy_score"], cb["gt_tachy"])
            q = S.conformal_quantile((cb["pred_rr_bpm"] - cb["gt_rr_bpm"]).abs(), 0.20)
            m = test["age_band"] == b
            test.loc[m, "op_positive"] = (test.loc[m, "tachy_score"] >= cut).astype(int)
            test.loc[m, "triage_salience"] = S.apply_triage(test.loc[m, "tachy_score"], tri["t_clear"], tri["t_alert"])
            lo = test.loc[m, "pred_rr_bpm"] - q; hi = test.loc[m, "pred_rr_bpm"] + q
            test.loc[m, "interval_lo"], test.loc[m, "interval_hi"] = lo, hi
            thrv = test.loc[m, "threshold_bpm"]
            test.loc[m, "triage_rate"] = np.where(hi < thrv, 0, np.where(lo >= thrv, 2, 1))
            thr_rows.append({"ensemble": label, "outer_fold": k, "age_band": b, "calibration_n": len(cb),
                             "calibration_positives": npos, "op_cutoff": cut, "op_fallback_pooled": fallback,
                             "pooled_cutoff": pooled_cut, **tri, "interval_q_bpm": q, "alpha": 0.20})
        applied.append(test)
    return pd.DataFrame(thr_rows), pd.concat(applied, ignore_index=True)


def stage_nested(a, cohort, outer):
    out = Path(a.out); mr = Path(a.models_root)
    inner = C.load_inner_folds()
    prim = load_outer_role("primary", mr, cohort, outer)
    oof = load_inner_oof(mr, cohort, outer, inner)
    C.write_new_csv(out / "predictions" / "inner_oof" / "inner_oof_seeds.csv", oof)
    all_thr, all_op, all_tri, all_cov, tests = [], [], [], [], []
    for label, seeds in {"full_6seed": SEEDS, **HALVES}.items():
        E = ensemble(prim, seeds, f"primary {label}"); oofE = inner_ensemble(oof, seeds)
        C.write_new_csv(out / "predictions" / "inner_oof" / f"inner_oof_ensemble_{label}.csv", oofE)
        thr, T = nested_for(E, oofE, label)
        all_thr.append(thr)
        C.write_new_csv(out / "predictions" / "primary_ensemble" / f"nested_decisions_{label}.csv", T)
        for band, g in group_frames(T):
            y = g["gt_tachy"].to_numpy(int)
            rule = (g["pred_rr_bpm"] >= g["threshold_bpm"]).to_numpy(int); op = g["op_positive"].to_numpy(int)
            cr, co = S.confusion(y, rule), S.confusion(y, op)
            rec = (op == 1) & (rule == 0) & (y == 1); lost = (op == 0) & (rule == 1) & (y == 1)
            n10, n01, p = S.mcnemar_exact(y, op, rule)
            gi = g.reset_index(drop=True); idx = S.boot_indices(len(gi), a.n_boot)
            Y = y[idx]
            with np.errstate(invalid="ignore", divide="ignore"):
                sens_op = (op[idx] * Y).sum(1) / Y.sum(1); spec_op = ((1 - op[idx]) * (1 - Y)).sum(1) / (1 - Y).sum(1)
            sl, sh, _ = S.percentile_ci(sens_op); pl, ph, _ = S.percentile_ci(spec_op)
            all_op.append({"ensemble": label, "age_band": band, "n": len(g), "n_positive": int(y.sum()),
                           **{f"who_rule_{k}": v for k, v in cr.items()}, **{f"nested_op_{k}": v for k, v in co.items()},
                           "nested_op_sens_ci_low": sl, "nested_op_sens_ci_high": sh,
                           "nested_op_spec_ci_low": pl, "nested_op_spec_ci_high": ph,
                           "recovered_positives": int(rec.sum()), "lost_positives": int(lost.sum()),
                           "mcnemar_op_right": n10, "mcnemar_rule_right": n01, "mcnemar_p": p})
            if label == "full_6seed":
                tests.append({"family": "F4_operating_point", "comparison": "nested score cut-off vs WHO rate rule",
                              "age_band": band, "n": len(g), "n_positive": int(y.sum()), "metric": "decision correctness",
                              "test": "exact McNemar", "p_value": p, "discordant_a_right": n10, "discordant_b_right": n01})
            for tri_col, tri_name in (("triage_salience", "salience score triage"), ("triage_rate", "rate-interval triage")):
                t = g[tri_col].to_numpy(int)
                all_tri.append({"ensemble": label, "policy": tri_name, "age_band": band, "n": len(g), "n_positive": int(y.sum()),
                                "cleared": int((t == 0).sum()), "referred": int((t == 1).sum()), "alerted": int((t == 2).sum()),
                                "onward_burden": float((t > 0).mean()), "tachypneic_cleared": int(((t == 0) & (y == 1)).sum()),
                                "false_alerts": int(((t == 2) & (y == 0)).sum()),
                                "cleared_tachypnea_rate": float(y[t == 0].mean()) if (t == 0).any() else np.nan,
                                "alert_false_rate": float(1 - y[t == 2].mean()) if (t == 2).any() else np.nan})
            if label == "full_6seed":
                ts, tr = g["triage_salience"].to_numpy(int), g["triage_rate"].to_numpy(int)
                for metric, va, vb, sub in (("onward burden (refer or alert)", ts > 0, tr > 0, np.ones(len(g), bool)),
                                            ("tachypneic child cleared", ts == 0, tr == 0, y == 1)):
                    n10, n01, p = mcnemar_binary(va[sub], vb[sub])
                    tests.append({"family": "F5_triage", "comparison": "salience triage vs rate-interval triage",
                                  "age_band": band, "n": int(sub.sum()), "n_positive": int(y[sub].sum()), "metric": metric,
                                  "test": "exact McNemar", "p_value": p, "discordant_a_right": n10, "discordant_b_right": n01})
            cov = (g["gt_rr_bpm"] >= g["interval_lo"]) & (g["gt_rr_bpm"] <= g["interval_hi"])
            all_cov.append({"ensemble": label, "age_band": band, "n": len(g), "alpha": 0.20, "empirical_coverage": float(cov.mean()),
                            "mean_width_bpm": float((g["interval_hi"] - g["interval_lo"]).replace(np.inf, np.nan).mean()),
                            "n_infinite": int(np.isinf(g["interval_hi"]).sum()),
                            "method": "nested OOF residual interval, empirical coverage (no finite-sample guarantee)"})
        # neonatal mandatory-referral policy simulation (clinical burden reported separately)
        T2 = T.copy(); T2.loc[T2["age_band"] == "<2mo", "triage_salience"] = 1
        y = T2["gt_tachy"].to_numpy(int); t = T2["triage_salience"].to_numpy(int)
        all_tri.append({"ensemble": label, "policy": "salience triage + mandatory referral of all <2mo", "age_band": "pooled",
                        "n": len(T2), "n_positive": int(y.sum()), "cleared": int((t == 0).sum()), "referred": int((t == 1).sum()),
                        "alerted": int((t == 2).sum()), "onward_burden": float((t > 0).mean()),
                        "tachypneic_cleared": int(((t == 0) & (y == 1)).sum()), "false_alerts": int(((t == 2) & (y == 0)).sum())})
    for r in pd.DataFrame(all_op).itertuples():
        for metric in ("nested_op_sens", "nested_op_spec", "who_rule_sens", "who_rule_spec"):
            manifest(claim_id=f"nested|{r.ensemble}|{r.age_band}|{metric}", analysis="nested operating point (inner-OOF fitted)",
                     method="per-fold/per-band cut-off, sens>=0.70 on inner OOF", run_name="primary ensemble",
                     cohort="Pediatric-RR-332", n=r.n, n_positive=r.n_positive, age_band=r.age_band, seed_or_ensemble=r.ensemble,
                     metric=metric, value=getattr(r, metric),
                     ci_low=getattr(r, f"{metric}_ci_low", np.nan), ci_high=getattr(r, f"{metric}_ci_high", np.nan),
                     p_value=r.mcnemar_p if metric == "nested_op_sens" else np.nan, q_value=np.nan,
                     prediction_file=f"predictions/primary_ensemble/nested_decisions_{r.ensemble}.csv",
                     source_table="operating_point_metrics.csv")
    for r in pd.DataFrame(all_tri).itertuples():
        for metric in ("onward_burden", "tachypneic_cleared", "alerted", "referred"):
            manifest(claim_id=f"triage|{r.ensemble}|{r.policy}|{r.age_band}|{metric}", analysis="nested triage (empirical budgets)",
                     method="delta=0.05 / gamma=0.30 on inner OOF" if "salience" in r.policy else "nested OOF residual interval",
                     run_name=r.policy, cohort="Pediatric-RR-332", n=r.n, n_positive=r.n_positive, age_band=r.age_band,
                     seed_or_ensemble=r.ensemble, metric=metric, value=getattr(r, metric), ci_low=np.nan, ci_high=np.nan,
                     p_value=np.nan, q_value=np.nan, prediction_file="predictions/primary_ensemble/", source_table="triage_metrics.csv")
    for r in pd.DataFrame(all_cov).itertuples():
        manifest(claim_id=f"interval|{r.ensemble}|{r.age_band}", analysis="empirical interval coverage", method=r.method,
                 run_name="primary ensemble", cohort="Pediatric-RR-332", n=r.n, n_positive=np.nan, age_band=r.age_band,
                 seed_or_ensemble=r.ensemble, metric="empirical_coverage", value=r.empirical_coverage, ci_low=np.nan,
                 ci_high=np.nan, p_value=np.nan, q_value=np.nan, prediction_file="predictions/primary_ensemble/",
                 source_table="empirical_interval_coverage.csv")
    C.write_new_csv(out / "selected_thresholds.csv", pd.concat(all_thr, ignore_index=True))
    C.write_new_csv(out / "operating_point_metrics.csv", pd.DataFrame(all_op))
    C.write_new_csv(out / "triage_metrics.csv", pd.DataFrame(all_tri))
    C.write_new_csv(out / "empirical_interval_coverage.csv", pd.DataFrame(all_cov))
    C.write_new_csv(out / "paired_tests_nested.csv", add_bh(pd.DataFrame(tests)))
    print(pd.DataFrame(all_op)[["ensemble", "age_band", "who_rule_sens", "nested_op_sens", "nested_op_spec", "mcnemar_p"]].to_string(index=False))


def stage_spectral(a, cohort, outer):
    import acquisition_limit_probe as AL                      # frozen detection rule (imported, not copied)
    out = Path(a.out)
    E = pd.read_csv(Path(a.out) / "predictions" / "primary_ensemble" / "primary_ensemble.csv", dtype={"subject_id": str})
    E = E.set_index("subject_id")
    fast = cohort[cohort["gt_rr_bpm"] >= 60]
    rows = []
    for r in fast.itertuples():
        k = int(r.outer_fold)
        f = Path(a.signal_root) / f"fold{k}" / C.signal_name(r.subject_id, r.video_id)
        z = np.load(f, allow_pickle=False)
        if str(z["rv2_extractor_id"]) != f"outer{k}":
            C.stop(f"{r.subject_id}: spectral test must use its own outer-test-fold extractor signal")
        m = AL.analyse_signal(np.asarray(z["flow"], float), float(r.gt_rr_bpm), 0.15, 1.80, 0.10, 3.0, 3)
        if not m:
            C.stop(f"{r.subject_id}: spectrum could not be computed")
        thr = float(r.threshold_bpm)
        rows.append({"subject_id": r.subject_id, "age_band": r.age_band, "gt_rr_bpm": r.gt_rr_bpm, "threshold_bpm": thr,
                     "gt_tachy": r.gt_tachy, "extractor": f"outer{k}", "signal_path": str(f.relative_to(C.ROOT)) if str(f).startswith(str(C.ROOT)) else str(f),
                     "detectable_peak_at_true_rate": m["any_peak_at_true"], "rank_true_peak": m["rank_true"],
                     "argmax_bpm": m["argmax_bpm"], "argmax_hit": m["argmax_hit"], "snr_true": m["snr_true"],
                     "snr_argmax": m["snr_argmax"], "true_rate_outside_band": int(not (0.15 <= r.gt_rr_bpm / 60 <= 1.80)),
                     "fft_detects": int(m["argmax_bpm"] >= thr), "regression_detects": int(E.at[r.subject_id, "pred_rr_bpm"] >= thr),
                     "ensemble_pred_rr_bpm": float(E.at[r.subject_id, "pred_rr_bpm"])})
    sp = pd.DataFrame(rows)
    tests = []
    for label, sub in (("all RR>=60", sp), ("<2mo RR>=60", sp[sp["age_band"] == "<2mo"])):
        n10, n01, p = mcnemar_binary(sub["fft_detects"].astype(bool), sub["regression_detects"].astype(bool))
        tests.append({"family": "F6_spectral", "comparison": "FFT argmax rule vs regression (ensemble pred_rr) rule",
                      "age_band": label, "n": len(sub), "fft_detected": int(sub["fft_detects"].sum()),
                      "regression_detected": int(sub["regression_detects"].sum()), "discordant_fft_only": n10,
                      "discordant_regression_only": n01, "test": "exact McNemar", "p_value": p,
                      "n_detectable_peak": int(sub["detectable_peak_at_true_rate"].sum()),
                      "median_snr_true": float(sub["snr_true"].median())})
    for t in tests:
        manifest(claim_id=f"spectral|{t['age_band']}", analysis="spectral-peak test on clean fold-specific flow",
                 method="acquisition_limit_probe rule; exact McNemar FFT vs regression", run_name="primary ensemble",
                 cohort="RR>=60 subset", n=t["n"], n_positive=t["n"], age_band=t["age_band"], seed_or_ensemble="6-seed ensemble",
                 metric="n_detectable_peak", value=t["n_detectable_peak"], ci_low=np.nan, ci_high=np.nan,
                 p_value=t["p_value"], q_value=np.nan, prediction_file="spectral_peak_cleanflow.csv",
                 source_table="paired_tests_spectral.csv")
    C.write_new_csv(out / "spectral_peak_cleanflow.csv", sp)
    C.write_new_csv(out / "paired_tests_spectral.csv", add_bh(pd.DataFrame(tests)))
    print(pd.DataFrame(tests).to_string(index=False))


def stage_matched298(a, cohort, outer):
    out = Path(a.out)
    E = pd.read_csv(out / "predictions" / "primary_ensemble" / "primary_ensemble.csv", dtype={"subject_id": str})
    P = pd.read_csv(out / "predictions" / "prism_clean" / "prism_clean.csv", dtype={"subject_id": str})
    coh = cohort.set_index("subject_id")
    base = {"EfficientPhys": "pedrr_kfold_efficientphys", "TS-CAN": "pedrr_kfold_tscan", "VIRENet": "pedrr_kfold_virenet",
            "DeepPhys(100ep)": "pedrr_kfold_deepphys_100ep", "PhysFormer": "pedrr_kfold_physformer"}
    B = {}
    for name, tag in base.items():
        fs = sorted((C.ROOT / "outputs" / "paper_runs" / tag).glob("fold*/test_eval/*predictions*.csv"))
        if len(fs) != 5:
            C.stop(f"matched298: {tag} does not have 5 fold prediction files")
        d = pd.concat([pd.read_csv(f, dtype={"subject_id": str}) for f in fs], ignore_index=True)
        if d["subject_id"].duplicated().any():
            C.stop(f"matched298: duplicate subjects in {tag}")
        d = d[["subject_id", "tachy_prob", "pred_rr_bpm"]].rename(columns={"tachy_prob": "tachy_score"})
        B[name] = d
    matched = sorted(set.intersection(*[set(d["subject_id"]) for d in B.values()]))
    finite = [s for s in matched if all(np.isfinite(B[n].set_index("subject_id").at[s, "tachy_score"]) for n in B)]
    rows = []
    for sysname, S_ in (("RespSalience_clean_6seed_ensemble", E), ("PRISM_clean_seed42", P)):
        a_ = S_.set_index("subject_id").loc[finite]
        for bname, d in B.items():
            b_ = d.set_index("subject_id").loc[finite]
            y = coh.loc[finite, "gt_tachy"].to_numpy(int)
            au_a, au_b, p = S.delong_test(y, a_["tachy_score"].to_numpy(float), b_["tachy_score"].to_numpy(float))
            rows.append({"system": sysname, "baseline": bname, "n": len(finite), "n_positive": int(y.sum()),
                         "auroc_system": au_a, "auroc_baseline": au_b, "delta": au_a - au_b, "delong_p": p,
                         "mae_system": float((a_["pred_rr_bpm"] - coh.loc[finite, "gt_rr_bpm"]).abs().mean()),
                         "mae_baseline": float((b_["pred_rr_bpm"] - coh.loc[finite, "gt_rr_bpm"]).abs().mean()),
                         "note": f"secondary; matched intersection of published-extractor runs (n_intersection={len(matched)}, finite={len(finite)}); never mixed with n=332"})
    for r in rows:
        manifest(claim_id=f"matched298|{r['system']}|{r['baseline']}", analysis="secondary matched benchmark (published extractors)",
                 method="paired DeLong", run_name=r["system"], cohort=f"matched n={r['n']}", n=r["n"], n_positive=r["n_positive"],
                 age_band="pooled", seed_or_ensemble="ensemble" if "ensemble" in r["system"] else "single seed 42",
                 metric="delta_auroc_vs_" + r["baseline"], value=r["delta"], ci_low=np.nan, ci_high=np.nan,
                 p_value=r["delong_p"], q_value=np.nan, prediction_file="predictions/", source_table="matched298_metrics.csv")
    C.write_new_csv(out / "matched298_metrics.csv", pd.DataFrame(rows))
    print(pd.DataFrame(rows)[["system", "baseline", "n", "auroc_system", "auroc_baseline", "delong_p"]].to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["outer", "nested", "spectral", "matched298"])
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    ap.add_argument("--prism-root", default=str(C.OUT / "prism_clean"))
    ap.add_argument("--signal-root", default=str(C.OUTER_SIG_ROOT))
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    if a.n_boot != S.N_BOOT and Path(a.out).resolve() == C.OUT.resolve():
        C.stop("the frozen protocol requires 10000 bootstrap replicates for real outputs")
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    {"outer": stage_outer, "nested": stage_nested, "spectral": stage_spectral, "matched298": stage_matched298}[a.stage](a, cohort, outer)
    if MANIFEST_ROWS:
        gi = C.git_info()["commit"]
        mf = pd.DataFrame(MANIFEST_ROWS); mf["script_commit"] = gi; mf["figure_or_table_target"] = ""
        C.write_new_csv(Path(a.out) / f"results_manifest_{a.stage}.csv", mf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
