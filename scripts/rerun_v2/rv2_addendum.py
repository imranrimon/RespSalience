"""Addendum A1 analyses (scripts/rerun_v2/analysis_protocol_addendum_A1.yaml).

Pre-registered and committed 2026-11-21 BEFORE any clean rerun prediction existed. SECONDARY / EXPLORATORY:
every p-value is BH-adjusted within its own A1_* family, and nothing here replaces a frozen F1-F6 result.
Reads predictions and signals only; never trains; writes to <out>/addendum_A1/ with the never-overwrite writer.
The frozen loaders, ensemble rule, paired DeLong/bootstrap helper and BH come from rv2_analyze (imported).

    python scripts/rerun_v2/rv2_addendum.py outer    # A1.1 read-out, A1.5 ladder, A1.4 borderline, A1.2 failure
                                                     # table (WHO-rule decisions), A1.3 two-level bootstrap
    python scripts/rerun_v2/rv2_addendum.py prism6   # A1.6 six-seed PRISM (+ its two-level bootstrap)
    python scripts/rerun_v2/rv2_addendum.py nested   # A1.2 / A1.4 at the nested operating point
                                                     # (after rv2_analyze.py nested and this script's outer stage)
    ... --out --models-root --prism-root --prism-seeds-root --signal-root --n-boot   (legacy stand-ins only)
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C    # noqa: E402
import rv2_stats as S     # noqa: E402
import rv2_analyze as A   # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A1.yaml"
SEEDS = A.SEEDS
PRISM_SEEDS = [42, 43, 44, 45, 46, 47]
BORDER_W = 2.0                      # primary exclusion half-width (bpm)
BORDER_WIDTHS = (1.0, 2.0, 3.0)     # 1 and 3 descriptive
CAUSES = ("off_grid", "extractor_miss", "borderline_reference", "readout_miss")
MANIFEST: list = []


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def adir(a) -> Path:
    return Path(a.out) / "addendum_A1"


def record_protocol(a) -> str:
    """Keep a copy of the committed addendum beside its outputs; refuse if a different version was used before."""
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A1.yaml differs from the copy used for earlier addendum outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def as_margin(df: pd.DataFrame) -> pd.DataFrame:
    """Same rows, tachy_score replaced by the rate margin pred_rr_bpm - threshold_bpm (lets the frozen AUROC
    helpers score a rate estimate; within an age band the margin ranks exactly like pred_rr_bpm)."""
    d = df.copy()
    d["tachy_score"] = d["pred_rr_bpm"].to_numpy(float) - d["threshold_bpm"].to_numpy(float)
    return d


def load_reghead(models_root: Path, cohort, outer) -> pd.DataFrame:
    rows = []
    for s in SEEDS:
        parts = []
        for k in range(C.N_FOLDS):
            f = Path(models_root) / "reghead" / f"outer{k}" / f"seed{s}" / "predictions.csv"
            if not f.is_file():
                C.stop(f"missing predictions {f}")
            d = pd.read_csv(f, dtype={"subject_id": str})
            C.assert_same_ids(outer[k]["test"], d["subject_id"].tolist(), f"reghead seed{s} outer{k}")
            parts.append(d)
        ds = pd.concat(parts, ignore_index=True)
        C.assert_same_ids(cohort["subject_id"], ds["subject_id"].tolist(), f"reghead seed{s}: 332 unique test subjects")
        if ds["tachy_score"].notna().any():
            C.stop(f"reghead seed{s}: tachy_score must be empty for the regression control")
        ds = as_margin(ds)                                   # the regression model is scored by its rate margin
        A._check_against_cohort(ds, cohort, f"reghead seed{s}")
        ds["model_seed"] = s
        rows.append(ds)
    return pd.concat(rows, ignore_index=True)


def load_prism_seeds(a, cohort, outer) -> pd.DataFrame:
    parts = []
    for s in PRISM_SEEDS:
        root = Path(a.prism_root) if s == 42 else Path(a.prism_seeds_root) / f"seed{s}"
        d = A.load_prism(root, cohort, outer)
        if "model_seed" in d and not (d["model_seed"].astype(int) == s).all():
            C.stop(f"PRISM predictions under {root} are not all seed {s}")
        d["model_seed"] = s
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def seed_matrix(df: pd.DataFrame, seeds, col: str, subjects) -> np.ndarray:
    piv = df[df["model_seed"].isin(seeds)].pivot(index="model_seed", columns="subject_id", values=col)
    piv = piv.reindex(index=seeds, columns=subjects)
    if piv.isna().to_numpy().any():
        C.stop(f"seed matrix {col}: missing (seed, subject) cells")
    return piv.to_numpy(float)


def two_level(y: np.ndarray, MA: np.ndarray, MB: np.ndarray, same_system: bool, n_boot: int, chunk: int = 500):
    """A1.3: percentile CI of AUROC(ens_A) - AUROC(ens_B), resampling training seeds, then subjects.
    Fresh default_rng(20261120); draws in the pre-registered order: seeds of A, seeds of B (only for a different
    multi-seed system; the same system shares A's draw), then subjects."""
    rng = np.random.default_rng(S.BOOT_SEED)
    nA, n = MA.shape; nB = MB.shape[0]
    sa = rng.integers(0, nA, size=(n_boot, nA)) if nA > 1 else np.zeros((n_boot, 1), int)
    if same_system:
        if MA.shape != MB.shape:
            C.stop("two-level: same-system scores must share their seeds")
        sb = sa
    else:
        sb = rng.integers(0, nB, size=(n_boot, nB)) if nB > 1 else np.zeros((n_boot, 1), int)
    si = rng.integers(0, n, size=(n_boot, n))
    d = np.empty(n_boot)
    for lo in range(0, n_boot, chunk):
        hi = min(n_boot, lo + chunk)
        rows = np.arange(hi - lo)[:, None]
        EA, EB = MA[sa[lo:hi]].mean(1), MB[sb[lo:hi]].mean(1)
        Y = y[si[lo:hi]]
        d[lo:hi] = S.auroc_rows(Y, EA[rows, si[lo:hi]]) - S.auroc_rows(Y, EB[rows, si[lo:hi]])
    return S.percentile_ci(d)


def auroc_ci(d: pd.DataFrame, n_boot: int):
    y = d["gt_tachy"].to_numpy(int); s = d["tachy_score"].to_numpy(float)
    idx = S.boot_indices(len(d), n_boot)
    lo, hi, nd = S.percentile_ci(S.auroc_rows(y[idx], s[idx]))
    return S.auroc(y, s), lo, hi, nd


def rule_metrics(d: pd.DataFrame, col: str | None, n_boot: int) -> dict:
    """Sensitivity/specificity (with subject-bootstrap CIs) of a binary decision: WHO rate rule when col is None."""
    y = d["gt_tachy"].to_numpy(int)
    dec = ((d["pred_rr_bpm"] >= d["threshold_bpm"]).to_numpy(int) if col is None else d[col].to_numpy(int))
    cm = S.confusion(y, dec)
    idx = S.boot_indices(len(d), n_boot); Y, D = y[idx], dec[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        sl, sh, _ = S.percentile_ci((D * Y).sum(1) / Y.sum(1))
        pl, ph, _ = S.percentile_ci(((1 - D) * (1 - Y)).sum(1) / (1 - Y).sum(1))
    return {**cm, "sens_ci_low": sl, "sens_ci_high": sh, "spec_ci_low": pl, "spec_ci_high": ph}


def bands(d: pd.DataFrame):
    return A.group_frames(d.reset_index(drop=True))


def manifest_tests(df: pd.DataFrame, source: str) -> None:
    for r in df.itertuples():
        MANIFEST.append({"claim_id": f"{r.family}|{r.comparison}|{r.age_band}", "analysis": "addendum A1 (exploratory)",
                         "method": r.test, "run_name": r.comparison, "cohort": "Pediatric-RR-332", "n": r.n,
                         "n_positive": r.n_positive, "age_band": r.age_band, "metric": r.metric, "value": r.delta,
                         "ci_low": getattr(r, "ci_low", np.nan), "ci_high": getattr(r, "ci_high", np.nan),
                         "p_value": r.p_value, "q_value": r.q_value, "source_table": source})


def load_E(a, cohort, outer):
    prim = A.load_outer_role("primary", Path(a.models_root), cohort, outer)
    prim["rate_margin"] = prim["pred_rr_bpm"] - prim["threshold_bpm"]
    return prim, A.ensemble(prim, SEEDS, "primary")


# --------------------------------------------------------------------------------------------- #
# A1.2 failure table
# --------------------------------------------------------------------------------------------- #
def failure_flags(a, cohort) -> pd.DataFrame:
    import acquisition_limit_probe as AL                      # frozen spectral rule (imported, not copied)
    rows = []
    for r in cohort[cohort["gt_tachy"] == 1].itertuples():
        k = int(r.outer_fold)
        f = Path(a.signal_root) / f"fold{k}" / C.signal_name(r.subject_id, r.video_id)
        if not f.is_file():
            C.stop(f"{r.subject_id}: signal missing for the failure table ({f})")
        z = np.load(f, allow_pickle=False)
        if str(z["rv2_extractor_id"]) != f"outer{k}":
            C.stop(f"{r.subject_id}: failure flags must use its own outer-test-fold extractor signal")
        gt, thr = float(r.gt_rr_bpm), float(r.threshold_bpm)
        m = AL.analyse_signal(np.asarray(z["flow"], float), gt, 0.15, 1.80, 0.10, 3.0, 3)
        if not m:
            C.stop(f"{r.subject_id}: spectrum could not be computed")
        outside = int(not (0.15 <= gt / 60.0 <= 1.80))
        rows.append({"subject_id": r.subject_id, "age_band": r.age_band, "outer_fold": k, "gt_rr_bpm": gt,
                     "threshold_bpm": thr, "off_grid": int(gt > 90),
                     "detectable_peak_at_true_rate": int(m["any_peak_at_true"]), "true_rate_outside_band": outside,
                     "extractor_miss": int((not m["any_peak_at_true"]) or bool(outside)),
                     "extractor_weak": int(bool(m["any_peak_at_true"]) and not m["in_top_k"]),
                     "rank_true_peak": m["rank_true"], "argmax_hit": int(m["argmax_hit"]), "snr_true": m["snr_true"],
                     "borderline_reference": int(abs(gt - thr) <= BORDER_W)})
    fl = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    if len(fl) != int(cohort["gt_tachy"].sum()):
        C.stop("failure flags: not every tachypneic child was assessed")
    return fl


def cause_of(r, strict: bool = False) -> str:
    """Pre-registered precedence. strict=True also charges a weak true-rate peak (not among the 3 strongest
    in-band peaks) to the extractor -- the sensitivity variant of the primary (any-peak) rule."""
    if r.off_grid:
        return "off_grid"
    if r.extractor_miss or (strict and r.extractor_weak):
        return "extractor_miss"
    if r.borderline_reference:
        return "borderline_reference"
    return "readout_miss"


def failure_tables(rule: str, decision: pd.Series, flags: pd.DataFrame):
    """decision: subject_id -> 1 (flagged tachypneic) / 0, for every tachypneic child."""
    F = flags.set_index("subject_id")
    dec = decision.reindex(F.index)
    if dec.isna().any():
        C.stop(f"failure table {rule}: decision missing for some tachypneic children")
    F = F.assign(decision=dec.astype(int).to_numpy())
    F["coverable"] = ((F["off_grid"] == 0) & (F["extractor_miss"] == 0) & (F["borderline_reference"] == 0)).astype(int)
    F["coverable_strict"] = ((F["coverable"] == 1) & (F["extractor_weak"] == 0)).astype(int)
    F["cause"] = [cause_of(r) if r.decision == 0 else "" for r in F.itertuples()]
    F["cause_strict"] = [cause_of(r, strict=True) if r.decision == 0 else "" for r in F.itertuples()]

    def rate(g, col):
        n_cov = int(g[col].sum()); ro = int(((g["decision"] == 0) & (g[col] == 1)).sum())
        if not n_cov:
            return n_cov, ro, np.nan, np.nan, np.nan
        ci = binomtest(ro, n_cov).proportion_ci(method="exact")
        return n_cov, ro, ro / n_cov, float(ci.low), float(ci.high)

    summ = []
    for band, g in [("pooled", F)] + [(b, F[F["age_band"] == b]) for b in C.BANDS]:
        miss = g[g["decision"] == 0]
        n_cov, ro, rr_, lo, hi = rate(g, "coverable")
        n_cs, ros, rrs, los, his = rate(g, "coverable_strict")
        summ.append({"rule": rule, "age_band": band, "n_tachypneic": len(g), "n_missed": len(miss),
                     **{f"missed_{c}": int((miss["cause"] == c).sum()) for c in CAUSES},
                     "n_coverable": n_cov, "readout_misses_among_coverable": ro, "readout_miss_rate": rr_,
                     "readout_miss_rate_ci_low": lo, "readout_miss_rate_ci_high": hi,
                     **{f"strict_missed_{c}": int((miss["cause_strict"] == c).sum()) for c in CAUSES},
                     "strict_n_coverable": n_cs, "strict_readout_misses_among_coverable": ros,
                     "strict_readout_miss_rate": rrs, "strict_readout_miss_rate_ci_low": los,
                     "strict_readout_miss_rate_ci_high": his,
                     "missed_with_extractor_weak": int(miss["extractor_weak"].sum()),
                     "median_snr_true_missed": float(miss["snr_true"].median()) if len(miss) else np.nan,
                     "median_snr_true_detected": float(g.loc[g["decision"] == 1, "snr_true"].median())
                     if (g["decision"] == 1).any() else np.nan})
    miss = F[F["decision"] == 0]
    flag_cols = ["off_grid", "extractor_miss", "borderline_reference", "extractor_weak"]
    xt = (miss.groupby(flag_cols).size().rename("n_missed").reset_index() if len(miss)
          else pd.DataFrame(columns=flag_cols + ["n_missed"]))
    xt.insert(0, "rule", rule)
    kids = miss.reset_index()[["subject_id", "age_band", "gt_rr_bpm", "threshold_bpm", "cause", "cause_strict", "off_grid",
                               "extractor_miss", "borderline_reference", "extractor_weak", "rank_true_peak", "snr_true"]]
    kids.insert(0, "rule", rule)
    return pd.DataFrame(summ), xt, kids


# --------------------------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------------------------- #
def stage_outer(a, cohort, outer):
    out = adir(a)
    prim, E = load_E(a, cohort, outer)
    P = A.load_prism(Path(a.prism_root), cohort, outer)
    reg = load_reghead(Path(a.models_root), cohort, outer)
    R = A.ensemble(reg, SEEDS, "reghead")                  # tachy_score column = mean rate margin = margin of mean rate
    C.write_new_csv(out / "predictions" / "reghead_seeds.csv", reg)
    C.write_new_csv(out / "predictions" / "reghead_ensemble.csv", R)
    R0, R1, R2 = R, as_margin(E), E
    subjects = E["subject_id"].tolist(); y = E["gt_tachy"].to_numpy(int)

    # A1.1 read-out isolation + A1.5 ladder tests
    rows = A.paired_auroc_rows("A1_readout", "R2 E tachy score vs R1 E rate margin (same weights)", R2, R1, a.n_boot)
    rows += A.paired_auroc_rows("A1_ladder", "R1 E rate margin vs R0 regression-head rate margin", R1, R0, a.n_boot)
    rows += A.paired_auroc_rows("A1_ladder", "R2 E tachy score vs R0 regression-head rate margin", R2, R0, a.n_boot)

    # A1.4 borderline: the one pre-registered test (pooled E vs P42 excluding |RR - threshold| <= 2 bpm)
    keep = (E["gt_rr_bpm"] - E["threshold_bpm"]).abs().to_numpy() > BORDER_W
    keep_ids = set(E.loc[keep, "subject_id"])
    br = A.paired_auroc_rows("A1_borderline", f"E vs P42 excluding |RR - threshold| <= {BORDER_W:g} bpm",
                             E[E["subject_id"].isin(keep_ids)], P[P["subject_id"].isin(keep_ids)], a.n_boot)
    rows += [r for r in br if r["age_band"] == "pooled"]
    pt = A.add_bh(pd.DataFrame(rows))
    C.write_new_csv(out / "paired_tests_addendum_outer.csv", pt)
    manifest_tests(pt, "addendum_A1/paired_tests_addendum_outer.csv")

    # per-seed read-out and ladder (seed spread of every trained system)
    ps = []
    for s in SEEDS:
        ds = prim[prim["model_seed"] == s].sort_values("subject_id"); dr = reg[reg["model_seed"] == s].sort_values("subject_id")
        for band, g in A.group_frames(ds.reset_index(drop=True)):
            gr = dr[dr["subject_id"].isin(g["subject_id"])]
            yy = g["gt_tachy"].to_numpy(int)
            ps.append({"seed": s, "age_band": band, "n": len(g),
                       "auroc_E_tachy_score": S.auroc(yy, g["tachy_score"]),
                       "auroc_E_rate_margin": S.auroc(yy, g["rate_margin"]),
                       "auroc_reghead_rate_margin": S.auroc(gr["gt_tachy"].to_numpy(int), gr["tachy_score"]),
                       "rr_mae_E": float((g["pred_rr_bpm"] - g["gt_rr_bpm"]).abs().mean()),
                       "rr_mae_reghead": float((gr["pred_rr_bpm"] - gr["gt_rr_bpm"]).abs().mean())})
    ps = pd.DataFrame(ps)
    ps["readout_delta"] = ps["auroc_E_tachy_score"] - ps["auroc_E_rate_margin"]
    summ = []
    for band, g in ps.groupby("age_band"):
        rec = {"seed": "mean+-sd (6 seeds)", "age_band": band}
        for col in ("auroc_E_tachy_score", "auroc_E_rate_margin", "auroc_reghead_rate_margin", "readout_delta",
                    "rr_mae_E", "rr_mae_reghead"):
            v = g[col].to_numpy(float)
            rec.update({f"{col}_mean": v.mean(), f"{col}_sd": v.std(ddof=1), f"{col}_min": v.min(), f"{col}_max": v.max()})
        summ.append(rec)
    C.write_new_csv(out / "per_seed_readout_and_ladder.csv", pd.concat([ps, pd.DataFrame(summ)], ignore_index=True))

    # ladder rungs (descriptive)
    lr = []
    for rung, label, d in (("R0", "regression head, rate margin", R0), ("R1", "RespSalience, rate margin (distribution mean)", R1),
                           ("R2", "RespSalience, tachy score (mass above threshold)", R2)):
        for band, g in bands(d):
            au, lo, hi, nd = auroc_ci(g.reset_index(drop=True), a.n_boot)
            rm = rule_metrics(g.reset_index(drop=True), None, a.n_boot)
            lr.append({"rung": rung, "system": label, "age_band": band, "n": len(g), "n_positive": int(g["gt_tachy"].sum()),
                       "auroc": au, "auroc_ci_low": lo, "auroc_ci_high": hi, "auroc_n_dropped": nd,
                       "rr_mae": float((g["pred_rr_bpm"] - g["gt_rr_bpm"]).abs().mean()),
                       **{f"who_rule_{k}": v for k, v in rm.items()},
                       "note": "R2 shares R1's pred_rr, so its WHO-rule decisions equal R1's" if rung == "R2" else ""})
    C.write_new_csv(out / "ladder_rungs.csv", pd.DataFrame(lr))

    # A1.3 two-level bootstrap (seeds, then subjects)
    MS_t = seed_matrix(prim, SEEDS, "tachy_score", subjects); MS_m = seed_matrix(prim, SEEDS, "rate_margin", subjects)
    MR_m = seed_matrix(reg, SEEDS, "tachy_score", subjects)
    MP = P.set_index("subject_id").loc[subjects, "tachy_score"].to_numpy(float)[None, :]
    one = {(r["comparison"], r["age_band"]): r for r in rows}
    f1 = A.paired_auroc_rows("F1_system_A", "RespSalience clean ensemble vs PRISM clean", E, P, a.n_boot)
    one[("F1", "pooled")] = [r for r in f1 if r["age_band"] == "pooled"][0]
    tl = []
    for key, label, MA, MB, same in (
            (("F1", "pooled"), "F1: E vs P42 (frozen Report A comparison)", MS_t, MP, False),
            (("R2 E tachy score vs R1 E rate margin (same weights)", "pooled"), "A1.1: E tachy score vs E rate margin", MS_t, MS_m, True),
            (("R1 E rate margin vs R0 regression-head rate margin", "pooled"), "A1.5: R1 vs R0", MS_m, MR_m, False),
            (("R2 E tachy score vs R0 regression-head rate margin", "pooled"), "A1.5: R2 vs R0", MS_t, MR_m, False)):
        lo, hi, nd = two_level(y, MA, MB, same, a.n_boot)
        r1 = one[key]
        tl.append({"comparison": label, "age_band": "pooled", "delta_auroc": r1["delta"],
                   "one_level_ci_low": r1["ci_low"], "one_level_ci_high": r1["ci_high"],
                   "two_level_ci_low": lo, "two_level_ci_high": hi, "two_level_n_dropped": nd,
                   "seeds_a": MA.shape[0], "seeds_b": MB.shape[0], "shared_seed_draw": same, "n_boot": a.n_boot})
    tl = pd.DataFrame(tl)
    C.write_new_csv(out / "two_level_bootstrap_outer.csv", tl)
    for r in tl.itertuples():
        MANIFEST.append({"claim_id": f"A1.3|{r.comparison}", "analysis": "addendum A1 (exploratory)",
                         "method": "two-level bootstrap (seeds then subjects)", "run_name": r.comparison,
                         "cohort": "Pediatric-RR-332", "n": len(E), "n_positive": int(y.sum()), "age_band": "pooled",
                         "metric": "delta_auroc", "value": r.delta_auroc, "ci_low": r.two_level_ci_low,
                         "ci_high": r.two_level_ci_high, "p_value": np.nan, "q_value": np.nan,
                         "source_table": "addendum_A1/two_level_bootstrap_outer.csv"})

    # A1.4 borderline sensitivity (descriptive table at 1 / 2 / 3 bpm)
    bt = []
    for w in BORDER_WIDTHS:
        kk = set(E.loc[(E["gt_rr_bpm"] - E["threshold_bpm"]).abs().to_numpy() > w, "subject_id"])
        for name, d, kind in (("E (RespSalience 6-seed ensemble)", E, "tachy score"), ("P42 (PRISM seed 42)", P, "tachy score"),
                              ("R (regression head 6-seed ensemble)", R0, "rate margin")):
            g = d[d["subject_id"].isin(kk)].sort_values("subject_id").reset_index(drop=True)
            au, lo, hi, nd = auroc_ci(g, a.n_boot)
            rm = rule_metrics(g, None, a.n_boot)
            bt.append({"exclusion_half_width_bpm": w, "primary_width": w == BORDER_W, "system": name, "score": kind,
                       "n_excluded": len(E) - len(kk), "n": len(g), "n_positive": int(g["gt_tachy"].sum()),
                       "auroc": au, "auroc_ci_low": lo, "auroc_ci_high": hi,
                       "auprc": S.auprc(g["gt_tachy"], g["tachy_score"]),
                       **{f"who_rule_{k}": v for k, v in rm.items()}})
    C.write_new_csv(out / "borderline_sensitivity.csv", pd.DataFrame(bt))

    # A1.2 failure table for the WHO-rule decisions (nested operating point: nested stage)
    flags = failure_flags(a, cohort)
    C.write_new_csv(out / "failure_flags_tachypneic.csv", flags)
    S_all, X_all, K_all = [], [], []
    for rule, d in (("E WHO rate rule", E), ("R WHO rate rule", R0), ("P42 WHO rate rule", P)):
        dec = pd.Series((d["pred_rr_bpm"] >= d["threshold_bpm"]).astype(int).to_numpy(), index=d["subject_id"])
        s_, x_, k_ = failure_tables(rule, dec, flags)
        S_all.append(s_); X_all.append(x_); K_all.append(k_)
    C.write_new_csv(out / "failure_table_summary_outer.csv", pd.concat(S_all, ignore_index=True))
    C.write_new_csv(out / "failure_table_crosstab_outer.csv", pd.concat(X_all, ignore_index=True))
    C.write_new_csv(out / "failure_table_children_outer.csv", pd.concat(K_all, ignore_index=True))
    print(pt[["family", "comparison", "age_band", "value_a", "value_b", "delta", "ci_low", "ci_high", "p_value", "q_value"]]
          .to_string(index=False))
    print(tl.to_string(index=False))


def stage_prism6(a, cohort, outer):
    out = adir(a)
    prim, E = load_E(a, cohort, outer)
    Pall = load_prism_seeds(a, cohort, outer)
    P6 = A.ensemble(Pall, PRISM_SEEDS, "PRISM 6-seed")
    C.write_new_csv(out / "predictions" / "prism_seeds.csv", Pall)
    C.write_new_csv(out / "predictions" / "prism6_ensemble.csv", P6)
    pooled, banded = A.metrics_table({"PRISM_clean_6seed_ensemble": P6}, a.n_boot)
    C.write_new_csv(out / "prism6_metrics.csv", pd.concat([pooled, banded], ignore_index=True))
    sm = []
    for s in PRISM_SEEDS:
        ds = Pall[Pall["model_seed"] == s].sort_values("subject_id").reset_index(drop=True)
        for band, g in A.group_frames(ds):
            pm = A.point_metrics(g)
            sm.append({"seed": s, "age_band": band, "auroc": pm["auroc"], "rr_mae": pm["rr_mae"], "auprc": pm["auprc"],
                       "rate_rule_sens": pm["rate_rule_sens"], "rate_rule_spec": pm["rate_rule_spec"]})
    sm = pd.DataFrame(sm); summ = []
    for band, g in sm.groupby("age_band"):
        rec = {"seed": "mean+-sd (6 seeds)", "age_band": band}
        for col in ("auroc", "rr_mae"):
            v = g[col].to_numpy(float)
            rec.update({f"{col}_mean": v.mean(), f"{col}_sd": v.std(ddof=1), f"{col}_min": v.min(), f"{col}_max": v.max()})
        summ.append(rec)
    C.write_new_csv(out / "prism6_seed_metrics.csv", pd.concat([sm, pd.DataFrame(summ)], ignore_index=True))
    vs = []
    for s in PRISM_SEEDS:
        pp = Pall[Pall["model_seed"] == s].sort_values("subject_id")
        au_e, au_p, p = S.delong_test(E["gt_tachy"].to_numpy(int), E["tachy_score"].to_numpy(float), pp["tachy_score"].to_numpy(float))
        vs.append({"comparison": f"E vs PRISM seed {s}", "auroc_E": au_e, "auroc_prism": au_p, "delta": au_e - au_p,
                   "delong_p": p, "note": "descriptive (no family); seed 42 = frozen F1"})
    C.write_new_csv(out / "prism6_vs_single_seeds.csv", pd.DataFrame(vs))
    pt = A.add_bh(pd.DataFrame(A.paired_auroc_rows("A1_prism6", "E vs PRISM 6-seed ensemble", E, P6, a.n_boot)))
    C.write_new_csv(out / "paired_tests_addendum_prism6.csv", pt)
    manifest_tests(pt, "addendum_A1/paired_tests_addendum_prism6.csv")
    subjects = E["subject_id"].tolist(); y = E["gt_tachy"].to_numpy(int)
    lo, hi, nd = two_level(y, seed_matrix(prim, SEEDS, "tachy_score", subjects),
                           seed_matrix(Pall, PRISM_SEEDS, "tachy_score", subjects), False, a.n_boot)
    r1 = pt[pt["age_band"] == "pooled"].iloc[0]
    tl = pd.DataFrame([{"comparison": "A1.6: E vs PRISM 6-seed ensemble", "age_band": "pooled", "delta_auroc": r1["delta"],
                        "one_level_ci_low": r1["ci_low"], "one_level_ci_high": r1["ci_high"], "two_level_ci_low": lo,
                        "two_level_ci_high": hi, "two_level_n_dropped": nd, "seeds_a": 6, "seeds_b": 6,
                        "shared_seed_draw": False, "n_boot": a.n_boot}])
    C.write_new_csv(out / "two_level_bootstrap_prism6.csv", tl)
    MANIFEST.append({"claim_id": "A1.3|A1.6: E vs PRISM 6-seed ensemble", "analysis": "addendum A1 (exploratory)",
                     "method": "two-level bootstrap (seeds then subjects)", "run_name": "E vs PRISM-6", "cohort": "Pediatric-RR-332",
                     "n": len(E), "n_positive": int(y.sum()), "age_band": "pooled", "metric": "delta_auroc",
                     "value": r1["delta"], "ci_low": lo, "ci_high": hi, "p_value": np.nan, "q_value": np.nan,
                     "source_table": "addendum_A1/two_level_bootstrap_prism6.csv"})
    print(pt[["family", "comparison", "age_band", "value_a", "value_b", "delta", "ci_low", "ci_high", "p_value", "q_value"]]
          .to_string(index=False))
    print(tl.to_string(index=False))


def stage_nested(a, cohort, outer):
    out = adir(a)
    f = Path(a.out) / "predictions" / "primary_ensemble" / "nested_decisions_full_6seed.csv"
    if not f.is_file():
        C.stop(f"{f} missing: run rv2_analyze.py nested first")
    T = pd.read_csv(f, dtype={"subject_id": str}).sort_values("subject_id").reset_index(drop=True)
    C.assert_same_ids(cohort["subject_id"], T["subject_id"].tolist(), "nested decisions: 332")
    A._check_against_cohort(T, cohort, "nested decisions")
    ff = out / "failure_flags_tachypneic.csv"
    if not ff.is_file():
        C.stop(f"{ff} missing: run this script's outer stage first")
    flags = pd.read_csv(ff, dtype={"subject_id": str})
    s_, x_, k_ = failure_tables("E nested operating point", pd.Series(T["op_positive"].to_numpy(int), index=T["subject_id"]), flags)
    C.write_new_csv(out / "failure_table_summary_nested.csv", s_)
    C.write_new_csv(out / "failure_table_crosstab_nested.csv", x_)
    C.write_new_csv(out / "failure_table_children_nested.csv", k_)
    bt, r3 = [], []
    for w in BORDER_WIDTHS:
        g = T[(T["gt_rr_bpm"] - T["threshold_bpm"]).abs() > w].reset_index(drop=True)
        for dname, col in (("nested operating point", "op_positive"), ("WHO rate rule", None)):
            bt.append({"exclusion_half_width_bpm": w, "primary_width": w == BORDER_W, "decision": dname,
                       "n_excluded": len(T) - len(g), "n": len(g), "n_positive": int(g["gt_tachy"].sum()),
                       **rule_metrics(g, col, a.n_boot)})
    for band, g in bands(T):
        r3.append({"rung": "R3", "system": "RespSalience, nested per-band cut-off on tachy score", "age_band": band,
                   "n": len(g), "n_positive": int(g["gt_tachy"].sum()),
                   **{f"nested_op_{k}": v for k, v in rule_metrics(g.reset_index(drop=True), "op_positive", a.n_boot).items()},
                   "note": "R3 vs WHO rule is the frozen F4 test (paired_tests_nested.csv); not retested here"})
    C.write_new_csv(out / "borderline_sensitivity_nested.csv", pd.DataFrame(bt))
    C.write_new_csv(out / "ladder_rung3_nested.csv", pd.DataFrame(r3))
    print(s_.to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["outer", "prism6", "nested"])
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    ap.add_argument("--prism-root", default=str(C.OUT / "prism_clean"))
    ap.add_argument("--prism-seeds-root", default=str(C.OUT / "prism_clean_seeds"))
    ap.add_argument("--signal-root", default=str(C.OUTER_SIG_ROOT))
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    if a.n_boot != S.N_BOOT and Path(a.out).resolve() == C.OUT.resolve():
        C.stop("the protocol requires 10000 bootstrap replicates for real outputs")
    sha = record_protocol(a)
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    {"outer": stage_outer, "prism6": stage_prism6, "nested": stage_nested}[a.stage](a, cohort, outer)
    if MANIFEST:
        mf = pd.DataFrame(MANIFEST)
        mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
        C.write_new_csv(adir(a) / f"results_manifest_addendum_{a.stage}.csv", mf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
