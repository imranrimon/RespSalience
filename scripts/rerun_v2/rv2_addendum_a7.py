"""Addendum A7 selection and evaluation (scripts/rerun_v2/analysis_protocol_addendum_A7.yaml).

    python scripts/rerun_v2/rv2_addendum_a7.py select     # after the 960 inner fits (S29) and the frozen nested stage
    python scripts/rerun_v2/rv2_addendum_a7.py evaluate   # after the selected configuration's outer fits (S31)
    ... --out <dir> --models-root <dir> --signal-root <dir> --flat-signals --n-boot N   (legacy stand-ins only)
Writes to <out>/addendum_A7/ with the never-overwrite writer.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402
import rv2_stats as S           # noqa: E402
import rv2_addendum_a2 as A2    # noqa: E402
import rv2_addendum_a6 as A6    # noqa: E402
from compare_clinical_models import delong_test, mcnemar_exact  # noqa: E402  (frozen arithmetic)

ADDENDUM = HERE / "analysis_protocol_addendum_A7.yaml"
CONFIGS = tuple(f"{i:03b}" for i in range(8))
READOUTS = {"mean": "pred_rr_bpm", "median": "pred_rr_median_bpm", "peak": "pred_rr_peak_bpm"}
SEEDS = range(6)
TOL_AUC, TOL_BA = 0.005, 0.005
MANIFEST: list = []


def adir(a) -> Path:
    return Path(a.out) / "addendum_A7"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A7.yaml differs from the copy used for earlier addendum outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def balanced_accuracy(y, rate, thr) -> float:
    d = rate >= thr
    sens = (d & (y == 1)).sum() / max((y == 1).sum(), 1); spec = (~d & (y == 0)).sum() / max((y == 0).sum(), 1)
    return float((sens + spec) / 2)


def ensemble(frames):
    """Frozen ensemble rule: mean of per-seed rate read-outs and, separately, of per-seed tachy scores."""
    d = pd.concat(frames, ignore_index=True)
    cols = ["tachy_score"] + [c for c in READOUTS.values() if c in d.columns]
    g = d.groupby("subject_id")
    e = g[cols].mean()
    if (g.size() != len(frames)).any():
        C.stop("A7 ensemble: a child is missing from some seed")
    first = g[["gt_tachy", "gt_rr_bpm", "threshold_bpm", "age_band"]].first()
    return e.join(first).reset_index().sort_values("subject_id").reset_index(drop=True)


def inner_oof(models_root: Path, sub: str, k: int, outer, inner, cohort):
    """Six-seed inner out-of-fold ensemble over the outer-training children of fold k."""
    parts = []
    for j in range(4):
        scope = f"outer{k}_inner{j}"
        frames = []
        for s in SEEDS:
            f = models_root / sub / scope / f"seed{s}" / "predictions.csv"
            if not f.is_file():
                C.stop(f"A7: missing inner predictions {f}")
            frames.append(pd.read_csv(f, dtype={"subject_id": str}))
        parts.append(ensemble(frames))
    oof = pd.concat(parts, ignore_index=True)
    C.assert_same_ids(outer[k]["outer_train"], oof["subject_id"], f"A7 inner OOF fold {k}: each outer-training child once")
    return oof.sort_values("subject_id").reset_index(drop=True)


# --------------------------------------------------------------------------------------------- #
def stage_select(a, cohort):
    outer = C.load_outer_folds(cohort); inner = C.load_inner_folds()
    mr = Path(a.models_root)
    rows, oofs = [], {}
    for cfg in CONFIGS:
        per = []
        for k in range(5):
            o = inner_oof(mr, f"a7/cfg{cfg}", k, outer, inner, cohort)
            oofs[(cfg, k)] = o
            y = o["gt_tachy"].to_numpy(int); thr = o["threshold_bpm"].to_numpy(float)
            r = {"config": cfg, "outer_fold": k, "n": len(o), "n_positive": int(y.sum()),
                 "auroc": S.auroc(y, o["tachy_score"].to_numpy(float))}
            for ro, col in READOUTS.items():
                r[f"ba_{ro}"] = balanced_accuracy(y, o[col].to_numpy(float), thr)
                r[f"mae_{ro}"] = float((o[col] - o["gt_rr_bpm"]).abs().mean())
            per.append(r)
        rows += per
    per_fold = pd.DataFrame(rows)
    # self-check: configuration 000 = the frozen inner fits
    worst = 0.0
    for k in range(5):
        fz = inner_oof(mr, "inner", k, outer, inner, cohort)
        a0 = oofs[("000", k)]
        worst = max(worst, float((fz["tachy_score"] - a0["tachy_score"]).abs().max()),
                    float((fz["pred_rr_bpm"] - a0["pred_rr_bpm"]).abs().max()))
    if worst > 1e-3:
        C.stop(f"A7: configuration 000 differs from the frozen inner fits by {worst:.3g} (> 1e-3): implementation drift")
    summ = per_fold.groupby("config").mean(numeric_only=True).drop(columns=["outer_fold"]).reset_index()
    summ["n_components"] = summ["config"].str.count("1")
    base_auc = float(summ.loc[summ.config == "000", "auroc"].iloc[0])
    base_ba = float(summ.loc[summ.config == "000", "ba_mean"].iloc[0])
    summ["eligible"] = summ["auroc"] >= base_auc - TOL_AUC
    cand = []
    for r in summ[summ["eligible"]].itertuples():
        for ro_i, ro in enumerate(READOUTS):
            cand.append({"config": r.config, "read_out": ro, "ba": getattr(r, f"ba_{ro}"), "auroc": r.auroc,
                         "n_components": r.n_components, "ro_order": ro_i, "cfg_order": CONFIGS.index(r.config)})
    cd = pd.DataFrame(cand)
    best = cd["ba"].max()
    tied = cd[cd["ba"] >= best - TOL_BA].sort_values(["n_components", "ro_order", "cfg_order"])
    win = tied.iloc[0]
    improved = bool(win["ba"] >= base_ba + TOL_BA) and not (win["config"] == "000" and win["read_out"] == "mean")
    sel = {"selected_config": str(win["config"]) if improved else None,
           "selected_read_out": str(win["read_out"]) if improved else None,
           "winner_balanced_accuracy": float(win["ba"]), "winner_auroc": float(win["auroc"]),
           "base_balanced_accuracy_000_mean": base_ba, "base_auroc_000": base_auc,
           "rule": "eligible: inner AUROC >= base - 0.005; best WHO balanced accuracy over (config, read-out); ties within 0.005 -> "
                   "fewer components, mean < median < peak, config order; null unless the winner beats (000, mean) by >= 0.005",
           "config_000_max_abs_diff_vs_frozen_inner": worst, "selected_utc": C.now_utc()}
    C.write_new_csv(adir(a) / "selection_per_fold.csv", per_fold)
    C.write_new_csv(adir(a) / "selection_summary.csv", summ)
    C.write_new_json(adir(a) / "selection.json", sel)
    if improved:
        io = pd.concat([oofs[(sel["selected_config"], k)].assign(outer_fold=k) for k in range(5)], ignore_index=True)
        C.write_new_csv(adir(a) / "selected_inner_oof.csv", io)
    MANIFEST.append({"claim_id": "A7.select", "analysis": "addendum A7 inner-fold selection", "method": "mechanical rule (A7 yaml)",
                     "metric": "selected_config", "value": sel["selected_config"] or "none", "n": int(summ["n"].mean()),
                     "age_band": "pooled", "p_value": np.nan, "source_table": "addendum_A7/selection.json"})
    print(summ.to_string(index=False)); print(json.dumps(sel, indent=1))


# --------------------------------------------------------------------------------------------- #
def rocket_scores(a, cohort, outer):
    import framing_headswap as FH                       # frozen ROCKET-style transform (imported, not copied)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import rv2_train_salience as TS
    coh = cohort.set_index("subject_id")
    out = []
    for k in range(5):
        sd = Path(a.signal_root) if a.flat_signals else Path(a.signal_root) / f"fold{k}"

        def X_of(ids):
            if a.flat_signals:
                return np.stack([TS.RS.prep(np.asarray(np.load(sd / C.signal_name(s, coh.at[s, "video_id"]))["flow"], float))
                                 for s in ids]).astype(np.float32)
            return TS.load_signals(ids, sd, f"outer{k}", cohort)[0]
        tr, te = sorted(outer[k]["outer_train"]), sorted(outer[k]["test"])
        Ftr, Fte = FH.rocket(X_of(tr)), FH.rocket(X_of(te))
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.2))
        clf.fit(Ftr, coh.loc[tr, "gt_tachy"].to_numpy(int))
        out.append(pd.DataFrame({"subject_id": te, "rocket_score": clf.predict_proba(Fte)[:, 1]}))
    return pd.concat(out, ignore_index=True).sort_values("subject_id").reset_index(drop=True)


def nested_op(inner_oof_df: pd.DataFrame, outer_df: pd.DataFrame, outer) -> pd.DataFrame:
    """Frozen rule: per outer fold and band, largest cut-off with inner-OOF sensitivity >= 0.70 when the band has >= 5
    inner positives, else the pooled cut-off of that fold."""
    rows = []
    for k in range(5):
        io = inner_oof_df[inner_oof_df["outer_fold"] == k]
        pooled = S.op_cutoff(io["tachy_score"].to_numpy(float), io["gt_tachy"].to_numpy(int))
        te = outer_df[outer_df["subject_id"].isin(outer[k]["test"])]
        for band in C.BANDS:
            ib = io[io["age_band"] == band]
            fb = int(ib["gt_tachy"].sum()) < 5
            cut = pooled if fb else S.op_cutoff(ib["tachy_score"].to_numpy(float), ib["gt_tachy"].to_numpy(int))
            tb = te[te["age_band"] == band]
            for r in tb.itertuples():
                rows.append({"subject_id": r.subject_id, "outer_fold": k, "age_band": band, "cutoff": cut, "fallback": fb,
                             "decision": int(r.tachy_score >= cut), "gt_tachy": r.gt_tachy})
    return pd.DataFrame(rows)


def stage_evaluate(a, cohort):
    sel = json.loads((adir(a) / "selection.json").read_text(encoding="utf-8"))
    cfg, ro = sel["selected_config"], sel["selected_read_out"]
    if cfg is None:
        MANIFEST.append({"claim_id": "A7.evaluate", "analysis": "addendum A7", "method": "not run", "metric": "selected_config",
                         "value": "none: no improvement on the inner folds", "age_band": "pooled", "p_value": np.nan,
                         "source_table": "addendum_A7/selection.json"})
        print("A7: nothing selected; no tests"); return
    outer = C.load_outer_folds(cohort)
    mr = Path(a.models_root)
    frames = [pd.concat([pd.read_csv(mr / "a7_outer" / f"cfg{cfg}" / f"outer{k}" / f"seed{s}" / "predictions.csv",
                                     dtype={"subject_id": str}) for k in range(5)], ignore_index=True) for s in SEEDS]
    X = ensemble(frames)
    C.assert_same_ids(cohort["subject_id"], X["subject_id"], "A7 outer ensemble: 332 children")
    E = pd.read_csv(Path(a.out) / "predictions" / "primary_ensemble" / "primary_ensemble.csv",
                    dtype={"subject_id": str}).sort_values("subject_id").reset_index(drop=True)
    C.assert_same_ids(X["subject_id"], E["subject_id"], "A7: frozen ensemble children")
    y = X["gt_tachy"].to_numpy(int); thr = X["threshold_bpm"].to_numpy(float); gt = X["gt_rr_bpm"].to_numpy(float)
    rx = X[READOUTS[ro]].to_numpy(float); sx = X["tachy_score"].to_numpy(float)
    re_, se_ = E["pred_rr_bpm"].to_numpy(float), E["tachy_score"].to_numpy(float)
    n = len(y)
    tests = []
    b, c, p = mcnemar_exact(y, (rx >= thr).astype(int), (re_ >= thr).astype(int))
    tests.append({"test_id": "T1", "comparison": "extended vs frozen RespSalience: WHO-rule decision", "test": "exact McNemar", "n": n,
                  "value_a": float(((rx >= thr) == y).mean()), "value_b": float(((re_ >= thr) == y).mean()),
                  "discordant_a_right": b, "discordant_b_right": c, "p_value": p, "mde80": A2.mcnemar_mde(b + c, n)[0]})
    aa, ab, p = delong_test(y, sx, se_); _, v = A2.delong_var(y, sx, se_)
    tests.append({"test_id": "T2", "comparison": "extended vs frozen RespSalience: AUROC", "test": "paired DeLong", "n": n,
                  "value_a": aa, "value_b": ab, "p_value": p, "mde80": A2.Z_MDE * np.sqrt(v) if v > 0 else np.nan})
    ea, eb = np.abs(rx - gt), np.abs(re_ - gt)
    p = float(wilcoxon(ea, eb).pvalue) if np.any(ea != eb) else 1.0
    tests.append({"test_id": "T3", "comparison": "extended vs frozen RespSalience: absolute rate error", "test": "paired Wilcoxon",
                  "n": n, "value_a": float(ea.mean()), "value_b": float(eb.mean()), "p_value": p, "mde80": np.nan})
    B, matched, finite = A6.load_baselines()
    Xm = X.set_index("subject_id").loc[finite]
    ym, tm = Xm["gt_tachy"].to_numpy(int), Xm["threshold_bpm"].to_numpy(float)
    dx = (Xm[READOUTS[ro]].to_numpy(float) >= tm).astype(int)
    dd = (B["DeepPhys(100ep)"].loc[finite, "pred_rr_bpm"].to_numpy(float) >= tm).astype(int)
    b, c, p = mcnemar_exact(ym, dx, dd)
    tests.append({"test_id": "T4", "comparison": "extended vs DeepPhys(100ep): WHO-rule decision, matched set", "test": "exact McNemar",
                  "n": len(finite), "value_a": float((dx == ym).mean()), "value_b": float((dd == ym).mean()),
                  "discordant_a_right": b, "discordant_b_right": c, "p_value": p, "mde80": A2.mcnemar_mde(b + c, len(finite))[0]})
    rk = rocket_scores(a, cohort, outer)
    C.assert_same_ids(X["subject_id"], rk["subject_id"], "A7 ROCKET control: 332 children")
    aa, ab, p = delong_test(y, sx, rk["rocket_score"].to_numpy(float)); _, v = A2.delong_var(y, sx, rk["rocket_score"].to_numpy(float))
    tests.append({"test_id": "T5", "comparison": "extended vs ROCKET-style classifier on the same input: AUROC", "test": "paired DeLong",
                  "n": n, "value_a": aa, "value_b": ab, "p_value": p, "mde80": A2.Z_MDE * np.sqrt(v) if v > 0 else np.nan})
    tt = pd.DataFrame(tests); tt["family"] = "A7_extended"; tt["q_value"] = S.bh(tt["p_value"].to_numpy(float))
    tt["selected_config"] = cfg; tt["read_out"] = ro
    # descriptive
    idx = S.boot_indices(n, a.n_boot)
    desc = []
    for band in ("pooled",) + tuple(C.BANDS):
        m = np.ones(n, bool) if band == "pooled" else X["age_band"].to_numpy() == band
        for name, s_, r_ in (("extended", sx, rx), ("frozen", se_, re_), ("rocket", rk["rocket_score"].to_numpy(float), None)):
            yy = y[m]; d = {"system": name, "age_band": band, "n": int(m.sum()), "n_positive": int(yy.sum()), "auroc": S.auroc(yy, s_[m])}
            if band == "pooled":
                d["auroc_ci_low"], d["auroc_ci_high"], _ = S.percentile_ci(S.auroc_rows(y[idx], s_[idx]))
                d.update({"ece": S.ece(y, s_)[0] if isinstance(S.ece(y, s_), tuple) else S.ece(y, s_), "brier": S.brier(y, s_)})
            if r_ is not None:
                dd_ = r_[m] >= thr[m]
                d.update({"rr_mae": float(np.abs(r_[m] - gt[m]).mean()),
                          "who_sens": float((dd_ & (yy == 1)).sum() / max((yy == 1).sum(), 1)),
                          "who_spec": float((~dd_ & (yy == 0)).sum() / max((yy == 0).sum(), 1))})
            desc.append(d)
    io = pd.read_csv(adir(a) / "selected_inner_oof.csv", dtype={"subject_id": str})
    op = nested_op(io, X, outer)
    C.write_new_csv(adir(a) / "paired_tests_addendum_A7.csv", tt)
    C.write_new_csv(adir(a) / "extended_descriptive.csv", pd.DataFrame(desc))
    C.write_new_csv(adir(a) / "extended_nested_operating_point.csv", op)
    C.write_new_csv(adir(a) / "extended_ensemble_predictions.csv", X.assign(rocket_score=rk["rocket_score"].to_numpy(float)))
    for r in tt.itertuples():
        MANIFEST.append({"claim_id": f"A7.{r.test_id}", "analysis": "addendum A7 extended model", "method": f"{r.test}, BH within A7",
                         "metric": "a_minus_b", "value": r.value_a - r.value_b, "n": r.n, "age_band": "pooled",
                         "p_value": r.p_value, "q_value": r.q_value, "source_table": "addendum_A7/paired_tests_addendum_A7.csv"})
    print(tt[["test_id", "comparison", "value_a", "value_b", "p_value", "q_value", "mde80"]].to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "evaluate"])
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    ap.add_argument("--signal-root", default=str(C.OUTER_SIG_ROOT))
    ap.add_argument("--flat-signals", action="store_true", help="stand-ins only")
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.n_boot != S.N_BOOT or a.flat_signals or Path(a.models_root).resolve() != (C.OUT / "models").resolve()
                 or Path(a.signal_root).resolve() != C.OUTER_SIG_ROOT.resolve()):
        C.stop("real outputs refuse every override")
    sha = record_protocol(a)
    cohort = C.load_cohort()
    {"select": stage_select, "evaluate": stage_evaluate}[a.stage](a, cohort)
    if MANIFEST:
        mf = pd.DataFrame(MANIFEST); mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
        mf["figure_or_table_target"] = ""
        C.write_new_csv(adir(a) / f"results_manifest_addendum_A7_{a.stage}.csv", mf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
