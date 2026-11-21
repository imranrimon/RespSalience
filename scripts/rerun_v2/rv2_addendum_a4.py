"""Addendum A4 analysis: NCHSDB-pretrained vs from-scratch RespSalience (analysis_protocol_addendum_A4.yaml).

Pre-registered before any clean rerun prediction existed. SECONDARY / EXPLORATORY; A4_pretrain p-values are
BH-adjusted within their own family with MDE80 (addendum A2.1 method) beside each. Reads predictions only;
writes to <out>/addendum_A4/ with the never-overwrite writer.

    python scripts/rerun_v2/rv2_addendum_a4.py     # after rv2_train_pretrained.py and rv2_train_salience.py --role primary
    ... --out <dir> --models-root <dir> --pretrained-dir <dir> --n-boot N   (legacy stand-ins only)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402
import rv2_stats as S           # noqa: E402
import rv2_analyze as A         # noqa: E402
import rv2_addendum as A1       # noqa: E402
import rv2_addendum_a2 as A2    # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A4.yaml"
SEEDS = A.SEEDS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    ap.add_argument("--pretrained-dir", default=str(C.OUT / "addendum_A4" / "pretrained"))
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    root = Path(a.out)
    if a.n_boot != S.N_BOOT and root.resolve() == C.OUT.resolve():
        C.stop("real outputs require 10000 bootstrap replicates")
    out = root / "addendum_A4"; out.mkdir(parents=True, exist_ok=True)
    dst, sha = out / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists() and C.sha256_file(dst) != sha:
        C.stop("analysis_protocol_addendum_A4.yaml differs from the copy used for earlier A4 outputs")
    if not dst.exists():
        shutil.copyfile(ADDENDUM, dst)
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    mr = Path(a.models_root)
    prim = A.load_outer_role("primary", mr, cohort, outer)
    pre = A.load_outer_role("pretrained", mr, cohort, outer)
    E, EP = A.ensemble(prim, SEEDS, "primary"), A.ensemble(pre, SEEDS, "pretrained")
    C.write_new_csv(out / "predictions" / "pretrained_seeds.csv", pre)
    C.write_new_csv(out / "predictions" / "pretrained_ensemble.csv", EP)

    rows = A.paired_auroc_rows("A4_pretrain", "NCHSDB-pretrained ensemble vs from-scratch primary ensemble", EP, E, a.n_boot)
    for r in rows:
        sel = np.ones(len(E), bool) if r["age_band"] == "pooled" else E["age_band"].to_numpy() == r["age_band"]
        _, var = A2.delong_var(E.loc[sel, "gt_tachy"].to_numpy(int), EP.loc[sel, "tachy_score"].to_numpy(float),
                               E.loc[sel, "tachy_score"].to_numpy(float))
        r["mde80"] = A2.Z_MDE * np.sqrt(var) if var > 0 else np.nan
    pt = A.add_bh(pd.DataFrame(rows))
    C.write_new_csv(out / "paired_tests_addendum_A4.csv", pt)

    mae = []
    for band, g in A.group_frames(E):
        ids = g["subject_id"]; gp = EP[EP["subject_id"].isin(ids)].reset_index(drop=True); g = g.reset_index(drop=True)
        ea = (gp["pred_rr_bpm"] - gp["gt_rr_bpm"]).abs().to_numpy(); eb = (g["pred_rr_bpm"] - g["gt_rr_bpm"]).abs().to_numpy()
        idx = S.boot_indices(len(g), a.n_boot)
        lo, hi, _ = S.percentile_ci(ea[idx].mean(1) - eb[idx].mean(1))
        mae.append({"age_band": band, "n": len(g), "mae_pretrained": float(ea.mean()), "mae_scratch": float(eb.mean()),
                    "delta_mae": float(ea.mean() - eb.mean()), "ci_low": lo, "ci_high": hi,
                    "who_rule_sens_pretrained": A1.rule_metrics(gp, None, a.n_boot)["sens"],
                    "who_rule_sens_scratch": A1.rule_metrics(g, None, a.n_boot)["sens"]})
    C.write_new_csv(out / "pretrained_vs_scratch_mae.csv", pd.DataFrame(mae))

    ps = []
    for s in SEEDS:
        a_ = pre[pre["model_seed"] == s].sort_values("subject_id"); b_ = prim[prim["model_seed"] == s].sort_values("subject_id")
        y = a_["gt_tachy"].to_numpy(int)
        ps.append({"seed": s, "auroc_pretrained": S.auroc(y, a_["tachy_score"]), "auroc_scratch": S.auroc(y, b_["tachy_score"]),
                   "mae_pretrained": float((a_["pred_rr_bpm"] - a_["gt_rr_bpm"]).abs().mean()),
                   "mae_scratch": float((b_["pred_rr_bpm"] - b_["gt_rr_bpm"]).abs().mean())})
    ps = pd.DataFrame(ps); ps["delta_auroc"] = ps["auroc_pretrained"] - ps["auroc_scratch"]
    C.write_new_csv(out / "pretrained_seed_metrics.csv", ps)

    subjects = E["subject_id"].tolist()
    lo, hi, nd = A1.two_level(E["gt_tachy"].to_numpy(int), A1.seed_matrix(pre, SEEDS, "tachy_score", subjects),
                              A1.seed_matrix(prim, SEEDS, "tachy_score", subjects), False, a.n_boot)
    r0 = pt[pt["age_band"] == "pooled"].iloc[0]
    pdir = Path(a.pretrained_dir)
    diag = json.load(open(pdir / "DONE.json", encoding="utf-8")) if (pdir / "DONE.json").is_file() else {}
    C.write_new_json(out / "pretraining_summary.json", {
        "pooled_delta_auroc": float(r0["delta"]), "one_level_ci": [float(r0["ci_low"]), float(r0["ci_high"])],
        "two_level_ci": [lo, hi], "two_level_n_dropped": nd, "delong_p": float(r0["p_value"]), "mde80": float(r0["mde80"]),
        "per_seed_delta_auroc_mean": float(ps["delta_auroc"].mean()), "per_seed_delta_auroc_sd": float(ps["delta_auroc"].std(ddof=1)),
        "pretraining": {k: diag.get(k) for k in ("checkpoint_sha256", "n_train_windows", "n_monitor_windows", "final_monitor_mae_bpm")},
        "addendum_sha256": sha, "script_commit": C.git_info()["commit"], "n_boot": a.n_boot})
    mf = pd.DataFrame([{"claim_id": f"A4|{r.comparison}|{r.age_band}", "analysis": "addendum A4 (exploratory)", "method": r.test,
                        "n": r.n, "n_positive": r.n_positive, "age_band": r.age_band, "metric": "delta_auroc", "value": r.delta,
                        "ci_low": r.ci_low, "ci_high": r.ci_high, "p_value": r.p_value, "q_value": r.q_value, "mde80": r.mde80,
                        "source_table": "addendum_A4/paired_tests_addendum_A4.csv"} for r in pt.itertuples()])
    mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
    C.write_new_csv(out / "results_manifest_addendum_A4.csv", mf)
    print(pt[["age_band", "value_a", "value_b", "delta", "ci_low", "ci_high", "p_value", "q_value", "mde80"]].to_string(index=False))
    print(f"two-level CI pooled: [{lo:.3f}, {hi:.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
