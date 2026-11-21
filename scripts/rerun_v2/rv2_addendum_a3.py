"""Addendum A3 analysis: leave-one-site-out (scripts/rerun_v2/analysis_protocol_addendum_A3.yaml).

Pre-registered before any clean rerun prediction existed. SECONDARY / EXPLORATORY; the A3_loso p-values are
BH-adjusted within their own family, with MDE80 (addendum A2.1 method) beside each. Reads predictions only;
writes to <out>/addendum_A3/ with the never-overwrite writer.

    python scripts/rerun_v2/rv2_addendum_a3.py     # after rv2_train_loso.py, rv2_prism_loso.py, rv2_analyze.py outer
    ... --out <dir> --n-boot N                     (legacy stand-ins only)
"""
from __future__ import annotations

import argparse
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
import rv2_loso as L            # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A3.yaml"
SEEDS = A.SEEDS


def record_protocol(out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    dst, sha = out / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A3.yaml differs from the copy used for earlier A3 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def load_loso(models_root: Path, cohort, man) -> pd.DataFrame:
    rows = []
    for s in SEEDS:
        parts = []
        for site in L.SITES:
            f = models_root / "loso" / f"loso_{site}" / f"seed{s}" / "predictions.csv"
            if not f.is_file():
                C.stop(f"missing predictions {f}")
            d = pd.read_csv(f, dtype={"subject_id": str})
            C.assert_same_ids(L.loso_sets(site, cohort, man)["test"], d["subject_id"].tolist(), f"loso_{site} seed{s}")
            parts.append(d)
        ds = pd.concat(parts, ignore_index=True)
        C.assert_same_ids(cohort["subject_id"], ds["subject_id"].tolist(), f"loso seed{s}: 332 children")
        A._check_against_cohort(ds, cohort, f"loso seed{s}")
        ds["model_seed"] = s
        rows.append(ds)
    return pd.concat(rows, ignore_index=True)


def load_prism_loso(prism_root: Path, cohort, man) -> pd.DataFrame:
    parts = []
    for site in L.SITES:
        f = prism_root / f"loso_{site}" / "predictions_standard.csv"
        if not f.is_file():
            C.stop(f"missing PRISM predictions {f}")
        d = pd.read_csv(f, dtype={"subject_id": str})
        C.assert_same_ids(L.loso_sets(site, cohort, man)["test"], d["subject_id"].tolist(), f"PRISM loso_{site}")
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    C.assert_same_ids(cohort["subject_id"], d["subject_id"].tolist(), "PRISM loso: 332 children")
    A._check_against_cohort(d, cohort, "PRISM loso")
    return d.sort_values("subject_id").reset_index(drop=True)


def groups(d: pd.DataFrame):
    yield "pooled", "all held-out sites", d
    for site in L.SITES:
        yield site, "held-out site", d[d["site"] == site]
    for b in C.BANDS:
        yield b, "age band (pooled held-out predictions)", d[d["age_band"] == b]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    ap.add_argument("--prism-loso-root", default=str(C.OUT / "prism_loso"))
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    out_root = Path(a.out)
    if a.n_boot != S.N_BOOT and out_root.resolve() == C.OUT.resolve():
        C.stop("real outputs require 10000 bootstrap replicates")
    out = out_root / "addendum_A3"
    sha = record_protocol(out)
    cohort = C.load_cohort(); man = L.load_splits()
    seeds_df = load_loso(Path(a.models_root), cohort, man)
    EL = A.ensemble(seeds_df, SEEDS, "loso")
    PL = load_prism_loso(Path(a.prism_loso_root), cohort, man)
    rd = lambda f: pd.read_csv(f, dtype={"subject_id": str}).sort_values("subject_id").reset_index(drop=True)  # noqa: E731
    E = rd(out_root / "predictions" / "primary_ensemble" / "primary_ensemble.csv")
    P42 = rd(out_root / "predictions" / "prism_clean" / "prism_clean.csv")
    for name, d in (("EL", EL), ("PL", PL), ("E", E), ("P42", P42)):
        if d["subject_id"].tolist() != EL["subject_id"].tolist():
            C.stop(f"{name}: subjects differ")
    C.write_new_csv(out / "predictions" / "loso_seeds.csv", seeds_df)
    C.write_new_csv(out / "predictions" / "loso_ensemble.csv", EL)
    C.write_new_csv(out / "predictions" / "prism_loso.csv", PL)
    systems = {"RespSalience LOSO 6-seed ensemble": EL, "PRISM LOSO seed 42": PL,
               "RespSalience random-CV 6-seed ensemble (frozen primary)": E, "PRISM random-CV seed 42 (frozen F1)": P42}

    met = []
    for name, d in systems.items():
        for gname, gkind, g in groups(d):
            g = g.reset_index(drop=True)
            au, lo, hi, nd = A1.auroc_ci(g, a.n_boot)
            met.append({"system": name, "group": gname, "group_kind": gkind, "n": len(g), "n_positive": int(g["gt_tachy"].sum()),
                        "auroc": au, "auroc_ci_low": lo, "auroc_ci_high": hi, "auroc_n_dropped": nd,
                        "auprc": S.auprc(g["gt_tachy"], g["tachy_score"]),
                        "rr_mae": float((g["pred_rr_bpm"] - g["gt_rr_bpm"]).abs().mean()),
                        **{f"who_rule_{k}": v for k, v in A1.rule_metrics(g, None, a.n_boot).items()}})
    C.write_new_csv(out / "loso_metrics.csv", pd.DataFrame(met))

    tests, trans = [], []
    for gname, gkind, g_el in groups(EL):
        if gkind == "age band (pooled held-out predictions)":
            continue
        ids = set(g_el["subject_id"])
        sub = {k: v[v["subject_id"].isin(ids)].reset_index(drop=True) for k, v in (("EL", EL), ("PL", PL), ("E", E), ("P42", P42))}
        y = sub["EL"]["gt_tachy"].to_numpy(int)
        idx = S.boot_indices(len(y), a.n_boot)
        xa, xb = sub["EL"]["tachy_score"].to_numpy(float), sub["PL"]["tachy_score"].to_numpy(float)
        au_a, au_b, p = S.delong_test(y, xa, xb)
        _, var = A2.delong_var(y, xa, xb)
        lo, hi, nd = S.percentile_ci(S.auroc_rows(y[idx], xa[idx]) - S.auroc_rows(y[idx], xb[idx]))
        tests.append({"family": "A3_loso", "comparison": "RespSalience LOSO ensemble vs PRISM LOSO", "age_band": gname,
                      "n": len(y), "n_positive": int(y.sum()), "metric": "auroc", "value_a": au_a, "value_b": au_b,
                      "delta": au_a - au_b, "ci_low": lo, "ci_high": hi, "n_boot_dropped": nd, "test": "paired DeLong",
                      "p_value": p, "mde80": A2.Z_MDE * np.sqrt(var) if var > 0 else np.nan,
                      "mae_a": float((sub["EL"]["pred_rr_bpm"] - sub["EL"]["gt_rr_bpm"]).abs().mean()),
                      "mae_b": float((sub["PL"]["pred_rr_bpm"] - sub["PL"]["gt_rr_bpm"]).abs().mean())})
        for label, lo_d, cv_d in (("RespSalience", sub["EL"], sub["E"]), ("PRISM", sub["PL"], sub["P42"])):
            s_lo, s_cv = lo_d["tachy_score"].to_numpy(float), cv_d["tachy_score"].to_numpy(float)
            dd = S.auroc_rows(y[idx], s_lo[idx]) - S.auroc_rows(y[idx], s_cv[idx])
            l2, h2, n2 = S.percentile_ci(dd)
            e_lo = (lo_d["pred_rr_bpm"] - lo_d["gt_rr_bpm"]).abs().to_numpy(); e_cv = (cv_d["pred_rr_bpm"] - cv_d["gt_rr_bpm"]).abs().to_numpy()
            l3, h3, _ = S.percentile_ci(e_lo[idx].mean(1) - e_cv[idx].mean(1))
            trans.append({"system": label, "group": gname, "n": len(y), "n_positive": int(y.sum()),
                          "auroc_loso": S.auroc(y, s_lo), "auroc_random_cv": S.auroc(y, s_cv),
                          "delta_auroc_loso_minus_cv": S.auroc(y, s_lo) - S.auroc(y, s_cv), "ci_low": l2, "ci_high": h2,
                          "n_boot_dropped": n2, "mae_loso": float(e_lo.mean()), "mae_random_cv": float(e_cv.mean()),
                          "delta_mae_loso_minus_cv": float(e_lo.mean() - e_cv.mean()), "delta_mae_ci_low": l3,
                          "delta_mae_ci_high": h3, "note": "descriptive (no test): same children, site-held-out vs random-CV training"})
    pt = A.add_bh(pd.DataFrame(tests))
    C.write_new_csv(out / "paired_tests_addendum_A3.csv", pt)
    C.write_new_csv(out / "transportability.csv", pd.DataFrame(trans))
    ps = []
    for s in SEEDS:
        d = seeds_df[seeds_df["model_seed"] == s]
        for gname, gkind, g in groups(d):
            if gkind == "age band (pooled held-out predictions)":
                continue
            ps.append({"seed": s, "group": gname, "auroc": S.auroc(g["gt_tachy"], g["tachy_score"]),
                       "rr_mae": float((g["pred_rr_bpm"] - g["gt_rr_bpm"]).abs().mean())})
    C.write_new_csv(out / "loso_seed_metrics.csv", pd.DataFrame(ps))
    mf = pd.DataFrame([{"claim_id": f"A3|{r.comparison}|{r.age_band}", "analysis": "addendum A3 (exploratory)", "method": r.test,
                        "n": r.n, "n_positive": r.n_positive, "group": r.age_band, "metric": "delta_auroc", "value": r.delta,
                        "ci_low": r.ci_low, "ci_high": r.ci_high, "p_value": r.p_value, "q_value": r.q_value, "mde80": r.mde80,
                        "source_table": "addendum_A3/paired_tests_addendum_A3.csv"} for r in pt.itertuples()])
    mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
    C.write_new_csv(out / "results_manifest_addendum_A3.csv", mf)
    print(pt[["age_band", "n", "n_positive", "value_a", "value_b", "delta", "ci_low", "ci_high", "p_value", "q_value", "mde80"]].to_string(index=False))
    print(pd.DataFrame(trans)[["system", "group", "auroc_loso", "auroc_random_cv", "delta_auroc_loso_minus_cv", "ci_low", "ci_high"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
