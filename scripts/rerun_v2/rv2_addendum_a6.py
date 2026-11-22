"""Addendum A6 analyses (scripts/rerun_v2/analysis_protocol_addendum_A6.yaml): WHO-decision McNemar tests and the
RespSalience vs PRISM-Breath DeLong on the matched 298 set (manuscript Table III).

Pre-registered and committed 2026-11-22 BEFORE any clean rerun prediction existed. Reads predictions only; writes to
<out>/addendum_A6/ with the never-overwrite writer.

    python scripts/rerun_v2/rv2_addendum_a6.py            # after rv2_analyze.py matched298 (S09)
    ... --out <dir> --n-boot N                             (legacy stand-ins only)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402
import rv2_stats as S           # noqa: E402
import rv2_addendum_a2 as A2    # noqa: E402
from compare_clinical_models import delong_test, mcnemar_exact  # noqa: E402  (frozen arithmetic)

ADDENDUM = HERE / "analysis_protocol_addendum_A6.yaml"
BASELINES = {"EfficientPhys": "pedrr_kfold_efficientphys", "TS-CAN": "pedrr_kfold_tscan", "VIRENet": "pedrr_kfold_virenet",
             "DeepPhys(100ep)": "pedrr_kfold_deepphys_100ep", "PhysFormer": "pedrr_kfold_physformer"}   # = frozen matched298
ORDER = ("PRISM_clean_seed42", "DeepPhys(100ep)", "VIRENet", "EfficientPhys", "PhysFormer", "TS-CAN")


def adir(a) -> Path:
    return Path(a.out) / "addendum_A6"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A6.yaml differs from the copy used for earlier addendum outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def load_baselines():
    """The published-extractor predictions and the matched set, exactly as rv2_analyze.stage_matched298 builds them."""
    B = {}
    for name, tag in BASELINES.items():
        fs = sorted((C.ROOT / "outputs" / "paper_runs" / tag).glob("fold*/test_eval/*predictions*.csv"))
        if len(fs) != 5:
            C.stop(f"A6: {tag} does not have 5 fold prediction files")
        d = pd.concat([pd.read_csv(f, dtype={"subject_id": str}) for f in fs], ignore_index=True)
        if d["subject_id"].duplicated().any():
            C.stop(f"A6: duplicate subjects in {tag}")
        B[name] = d[["subject_id", "tachy_prob", "pred_rr_bpm"]].rename(columns={"tachy_prob": "tachy_score"}).set_index("subject_id")
    matched = sorted(set.intersection(*[set(d.index) for d in B.values()]))
    finite = [s for s in matched if all(np.isfinite(B[n].at[s, "tachy_score"]) for n in B)]
    return B, matched, finite


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    out = Path(a.out)
    if out.resolve() == C.OUT.resolve() and a.n_boot != S.N_BOOT:
        C.stop("real outputs require 10000 replicates")
    sha = record_protocol(a)
    cohort = C.load_cohort(); coh = cohort.set_index("subject_id")
    m298 = out / "matched298_metrics.csv"
    if not m298.is_file():
        C.stop("A6 runs after rv2_analyze.py matched298 (matched298_metrics.csv missing)")
    n_frozen = set(pd.read_csv(m298)["n"].astype(int))
    B, matched, finite = load_baselines()
    if n_frozen != {len(finite)}:
        C.stop(f"A6: re-derived matched set has {len(finite)} children, matched298_metrics.csv has {sorted(n_frozen)}")
    rd = lambda f: pd.read_csv(f, dtype={"subject_id": str}).set_index("subject_id")  # noqa: E731
    E = rd(out / "predictions" / "primary_ensemble" / "primary_ensemble.csv")
    P = rd(out / "predictions" / "prism_clean" / "prism_clean.csv")
    systems = {"PRISM_clean_seed42": P, **B}
    for name, d in (("RespSalience ensemble", E), *systems.items()):
        missing = sorted(set(finite) - set(d.index))
        if missing:
            C.stop(f"A6: {name} lacks {len(missing)} matched children, e.g. {missing[:3]}")
    y = coh.loc[finite, "gt_tachy"].to_numpy(int)
    thr = coh.loc[finite, "threshold_bpm"].to_numpy(float)
    dec = {k: (v.loc[finite, "pred_rr_bpm"].to_numpy(float) >= thr).astype(int) for k, v in systems.items()}
    de = (E.loc[finite, "pred_rr_bpm"].to_numpy(float) >= thr).astype(int)
    for k, v in (("RespSalience ensemble", E.loc[finite, "pred_rr_bpm"]), *((n, s.loc[finite, "pred_rr_bpm"]) for n, s in systems.items())):
        if not np.all(np.isfinite(v.to_numpy(float))):
            C.stop(f"A6: non-finite rate estimates for {k}")
    n = len(finite)
    rows = []
    for name in ORDER:
        b, c, p = mcnemar_exact(y, de, dec[name])
        mde, how = A2.mcnemar_mde(b + c, n)
        rows.append({"family": "A6_matched298_who", "comparison": f"RespSalience clean ensemble vs {name} (WHO rate rule)",
                     "age_band": "pooled", "n": n, "n_positive": int(y.sum()), "metric": "WHO rate-rule decision correctness",
                     "value_a": float((de == y).mean()), "value_b": float((dec[name] == y).mean()),
                     "delta": float((de == y).mean() - (dec[name] == y).mean()), "discordant_a_right": b, "discordant_b_right": c,
                     "test": "exact McNemar", "p_value": p, "mde80": mde, "mde_method": how})
    tt = pd.DataFrame(rows); tt["q_value"] = S.bh(tt["p_value"].to_numpy(float))
    # A6.2: DeLong RespSalience vs PRISM on the matched set (restriction of frozen F1)
    sa, sb = E.loc[finite, "tachy_score"].to_numpy(float), P.loc[finite, "tachy_score"].to_numpy(float)
    au_a, au_b, p = delong_test(y, sa, sb)
    idx = S.boot_indices(n, a.n_boot)
    lo, hi, _ = S.percentile_ci(S.auroc_rows(y[idx], sa[idx]) - S.auroc_rows(y[idx], sb[idx]))
    _, var = A2.delong_var(y, sa, sb)
    se = float(np.sqrt(var)) if var > 0 else np.nan
    a62 = pd.DataFrame([{"family": "F1_system_A (matched-set restriction, A6.2)", "comparison": "RespSalience clean ensemble vs PRISM clean",
                         "age_band": "pooled", "n": n, "n_positive": int(y.sum()), "metric": "auroc", "value_a": au_a, "value_b": au_b,
                         "delta": au_a - au_b, "ci_low": lo, "ci_high": hi, "test": "paired DeLong", "p_value": p, "q_value": np.nan,
                         "se": se, "mde80": A2.Z_MDE * se if var > 0 else np.nan, "mde_method": "2.8016 x DeLong SE"}])
    C.write_new_csv(adir(a) / "paired_tests_addendum_A6.csv", pd.concat([tt, a62], ignore_index=True))
    gi = C.git_info()["commit"]
    mf = [{"claim_id": f"A6.1|{r.comparison}", "analysis": "addendum A6 matched-298 WHO decision", "method": "exact McNemar, BH within A6",
           "metric": "delta_decision_accuracy", "value": r.delta, "n": r.n, "n_positive": r.n_positive, "age_band": "pooled",
           "p_value": r.p_value, "q_value": r.q_value, "source_table": "addendum_A6/paired_tests_addendum_A6.csv"} for r in tt.itertuples()]
    mf.append({"claim_id": "A6.2|RespSalience vs PRISM matched set", "analysis": "addendum A6 matched-set restriction of F1",
               "method": "paired DeLong, bootstrap CI", "metric": "delta_auroc", "value": au_a - au_b, "ci_low": lo, "ci_high": hi,
               "n": n, "n_positive": int(y.sum()), "age_band": "pooled", "p_value": p, "q_value": np.nan,
               "source_table": "addendum_A6/paired_tests_addendum_A6.csv"})
    mfd = pd.DataFrame(mf); mfd["script_commit"] = gi; mfd["addendum_sha256"] = sha; mfd["figure_or_table_target"] = "Table III"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A6.csv", mfd)
    print(f"matched set n={n} (intersection {len(matched)}), positives {int(y.sum())}")
    print(tt[["comparison", "value_a", "value_b", "discordant_a_right", "discordant_b_right", "p_value", "q_value", "mde80"]].to_string(index=False))
    print(a62[["comparison", "value_a", "value_b", "delta", "ci_low", "ci_high", "p_value"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
