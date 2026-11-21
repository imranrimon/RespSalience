"""Freeze the strict-nested inner folds (handoff section 5) BEFORE any new metric is computed.

For each of the five EXISTING outer folds, the outer-training population (outer train.json +
val.json, 265-266 children) is split into FOUR deterministic inner folds, stratified by
age band x tachypnea (6 strata).  Within a stratum, children are ordered by
SHA-256("rv2-inner-v1|outer{k}|{subject_id}") and dealt round-robin to inner folds 0..3; the
dealing offset carries across strata (fixed stratum order below) so inner-fold sizes stay
balanced.  No random-number generator is involved, so the assignment is reproducible from this
file alone, and it uses labels only from the outer-TRAINING children (never the outer test fold).

Outputs (new files only; refuses to overwrite):
  outputs/rerun_cleanouter_v2/inner_fold_manifest.csv   one row per (outer fold, child)
  outputs/rerun_cleanouter_v2/inner_fold_summary.csv    n / positives per inner fold and band
  outputs/rerun_cleanouter_v2/inner_fold_freeze.json    SHA-256 of the manifest + freeze time
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv2_common as C  # noqa: E402

SALT = "rv2-inner-v1"
STRATUM_ORDER = [("<2mo", 1), ("<2mo", 0), ("2-12mo", 1), ("2-12mo", 0), ("12-60mo", 1), ("12-60mo", 0)]


def main() -> int:
    cohort = C.load_cohort()
    outer = C.load_outer_folds(cohort)
    lab = cohort.set_index("subject_id")
    rows = []
    for k in range(C.N_FOLDS):
        pop = outer[k]["outer_train"]
        role = {s: "train" for s in outer[k]["train"]} | {s: "val" for s in outer[k]["val"]}
        offset = 0
        for band, y in STRATUM_ORDER:
            members = [s for s in pop if lab.at[s, "age_band"] == band and int(lab.at[s, "gt_tachy"]) == y]
            members.sort(key=lambda s: C.sha256_text(f"{SALT}|outer{k}|{s}"))
            for i, s in enumerate(members):
                rows.append({"outer_fold": k, "subject_id": s, "inner_fold": (offset + i) % C.N_INNER,
                             "outer_role": role[s], "age_band": band, "gt_tachy": y,
                             "stratum": f"{band}|tachy={y}", "order_key": C.sha256_text(f"{SALT}|outer{k}|{s}")})
            offset = (offset + len(members)) % C.N_INNER
    man = pd.DataFrame(rows).sort_values(["outer_fold", "subject_id"]).reset_index(drop=True)

    # integrity: every outer-training child exactly once per outer fold, never an outer-test child
    for k in range(C.N_FOLDS):
        sub = man[man["outer_fold"] == k]
        C.assert_same_ids(outer[k]["outer_train"], sub["subject_id"].tolist(), f"inner population outer{k}")
        C.assert_disjoint(outer[k]["test"], sub["subject_id"], f"inner population outer{k} vs outer test")

    summ = []
    for (k, j), g in man.groupby(["outer_fold", "inner_fold"]):
        rec = {"outer_fold": k, "inner_fold": j, "n": len(g), "positives": int(g["gt_tachy"].sum()),
               "n_outer_train_role": int((g["outer_role"] == "train").sum()),
               "n_outer_val_role": int((g["outer_role"] == "val").sum())}
        for b in C.BANDS:
            gb = g[g["age_band"] == b]
            rec[f"n_{b}"] = len(gb); rec[f"pos_{b}"] = int(gb["gt_tachy"].sum())
        summ.append(rec)
    summ = pd.DataFrame(summ)

    C.write_new_csv(C.INNER_MANIFEST, man)
    C.write_new_csv(C.OUT / "inner_fold_summary.csv", summ)
    C.write_new_json(C.INNER_FREEZE, {
        "frozen_utc": C.now_utc(),
        "inner_fold_manifest_sha256": C.sha256_file(C.INNER_MANIFEST),
        "salt": SALT, "stratum_order": STRATUM_ORDER, "n_inner": C.N_INNER,
        "statement": "Inner assignments frozen before any rerun_cleanouter_v2 model was trained or any "
                     "new metric was computed.",
        "git": C.git_info()["commit"],
    })
    print(summ.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
