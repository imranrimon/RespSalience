"""Addendum A3: P0-style gate for the three leave-one-site-out signal sets.

Runs the frozen rv2_signal_gate.check_scope() unchanged for scopes loso_CC / loso_ICMH / loso_UHC, with only its
expected-set function swapped for the leave-one-site-out sets (re-derived from the frozen split manifest).
Every frozen check applies: recorded ID sets and hashes, held-out-site children never used to fit the extractor,
checkpoint file + state hashes, exact signal file set, keys, finiteness, labels, provenance fields, and the
84 / 10-45-29 label reconciliation over the 332 extracted children. rv2_signal_gate.py itself is not edited.

    python scripts/rerun_v2/rv2_signal_gate_loso.py      # after the three site-held-out extractors

Writes extractor_provenance_loso.csv, signal_coverage_by_fold_loso.csv and p0_gate_loso.json on PASS
(logs/p0_gate_loso_FAIL_<stamp>.json on FAIL). Trainers call rv2_signal_gate.require_gate("loso", scope).
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rv2_common as C         # noqa: E402
import rv2_loso as L           # noqa: E402
import rv2_signal_gate as G    # noqa: E402


def main() -> int:
    verdict = {"scope": "loso", "checked_utc": C.now_utc(), "git_head": C.git_info()["commit"],
               "script_sha256": C.sha256_file(Path(__file__)), "frozen_gate_sha256": C.sha256_file(Path(G.__file__)),
               "passed_scopes": [], "failures": []}
    prov_rows, cov_rows = [], []
    try:
        cohort = C.load_cohort(); outer = C.load_outer_folds(cohort); inner = C.load_inner_folds()
        man = L.load_splits()

        def expected_sets(k, j, cohort_, outer_, inner_):          # k = held-out site
            S = L.loso_sets(k, cohort_, man)
            return {"scope": f"loso_{k}", "opt": S["opt"], "mon": S["mon"], "extract": S["extract"],
                    "roles": S["roles"], "sig_dir": L.LOSO_SIG_ROOT / f"loso_{k}", "forbidden_train": S["test"]}
        G.expected_sets = expected_sets
        for site in L.SITES:
            verdict["passed_scopes"].append(G.check_scope(site, None, cohort, outer, inner, prov_rows, cov_rows))
        pr = pd.DataFrame(prov_rows).rename(columns={"outer_fold": "held_out_site"})
        if len(pr) != len(L.SITES) * 332 or pr.groupby("held_out_site")["subject_id"].nunique().tolist() != [332] * len(L.SITES):
            C.stop("leave-one-site-out signal sets do not cover 332 children for every held-out site")
        verdict["verdict"] = "PASS"
    except C.StopCondition as e:
        verdict["verdict"] = "FAIL"; verdict["failures"].append(str(e))
    except Exception as e:  # any other error is a failed gate, never a pass
        verdict["verdict"] = "FAIL"; verdict["failures"].append(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
    stamp = C.now_utc().replace(":", "").replace("-", "")
    if verdict["verdict"] == "PASS":
        C.write_new_csv(C.OUT / "extractor_provenance_loso.csv", pd.DataFrame(prov_rows).rename(columns={"outer_fold": "held_out_site"}))
        C.write_new_csv(C.OUT / "signal_coverage_by_fold_loso.csv", pd.DataFrame(cov_rows))
        C.write_new_json(C.OUT / "p0_gate_loso.json", verdict)
    else:
        C.write_new_json(C.OUT / "logs" / f"p0_gate_loso_FAIL_{stamp}.json", verdict)
    print(json.dumps({k: v for k, v in verdict.items() if k != "failures"}, indent=1))
    for f in verdict["failures"]:
        print("FAILURE:", f[:2000])
    return 0 if verdict["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
