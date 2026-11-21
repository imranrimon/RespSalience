"""P0 gate (handoff section 2): no model may train until the fold-specific signals pass
provenance and exact-ID checks.  Independent of the extractor: it re-derives every ID set from the
frozen folds, re-hashes every checkpoint and signal file, and re-reads every array.

    python scripts/rerun_v2/rv2_signal_gate.py --scope outer     # after the 5 outer extractors
    python scripts/rerun_v2/rv2_signal_gate.py --scope inner     # after the 20 inner extractors

Writes (new files): extractor_provenance_<scope>.csv, signal_coverage_by_fold_<scope>.csv,
p0_gate_<scope>.json (verdict PASS/FAIL with every failed check).  Exit code 0 only on PASS.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv2_common as C  # noqa: E402


def scopes_for(kind: str):
    if kind == "outer":
        return [(k, None) for k in range(C.N_FOLDS)]
    return [(k, j) for k in range(C.N_FOLDS) for j in range(C.N_INNER)]


def expected_sets(k, j, cohort, outer, inner):
    if j is None:
        roles = ({s: "train" for s in outer[k]["train"]} | {s: "val" for s in outer[k]["val"]}
                 | {s: "test" for s in outer[k]["test"]})
        return {"scope": f"outer{k}", "opt": outer[k]["train"], "mon": outer[k]["val"],
                "extract": sorted(cohort["subject_id"]), "roles": roles,
                "sig_dir": C.OUTER_SIG_ROOT / f"fold{k}", "forbidden_train": outer[k]["test"]}
    s = C.inner_sets(k, j, outer, inner)
    roles = {x: "extr_opt" for x in s["extr_opt"]} | {x: "extr_mon" for x in s["extr_mon"]} | {x: "inner_val" for x in s["iv"]}
    return {"scope": f"outer{k}_inner{j}", "opt": s["extr_opt"], "mon": s["extr_mon"], "extract": s["extract"],
            "roles": roles, "sig_dir": C.INNER_SIG_ROOT / f"outer{k}_inner{j}",
            "forbidden_train": sorted(set(outer[k]["test"]) | set(s["iv"])), "forbidden_any": outer[k]["test"]}


def check_scope(k, j, cohort, outer, inner, prov_rows, cov_rows):
    import torch
    E = expected_sets(k, j, cohort, outer, inner)
    scope = E["scope"]
    rd = C.EXTRACTOR_ROOT / scope
    done, provp = rd / "DONE.json", rd / "provenance.json"
    if not done.exists() or not provp.exists():
        C.stop(f"{scope}: extractor not complete (DONE/provenance missing)")
    D = json.load(open(done, encoding="utf-8")); P = json.load(open(provp, encoding="utf-8"))
    if D["provenance_sha256"] != C.sha256_file(provp):
        C.stop(f"{scope}: provenance.json changed after DONE was written")
    C.assert_same_ids(E["opt"], P["optimisation_ids"], f"{scope}: recorded optimisation IDs")
    C.assert_same_ids(E["mon"], P["monitoring_ids"], f"{scope}: recorded monitoring IDs")
    C.assert_same_ids(E["extract"], P["extraction_ids"], f"{scope}: recorded extraction IDs")
    th, vh = C.id_hash(E["opt"]), C.id_hash(E["mon"])
    if th != P["optimisation_ids_sha256"] or vh != P["monitoring_ids_sha256"]:
        C.stop(f"{scope}: ID hashes do not reproduce")
    C.assert_disjoint(E["forbidden_train"], E["opt"] + E["mon"], f"{scope}: held-out child used to fit the extractor")
    if "forbidden_any" in E:
        C.assert_disjoint(E["forbidden_any"], E["extract"], f"{scope}: outer-test child touched by an inner extractor")
    ck = C.ROOT / P["final_epoch_checkpoint"]
    ck_sha = C.sha256_file(ck)
    if ck_sha != P["final_epoch_checkpoint_sha256"]:
        C.stop(f"{scope}: final-epoch checkpoint file hash changed")
    if C.state_dict_sha256(torch.load(ck, map_location="cpu", weights_only=True)) != P["final_epoch_state_sha256"]:
        C.stop(f"{scope}: final-epoch checkpoint state hash changed")

    sig_dir = E["sig_dir"]
    if not sig_dir.is_dir():
        C.stop(f"{scope}: signal directory missing {sig_dir}")
    vid = dict(zip(cohort["subject_id"], cohort["video_id"]))
    expected_files = {C.signal_name(s, vid[s]): s for s in E["extract"]}
    present = sorted(p.name for p in sig_dir.iterdir())
    C.assert_same_ids(expected_files.keys(), present, f"{scope}: files in {sig_dir.name}")
    coh = cohort.set_index("subject_id")
    invalid = []
    for fname, s in expected_files.items():
        f = sig_dir / fname
        sha = C.sha256_file(f)
        if sha != P["signal_sha256"].get(s):
            invalid.append(f"{s}: file hash differs from provenance"); continue
        z = np.load(f, allow_pickle=False)
        need = ("flow", "depth", "audio", "gt", "age_months", "subject_id", "video_id", "rv2_extractor_id",
                "rv2_extractor_ckpt_sha256", "rv2_extractor_train_ids_sha256", "rv2_extractor_val_ids_sha256", "rv2_scope")
        miss = [x for x in need if x not in z.files]
        if miss:
            invalid.append(f"{s}: missing keys {miss}"); continue
        fl = z["flow"]
        if fl.shape != (C.SIGNAL_LEN,) or not np.all(np.isfinite(fl)) or float(np.std(fl)) <= 1e-8:
            invalid.append(f"{s}: invalid flow"); continue
        if not (np.all(np.isfinite(z["depth"])) and np.asarray(z["depth"]).size > 0 and np.all(np.isfinite(z["audio"]))):
            invalid.append(f"{s}: invalid depth/audio"); continue
        if abs(float(z["gt"]) - float(coh.at[s, "gt_rr_bpm"])) > 1e-6 or float(z["age_months"]) != float(coh.at[s, "age_months"]):
            invalid.append(f"{s}: gt/age disagree with the corrected cohort"); continue
        if str(z["subject_id"]) != s or str(z["video_id"]) != vid[s]:
            invalid.append(f"{s}: ID fields disagree"); continue
        if (str(z["rv2_extractor_id"]) != scope or str(z["rv2_extractor_ckpt_sha256"]) != ck_sha
                or str(z["rv2_extractor_train_ids_sha256"]) != th or str(z["rv2_extractor_val_ids_sha256"]) != vh
                or str(z["rv2_scope"]) != E["roles"][s]):
            invalid.append(f"{s}: signal was not produced by {scope}'s verified checkpoint / ID sets"); continue
        prov_rows.append({"outer_fold": k, "inner_fold": "" if j is None else j, "split": E["roles"][s],
                          "subject_id": s, "video_id": vid[s], "extractor_checkpoint_SHA256": ck_sha,
                          "extractor_train_ID_hash": th, "extractor_val_ID_hash": vh,
                          "signal_path": str(f.relative_to(C.ROOT)), "signal_SHA256": sha,
                          "normalization_fit_ID_hash": "per_clip_only",
                          "cache_hit_status": P.get("cache_hit_status", "")})
    for role in sorted(set(E["roles"].values())):
        ids = [s for s, r in E["roles"].items() if r == role]
        bad = [x for x in invalid if x.split(":")[0] in ids]
        cov_rows.append({"scope": scope, "role": role, "n_required": len(ids), "n_present": len(ids),
                         "n_valid": len(ids) - len(bad), "invalid": " | ".join(bad)})
    if invalid:
        C.stop(f"{scope}: {len(invalid)} invalid signals: {invalid[:10]}")
    # label reconciliation for the children this scope serves
    sub = coh.loc[E["extract"]]
    if j is None and (int(sub["gt_tachy"].sum()) != 84 or
                      {b: int(sub.loc[sub["age_band"] == b, "gt_tachy"].sum()) for b in C.BANDS} != C.EXPECTED["band_pos"]):
        C.stop(f"{scope}: labels do not reconcile to 84 / 10-45-29")
    return scope


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["outer", "inner"], required=True)
    a = ap.parse_args()
    verdict = {"scope": a.scope, "checked_utc": C.now_utc(), "git_head": C.git_info()["commit"],
               "script_sha256": C.sha256_file(Path(__file__)), "passed_scopes": [], "failures": []}
    prov_rows, cov_rows = [], []
    try:
        cohort = C.load_cohort()
        outer = C.load_outer_folds(cohort)
        inner = C.load_inner_folds()
        for k, j in scopes_for(a.scope):
            verdict["passed_scopes"].append(check_scope(k, j, cohort, outer, inner, prov_rows, cov_rows))
        if a.scope == "outer":
            # each child must have exactly one signal per outer fold, i.e. 5 x 332 rows
            pr = pd.DataFrame(prov_rows)
            if len(pr) != 5 * 332 or pr.groupby("outer_fold")["subject_id"].nunique().tolist() != [332] * 5:
                C.stop("outer signal sets do not cover 332 children in every fold")
        verdict["verdict"] = "PASS"
    except C.StopCondition as e:
        verdict["verdict"] = "FAIL"; verdict["failures"].append(str(e))
    except Exception as e:  # any other error is also a failed gate, never a pass
        verdict["verdict"] = "FAIL"; verdict["failures"].append(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
    tag = a.scope
    stamp = C.now_utc().replace(":", "").replace("-", "")
    if verdict["verdict"] == "PASS":
        C.write_new_csv(C.OUT / f"extractor_provenance_{tag}.csv", pd.DataFrame(prov_rows))
        C.write_new_csv(C.OUT / f"signal_coverage_by_fold_{tag}.csv", pd.DataFrame(cov_rows))
        C.write_new_json(C.OUT / f"p0_gate_{tag}.json", verdict)
    else:
        C.write_new_json(C.OUT / "logs" / f"p0_gate_{tag}_FAIL_{stamp}.json", verdict)
        if cov_rows:
            C.write_new_csv(C.OUT / "logs" / f"signal_coverage_by_fold_{tag}_FAIL_{stamp}.csv", pd.DataFrame(cov_rows))
    print(json.dumps({k: v for k, v in verdict.items() if k != "failures"}, indent=1))
    for f in verdict["failures"]:
        print("FAILURE:", f[:2000])
    return 0 if verdict["verdict"] == "PASS" else 2


def require_gate(scope_kind: str, scope_name: str) -> None:
    """Called by every trainer: refuse to train unless the P0 gate for these signals PASSED."""
    p = C.OUT / f"p0_gate_{scope_kind}.json"
    if not p.exists():
        C.stop(f"P0 gate '{scope_kind}' has not passed; no model may train on {scope_name} signals")
    v = json.load(open(p, encoding="utf-8"))
    if v.get("verdict") != "PASS" or scope_name not in v.get("passed_scopes", []):
        C.stop(f"P0 gate '{scope_kind}' did not pass for {scope_name}")


if __name__ == "__main__":
    raise SystemExit(main())
