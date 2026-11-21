"""Addendum A3: leave-one-site-out PRISM comparator (3 held-out sites, seed 42).

The frozen main332 recipe through rv2_prism.stage_commands / rv2_prism.run (PRISM_STRICT_SIGNALS=1), with
train = extr_opt, val = extr_mon (checkpoint selection on val MAE, as val.json), test = the held-out site, on the
site-held-out signals (data/pedrr_signals_learned_loso/loso_{s}/). Manifests are built from the frozen fold
manifests by rv2_loso.write_prism_manifests. Outputs: outputs/rerun_cleanouter_v2/prism_loso/loso_{s}/.

    python scripts/rerun_v2/rv2_prism_loso.py                # all three sites, serially, resume-safe
    python scripts/rerun_v2/rv2_prism_loso.py --sites ICMH
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import rv2_common as C        # noqa: E402
import rv2_loso as L          # noqa: E402
import rv2_prism as P         # noqa: E402
from rv2_signal_gate import require_gate  # noqa: E402

OUT = C.OUT / "prism_loso"
SEED = 42


def one_site(site, cohort, man):
    scope = f"loso_{site}"
    fd = OUT / scope
    if (fd / "DONE.json").exists():
        print(f"[skip] PRISM {scope} (done)", flush=True); return
    if fd.exists():
        dest = OUT / "_failed_attempts" / f"{scope}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True); os.replace(fd, dest)
    require_gate("loso", scope)
    S = L.loso_sets(site, cohort, man)
    sig = L.LOSO_SIG_ROOT / scope
    vid = dict(zip(cohort["subject_id"], cohort["video_id"]))
    for role, ids in (("train", S["opt"]), ("val", S["mon"]), ("test", S["test"])):
        for s in ids:
            if not (sig / C.signal_name(s, vid[s])).is_file():
                C.stop(f"PRISM {scope}: missing {role} signal for {s}")
    man_paths = L.write_prism_manifests(site, cohort, man)
    for role, ids in (("train", S["opt"]), ("val", S["mon"]), ("test", S["test"])):
        got = [str(e["subject_id"]) for e in json.load(open(man_paths[role], encoding="utf-8"))]
        C.assert_same_ids(ids, got, f"PRISM {scope}: {role} manifest")
    fd.mkdir(parents=True)
    log = fd / "prism_loso.log"
    t0 = time.time()
    pre_cmd, train_cmd, eval_cmd = P.stage_commands(sig, man_paths, fd, SEED)
    P.run(pre_cmd, log)
    P.run(train_cmd, log)
    hist = json.load(open(fd / "run" / "training_history.json", encoding="utf-8"))
    if hist["model_config"] != P.EXPECTED_MODEL_CONFIG:
        C.stop(f"PRISM {scope}: model_config drifted from main332: {hist['model_config']}")
    P.run(eval_cmd, log)
    d = pd.read_csv(fd / "test_eval" / "prism_breath_predictions.csv", dtype={"subject_id": str})
    C.assert_same_ids(S["test"], d["subject_id"].tolist(), f"PRISM {scope} predictions")
    coh = cohort.set_index("subject_id")
    d = d.set_index("subject_id").loc[S["test"]].reset_index()
    for col in ("gt_rr_bpm", "threshold_bpm", "gt_tachy", "age_months"):
        if not np.allclose(d[col].to_numpy(float), coh.loc[d["subject_id"], col].to_numpy(float)):
            C.stop(f"PRISM {scope}: {col} disagrees with the corrected cohort")
    if not (np.all(np.isfinite(d["tachy_prob"])) and np.all(np.isfinite(d["pred_rr_bpm"]))):
        C.stop(f"PRISM {scope}: non-finite predictions")
    ck_sha = C.sha256_file(fd / "run" / "prism_breath_best.pt")
    prov = json.load(open(C.EXTRACTOR_ROOT / scope / "provenance.json", encoding="utf-8"))
    std = pd.DataFrame({
        "subject_id": d["subject_id"], "video_id": coh.loc[d["subject_id"], "video_id"].to_numpy(), "fold": site,
        "age_months": d["age_months"], "site": coh.loc[d["subject_id"], "site"].to_numpy(),
        "threshold_bpm": d["threshold_bpm"], "gt_rr_bpm": d["gt_rr_bpm"], "gt_tachy": d["gt_tachy"],
        "pred_rr_bpm": d["pred_rr_bpm"], "tachy_score": d["tachy_prob"], "model_seed": SEED, "extractor_fold": scope,
        "extractor_checkpoint_hash": prov["final_epoch_checkpoint_sha256"], "model_checkpoint_hash": ck_sha,
        "signal_path": d["signal_path"], "role": "prism_loso", "inner_fold": "",
        "age_band": coh.loc[d["subject_id"], "age_band"].to_numpy(), "sex": coh.loc[d["subject_id"], "sex"].to_numpy(),
        "model_train_ids_sha256": C.id_hash(S["opt"]), "n_train": len(S["opt"])})
    std.to_csv(fd / "predictions_standard.csv", index=False)
    C.write_new_json(fd / "DONE.json", {"held_out_site": site, "seed": SEED, "seconds": round(time.time() - t0, 1),
                                         "finished_utc": C.now_utc(), "checkpoint_sha256": ck_sha,
                                         "selected_epoch_best_score": hist.get("best_score"),
                                         "script_sha256": C.sha256_file(Path(__file__)),
                                         "prism_driver_sha256": C.sha256_file(Path(P.__file__)), "git_head": C.git_info()["commit"]})
    print(f"[PRISM] {scope} done in {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(L.SITES))
    a = ap.parse_args()
    sites = [s for s in a.sites.split(",") if s]
    if not set(sites) <= set(L.SITES):
        C.stop(f"unknown site in {sites}")
    cohort = C.load_cohort(); man = L.load_splits()
    for s in sites:
        one_site(s, cohort, man)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
