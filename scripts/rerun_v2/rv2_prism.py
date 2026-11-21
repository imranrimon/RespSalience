"""Clean PRISM-Breath comparator on the verified fold-specific signals (handoff section 4, Report A).

Identical to the canonical regenerated run pedrr_kfold_main332 (prism_config_frozen.yaml) except
that fold k reads data/pedrr_signals_learned_outerfold/fold{k}, where train, validation and test
signals all come from extractor k.  PRISM_STRICT_SIGNALS=1 makes the PRISM dataset raise on any
manifest child without a signal (its default silently drops them), and this driver re-checks the
exact subject-ID sets before and after every stage.

    python scripts/rerun_v2/rv2_prism.py                 # all five folds, serially, resume-safe
    python scripts/rerun_v2/rv2_prism.py --folds 0,1
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import rv2_common as C        # noqa: E402
from rv2_signal_gate import require_gate  # noqa: E402

PRISM_OUT = C.OUT / "prism_clean"
EPOCHS, PRETRAIN_EPOCHS, FREEZE = 100, 100, 2
EXPECTED_MODEL_CONFIG = json.load(open(C.ROOT / "outputs" / "paper_runs" / "pedrr_kfold_main332" / "fold0" / "run"
                                       / "training_history.json", encoding="utf-8"))["model_config"]


def run(cmd, log):
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n+ {' '.join(map(str, cmd))}\n"); f.flush()
        env = dict(os.environ, PRISM_STRICT_SIGNALS="1", PYTHONUNBUFFERED="1")
        p = subprocess.run([str(c) for c in cmd], cwd=str(C.ROOT), stdout=f, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, env=env)
    if p.returncode != 0:
        C.stop(f"command failed (exit {p.returncode}): {' '.join(map(str, cmd))} -- see {log}")


def one_fold(k, cohort, outer):
    fd = PRISM_OUT / f"fold{k}"
    if (fd / "DONE.json").exists():
        print(f"[skip] PRISM fold{k} (done)", flush=True); return
    if fd.exists():
        dest = PRISM_OUT / "_failed_attempts" / f"fold{k}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True); os.replace(fd, dest)
    require_gate("outer", f"outer{k}")
    sig = C.OUTER_SIG_ROOT / f"fold{k}"
    vid = dict(zip(cohort["subject_id"], cohort["video_id"]))
    for role in ("train", "val", "test"):
        for s in outer[k][role]:
            if not (sig / C.signal_name(s, vid[s])).is_file():
                C.stop(f"PRISM fold{k}: missing {role} signal for {s}")
    fd.mkdir(parents=True)
    log = fd / "prism_fold.log"
    t0 = time.time()
    man = {r: C.KF / f"fold{k}" / f"{r}.json" for r in ("train", "val", "test")}
    run([C.PY, "scripts/pretrain_prism_breath.py", "--signal-dir", sig, "--train-manifest", man["train"],
         "--val-manifest", man["val"], "--output-dir", fd / "pretrain", "--epochs", PRETRAIN_EPOCHS], log)
    run([C.PY, "scripts/train_prism_breath.py", "--signal-dir", sig, "--train-manifest", man["train"],
         "--val-manifest", man["val"], "--output-dir", fd / "run", "--epochs", EPOCHS,
         "--freeze-encoder-epochs", FREEZE, "--encoder-pretrained", fd / "pretrain" / "prism_breath_pretrained.pt"], log)
    hist = json.load(open(fd / "run" / "training_history.json", encoding="utf-8"))
    if hist["model_config"] != EXPECTED_MODEL_CONFIG:
        C.stop(f"PRISM fold{k}: model_config drifted from main332: {hist['model_config']}")
    run([C.PY, "scripts/evaluate_prism_breath.py", "--signal-dir", sig, "--manifest", man["test"],
         "--checkpoint", fd / "run" / "prism_breath_best.pt", "--output-dir", fd / "test_eval"], log)
    d = pd.read_csv(fd / "test_eval" / "prism_breath_predictions.csv", dtype={"subject_id": str})
    C.assert_same_ids(outer[k]["test"], d["subject_id"].tolist(), f"PRISM fold{k} predictions")
    coh = cohort.set_index("subject_id")
    d = d.set_index("subject_id").loc[outer[k]["test"]].reset_index()
    for col, ref in (("gt_rr_bpm", "gt_rr_bpm"), ("threshold_bpm", "threshold_bpm"), ("gt_tachy", "gt_tachy"),
                     ("age_months", "age_months")):
        if not np.allclose(d[col].to_numpy(float), coh.loc[d["subject_id"], ref].to_numpy(float)):
            C.stop(f"PRISM fold{k}: {col} disagrees with the corrected cohort")
    if not (np.all(np.isfinite(d["tachy_prob"])) and np.all(np.isfinite(d["pred_rr_bpm"]))):
        C.stop(f"PRISM fold{k}: non-finite predictions")
    ck_sha = C.sha256_file(fd / "run" / "prism_breath_best.pt")
    std = pd.DataFrame({
        "subject_id": d["subject_id"], "video_id": coh.loc[d["subject_id"], "video_id"].to_numpy(), "fold": k,
        "age_months": d["age_months"], "site": coh.loc[d["subject_id"], "site"].to_numpy(),
        "threshold_bpm": d["threshold_bpm"], "gt_rr_bpm": d["gt_rr_bpm"], "gt_tachy": d["gt_tachy"],
        "pred_rr_bpm": d["pred_rr_bpm"], "tachy_score": d["tachy_prob"], "model_seed": 42,
        "extractor_fold": f"outer{k}",
        "extractor_checkpoint_hash": json.load(open(C.EXTRACTOR_ROOT / f"outer{k}" / "provenance.json",
                                                    encoding="utf-8"))["final_epoch_checkpoint_sha256"],
        "model_checkpoint_hash": ck_sha, "signal_path": d["signal_path"], "role": "prism_clean", "inner_fold": "",
        "age_band": coh.loc[d["subject_id"], "age_band"].to_numpy(), "sex": coh.loc[d["subject_id"], "sex"].to_numpy(),
        "model_train_ids_sha256": C.id_hash(outer[k]["train"]), "n_train": len(outer[k]["train"])})
    std.to_csv(fd / "predictions_standard.csv", index=False)
    C.write_new_json(fd / "DONE.json", {"fold": k, "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                         "checkpoint_sha256": ck_sha, "selected_epoch_best_score": hist.get("best_score"),
                                         "script_sha256": C.sha256_file(Path(__file__)), "git_head": C.git_info()["commit"]})
    print(f"[PRISM] fold{k} done in {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    for k in [int(x) for x in a.folds.split(",")]:
        one_fold(k, cohort, outer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
