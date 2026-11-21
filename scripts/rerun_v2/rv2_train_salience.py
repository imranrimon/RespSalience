"""RespSalience fits on fold-specific clean flow (handoff sections 3-5).

The network, rate grid, Gaussian target, preprocessing and seeding function are IMPORTED unchanged
from scripts/train_resp_salience_ssl.py.  What changes is only (i) where each fold's signals come
from (its own extractor), (ii) fail-fast loading (no skipped files, no dropped samples), (iii) one
seeded fit per (role, fold, seed), and (iv) the required per-subject prediction schema.

Roles (respsalience_config_frozen.yaml):
  primary    outer-training population of fold k -> outer test fold k            (5 x 6 = 30)
  repeat     identical to primary, seed 0 only (reproducibility check)           (5)
  matched85  fold k train.json only (PRISM optimisation IDs) -> outer test fold k (5 x 6 = 30)
  inner      outer-training of k minus inner-val (k,j), inner extractor signals
             -> inner-validation (k,j)                                           (5 x 4 x 6 = 120)

    python scripts/rerun_v2/rv2_train_salience.py --role primary
    python scripts/rerun_v2/rv2_train_salience.py --role inner --outer 0,1 --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import rv2_common as C        # noqa: E402
from rv2_signal_gate import require_gate  # noqa: E402
import train_resp_salience_ssl as RS      # noqa: E402  (Encoder, SalHead, gauss, prep, set_seed, BINS, FS, N, DEV)

EPOCHS, BATCH, LR, WD = 70, 16, 1e-3, 1e-4      # frozen (respsalience_config_frozen.yaml)
ROLES = ("primary", "repeat", "matched85", "inner")
PRED_COLS = ["subject_id", "video_id", "fold", "age_months", "site", "threshold_bpm", "gt_rr_bpm", "gt_tachy",
             "pred_rr_bpm", "tachy_score", "model_seed", "extractor_fold", "extractor_checkpoint_hash",
             "model_checkpoint_hash", "signal_path", "role", "inner_fold", "age_band", "sex",
             "model_train_ids_sha256", "n_train"]


def fit_plan(role, k, j, cohort, outer, inner):
    if role in ("primary", "repeat", "matched85"):
        train = outer[k]["outer_train"] if role != "matched85" else outer[k]["train"]
        pred = outer[k]["test"]
        scope, gate = f"outer{k}", "outer"
        sig_dir = C.OUTER_SIG_ROOT / f"fold{k}"
    else:
        s = C.inner_sets(k, j, outer, inner)
        train, pred = s["model_train"], s["iv"]
        scope, gate = f"outer{k}_inner{j}", "inner"
        sig_dir = C.INNER_SIG_ROOT / scope
    C.assert_disjoint(train, pred, f"{role}/{scope}: train vs predict")
    C.assert_disjoint(outer[k]["test"], train, f"{role}/{scope}: outer-test child in training")
    if role == "matched85":
        C.assert_disjoint(outer[k]["val"], train, f"matched85/{scope}: PRISM validation child in optimisation")
    return {"train": sorted(train), "pred": sorted(pred), "scope": scope, "gate": gate, "sig_dir": sig_dir}


def load_signals(ids, sig_dir, scope, cohort):
    coh = cohort.set_index("subject_id")
    X, meta = [], []
    for s in ids:
        f = sig_dir / C.signal_name(s, coh.at[s, "video_id"])
        if not f.is_file():
            C.stop(f"{scope}: signal file missing for {s} ({f})")
        z = np.load(f, allow_pickle=False)
        fl = np.asarray(z["flow"], dtype=float)
        if fl.shape != (C.SIGNAL_LEN,) or not np.all(np.isfinite(fl)):
            C.stop(f"{scope}: invalid flow for {s} (shape {fl.shape}, finite {bool(np.all(np.isfinite(fl)))})")
        if str(z["rv2_extractor_id"]) != scope:
            C.stop(f"{s}: signal from extractor {z['rv2_extractor_id']} used for {scope}")
        if abs(float(z["gt"]) - float(coh.at[s, "gt_rr_bpm"])) > 1e-6:
            C.stop(f"{s}: signal gt disagrees with cohort")
        x = RS.prep(fl)                      # finite + exactly N samples -> nothing dropped, padded or cropped
        if x.shape != (RS.N,) or not np.all(np.isfinite(x)):
            C.stop(f"{s}: prep() output invalid")
        X.append(x)
        meta.append({"subject_id": s, "signal_path": str(f.relative_to(C.ROOT)),
                     "extractor_checkpoint_hash": str(z["rv2_extractor_ckpt_sha256"])})
    return np.stack(X).astype(np.float32), pd.DataFrame(meta)


def one_fit(role, k, j, seed, cohort, outer, inner):
    import torch
    import torch.nn as nn
    plan = fit_plan(role, k, j, cohort, outer, inner)
    out = C.OUT / "models" / role / plan["scope"] / f"seed{seed}"
    if (out / "DONE.json").exists():
        print(f"[skip] {role} {plan['scope']} seed{seed} (done)", flush=True)
        return
    if out.exists():
        dest = out.parent / "_failed_attempts" / f"{out.name}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out, dest)
    require_gate(plan["gate"], plan["scope"])
    t0 = time.time()
    Xtr, mtr = load_signals(plan["train"], plan["sig_dir"], plan["scope"], cohort)
    Xte, mte = load_signals(plan["pred"], plan["sig_dir"], plan["scope"], cohort)
    coh = cohort.set_index("subject_id")
    Ytr = np.stack([RS.gauss(float(coh.at[s, "gt_rr_bpm"])) for s in plan["train"]])
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)            # per fit, immediately before model construction
    enc, head = RS.Encoder().to(dev), RS.SalHead().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), LR, weight_decay=WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    idx = np.arange(len(Xtr_t))
    for ep in range(EPOCHS):
        enc.train(); head.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]; opt.zero_grad(); lf(head(enc(Xtr_t[b].unsqueeze(1))), Ytr_t[b]).backward(); opt.step()
    enc.eval(); head.eval()
    binsT = torch.tensor(RS.BINS, device=dev)
    with torch.no_grad():
        sal = head(enc(Xte_t.unsqueeze(1))); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
        pr = (saln * binsT).sum(1).cpu().numpy()
        thr = torch.tensor(coh.loc[plan["pred"], "threshold_bpm"].to_numpy(float), device=dev)
        pb = torch.stack([saln[q, binsT >= thr[q]].sum() for q in range(len(saln))]).cpu().numpy()
        saln_np = saln.cpu().numpy().astype(np.float32)
    if not (np.all(np.isfinite(pr)) and np.all(np.isfinite(pb))):
        C.stop(f"{role} {plan['scope']} seed{seed}: non-finite predictions")
    out.mkdir(parents=True)
    ck = out / "resp_salience_final.pt"
    torch.save({"format_version": RS.CKPT_FORMAT, "model": "RespSalience",
                "encoder_state_dict": {kk: v.cpu() for kk, v in enc.state_dict().items()},
                "head_state_dict": {kk: v.cpu() for kk, v in head.state_dict().items()},
                "config": {"bins_bpm": RS.BINS.tolist(), "fs_hz": RS.FS, "window_samples": RS.N, "channel": "flow",
                           "bandpass_hz": [0.1, 1.7], "ssl_pretrain": False, "epochs": EPOCHS, "seed": seed,
                           "role": role, "scope": plan["scope"], "outer_fold": k, "inner_fold": j,
                           "train_ids_sha256": C.id_hash(plan["train"]), "n_train_signals": len(plan["train"]),
                           "signal_dir": str(plan["sig_dir"].relative_to(C.ROOT)), "weights": "final_epoch"}}, ck)
    ck_sha = C.sha256_file(ck)
    P = coh.loc[plan["pred"]].reset_index()
    df = pd.DataFrame({
        "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
        "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"],
        "pred_rr_bpm": pr, "tachy_score": pb, "model_seed": seed, "extractor_fold": plan["scope"],
        "extractor_checkpoint_hash": mte["extractor_checkpoint_hash"].to_numpy(), "model_checkpoint_hash": ck_sha,
        "signal_path": mte["signal_path"].to_numpy(), "role": role, "inner_fold": "" if j is None else j,
        "age_band": P["age_band"], "sex": P["sex"], "model_train_ids_sha256": C.id_hash(plan["train"]),
        "n_train": len(plan["train"])})[PRED_COLS]
    df.to_csv(out / "predictions.csv", index=False)
    np.savez_compressed(out / "salience_distributions.npz", subject_id=np.array(plan["pred"]), bins_bpm=RS.BINS,
                        saln=saln_np)
    C.write_new_json(out / "DONE.json", {"role": role, "scope": plan["scope"], "seed": seed, "n_train": len(plan["train"]),
                                          "n_pred": len(plan["pred"]), "model_checkpoint_sha256": ck_sha,
                                          "predictions_sha256": C.sha256_file(out / "predictions.csv"),
                                          "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                          "script_sha256": C.sha256_file(Path(__file__)),
                                          "trainer_source_sha256": C.sha256_file(Path(RS.__file__)),
                                          "git_head": C.git_info()["commit"], "torch": torch.__version__})
    print(f"[{role}] {plan['scope']} seed{seed}: n_train={len(plan['train'])} n_pred={len(plan['pred'])} "
          f"{time.time() - t0:.1f}s", flush=True)
    del enc, head, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=ROLES, required=True)
    ap.add_argument("--outer", default="0,1,2,3,4")
    ap.add_argument("--inner", default="0,1,2,3")
    ap.add_argument("--seeds", default="")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()] or ([0] if a.role == "repeat" else [0, 1, 2, 3, 4, 5])
    if a.role == "repeat" and seeds != [0]:
        C.stop("the repeat role is seed 0 only")
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    inner = C.load_inner_folds() if a.role == "inner" else None
    for k in [int(x) for x in a.outer.split(",")]:
        for j in ([int(x) for x in a.inner.split(",")] if a.role == "inner" else [None]):
            for seed in seeds:
                one_fit(a.role, k, j, seed, cohort, outer, inner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
