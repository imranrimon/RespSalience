"""Addendum A4: fine-tune the NCHSDB-pretrained RespSalience network on each outer fold (5 folds x seeds 0-5 = 30 fits).

Identical to the PRIMARY role (rv2_train_salience.py: same subjects, fold-specific clean flow, RS.prep, BCE on the
Gaussian target, Adam lr 1e-3, weight decay 1e-4, batch 16, 70 epochs, final-epoch weights, read-out, schema,
fit_plan and load_signals reused unchanged), except that after RS.set_seed(seed) constructs the network, the
encoder and head weights are replaced by the pretrained ones (addendum_A4/pretrained/rs_nchsdb_pretrained.pt,
verified against its DONE.json hash). The seed therefore fixes the same batch order as the primary seed, so the
from-scratch primary is the architecture- and schedule-matched control.

    python scripts/rerun_v2/rv2_train_pretrained.py            # 30 fits -> outputs/rerun_cleanouter_v2/models/pretrained/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import rv2_common as C        # noqa: E402
import rv2_train_salience as T  # noqa: E402
from rv2_signal_gate import require_gate  # noqa: E402
import train_resp_salience_ssl as RS      # noqa: E402

ROLE = "pretrained"
SEEDS = [0, 1, 2, 3, 4, 5]
PRE_DIR = C.OUT / "addendum_A4" / "pretrained"


def load_pretrained(pre_dir: Path):
    import torch
    ck = pre_dir / "rs_nchsdb_pretrained.pt"
    done = json.load(open(pre_dir / "DONE.json", encoding="utf-8"))
    sha = C.sha256_file(ck)
    if sha != done["checkpoint_sha256"]:
        C.stop("pretrained checkpoint hash differs from its DONE record")
    return torch.load(ck, map_location="cpu", weights_only=False), sha


def one_fit(k, seed, cohort, outer, pre, pre_sha):
    import torch
    import torch.nn as nn
    plan = T.fit_plan("primary", k, None, cohort, outer, None)
    out = C.OUT / "models" / ROLE / plan["scope"] / f"seed{seed}"
    if (out / "DONE.json").exists():
        print(f"[skip] {ROLE} {plan['scope']} seed{seed} (done)", flush=True); return
    if out.exists():
        dest = out.parent / "_failed_attempts" / f"{out.name}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True); os.replace(out, dest)
    require_gate(plan["gate"], plan["scope"])
    t0 = time.time()
    Xtr, _ = T.load_signals(plan["train"], plan["sig_dir"], plan["scope"], cohort)
    Xte, mte = T.load_signals(plan["pred"], plan["sig_dir"], plan["scope"], cohort)
    coh = cohort.set_index("subject_id")
    Ytr = np.stack([RS.gauss(float(coh.at[s, "gt_rr_bpm"])) for s in plan["train"]])
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)
    enc, head = RS.Encoder().to(dev), RS.SalHead().to(dev)
    enc.load_state_dict(pre["encoder_state_dict"]); head.load_state_dict(pre["head_state_dict"])
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    idx = np.arange(len(Xtr_t))
    for ep in range(T.EPOCHS):
        enc.train(); head.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]; opt.zero_grad(); lf(head(enc(Xtr_t[b].unsqueeze(1))), Ytr_t[b]).backward(); opt.step()
    enc.eval(); head.eval()
    binsT = torch.tensor(RS.BINS, device=dev)
    with torch.no_grad():
        sal = head(enc(Xte_t.unsqueeze(1))); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
        pr = (saln * binsT).sum(1).cpu().numpy()
        thr = torch.tensor(coh.loc[plan["pred"], "threshold_bpm"].to_numpy(float), device=dev)
        pb = torch.stack([saln[q, binsT >= thr[q]].sum() for q in range(len(saln))]).cpu().numpy()
    if not (np.all(np.isfinite(pr)) and np.all(np.isfinite(pb))):
        C.stop(f"{ROLE} {plan['scope']} seed{seed}: non-finite predictions")
    out.mkdir(parents=True)
    ck = out / "resp_salience_pretrained_final.pt"
    torch.save({"format_version": RS.CKPT_FORMAT, "model": "RespSalience fine-tuned from NCHSDB pretraining (addendum A4)",
                "encoder_state_dict": {kk: v.cpu() for kk, v in enc.state_dict().items()},
                "head_state_dict": {kk: v.cpu() for kk, v in head.state_dict().items()},
                "config": {"pretrained_checkpoint_sha256": pre_sha, "epochs": T.EPOCHS, "seed": seed, "role": ROLE,
                           "scope": plan["scope"], "outer_fold": k, "train_ids_sha256": C.id_hash(plan["train"]),
                           "weights": "final_epoch"}}, ck)
    ck_sha = C.sha256_file(ck)
    P = coh.loc[plan["pred"]].reset_index()
    df = pd.DataFrame({
        "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
        "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"],
        "pred_rr_bpm": pr, "tachy_score": pb, "model_seed": seed, "extractor_fold": plan["scope"],
        "extractor_checkpoint_hash": mte["extractor_checkpoint_hash"].to_numpy(), "model_checkpoint_hash": ck_sha,
        "signal_path": mte["signal_path"].to_numpy(), "role": ROLE, "inner_fold": "",
        "age_band": P["age_band"], "sex": P["sex"], "model_train_ids_sha256": C.id_hash(plan["train"]),
        "n_train": len(plan["train"])})[T.PRED_COLS]
    df.to_csv(out / "predictions.csv", index=False)
    C.write_new_json(out / "DONE.json", {"role": ROLE, "scope": plan["scope"], "seed": seed, "n_train": len(plan["train"]),
                                          "n_pred": len(plan["pred"]), "pretrained_checkpoint_sha256": pre_sha,
                                          "model_checkpoint_sha256": ck_sha,
                                          "predictions_sha256": C.sha256_file(out / "predictions.csv"),
                                          "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                          "script_sha256": C.sha256_file(Path(__file__)), "git_head": C.git_info()["commit"],
                                          "torch": torch.__version__})
    print(f"[{ROLE}] {plan['scope']} seed{seed}: n_train={len(plan['train'])} {time.time() - t0:.1f}s", flush=True)
    del enc, head, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    if not set(seeds) <= set(SEEDS):
        C.stop(f"addendum A4 pre-registers seeds {SEEDS} only")
    pre, pre_sha = load_pretrained(PRE_DIR)
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    for k in [int(x) for x in a.outer.split(",")]:
        for seed in seeds:
            one_fit(k, seed, cohort, outer, pre, pre_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
