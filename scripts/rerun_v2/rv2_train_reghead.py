"""Addendum A1.5 (analysis_protocol_addendum_A1.yaml): regression-head control for RespSalience.

Same encoder (train_resp_salience_ssl.Encoder, imported unchanged), same subjects, fold-specific clean flow,
RS.prep, optimiser, batch size, epochs, final-epoch weights and per-fit seeding as the PRIMARY role
(rv2_train_salience.py, whose fit_plan and load_signals are reused unchanged). Only the head and the loss
differ: a scalar head (global average pool -> Linear(128, 1), i.e. SalHead with one output and no sigmoid)
trained with L1 loss on the respiratory rate, z-scored with the fit's own training-set mean and SD.

tachy_score is written empty (NaN): a regression model has no distributional score. The addendum analysis
scores it by the rate margin pred_rr_bpm - threshold_bpm and decides by the WHO rate rule.

    python scripts/rerun_v2/rv2_train_reghead.py                 # 5 outer folds x seeds 0-5 = 30 fits
    python scripts/rerun_v2/rv2_train_reghead.py --outer 0 --seeds 0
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
import rv2_train_salience as T  # noqa: E402  (fit_plan, load_signals, EPOCHS, BATCH, LR, WD, PRED_COLS)
from rv2_signal_gate import require_gate  # noqa: E402
import train_resp_salience_ssl as RS      # noqa: E402

ROLE = "reghead"
SEEDS = [0, 1, 2, 3, 4, 5]


def make_head():
    import torch.nn as nn

    class RegHead(nn.Module):
        def __init__(s):
            super().__init__(); s.pool = nn.AdaptiveAvgPool1d(1); s.fc = nn.Linear(128, 1)

        def forward(s, z):
            return s.fc(s.pool(z).squeeze(-1)).squeeze(-1)
    return RegHead()


def one_fit(k, seed, cohort, outer):
    import torch
    import torch.nn as nn
    plan = T.fit_plan("primary", k, None, cohort, outer, None)          # identical subject sets to the primary role
    out = C.OUT / "models" / ROLE / plan["scope"] / f"seed{seed}"
    if (out / "DONE.json").exists():
        print(f"[skip] {ROLE} {plan['scope']} seed{seed} (done)", flush=True)
        return
    if out.exists():
        dest = out.parent / "_failed_attempts" / f"{out.name}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out, dest)
    require_gate(plan["gate"], plan["scope"])
    t0 = time.time()
    Xtr, _ = T.load_signals(plan["train"], plan["sig_dir"], plan["scope"], cohort)
    Xte, mte = T.load_signals(plan["pred"], plan["sig_dir"], plan["scope"], cohort)
    coh = cohort.set_index("subject_id")
    ytr = coh.loc[plan["train"], "gt_rr_bpm"].to_numpy(float)
    mu, sd = float(ytr.mean()), float(ytr.std())
    if not (np.isfinite(mu) and sd > 0):
        C.stop(f"{ROLE} {plan['scope']}: degenerate training target (mean {mu}, sd {sd})")
    ztr = ((ytr - mu) / sd).astype(np.float32)
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)            # per fit, immediately before model construction (as primary)
    enc, head = RS.Encoder().to(dev), make_head().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    lf = nn.L1Loss()
    Xtr_t, Ztr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(ztr, device=dev), torch.tensor(Xte, device=dev))
    idx = np.arange(len(Xtr_t))
    for ep in range(T.EPOCHS):
        enc.train(); head.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]; opt.zero_grad(); lf(head(enc(Xtr_t[b].unsqueeze(1))), Ztr_t[b]).backward(); opt.step()
    enc.eval(); head.eval()
    with torch.no_grad():
        pr = head(enc(Xte_t.unsqueeze(1))).cpu().numpy().astype(float) * sd + mu
    if not np.all(np.isfinite(pr)):
        C.stop(f"{ROLE} {plan['scope']} seed{seed}: non-finite predictions")
    out.mkdir(parents=True)
    ck = out / "reghead_final.pt"
    torch.save({"format_version": RS.CKPT_FORMAT, "model": "RespSalience-encoder regression-head control (addendum A1.5)",
                "encoder_state_dict": {kk: v.cpu() for kk, v in enc.state_dict().items()},
                "head_state_dict": {kk: v.cpu() for kk, v in head.state_dict().items()},
                "config": {"fs_hz": RS.FS, "window_samples": RS.N, "channel": "flow", "bandpass_hz": [0.1, 1.7],
                           "head": "AdaptiveAvgPool1d(1) -> Linear(128, 1)", "loss": "L1 on z-scored gt_rr_bpm",
                           "target_mean_bpm": mu, "target_sd_bpm": sd, "epochs": T.EPOCHS, "batch": T.BATCH, "lr": T.LR,
                           "weight_decay": T.WD, "seed": seed, "role": ROLE, "scope": plan["scope"], "outer_fold": k,
                           "train_ids_sha256": C.id_hash(plan["train"]), "n_train_signals": len(plan["train"]),
                           "signal_dir": str(plan["sig_dir"].relative_to(C.ROOT)), "weights": "final_epoch"}}, ck)
    ck_sha = C.sha256_file(ck)
    P = coh.loc[plan["pred"]].reset_index()
    df = pd.DataFrame({
        "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
        "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"],
        "pred_rr_bpm": pr, "tachy_score": np.nan, "model_seed": seed, "extractor_fold": plan["scope"],
        "extractor_checkpoint_hash": mte["extractor_checkpoint_hash"].to_numpy(), "model_checkpoint_hash": ck_sha,
        "signal_path": mte["signal_path"].to_numpy(), "role": ROLE, "inner_fold": "",
        "age_band": P["age_band"], "sex": P["sex"], "model_train_ids_sha256": C.id_hash(plan["train"]),
        "n_train": len(plan["train"])})[T.PRED_COLS]
    df.to_csv(out / "predictions.csv", index=False)
    C.write_new_json(out / "DONE.json", {"role": ROLE, "scope": plan["scope"], "seed": seed, "n_train": len(plan["train"]),
                                          "n_pred": len(plan["pred"]), "target_mean_bpm": mu, "target_sd_bpm": sd,
                                          "model_checkpoint_sha256": ck_sha,
                                          "predictions_sha256": C.sha256_file(out / "predictions.csv"),
                                          "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                          "script_sha256": C.sha256_file(Path(__file__)),
                                          "trainer_source_sha256": C.sha256_file(Path(RS.__file__)),
                                          "git_head": C.git_info()["commit"], "torch": torch.__version__})
    print(f"[{ROLE}] {plan['scope']} seed{seed}: n_train={len(plan['train'])} n_pred={len(plan['pred'])} "
          f"{time.time() - t0:.1f}s", flush=True)
    del enc, head, Xtr_t, Ztr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    if not set(seeds) <= set(SEEDS):
        C.stop(f"addendum A1.5 pre-registers seeds {SEEDS} only")
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    for k in [int(x) for x in a.outer.split(",")]:
        for seed in seeds:
            one_fit(k, seed, cohort, outer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
