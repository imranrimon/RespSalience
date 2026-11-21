"""Addendum A4: pretrain the RespSalience network on NCHSDB infant thoracic-belt windows (one run, no Pediatric-RR data).

Network, grid, Gaussian target (s = 2 bins), BCE loss and preprocessing (RS.prep) are imported unchanged from
scripts/train_resp_salience_ssl.py, so the pretrained weights load directly into the primary architecture.
Data: addendum_A4/nchsdb_windows.npz (rv2_nchsdb_windows.py). Nights are split 60 / rest by SHA-256 order
('rv2-nchsdb-v1|record'); the held-out nights are monitored only (final-epoch weights are kept).
Each epoch, every training window is used once at one compression factor f: f = 1 with probability 0.5 when its
f = 1 label is valid, otherwise f drawn uniformly from its valid factors; input = the first round(1440 f) samples
linearly resampled to 1440, then RS.prep; target = RS.gauss(label_f). Adam lr 1e-3, weight decay 1e-4, batch 64,
20 epochs, RS.set_seed(0, deterministic=True), numpy default_rng(0) for the factor draws and batch order.

    python scripts/rerun_v2/rv2_pretrain_nchsdb.py       # -> outputs/rerun_cleanouter_v2/addendum_A4/pretrained/
    ... --data-dir <dir> --out <dir> --epochs N           (testing only)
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
import train_resp_salience_ssl as RS  # noqa: E402

SALT = "rv2-nchsdb-v1"
N_TRAIN_NIGHTS = 60
FACTORS = (1.0, 1.25, 1.5, 1.75, 2.0)
EPOCHS, BATCH, LR, WD, SEED = 20, 64, 1e-3, 1e-4, 0


def make_input(x2880: np.ndarray, f: float) -> np.ndarray:
    m = int(round(1440 * f)); seg = np.asarray(x2880[:m], float)
    return RS.prep(np.interp(np.linspace(0, m - 1, RS.N), np.arange(m), seg))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(C.OUT / "addendum_A4"))
    ap.add_argument("--out", default=str(C.OUT / "addendum_A4" / "pretrained"))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    out = Path(a.out)
    real = out.resolve() == (C.OUT / "addendum_A4" / "pretrained").resolve()
    if real and a.epochs != EPOCHS:
        C.stop("the pre-registered pretraining uses 20 epochs")
    if (out / "DONE.json").exists():
        print(f"[skip] {out} done", flush=True); return 0
    import torch
    import torch.nn as nn
    dd = Path(a.data_dir)
    z = np.load(dd / "nchsdb_windows.npz", allow_pickle=False)
    meta = pd.read_csv(dd / "nchsdb_windows.csv")
    X = z["X"]
    if len(X) != len(meta) or not (z["record_id"].astype(str) == meta["record_id"].astype(str).to_numpy()).all():
        C.stop("nchsdb_windows.npz and .csv disagree")
    L = np.stack([meta[f"label_f{f:g}"].to_numpy(float) for f in FACTORS], 1)       # (n, 5), NaN = invalid
    nights = sorted(meta["record_id"].astype(str).unique(), key=lambda r: C.sha256_text(f"{SALT}|{r}"))
    train_n = set(nights[:N_TRAIN_NIGHTS]) if len(nights) > N_TRAIN_NIGHTS else set(nights[:-1])
    is_tr = meta["record_id"].astype(str).isin(train_n).to_numpy()
    tr_idx, va_idx = np.flatnonzero(is_tr), np.flatnonzero(~is_tr & np.isfinite(L[:, 0]))
    if len(tr_idx) == 0 or len(va_idx) == 0:
        C.stop("empty pretraining or monitoring split")
    rng = np.random.default_rng(SEED)
    dev = RS.DEV
    RS.set_seed(SEED, deterministic=True)
    enc, head = RS.Encoder().to(dev), RS.SalHead().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), LR, weight_decay=WD)
    lf = nn.BCELoss(); binsT = torch.tensor(RS.BINS, device=dev, dtype=torch.float32)
    Xva = torch.tensor(np.stack([make_input(X[i], 1.0) for i in va_idx]), device=dev).unsqueeze(1)
    Yva = L[va_idx, 0]
    hist, t0 = [], time.time()
    for ep in range(a.epochs):
        enc.train(); head.train()
        order = rng.permutation(tr_idx); fac = np.empty(len(order))
        for q, i in enumerate(order):
            valid = np.flatnonzero(np.isfinite(L[i]))
            fac[q] = 0 if (0 in valid and rng.random() < 0.5) else rng.choice(valid)
        tot = 0.0
        for s in range(0, len(order), BATCH):
            ii, ff = order[s:s + BATCH], fac[s:s + BATCH].astype(int)
            xb = torch.tensor(np.stack([make_input(X[i], FACTORS[f]) for i, f in zip(ii, ff)]), device=dev).unsqueeze(1)
            yb = torch.tensor(np.stack([RS.gauss(L[i, f]) for i, f in zip(ii, ff)]), device=dev)
            opt.zero_grad(); loss = lf(head(enc(xb)), yb); loss.backward(); opt.step(); tot += loss.item() * len(ii)
        enc.eval(); head.eval()
        with torch.no_grad():
            sal = head(enc(Xva)); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
            mae = float(np.abs((saln * binsT).sum(1).cpu().numpy() - Yva).mean())
        hist.append({"epoch": ep, "train_bce": tot / len(order), "monitor_mae_bpm_f1": mae,
                     "factor_share": {f"{FACTORS[k]:g}": float(np.mean(fac == k)) for k in range(len(FACTORS))}})
        print(f"epoch {ep}: train BCE {tot / len(order):.4f}  monitor MAE {mae:.2f} bpm  ({time.time() - t0:.0f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "rs_nchsdb_pretrained.pt"
    torch.save({"format_version": RS.CKPT_FORMAT, "model": "RespSalience pretrained on NCHSDB thoracic belt (addendum A4)",
                "encoder_state_dict": {k: v.cpu() for k, v in enc.state_dict().items()},
                "head_state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
                "config": {"bins_bpm": RS.BINS.tolist(), "fs_hz": RS.FS, "window_samples": RS.N, "factors": FACTORS,
                           "epochs": a.epochs, "batch": BATCH, "lr": LR, "weight_decay": WD, "seed": SEED,
                           "train_nights": sorted(train_n), "n_train_windows": int(len(tr_idx)),
                           "n_monitor_windows": int(len(va_idx)), "weights": "final_epoch"}}, ck)
    with open(out / "pretrain_history.json", "w", encoding="utf-8") as h:
        json.dump(hist, h, indent=1)
    C.write_new_json(out / "DONE.json", {"checkpoint_sha256": C.sha256_file(ck), "epochs": a.epochs,
                                          "n_train_windows": int(len(tr_idx)), "n_monitor_windows": int(len(va_idx)),
                                          "final_monitor_mae_bpm": hist[-1]["monitor_mae_bpm_f1"],
                                          "windows_npz_sha256": C.sha256_file(dd / "nchsdb_windows.npz"),
                                          "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                          "script_sha256": C.sha256_file(Path(__file__)), "git_head": C.git_info()["commit"],
                                          "torch": torch.__version__})
    print(f"saved {ck}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
