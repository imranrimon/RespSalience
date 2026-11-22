"""Addendum A7: the extended RespSalience (analysis_protocol_addendum_A7.yaml). One process trains one configuration.

Configuration = three on/off bits "C1 C2 C3":
  C1 decision-point supervision  (+ BCE on the mass at or above the child's WHO cut-off)
  C2 harmonic-aware input        (4 x 169 harmonic spectrum branch added to the salience logits)
  C3 rate-shift augmentation     (time-warp by s in [0.8, 1.25], label moved to rate x s)
"000" runs the frozen RespSalience code path exactly (rv2_train_salience.fit_plan / load_signals, RS.Encoder /
RS.SalHead, same optimiser, same shuffling), which rv2_addendum_a7.py select verifies against the frozen inner fits.

    python scripts/rerun_v2/rv2_train_a7.py --role inner --config 101        # 20 inner folds x 6 seeds
    python scripts/rerun_v2/rv2_train_a7.py --role outer --config auto       # the configuration A7 selected (or none)
Every fit writes predictions.csv (with mean, median and peak rate read-outs), salience_distributions.npz and DONE.json;
an existing DONE fit is skipped, a partial one is moved to _failed_attempts/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np                 # noqa: E402
import pandas as pd                # noqa: E402
import rv2_common as C             # noqa: E402
import rv2_train_salience as T     # noqa: E402  (frozen: fit_plan, load_signals, LR, WD, BATCH, EPOCHS, PRED_COLS, RS)

RS = T.RS
CONFIGS = tuple(f"{i:03b}" for i in range(8))          # "000" ... "111" (bits C1 C2 C3)
HARMONICS = (0.5, 1.0, 2.0, 3.0)
N_FFT = 16384
WARP_LO, WARP_HI, WARP_P = 0.8, 1.25, 0.5
LAMBDA_C1 = 1.0
EXTRA_COLS = ["pred_rr_median_bpm", "pred_rr_peak_bpm", "a7_config"]


def flags(cfg: str) -> dict:
    if cfg not in CONFIGS:
        C.stop(f"A7: unknown configuration {cfg!r}")
    return {"C1": cfg[0] == "1", "C2": cfg[1] == "1", "C3": cfg[2] == "1"}


def load_raw(ids, sig_dir, cohort):
    """Raw extractor flow (files already validated by T.load_signals)."""
    coh = cohort.set_index("subject_id")
    return np.stack([np.asarray(np.load(sig_dir / C.signal_name(s, coh.at[s, "video_id"]), allow_pickle=False)["flow"],
                                dtype=np.float32) for s in ids])


def readouts(saln: np.ndarray):
    """mean (frozen), median (smallest grid rate whose cumulative mass reaches 0.5), peak (grid argmax)."""
    bins = RS.BINS
    mean = (saln * bins).sum(1)
    cdf = np.cumsum(saln, 1)
    median = bins[np.argmax(cdf >= 0.5 - 1e-12, axis=1)]
    peak = bins[np.argmax(saln, 1)]
    return mean, median.astype(float), peak.astype(float)


def build(dev, use_c2):
    import torch.nn as nn

    class HarmBranch(nn.Module):
        def __init__(s):
            super().__init__()
            s.net = nn.Sequential(nn.Conv1d(len(HARMONICS), 16, 9, padding=4), nn.ReLU(),
                                  nn.Conv1d(16, 16, 9, padding=4), nn.ReLU(), nn.Conv1d(16, 1, 1))

        def forward(s, h):
            return s.net(h).squeeze(1)
    enc, head = RS.Encoder().to(dev), RS.SalHead().to(dev)      # constructed first: identical init to the frozen fit
    harm = HarmBranch().to(dev) if use_c2 else None
    return enc, head, harm


def harmonic_features(raw, dev):
    """(B, 1440) raw flow -> (B, 4, 169) log harmonic spectrum on the output rate grid."""
    import torch
    x = raw - raw.mean(1, keepdim=True)
    t = torch.arange(x.shape[1], device=dev, dtype=x.dtype)
    tc = t - t.mean()
    slope = (x * tc).sum(1, keepdim=True) / (tc * tc).sum()
    x = x - slope * tc                                            # linear detrend
    x = x / (x.std(1, keepdim=True) + 1e-8)
    x = x * torch.hann_window(x.shape[1], periodic=False, device=dev, dtype=x.dtype)
    P = torch.fft.rfft(x, n=N_FFT).abs() ** 2
    P = torch.log1p(P / (P.median(1, keepdim=True).values + 1e-12))
    bins = torch.tensor(RS.BINS, device=dev, dtype=x.dtype)
    feats = []
    for h in HARMONICS:
        fi = h * bins / 60.0 * N_FFT / RS.FS                      # fractional rfft index
        i0 = fi.floor().long(); w = (fi - i0)
        feats.append(P[:, i0] * (1 - w) + P[:, i0 + 1] * w)
    return torch.stack(feats, 1)


def warp(x, s):
    """x (B, L), s (B,): x'(i) = x(i s), positions mirrored into [0, L-1], linear interpolation."""
    import torch
    L = x.shape[1]
    pos = torch.arange(L, device=x.device, dtype=x.dtype)[None, :] * s[:, None]
    per = 2 * (L - 1)
    pos = torch.remainder(pos, per)
    pos = torch.where(pos > L - 1, per - pos, pos)
    i0 = pos.floor().long().clamp(0, L - 2); w = pos - i0
    return x.gather(1, i0) * (1 - w) + x.gather(1, i0 + 1) * w


def out_dir(role, cfg, scope, seed) -> Path:
    base = C.OUT / "models" / ("a7" if role == "inner" else "a7_outer") / f"cfg{cfg}"
    return base / scope / f"seed{seed}"


def one_fit(role, k, j, seed, cfg, cohort, outer, inner):
    import torch
    import torch.nn as nn
    fl = flags(cfg)
    plan = T.fit_plan("inner" if role == "inner" else "primary", k, j, cohort, outer, inner)
    out = out_dir(role, cfg, plan["scope"], seed)
    if (out / "DONE.json").exists():
        print(f"[skip] A7 cfg{cfg} {plan['scope']} seed{seed} (done)", flush=True)
        return
    if out.exists():
        dest = out.parent / "_failed_attempts" / f"{out.name}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out, dest)
    T.require_gate(plan["gate"], plan["scope"])
    t0 = time.time()
    Xtr, mtr = T.load_signals(plan["train"], plan["sig_dir"], plan["scope"], cohort)
    Xte, mte = T.load_signals(plan["pred"], plan["sig_dir"], plan["scope"], cohort)
    coh = cohort.set_index("subject_id")
    rr_tr = coh.loc[plan["train"], "gt_rr_bpm"].to_numpy(float)
    thr_tr = coh.loc[plan["train"], "threshold_bpm"].to_numpy(float)
    Ytr = np.stack([RS.gauss(float(r)) for r in rr_tr])         # frozen targets (used whenever C3 is off)
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)                        # per fit, immediately before model construction
    enc, head, harm = build(dev, fl["C2"])
    params = list(enc.parameters()) + list(head.parameters()) + (list(harm.parameters()) if harm is not None else [])
    opt = torch.optim.Adam(params, T.LR, weight_decay=T.WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    binsT = torch.tensor(RS.BINS, device=dev, dtype=Xtr_t.dtype)
    rr_t = torch.tensor(rr_tr, device=dev, dtype=Xtr_t.dtype); thr_t = torch.tensor(thr_tr, device=dev, dtype=Xtr_t.dtype)
    if fl["C2"]:
        Rtr_t = torch.tensor(load_raw(plan["train"], plan["sig_dir"], cohort), device=dev)
        Rte_t = torch.tensor(load_raw(plan["pred"], plan["sig_dir"], cohort), device=dev)
        Htr_static = harmonic_features(Rtr_t, dev)
    gen = torch.Generator().manual_seed(int(seed) * 100003 + int(k) * 101 + (int(j) if j is not None else 99))

    def forward(xb, hb):
        if harm is None:
            return head(enc(xb.unsqueeze(1)))                    # frozen path
        z = head.pool(enc(xb.unsqueeze(1))).squeeze(-1)
        return torch.sigmoid(head.fc(z) + harm(hb))

    idx = np.arange(len(Xtr_t))
    for ep in range(T.EPOCHS):
        enc.train(); head.train()
        if harm is not None:
            harm.train()
        np.random.shuffle(idx)
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]
            bt = torch.as_tensor(b, device=dev)
            xb, hb, rrb, thrb = Xtr_t[bt], None, rr_t[bt], thr_t[bt]
            if fl["C3"]:
                coin = torch.rand(len(b), generator=gen) < WARP_P
                s = torch.exp(torch.empty(len(b)).uniform_(np.log(WARP_LO), np.log(WARP_HI), generator=gen))
                s = torch.where(coin, s, torch.ones_like(s)).to(dev, dtype=xb.dtype)
                xb = warp(xb, s); rrb = rrb * s
                target = torch.exp(-0.5 * ((binsT[None, :] - rrb[:, None]) / 2.0) ** 2)
                if harm is not None:
                    hb = harmonic_features(warp(Rtr_t[bt], s), dev)
            else:
                target = Ytr_t[bt]
                if harm is not None:
                    hb = Htr_static[bt]
            opt.zero_grad()
            sal = forward(xb, hb)
            loss = lf(sal, target)
            if fl["C1"]:
                p = (sal * (binsT[None, :] >= thrb[:, None])).sum(1) / (sal.sum(1) + 1e-8)
                loss = loss + LAMBDA_C1 * lf(p.clamp(1e-6, 1 - 1e-6), (rrb >= thrb).to(sal.dtype))
            loss.backward(); opt.step()
    enc.eval(); head.eval()
    if harm is not None:
        harm.eval()
    with torch.no_grad():
        sal = forward(Xte_t, harmonic_features(Rte_t, dev) if harm is not None else None)
        saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
        thr = torch.tensor(coh.loc[plan["pred"], "threshold_bpm"].to_numpy(float), device=dev)
        pb = torch.stack([saln[q, binsT >= thr[q]].sum() for q in range(len(saln))]).cpu().numpy()
        saln_np = saln.cpu().numpy().astype(np.float64)
    mean, median, peak = readouts(saln_np)
    if not all(np.all(np.isfinite(v)) for v in (mean, median, peak, pb)):
        C.stop(f"A7 cfg{cfg} {plan['scope']} seed{seed}: non-finite predictions")
    out.mkdir(parents=True)
    ck = out / "a7_final.pt"
    torch.save({"model": "RespSalience-A7", "config": cfg, "flags": fl,
                "encoder_state_dict": {kk: v.cpu() for kk, v in enc.state_dict().items()},
                "head_state_dict": {kk: v.cpu() for kk, v in head.state_dict().items()},
                "harm_state_dict": ({kk: v.cpu() for kk, v in harm.state_dict().items()} if harm is not None else None),
                "settings": {"lambda_c1": LAMBDA_C1, "harmonics": HARMONICS, "n_fft": N_FFT, "warp": [WARP_LO, WARP_HI, WARP_P],
                             "epochs": T.EPOCHS, "seed": seed, "scope": plan["scope"],
                             "train_ids_sha256": C.id_hash(plan["train"])}}, ck)
    ck_sha = C.sha256_file(ck)
    P = coh.loc[plan["pred"]].reset_index()
    df = pd.DataFrame({
        "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
        "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"],
        "pred_rr_bpm": mean, "tachy_score": pb, "model_seed": seed, "extractor_fold": plan["scope"],
        "extractor_checkpoint_hash": mte["extractor_checkpoint_hash"].to_numpy(), "model_checkpoint_hash": ck_sha,
        "signal_path": mte["signal_path"].to_numpy(), "role": f"a7_{role}", "inner_fold": "" if j is None else j,
        "age_band": P["age_band"], "sex": P["sex"], "model_train_ids_sha256": C.id_hash(plan["train"]),
        "n_train": len(plan["train"]), "pred_rr_median_bpm": median, "pred_rr_peak_bpm": peak, "a7_config": cfg})
    df = df[T.PRED_COLS + EXTRA_COLS]
    df.to_csv(out / "predictions.csv", index=False)
    np.savez_compressed(out / "salience_distributions.npz", subject_id=np.array(plan["pred"]), bins_bpm=RS.BINS,
                        saln=saln_np.astype(np.float32))
    C.write_new_json(out / "DONE.json", {"role": f"a7_{role}", "config": cfg, "flags": fl, "scope": plan["scope"], "seed": seed,
                                          "n_train": len(plan["train"]), "n_pred": len(plan["pred"]),
                                          "model_checkpoint_sha256": ck_sha,
                                          "predictions_sha256": C.sha256_file(out / "predictions.csv"),
                                          "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                          "script_sha256": C.sha256_file(Path(__file__)),
                                          "git_head": C.git_info()["commit"], "torch": torch.__version__})
    print(f"[A7 cfg{cfg}] {plan['scope']} seed{seed}: n_train={len(plan['train'])} n_pred={len(plan['pred'])} "
          f"{time.time() - t0:.1f}s", flush=True)
    del enc, head, harm, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["inner", "outer"], required=True)
    ap.add_argument("--config", required=True, help="3-bit configuration, or 'auto' (outer: the A7 selection)")
    ap.add_argument("--outer", default="0,1,2,3,4")
    ap.add_argument("--inner", default="0,1,2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    a = ap.parse_args()
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    inner = C.load_inner_folds() if a.role == "inner" else None
    seeds = [int(s) for s in a.seeds.split(",")]
    cfg = a.config
    if a.role == "outer":
        if cfg != "auto":
            C.stop("the outer role trains only the configuration A7 selected (--config auto)")
        sel = C.OUT / "addendum_A7" / "selection.json"
        if not sel.is_file():
            C.stop(f"{sel} missing: run rv2_addendum_a7.py select first")
        cfg = json.loads(sel.read_text(encoding="utf-8"))["selected_config"]
        marker = C.OUT / "models" / "a7_outer" / "ALL_DONE.json"
        if cfg is None:
            if not marker.exists():
                marker.parent.mkdir(parents=True, exist_ok=True)
                C.write_new_json(marker, {"selected_config": None, "fits": 0, "finished_utc": C.now_utc(),
                                          "reason": "A7 selection found no improvement on the inner folds"})
            print("A7: nothing selected; no outer fits", flush=True)
            return 0
    else:
        flags(cfg)
    for k in [int(x) for x in a.outer.split(",")]:
        for j in ([int(x) for x in a.inner.split(",")] if a.role == "inner" else [None]):
            for seed in seeds:
                one_fit(a.role, k, j, seed, cfg, cohort, outer, inner)
    if a.role == "outer" and a.outer == "0,1,2,3,4" and a.seeds == "0,1,2,3,4,5":
        marker = C.OUT / "models" / "a7_outer" / "ALL_DONE.json"
        if not marker.exists():
            C.write_new_json(marker, {"selected_config": cfg, "fits": 30, "finished_utc": C.now_utc()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
