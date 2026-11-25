"""The example child's registered outputs for the schematic figures (Figs. 2-4, version 2).

Everything is read from the clean-outer v2 rerun and checked against the registered predictions before a figure
may use it:
  waveform      data/pedrr_signals_learned_outerfold/fold{k}/<child>.npz ('flow'; rv2_scope must be 'test')
  salience      models/primary/outer{k}/seed{0..5}/salience_distributions.npz (normalised s~(r), 169 bins)
  ensemble      predictions/primary_ensemble/primary_ensemble.csv (pred_rr_bpm, tachy_score)
  cut-off       selected_thresholds.csv (ensemble full_6seed, the child's outer fold and age band: op_cutoff)
  decision      predictions/primary_ensemble/nested_decisions_full_6seed.csv (op_positive)
The ensemble averages the six per-seed rates and, separately, the six per-seed scores (169-bin outputs are never
averaged in the analysis).  Both are linear in s~(r), so the mean of the six normalised salience vectors has exactly
the ensemble's rate as its mean and the ensemble's score as its mass at or above the WHO cut-off; the figures show
that mean and this module stops if either identity fails.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RERUN = ROOT / "outputs" / "rerun_cleanouter_v2"
SIG = ROOT / "data" / "pedrr_signals_learned_outerfold"


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_example(subject: str = "ID-1323", video: str = "100-4914") -> dict:
    ens = [r for r in _rows(RERUN / "predictions" / "primary_ensemble" / "primary_ensemble.csv")
           if r["subject_id"] == subject and r["video_id"] == video]
    if len(ens) != 1:
        raise SystemExit(f"{subject}/{video}: expected one registered ensemble prediction, found {len(ens)}")
    e = ens[0]
    k, band, thr = int(e["fold"]), e["age_band"], float(e["threshold_bpm"])

    z = np.load(SIG / f"fold{k}" / f"Pediatric-RR_{subject}_{video}.npz", allow_pickle=False)
    if str(z["rv2_scope"]) != "test":
        raise SystemExit(f"{subject}: fold {k} signal is not its outer-test signal")
    x = np.asarray(z["flow"], float)
    if x.shape != (1440,) or not np.isfinite(x).all():
        raise SystemExit(f"{subject}: expected 1,440 finite flow samples")
    if abs(float(z["gt"]) - float(e["gt_rr_bpm"])) > 1e-9:
        raise SystemExit(f"{subject}: reference rate differs between the signal file and the predictions")

    sal, bins = [], None
    for s in range(6):
        d = np.load(RERUN / "models" / "primary" / f"outer{k}" / f"seed{s}" / "salience_distributions.npz")
        ids = [str(v) for v in d["subject_id"]]
        hit = [i for i, v in enumerate(ids) if v == subject]
        if len(hit) != 1:
            raise SystemExit(f"{subject}: found {len(hit)} salience rows in outer{k}/seed{s}")
        b = np.asarray(d["bins_bpm"], float)
        if bins is not None and not np.array_equal(b, bins):
            raise SystemExit("salience bins differ between seeds")
        bins = b
        sal.append(np.asarray(d["saln"][hit[0]], float))
    S = np.vstack(sal)
    s_mean = S.mean(0)
    r_hat, p = float((s_mean * bins).sum()), float(s_mean[bins >= thr].sum())
    r_reg, p_reg = float(e["pred_rr_bpm"]), float(e["tachy_score"])
    if abs(r_hat - r_reg) > 1e-4 or abs(p - p_reg) > 1e-6:
        raise SystemExit(f"{subject}: salience does not reproduce the registered ensemble "
                         f"(rate {r_hat:.6f} vs {r_reg:.6f}; score {p:.8f} vs {p_reg:.8f})")

    th = [r for r in _rows(RERUN / "selected_thresholds.csv")
          if r["ensemble"] == "full_6seed" and int(r["outer_fold"]) == k and r["age_band"] == band]
    if len(th) != 1:
        raise SystemExit(f"selected_thresholds.csv: expected one full_6seed row for fold {k} {band}")
    cut = float(th[0]["op_cutoff"])
    dec = [r for r in _rows(RERUN / "predictions" / "primary_ensemble" / "nested_decisions_full_6seed.csv")
           if r["subject_id"] == subject and r["video_id"] == video]
    if len(dec) != 1 or int(dec[0]["op_positive"]) != int(p_reg >= cut):
        raise SystemExit(f"{subject}: the registered nested decision does not equal score >= cut-off")
    return {"subject": subject, "video": video, "fold": k, "age_band": band, "age_months": int(e["age_months"]),
            "threshold": thr, "reference": float(e["gt_rr_bpm"]), "waveform": x, "bins": bins, "salience": s_mean,
            "salience_seeds": S, "r_hat": r_reg, "p": p_reg, "cutoff": cut, "alert": bool(p_reg >= cut),
            "who_alert": bool(r_reg >= thr), "check": {"rate_diff": r_hat - r_reg, "score_diff": p - p_reg}}


if __name__ == "__main__":
    ex = load_example()
    print({k: v for k, v in ex.items() if k not in ("waveform", "bins", "salience", "salience_seeds")})
