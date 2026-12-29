"""Recompute the manuscript's headline AUROCs and rate errors from this archive's prediction files alone.

Needs only numpy and pandas. Run from the archive root (the folder holding results/):
    python recompute_headline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"

# (label, file, score column, rate column, AUROC in the paper, MAE in the paper or None)
ROWS = [
    ("RespSalience, six seeds (primary)", "predictions/primary_ensemble/primary_ensemble.csv", "tachy_score", "pred_rr_bpm", 0.961, 3.99),
    ("PRISM-Breath, seed 42 (registered)", "predictions/prism_clean/prism_clean.csv", "tachy_score", "pred_rr_bpm", 0.865, 5.70),
    ("PRISM-Breath, six seeds (A1)", "addendum_A1/predictions/prism6_ensemble.csv", "tachy_score", "pred_rr_bpm", 0.887, None),
    ("Same-input regressor, six seeds (A1)", "addendum_A1/predictions/reghead_ensemble.csv", "tachy_score", "pred_rr_bpm", 0.943, None),
    ("RespSalience on 12 s, six seeds (A18)", "addendum_A18/window12_ensemble.csv", "tachy_score", "pred_rr_bpm", 0.914, 5.22),
    ("PRISM-Breath on 57.6 s, six seeds (A20)", "addendum_A20/prism_full6_ensemble.csv", "tachy_score", "pred_rr_bpm", 0.936, 4.08),
    ("RespSalience on flow and intensity (A22)", "addendum_A22/a22_ensembles.csv", "a22_flowint_tachy_score", "a22_flowint_pred_rr_bpm", 0.964, 4.08),
]


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC with ties counted as one half (average ranks)."""
    r = pd.Series(s).rank(method="average").to_numpy()
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> int:
    bad = 0
    print(f"{'model':44s} {'n':>4s} {'tachy':>5s} {'AUROC':>7s} {'paper':>6s} {'MAE':>6s} {'paper':>6s}")
    for label, f, sc, rate, a_ref, m_ref in ROWS:
        d = pd.read_csv(R / f, dtype={"subject_id": str})
        if len(d) != 332 or d.subject_id.nunique() != 332:
            print(f"{label}: expected 332 children, found {len(d)}"); bad += 1; continue
        y = d.gt_tachy.to_numpy(int)
        a = auroc(y, d[sc].to_numpy(float))
        m = float(np.abs(d[rate].to_numpy(float) - d.gt_rr_bpm.to_numpy(float)).mean())
        ok = round(a, 3) == a_ref and (m_ref is None or round(m, 2) == m_ref)
        bad += not ok
        print(f"{label:44s} {len(d):4d} {y.sum():5d} {a:7.4f} {a_ref:6.3f} {m:6.2f} {'' if m_ref is None else f'{m_ref:6.2f}'}"
              f"{'' if ok else '  MISMATCH'}")
    print("all values match the paper" if not bad else f"{bad} mismatch(es)")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
