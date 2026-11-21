"""Statistics for the clean-outer v2 rerun, implementing analysis_protocol_frozen.yaml exactly.

Written and committed BEFORE any rerun prediction existed.  Conventions:
  * subject bootstrap, 10,000 replicates, numpy default_rng(20261120), percentile two-sided 95% CIs;
    pooled metrics resample all subjects; age-band metrics resample within the band; deltas are paired
    (one index matrix shared by both systems); undefined replicates are dropped and counted;
  * paired fast DeLong = scripts/compare_clinical_models.py::delong_test (imported, not re-implemented);
  * exact McNemar = compare_clinical_models.mcnemar_exact;
  * Benjamini-Hochberg within named families;
  * ECE 10 equal-width bins (last bin closed), Brier on raw scores, calibration intercept/slope by an
    unpenalised logistic MLE (IRLS) of y on logit(clip(score, 1e-6, 1-1e-6)).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, Sequence

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_clinical_models import delong_test, mcnemar_exact  # noqa: E402,F401

N_BOOT = 10_000
BOOT_SEED = 20261120
EPS = 1e-6


# --------------------------------------------------------------------------------------------- #
# point metrics
# --------------------------------------------------------------------------------------------- #
def auroc(y, s) -> float:
    y = np.asarray(y, int); s = np.asarray(s, float)
    m = int(y.sum()); n = len(y) - m
    if m == 0 or n == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - m * (m + 1) / 2) / (m * n))


def auprc(y, s) -> float:
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, int)
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def confusion(y, yhat) -> Dict[str, float]:
    y = np.asarray(y, int); yhat = np.asarray(yhat, int)
    tp = int(((y == 1) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    tn = int(((y == 0) & (yhat == 0)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "sens": tp / (tp + fn) if tp + fn else float("nan"),
            "spec": tn / (tn + fp) if tn + fp else float("nan")}


def ece(y, s, n_bins: int = 10):
    """Expected calibration error with equal-width bins [0,.1),...,[.9,1]; returns (ece, bin table)."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    idx = np.minimum((s * n_bins).astype(int), n_bins - 1)
    idx[s >= 1.0] = n_bins - 1
    rows, tot = [], 0.0
    for b in range(n_bins):
        m = idx == b
        nb = int(m.sum())
        if nb:
            conf, acc = float(s[m].mean()), float(y[m].mean())
            tot += nb / len(y) * abs(acc - conf)
        else:
            conf = acc = float("nan")
        rows.append({"bin": b, "lo": b / n_bins, "hi": (b + 1) / n_bins, "n": nb, "mean_score": conf,
                     "observed_rate": acc})
    return float(tot), rows


def brier(y, s) -> float:
    return float(np.mean((np.asarray(s, float) - np.asarray(y, float)) ** 2))


def logit_clip(s):
    s = np.clip(np.asarray(s, float), EPS, 1 - EPS)
    return np.log(s / (1 - s))


def calibration_intercept_slope(y, s, max_iter: int = 100):
    """Unpenalised logistic MLE of y on logit(score): returns (intercept, slope); NaN if not converged."""
    y = np.asarray(y, float); x = logit_clip(s)
    X = np.column_stack([np.ones_like(x), x]); beta = np.zeros(2)
    for _ in range(max_iter):
        eta = X @ beta; p = expit(eta)
        W = p * (1 - p)
        if np.any(W < 1e-12):
            W = np.maximum(W, 1e-12)
        H = X.T @ (X * W[:, None]); g = X.T @ (y - p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            return float(beta[0]), float(beta[1])
    return float("nan"), float("nan")


# --------------------------------------------------------------------------------------------- #
# bootstrap
# --------------------------------------------------------------------------------------------- #
def boot_indices(n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED, strata: Sequence | None = None) -> np.ndarray:
    """(n_boot, n) subject-index matrix.  With strata, resampling happens within each stratum."""
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    strata = np.asarray(strata)
    out = np.empty((n_boot, n), dtype=np.int64)
    for v in sorted(set(strata.tolist())):
        pos = np.flatnonzero(strata == v)
        out[:, pos] = pos[rng.integers(0, len(pos), size=(n_boot, len(pos)))]
    return out


def auroc_rows(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Vectorised AUROC for each row of (B, n) label / score matrices (average ranks for ties)."""
    R = rankdata(S, axis=1)
    m = Y.sum(1); n = Y.shape[1] - m
    with np.errstate(invalid="ignore", divide="ignore"):
        a = ((R * Y).sum(1) - m * (m + 1) / 2) / (m * n)
    a[(m == 0) | (n == 0)] = np.nan
    return a


def percentile_ci(draws: np.ndarray):
    d = np.asarray(draws, float); ok = np.isfinite(d)
    if ok.sum() == 0:
        return float("nan"), float("nan"), int((~ok).sum())
    return float(np.percentile(d[ok], 2.5)), float(np.percentile(d[ok], 97.5)), int((~ok).sum())


def boot_metric(idx: np.ndarray, fn: Callable[[np.ndarray], float]) -> np.ndarray:
    return np.array([fn(row) for row in idx], float)


# --------------------------------------------------------------------------------------------- #
# multiplicity
# --------------------------------------------------------------------------------------------- #
def bh(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, float); q = np.full_like(p, np.nan)
    ok = np.isfinite(p); m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]; order = np.argsort(pv); ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(m); qq[order] = np.minimum(ranked, 1.0)
    q[ok] = qq
    return q


# --------------------------------------------------------------------------------------------- #
# nested operating point and triage (handoff section 5)
# --------------------------------------------------------------------------------------------- #
def op_cutoff(scores, y, target_sens: float = 0.70) -> float:
    """Largest cut-off c (positive iff score >= c) with calibration sensitivity >= target.
    Candidates are the unique calibration scores; ties resolve to the larger cut-off."""
    s = np.asarray(scores, float); y = np.asarray(y, int)
    pos = s[y == 1]
    if len(pos) == 0:
        return float("nan")
    for c in np.unique(s)[::-1]:                    # descending -> first feasible is the largest
        if (pos >= c).mean() >= target_sens:
            return float(c)
    return float(np.min(s))


def fit_triage(scores, y, delta: float = 0.05, gamma: float = 0.30):
    """Exhaustive two-threshold search.  CLEAR if score < t_clear, ALERT if score > t_alert, else REFER.
    Feasible: P(y=1 | cleared) <= delta (when any cleared) and P(y=0 | alerted) <= gamma (when any alerted),
    t_clear <= t_alert.  Maximise accepted = cleared + alerted; ties -> fewer false clears, then wider
    referral interval, then lexicographic (t_clear, t_alert).  No nontrivial feasible pair -> refer all.
    """
    s = np.asarray(scores, float); y = np.asarray(y, int)
    cuts = np.unique(np.concatenate([[0.0, 1.0], s]))
    clear_stats = []
    for c in cuts:
        m = s < c; nc = int(m.sum()); fc = int(y[m].sum())
        if nc == 0 or fc / nc <= delta:
            clear_stats.append((c, nc, fc))
    alert_stats = []
    for c in cuts:
        m = s > c; na = int(m.sum()); fa = int((1 - y[m]).sum())
        if na == 0 or fa / na <= gamma:
            alert_stats.append((c, na, fa))
    best = None
    for tc, nc, fc in clear_stats:
        for ta, na, fa in alert_stats:
            if tc > ta:
                continue
            acc = nc + na
            if acc == 0:
                continue
            key = (-acc, fc, -(ta - tc), tc, ta)
            if best is None or key < best[0]:
                best = (key, tc, ta, nc, na, fc, fa)
    if best is None:
        return {"t_clear": float("-inf"), "t_alert": float("inf"), "refer_all": 1, "cal_cleared": 0,
                "cal_alerted": 0, "cal_false_clear": 0, "cal_false_alert": 0}
    _, tc, ta, nc, na, fc, fa = best
    return {"t_clear": float(tc), "t_alert": float(ta), "refer_all": 0, "cal_cleared": nc, "cal_alerted": na,
            "cal_false_clear": fc, "cal_false_alert": fa}


def apply_triage(scores, t_clear: float, t_alert: float) -> np.ndarray:
    """0 = clear, 1 = refer, 2 = alert."""
    s = np.asarray(scores, float)
    out = np.ones(len(s), int)
    out[s < t_clear] = 0
    out[s > t_alert] = 2
    return out


def conformal_quantile(residuals, alpha: float = 0.20) -> float:
    """k = ceil((n+1)(1-alpha))-th smallest residual; inf when k > n."""
    r = np.sort(np.asarray(residuals, float)); n = len(r)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float("inf") if k > n or n == 0 else float(r[k - 1])
