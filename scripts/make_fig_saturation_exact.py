"""Fig. 11 (induced saturation on NCHSDB belts) with the EXACT permutation p-value in its annotation.

The published figure printed scipy's asymptotic Spearman p (0.005 for rho = +0.94 over 6 conditions) while the
manuscript text reports the exact two-sided permutation p (0.017), as its Methods specify. This wrapper redraws the
figure with scripts/saturation_severity.py UNCHANGED: scipy.stats.spearmanr is replaced, inside this process only,
by an exact version that enumerates every permutation (n <= 8), and the output goes to a NEW path so the historical
figure files are never overwritten. It reads only outputs/saturation_controlled.csv; nothing is recomputed.

Run from the repo root:
  python scripts/make_fig_saturation_exact.py --out-dir outputs/manuscript_update/figs
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_asymptotic = scipy.stats.spearmanr


def exact_spearman(x, y):
    """Spearman rho with the exact two-sided permutation p (all n! orderings; ties use average ranks)."""
    rx, ry = scipy.stats.rankdata(x), scipy.stats.rankdata(y)
    n = len(rx)
    if n > 8:
        raise ValueError("exact enumeration is meant for n <= 8")
    rho = float(np.corrcoef(rx, ry)[0, 1])
    perms = np.array(list(itertools.permutations(ry)))
    rx_c = rx - rx.mean()
    pc = perms - perms.mean(1, keepdims=True)
    rhos = (pc @ rx_c) / (np.sqrt((pc ** 2).sum(1)) * np.sqrt((rx_c ** 2).sum()))
    p = float(np.mean(np.abs(rhos) >= abs(rho) - 1e-12))
    return rho, p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "manuscript_update" / "figs"))
    ap.add_argument("--name", default="Fig11_saturation_exact")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_base = out / a.name
    for ext in (".pdf", ".png", ".json"):
        if (fig_base.parent / (fig_base.name + ext)).exists():
            raise SystemExit(f"{fig_base}{ext} exists: never overwritten")

    import saturation_severity as SS                    # imported unchanged
    ctl = pd.read_csv(SS.CTL_OUT).sort_values("sigma")
    dose = ctl["lowpass_hz"].replace(0.0, np.inf)       # no cutoff = least filtering
    stats = {
        "gain_vs_saturation": dict(zip(("rho", "p_exact"), exact_spearman(ctl["sigma"], ctl["gain"]))),
        "gain_vs_manipulation": dict(zip(("rho", "p_exact"), exact_spearman(-dose, ctl["gain"]))),
        "gain_vs_saturation_asymptotic_p": float(_asymptotic(ctl["sigma"], ctl["gain"])[1]),
        "n_conditions": int(len(ctl)), "source": "outputs/saturation_controlled.csv",
    }
    scipy.stats.spearmanr = exact_spearman              # this process only: the figure now prints the exact p
    SS.FIG = str(fig_base)
    rc = SS.make_figure()
    scipy.stats.spearmanr = _asymptotic
    (fig_base.parent / (fig_base.name + ".json")).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
