"""Figs. 6 and 9 (version 2): the rerun's data figures redrawn without label collisions, from the same registered
tables that the frozen paper script used (scripts/rerun_v2/rv2_paper.py, step S33; its figures are left unchanged).

Fig. 6  RR-MAE against tachypnea AUROC on the matched 298-child set: matched298_metrics.csv (every method's AUROC and
        MAE on the same 298 children; RespSalience and PRISM-Breath rows are the clean rerun's).
Fig. 9  (a) onward burden (refer + alert) of the two nested triage read-outs, triage_metrics.csv (full_6seed);
        (b) empirical coverage and mean width of the nested out-of-fold rate interval, empirical_interval_coverage.csv.

    python scripts/make_fig6_fig9_v2.py --check              # writes outputs/manuscript_update/figs_v2/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as S

ROOT = Path(__file__).resolve().parents[1]
RERUN = ROOT / "outputs" / "rerun_cleanouter_v2"
OUT = ROOT / "outputs" / "manuscript_update" / "figs_v2"
BANDS = (("<2mo", "Under 2\nmonths"), ("2-12mo", "2 to 12\nmonths"), ("12-60mo", "12 to 60\nmonths"), ("pooled", "All"))


def save(fig, out, name):
    for ext in ("pdf", "png", "svg"):
        f = out / f"{name}.{ext}"
        if f.exists():
            raise SystemExit(f"{f} exists; figures are never overwritten")
        fig.savefig(f, dpi=600, facecolor="white")
        print("wrote", f)
    plt.close(fig)


def fig6(out, check):
    m = pd.read_csv(RERUN / "matched298_metrics.csv")
    pts = {"RespSalience": None, "PRISM-Breath": None}
    for r in m.itertuples():
        name = {"RespSalience_clean_6seed_ensemble": "RespSalience", "PRISM_clean_seed42": "PRISM-Breath"}[r.system]
        pts[name] = (r.mae_system, r.auroc_system)
        base = "DeepPhys" if r.baseline.startswith("DeepPhys") else r.baseline
        if base in pts and pts[base] != (r.mae_baseline, r.auroc_baseline):
            raise SystemExit(f"{base}: inconsistent matched-set values")
        pts[base] = (r.mae_baseline, r.auroc_baseline)
    if len(pts) != 7 or int(m.n.unique()[0]) != 298:
        raise SystemExit("expected seven methods on the 298-child matched set")
    # label offsets (points) chosen so that no label overlaps a marker, another label or an axis
    place = {"RespSalience": (6, 4, "left", S.OURS), "PRISM-Breath": (6, 4, "left", S.REG),
             "DeepPhys": (-6, 5, "right", S.GREY_D), "VIRENet": (-6, -5, "right", S.GREY_D),
             "EfficientPhys": (6, 3, "left", S.GREY_D), "TS-CAN": (-6, -5, "right", S.GREY_D),
             "PhysFormer": (0, -7, "center", S.GREY_D)}
    fig = plt.figure(figsize=(3.5, 2.6))
    ax = fig.add_axes([0.16, 0.16, 0.80, 0.78])
    ax.spines[["top", "right"]].set_visible(False)
    T = []
    for name, (mae, auc) in pts.items():
        dx, dy, ha, col = place[name]
        ax.plot(mae, auc, "o", ms=5.0 if name in ("RespSalience", "PRISM-Breath") else 4.2, color=col, mec="white",
                mew=0.6, zorder=3)
        T.append(ax.annotate(name, (mae, auc), xytext=(dx, dy), textcoords="offset points", ha=ha,
                             va="bottom" if dy > 0 else "top", fontsize=S.FS_SMALL, color=col))
    ax.set_xlim(3.8, 7.0)
    ax.set_ylim(0.70, 0.99)
    ax.set_xlabel(r"RR-MAE (breaths/min, lower is better)", fontsize=S.FS_LAB)
    ax.set_ylabel("Tachypnea AUROC (higher is better)", fontsize=S.FS_LAB)
    ax.tick_params(labelsize=S.FS_SMALL)
    n = S.panel_text_check(fig, [ax], T)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    marks = [ax.transData.transform(p) for p in pts.values()]
    for t in T:                                   # a label must not sit on any marker
        bb = t.get_window_extent(renderer=rend)
        for (px, py) in marks:
            if bb.x0 - 3 <= px <= bb.x1 + 3 and bb.y0 - 3 <= py <= bb.y1 + 3:
                print(f"  ON-MARKER {t.get_text()!r}"); n += 1
    if check:
        print(f"Fig 6 issues: {n}")
    if n:
        raise SystemExit("Fig 6 layout has issues")
    save(fig, out, "Fig6_mae_vs_auroc_v2")


def fig9(out, check):
    t = pd.read_csv(RERUN / "triage_metrics.csv")
    t = t[t.ensemble == "full_6seed"]
    cov = pd.read_csv(RERUN / "empirical_interval_coverage.csv")
    cov = cov[cov.ensemble == "full_6seed"].set_index("age_band")
    fig = plt.figure(figsize=(7.16, 2.35))
    a = fig.add_axes([0.075, 0.17, 0.41, 0.70])
    b = fig.add_axes([0.575, 0.17, 0.41, 0.70])
    T = []
    x = np.arange(len(BANDS))
    for k, (policy, lab, col) in enumerate((("rate-interval triage", "rate with interval", S.GREY_M),
                                            ("salience score triage", "probability mass", S.OURS))):
        vals = [float(t[(t.policy == policy) & (t.age_band == bnd)].onward_burden.iloc[0]) for bnd, _ in BANDS]
        a.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=col, label=lab, zorder=2)
    a.set_xticks(x)
    a.set_xticklabels([b_ for _, b_ in BANDS])
    a.set_ylabel("Onward burden (refer + alert)", fontsize=S.FS_LAB)
    a.set_ylim(0, 0.6)
    a.legend(frameon=False, fontsize=S.FS_SMALL, loc="upper left", handlelength=1.2)
    T.append(a.set_title("(a) Triage burden by age band", fontsize=S.FS_PANEL, loc="left"))
    vals = [float(cov.loc[bnd, "empirical_coverage"]) for bnd, _ in BANDS]
    widths = [float(cov.loc[bnd, "mean_width_bpm"]) for bnd, _ in BANDS]
    b.bar(x, vals, width=0.5, color=S.OURS, zorder=2)
    for xi, v, w in zip(x, vals, widths):
        T.append(b.text(xi, v / 2, f"{v:.2f}\nwidth\n{w:.0f}/min", ha="center", va="center",
                        fontsize=S.FS_TINY, color="white", linespacing=1.15))
    b.hlines(0.80, -0.5, 3.33, color=S.REG, lw=0.8, ls=(0, (3, 2)), zorder=3)
    T.append(b.text(3.38, 0.80, "target 0.80", ha="left", va="center", fontsize=S.FS_TINY, color=S.REG))
    b.set_xlim(-0.5, 3.9)
    b.set_xticks(x)
    b.set_xticklabels([b_ for _, b_ in BANDS])
    b.set_ylabel("Empirical coverage", fontsize=S.FS_LAB)
    b.set_ylim(0, 1.0)
    T.append(b.set_title(r"(b) Nested out-of-fold rate interval ($\alpha$ = 0.20)", fontsize=S.FS_PANEL, loc="left"))
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=S.FS_SMALL)
    n = S.panel_text_check(fig, [a, b], T)
    if check:
        print(f"Fig 9 issues: {n}")
    if n:
        raise SystemExit("Fig 9 layout has issues")
    save(fig, out, "Fig9_triage_intervals_v2")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    S.setup()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig6(out, a.check)
    fig9(out, a.check)


if __name__ == "__main__":
    main()
