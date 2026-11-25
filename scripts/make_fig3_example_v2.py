"""Fig. 3 (version 2): one newborn's salience over rates, with both read-outs (single column).

The child is ID-1323 (outer fold 0, 0 months, reference 78 breaths/min), the same child as Fig. 2, chosen on
2026-11-21 before any rerun result existed.  The curve is the mean of the six seeds' normalised outputs; its mean
equals the registered ensemble rate and its mass at or above the WHO cut-off equals the registered ensemble score
(fig_data_example.py stops otherwise).  The per-seed rates and scores are printed for the caption.  Replaces the S33 version
(outputs/rerun_cleanouter_v2/paper/figures/Fig3_example_infant.*, unchanged), whose labels crossed the curve.

    python scripts/make_fig3_example_v2.py --check           # writes outputs/manuscript_update/figs_v2/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figstyle as S
from fig_data_example import load_example

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "manuscript_update" / "figs_v2"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--name", default="Fig3_example_infant_v2")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--draft", action="store_true", help="scratch renders only: do not stop on crossings")
    a = ap.parse_args()

    S.setup()
    ex = load_example()
    r, s, seeds = ex["bins"], ex["salience"], ex["salience_seeds"]
    thr, rh, ref, p, cut = ex["threshold"], ex["r_hat"], ex["reference"], ex["p"], ex["cutoff"]

    fig = plt.figure(figsize=(3.5, 2.35))
    ax = fig.add_axes([0.135, 0.17, 0.835, 0.79])
    ax.spines[["top", "right"]].set_visible(False)
    ax.fill_between(r[r >= thr], 0, s[r >= thr], color=S.OURS_L, lw=0, zorder=1)
    ax.plot(r, s, color=S.OURS, lw=1.1, zorder=4)
    top = 1.25 * s.max()
    ax.set_xlim(6, 90)
    ax.set_ylim(0, top)
    ax.axvline(thr, color=S.GREY_D, lw=0.7, ls=(0, (3, 2)), zorder=3)
    ax.axvline(ref, color=S.INK, lw=0.8, zorder=3)
    ax.set_xticks([10, 20, 30, 40, 50, 60, 70, 80, 90])
    ax.set_xlabel("Respiratory rate (breaths/min)", fontsize=S.FS_LAB)
    ax.set_ylabel(r"Normalized salience $\tilde s(r)$", fontsize=S.FS_LAB)
    ax.tick_params(labelsize=S.FS_SMALL)
    yt = np.arange(0.0, top, 0.005)
    ax.set_yticks(yt)
    ax.set_yticklabels(["0"] + [f"{v:.3f}" for v in yt[1:]])
    ax.plot([rh], [0], marker="^", ms=4.2, color=S.REG, clip_on=False, zorder=6, mec="none",
            transform=ax.get_xaxis_transform())

    T = []
    T.append(ax.text(thr - 0.8, 0.985 * top, r"WHO cut-off $\tau=%d$" % thr, ha="right", va="top",
                     fontsize=S.FS_SMALL, color=S.GREY_D))
    T.append(ax.text(ref + 0.8, 0.985 * top, "reference\n%d" % ref, ha="left", va="top", fontsize=S.FS_SMALL,
                     color=S.INK, linespacing=1.1))
    T.append(ax.text(rh - 1.0, 0.035 * top, r"$\hat r=%.1f$" % rh, ha="right", va="bottom", fontsize=S.FS_SMALL,
                     color=S.REG))
    T.append(ax.text(70.0, 0.30 * top, r"$p=%.2f$" % p, ha="center", va="center", fontsize=S.FS_SMALL,
                     color=S.OURS))
    reg_txt = "Regression: %.1f %s %d, %s" % (rh, "≥" if rh >= thr else "<", thr,
                                                "alert" if rh >= thr else "no alert")
    dist_txt = "Distributional: %.2f %s %.2f, %s" % (p, "≥" if p >= cut else "<", cut,
                                                     "alert" if p >= cut else "no alert")
    T.append(ax.text(7.5, 0.80 * top, reg_txt, ha="left", va="top", fontsize=S.FS_SMALL, color=S.REG))
    T.append(ax.text(7.5, 0.69 * top, dist_txt, ha="left", va="top", fontsize=S.FS_SMALL, color=S.OURS))
    n = S.panel_text_check(fig, [ax], T)
    hits = S.lines_cross_text(ax, T, [(r, s)])
    rs, ps = (seeds * r).sum(1), seeds[:, r >= thr].sum(1)
    print("per-seed rate %.1f-%.1f (>= tau: %d of 6); per-seed score %.2f-%.2f (>= cut-off: %d of 6)"
          % (rs.min(), rs.max(), (rs >= thr).sum(), ps.min(), ps.max(), (ps >= cut).sum()))
    if a.check:
        print(f"curve crossings: {hits}")
    if hits and not a.draft:
        raise SystemExit(f"{hits} annotation(s) cross a curve")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        f = out / f"{a.name}.{ext}"
        if f.exists():
            raise SystemExit(f"{f} exists; figures are never overwritten")
        fig.savefig(f, dpi=600, facecolor="white")
        print("wrote", f)
    plt.close(fig)
    return n


if __name__ == "__main__":
    main()
