"""Architecture figure: RespSalience (compact; full detail in the overview figure) above the PRISM-Breath
regression baseline drawn layer by layer, both ending in the same clear / refer / alert decision.

PRISM-Breath is drawn from the code that produced the published run (src/core/prism_breath_model.py,
variant prism_breath; the saved config of outputs/paper_runs/pedrr_kfold_main332/fold*/run/prism_breath_best.pt
has use_snr_fusion=False, num_experts=3, codebook 12, prototypes 6, seq_len 300, d_model 64):
  branch encoder: conv k9 (32) -> conv k5 (64) -> mean of convs k3/7/15 -> gated scan (+residual) -> mean|max pool,
                  plus log|FFT| -> MLP (64) and 8 signal statistics -> MLP (32) -> linear -> e_m (64);
                  heads r_m (rate), lambda_m (scale, softplus), q_m (quality, sigmoid)
  fusion:         s_m = mean agreement exp(-|r_m - r_m'|/10); w = softmax(q_m s_m / lambda_m); rbar = sum w_m r_m
                  [source/age-adapted e_m, meta(17)] -> 3 experts gated by meta -> z -> codebook -> + prototypes -> z'
  heads:          r = rbar + correction(z', meta);  p = sigmoid(h(z', meta, r - tau_age))
The input glyphs are real signals for one child; the s(r) curve is schematic.

Run from the repo root:
  python scripts/make_fig_architecture.py --out-dir outputs/manuscript_update/figs --check
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import make_fig_pipeline_overview as F  # noqa: E402  (same directory: shared style and primitives)
from make_fig_pipeline_overview import (ALERT, CLEAR, DIST, DIST_FILL, FAINT, FS_HEAD, FS_LAB, FS_SMALL, FS_TINY,  # noqa: E402
                               INK, MUTED, REFER, REG, REG_FILL, RS, RS_BAND, SLAB_1D, arrow, cuboid, rbox,
                               shade, text)

ROOT = Path(__file__).resolve().parents[1]
W_IN, UX, UY = 7.16, 100.0, 50.0
H_IN = W_IN * UY / UX

SLATE, SLATE_FILL, SLATE_BAND, SLATE_EDGE = "#4a5560", "#e9edf1", "#f6f6f5", "#7d8a96"
SLAB_B, SLAB_B2, SLAB_E = "#b7c4d1", "#a9b9c9", "#93a6b8"
FADE = 0.38
FT = FS_TINY - 0.25              # the smallest label size used here (5.35 pt)


# ----------------------------------------------------------------------------- data
def load_signal(path, key, t0=20.0, seconds=12.0, fs=25.0):
    z = np.load(path, allow_pickle=True)
    x = np.asarray(z[key], dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise SystemExit(f"{path}:{key} has non-finite samples")
    x = (x - x.mean()) / (x.std() + 1e-12)
    i0, n = int(round(t0 * fs)), int(round(seconds * fs))
    seg = x[i0:i0 + n]
    return seg / max(np.abs(seg).max(), 1e-9)


def glyph(ax, x0, x1, yc, amp, y, color, lw=0.6, alpha=1.0, z=5):
    ax.plot(np.linspace(x0, x1, len(y)), yc + amp * y, color=color, lw=lw, alpha=alpha, zorder=z,
            solid_joinstyle="round")


def badge(ax, x, y, letter, color):
    ax.add_patch(Circle((x, y), 0.95, fc=color, ec="none", zorder=9))
    text(ax, x, y - 0.05, letter, size=FS_SMALL, color="white", weight="bold", z=10, check=False)


# ----------------------------------------------------------------------------- lane A: RespSalience
def lane_a(ax, flow):
    rbox(ax, 0.5, 37.4, 87.4, 12.1, RS_BAND, "#d3deec", lw=0.6, r=1.2, z=0)
    badge(ax, 2.3, 48.0, "A", RS)
    text(ax, 3.75, 48.0, "RespSalience (ours): one input, a distribution over rates", size=FS_HEAD, color=RS,
         ha="left", weight="bold")
    yc = 42.2
    # input
    rbox(ax, 1.6, 38.3, 8.8, 8.0, "white", RS, lw=0.6, r=0.6, z=2)
    glyph(ax, 2.3, 9.7, 43.9, 1.15, flow[:150], F.FRONT)
    text(ax, 6.0, 40.75, "learned flow", size=FS_TINY)
    text(ax, 6.0, 39.45, "1,440 samples", size=FS_TINY, color=MUTED)
    arrow(ax, [(10.45, yc), (12.35, yc)], color=RS)
    # compact CNN (layer detail lives in the overview figure)
    rbox(ax, 12.5, 38.3, 19.6, 8.0, "white", RS, lw=0.7, r=0.7, z=1)
    text(ax, 22.3, 45.2, "1-D CNN (layers in Fig. 2)", size=FS_SMALL, color=RS, weight="bold")
    xs, ycn = 14.0, 42.2
    for w, h in ((2.7, 1.5), (2.0, 2.1), (1.4, 2.8), (1.4, 2.8)):
        r = cuboid(ax, xs, ycn - h / 2, w, h, 0.5, SLAB_1D)
        arrow(ax, [(r + 0.05, ycn), (r + 0.85, ycn)], color=RS, lw=0.5, ms=3.5)
        xs = r + 0.9
    rg = cuboid(ax, xs, ycn - 1.4, 0.35, 2.8, 0.3, SLAB_1D)
    arrow(ax, [(rg + 0.05, ycn), (rg + 0.95, ycn)], color=RS, lw=0.5, ms=3.5)
    rf = cuboid(ax, rg + 1.0, ycn - 1.75, 0.35, 3.5, 0.3, "#6e9bd0")
    text(ax, 22.3, 39.15, "Gaussian-target BCE; six seeds per fold", size=FT, color=MUTED, style="italic")
    # s(r)
    arrow(ax, [(rf + 0.1, yc), (33.85, yc)], color=RS)
    px0, px1 = 34.0, 50.6
    rbox(ax, px0, 38.3, px1 - px0, 8.0, "white", "#c4d0de", lw=0.6, r=0.6, z=1)
    text(ax, (px0 + px1) / 2, 45.2, "salience over 169 rates", size=FS_SMALL, weight="bold")
    r_, s_ = F.schematic_salience()
    a0, a1, base, top = px0 + 0.9, px1 - 0.9, 39.3, 42.4
    X = a0 + (a1 - a0) * (r_ - 6.0) / 84.0
    Y = base + (top - base) * s_
    m = r_ >= 60.0
    ax.fill_between(X[m], base, Y[m], color=shade(DIST, 0.72), lw=0, zorder=3)
    ax.plot(X, Y, color=DIST, lw=0.8, zorder=5)
    ax.plot([a0, a1], [base, base], color=FAINT, lw=0.45, zorder=4)
    xt = a0 + (a1 - a0) * (60.0 - 6.0) / 84.0
    ax.plot([xt, xt], [base, top + 0.7], color=INK, lw=0.6, ls=(0, (2.0, 1.3)), zorder=6)
    text(ax, xt + 1.4, top + 0.55, r"$\tau_{\mathrm{age}}$", size=FS_TINY)
    # read-out
    arrow(ax, [(px1 + 0.05, yc), (52.55, yc)], color=RS)
    rbox(ax, 52.7, 38.8, 21.0, 7.0, DIST_FILL, DIST, lw=0.9, r=0.7, z=2)
    text(ax, 53.6, 44.6, "Distributional read-out", size=FS_SMALL, color=DIST, weight="bold", ha="left")
    text(ax, 53.6, 42.4, r"$p=\Sigma_{r\geq\tau_{\mathrm{age}}}\,\tilde s(r)$", size=FS_SMALL, ha="left")
    text(ax, 53.6, 40.15, "age-band cut-offs fitted on inner folds", size=FS_TINY, color=MUTED, ha="left")
    arrow(ax, [(73.75, yc), (88.45, yc)], color=DIST, lw=0.9)
    text(ax, 81.1, yc + 0.95, r"score $p$", size=FS_TINY, color=DIST)


# ----------------------------------------------------------------------------- lane B: PRISM-Breath
def lane_b_top(ax, depth, flow, audio):
    rbox(ax, 0.5, 0.5, 87.4, 36.3, SLATE_BAND, "#dcdcd8", lw=0.6, r=1.2, z=0)
    badge(ax, 2.3, 35.0, "B", SLATE)
    text(ax, 3.75, 35.0, "PRISM-Breath (regression baseline): fused rate, then a tachypnea head", size=FS_HEAD,
         color=SLATE, ha="left", weight="bold")

    # inputs and the three branch encoders
    # the "depth" key of the signal files holds the band-passed mean grey level, not a depth estimate
    for y, name, sig, al in ((30.0, "intensity", depth, 1.0), (25.0, "flow", flow, 1.0), (20.0, "audio", audio, FADE)):
        on = al == 1.0
        rbox(ax, 1.6, y - 2.0, 9.8, 4.0, "white", SLATE_EDGE if on else FAINT, lw=0.5, r=0.5, z=2)
        text(ax, 2.2, y, name, size=FS_TINY, color=SLATE if on else FAINT, ha="left", weight="bold")
        glyph(ax, 7.0, 10.8, y, 1.25, sig, F.FRONT if name == "flow" else SLATE, lw=0.5, alpha=al)
        arrow(ax, [(11.45, y), (12.95, y)], color=SLATE if on else FAINT, lw=0.6, ms=4)
        rbox(ax, 13.1, y - 1.6, 13.4, 3.2, SLATE_FILL if on else "white", SLATE_EDGE if on else FAINT, lw=0.6,
             r=0.5, z=2)
        text(ax, 19.8, y, f"branch encoder ({name})", size=FS_TINY, color=SLATE if on else FAINT)
        ax.plot([26.55, 28.6], [y, y], color=SLATE if on else FAINT, lw=0.6, zorder=5)
    text(ax, 6.5, 16.95, "12-s windows", size=FS_TINY, color=MUTED)
    text(ax, 21.9, 16.95, "zero weight on this cohort", size=FT, color=FAINT, style="italic")
    ax.plot([28.6, 28.6], [20.0, 30.0], color=SLATE, lw=0.7, zorder=5)
    arrow(ax, [(28.6, 30.4), (31.35, 30.4)], color=SLATE, lw=0.7, ms=4.5)
    arrow(ax, [(28.6, 20.7), (31.35, 20.7)], color=SLATE, lw=0.7, ms=4.5)
    text(ax, 28.75, 32.55, r"$\hat r_m,\lambda_m,q_m$", size=FT, color=MUTED)
    text(ax, 29.95, 21.75, r"$e_m$", size=FS_TINY, color=MUTED)

    # reliability weighting of the branch rates
    rbox(ax, 31.5, 25.55, 19.6, 8.15, "white", SLATE, lw=0.7, r=0.6, z=2)
    text(ax, 41.3, 32.6, "Reliability weighting", size=FS_SMALL, color=SLATE, weight="bold")
    text(ax, 41.3, 30.75, r"$w=\mathrm{softmax}(q_m s_m/\lambda_m)$", size=FS_SMALL)
    text(ax, 41.3, 28.75, r"$\bar r=\Sigma_m\, w_m \hat r_m$", size=FS_SMALL)
    text(ax, 41.3, 26.6, r"$s_m$: agreement with the other branches", size=FT, color=MUTED)
    # latent fusion: mixture of three experts
    rbox(ax, 31.5, 15.6, 19.6, 9.2, "white", SLATE, lw=0.7, r=0.6, z=2)
    text(ax, 41.3, 23.6, "Latent fusion", size=FS_SMALL, color=SLATE, weight="bold")
    text(ax, 41.3, 22.1, r"age/source adapter on $e_m$; + 17 meta", size=FT, color=MUTED)
    for i in range(3):
        yy = 19.85 - 1.25 * i
        rbox(ax, 33.0, yy - 0.5, 6.2, 1.0, SLATE_FILL, SLATE_EDGE, lw=0.5, r=0.3, z=3)
        text(ax, 36.1, yy, f"expert {i + 1}", size=FT - 0.1, color=SLATE)
        ax.plot([39.25, 41.25], [yy, 18.6], color=SLATE_EDGE, lw=0.45, zorder=4)
    ax.add_patch(Circle((42.0, 18.6), 0.75, fc="white", ec=SLATE, lw=0.6, zorder=5))
    text(ax, 42.0, 18.6, r"$\Sigma$", size=FS_TINY, color=SLATE, check=False)
    text(ax, 42.0, 16.85, "gate(meta)", size=FT - 0.1, color=MUTED)
    arrow(ax, [(42.8, 18.6), (46.2, 18.6)], color=SLATE, lw=0.6, ms=4)
    text(ax, 48.55, 18.6, r"$z$ (64)", size=FS_TINY, color=SLATE)

    # codebook, then prototypes
    arrow(ax, [(51.15, 22.8), (52.45, 22.8)], color=SLATE, lw=0.6, ms=4)
    rbox(ax, 52.6, 20.8, 9.4, 4.0, SLATE_FILL, SLATE_EDGE, lw=0.6, r=0.5, z=2)
    text(ax, 57.3, 23.6, "codebook", size=FS_TINY, color=SLATE, weight="bold")
    text(ax, 57.3, 22.1, "12 codes, gated", size=FT, color=MUTED)
    arrow(ax, [(57.3, 20.75), (57.3, 19.85)], color=SLATE, lw=0.6, ms=3.8)
    rbox(ax, 52.6, 15.6, 9.4, 4.2, SLATE_FILL, SLATE_EDGE, lw=0.6, r=0.5, z=2)
    text(ax, 57.3, 18.5, "prototypes", size=FS_TINY, color=SLATE, weight="bold")
    text(ax, 57.3, 17.0, r"6, added to $z$", size=FT, color=MUTED)

    # heads
    ax.plot([62.05, 63.0], [17.7, 17.7], color=SLATE, lw=0.6, zorder=5)
    ax.plot([63.0, 63.0], [17.7, 28.6], color=SLATE, lw=0.6, zorder=5)
    arrow(ax, [(63.0, 28.6), (64.05, 28.6)], color=SLATE, lw=0.6, ms=4)
    arrow(ax, [(63.0, 19.6), (64.05, 19.6)], color=SLATE, lw=0.6, ms=4)
    text(ax, 63.55, 16.4, r"$z'$", size=FS_TINY, color=SLATE)
    arrow(ax, [(51.15, 31.0), (64.05, 31.0)], color=SLATE, lw=0.6, ms=4)
    text(ax, 57.6, 31.9, r"$\bar r$", size=FS_TINY, color=SLATE)
    rbox(ax, 64.2, 26.6, 20.6, 7.1, REG_FILL, REG, lw=0.7, r=0.6, z=2)
    text(ax, 65.1, 32.5, "Rate head", size=FS_SMALL, color=REG, weight="bold", ha="left")
    text(ax, 65.1, 30.35, r"$\hat r=\bar r+\Delta(z',\mathrm{meta})$", size=FS_SMALL, ha="left")
    text(ax, 65.1, 28.0, r"WHO rule: alert if $\hat r\geq\tau_{\mathrm{age}}$", size=FS_TINY, color=MUTED,
         ha="left")
    arrow(ax, [(82.6, 26.55), (82.6, 24.65)], color=REG, lw=0.6, ms=3.8)
    text(ax, 82.0, 25.6, r"$\hat r-\tau_{\mathrm{age}}$", size=FT, color=REG, ha="right")
    rbox(ax, 64.2, 15.6, 20.6, 9.0, REG_FILL, REG, lw=1.0, r=0.6, z=2)
    text(ax, 65.1, 23.45, "Tachypnea head", size=FS_SMALL, color=REG, weight="bold", ha="left")
    text(ax, 65.1, 21.25, r"$p=\sigma\,(h(z',\mathrm{meta},\hat r-\tau_{\mathrm{age}}))$", size=FS_SMALL,
         ha="left")
    text(ax, 65.1, 19.1, r"its AUROCs are computed from $p$", size=FS_TINY, color=MUTED, ha="left")
    text(ax, 65.1, 17.15, "+ uncertainty and auxiliary heads", size=FT, color=FAINT, ha="left")
    arrow(ax, [(84.85, 20.1), (88.45, 20.1)], color=REG, lw=0.9)
    text(ax, 86.6, 21.0, r"$p$", size=FS_TINY, color=REG)
    arrow(ax, [(84.85, 30.35), (88.45, 30.35)], color=REG, lw=0.7, ms=4.5)
    text(ax, 86.6, 31.25, r"$\hat r$", size=FS_TINY, color=REG)


def lane_b_encoder(ax):
    """The branch encoder, expanded (dashed callout under the branch stack)."""
    ax.plot([14.6, 14.6], [18.35, 14.95], color=SLATE, lw=0.6, ls=(0, (2.0, 1.4)), zorder=4)
    rbox(ax, 1.6, 1.3, 53.5, 13.6, "white", SLATE, lw=0.7, r=0.8, ls=(0, (3.0, 1.6)), z=1)
    text(ax, 28.35, 13.9, "Branch encoder (one per modality, separate weights)", size=FS_SMALL, color=SLATE,
         weight="bold")
    yc, xb = 8.2, 3.4
    ax.add_patch(Rectangle((xb, yc - 0.25), 3.0, 0.5, fc=SLAB_1D, ec=shade(SLAB_1D, -0.45), lw=0.5, zorder=4))
    text(ax, 5.6, yc + 1.15, r"$x_m$ (300)", size=FS_TINY, color=MUTED)
    arrow(ax, [(6.45, yc), (8.05, yc)], color=SLATE, lw=0.55, ms=3.8)
    r1 = cuboid(ax, 8.2, yc - 1.0, 2.2, 2.0, 0.55, SLAB_B)
    text(ax, 9.3, yc - 1.95, r"$k$=9, 32", size=FT, color=INK)
    arrow(ax, [(r1 + 0.05, yc), (12.25, yc)], color=SLATE, lw=0.55, ms=3.8)
    r2 = cuboid(ax, 12.4, yc - 1.4, 2.2, 2.8, 0.55, SLAB_B)
    text(ax, 13.5, yc - 2.35, r"$k$=5, 64", size=FT, color=INK)
    arrow(ax, [(r2 + 0.05, yc), (16.45, yc)], color=SLATE, lw=0.55, ms=3.8)
    for j in range(3):
        cuboid(ax, 16.6 + 0.55 * j, yc - 1.4 + 0.35 * j, 1.6, 2.8, 0.35, SLAB_B2, z=4 + j)
    text(ax, 17.95, yc - 2.35, r"$k$=3, 7, 15", size=FT, color=INK)
    text(ax, 17.95, yc + 2.75, "mean", size=FT, color=MUTED)
    arrow(ax, [(19.75, yc), (21.05, yc)], color=SLATE, lw=0.55, ms=3.8)
    rbox(ax, 21.2, yc - 1.4, 4.4, 2.8, SLATE_FILL, SLATE_EDGE, lw=0.6, r=0.45, z=3)
    text(ax, 23.4, yc + 0.5, "gated", size=FT, color=SLATE)
    text(ax, 23.4, yc - 0.55, "scan", size=FT, color=SLATE)
    text(ax, 23.4, yc - 2.35, "+ residual", size=FT, color=INK)
    arrow(ax, [(25.65, yc), (26.95, yc)], color=SLATE, lw=0.55, ms=3.8)
    rbox(ax, 27.0, yc - 1.4, 3.6, 2.8, SLATE_FILL, SLATE_EDGE, lw=0.6, r=0.45, z=3)
    text(ax, 28.8, yc + 0.5, "mean", size=FT, color=SLATE)
    text(ax, 28.8, yc - 0.55, "max", size=FT, color=SLATE)
    # parallel spectral and statistics paths, joined by concatenation
    xj = 32.3
    for yy, label in ((12.2, r"log$|$FFT$|$ $\to$ MLP (64)"), (3.9, r"8 statistics $\to$ MLP (32)")):
        ax.plot([xb, xb], [yc + (0.25 if yy > yc else -0.25), yy], color=SLATE_EDGE, lw=0.5, zorder=3)
        arrow(ax, [(xb, yy), (18.85, yy)], color=SLATE_EDGE, lw=0.5, ms=3.5)
        rbox(ax, 19.0, yy - 0.85, 11.6, 1.7, SLATE_FILL, SLATE_EDGE, lw=0.5, r=0.4, z=3)
        text(ax, 24.8, yy, label, size=FT, color=SLATE)
        ax.plot([30.65, xj], [yy, yy], color=SLATE_EDGE, lw=0.5, zorder=3)
        ax.plot([xj, xj], [yy, yc + (0.6 if yy > yc else -0.6)], color=SLATE_EDGE, lw=0.5, zorder=3)
    arrow(ax, [(30.65, yc), (31.65, yc)], color=SLATE, lw=0.55, ms=3.5)
    ax.add_patch(Circle((xj, yc), 0.6, fc="white", ec=SLATE, lw=0.6, zorder=5))
    text(ax, xj, yc - 0.03, r"$\oplus$", size=FS_TINY + 0.6, color=SLATE, check=False)
    arrow(ax, [(xj + 0.65, yc), (33.75, yc)], color=SLATE, lw=0.55, ms=3.8)
    re_ = cuboid(ax, 33.9, yc - 1.6, 0.6, 3.2, 0.4, SLAB_E)
    text(ax, 34.35, yc + 2.5, r"$e_m$", size=FS_TINY, color=SLATE)
    text(ax, 34.35, yc - 2.3, "64", size=FT, color=MUTED)
    # per-branch heads
    xv = 36.3
    ax.plot([re_ + 0.05, xv], [yc, yc], color=SLATE, lw=0.55, zorder=4)
    for yy, label in ((10.9, r"rate $\hat r_m$"), (8.2, r"scale $\lambda_m$ (softplus)"),
                      (5.5, r"quality $q_m$ (sigmoid)")):
        ax.plot([xv, xv], [yc, yy], color=SLATE, lw=0.55, zorder=4)
        arrow(ax, [(xv, yy), (36.85, yy)], color=SLATE, lw=0.55, ms=3.5)
        rbox(ax, 37.0, yy - 0.95, 13.4, 1.9, "white", SLATE_EDGE, lw=0.5, r=0.4, z=3)
        text(ax, 43.7, yy, label, size=FT, color=INK)
    text(ax, 28.35, 2.2, "GELU activations; pretrained with masked-signal reconstruction and a contrastive loss",
         size=FT, color=MUTED, style="italic")


def lane_b_training(ax):
    rbox(ax, 57.0, 1.3, 30.0, 12.6, "white", "#d5d9dd", lw=0.5, r=0.7, z=1)
    lines = ("Training (per outer fold, one seed)",
             "pretraining: masked reconstruction + contrastive",
             "supervised: at most 100 epochs, Adam",
             "synthetic motion artifacts, probability 0.20",
             "checkpoint chosen on validation",
             "inputs: band-passed mean grey level and",
             "the same fold-specific learned flow as RespSalience")
    for i, sline in enumerate(lines):
        text(ax, 58.0, 12.75 - 1.55 * i, sline, size=FS_TINY if i == 0 else FT,
             color=SLATE if i == 0 else MUTED, ha="left", weight="bold" if i == 0 else "normal")


# ----------------------------------------------------------------------------- decision column
def decision(ax):
    rbox(ax, 88.6, 0.5, 10.9, 49.0, "white", "#c9d3da", lw=0.6, r=1.0, z=1)
    text(ax, 94.05, 47.6, "Decision", size=FS_LAB, weight="bold")
    text(ax, 94.05, 45.9, "both models", size=FS_TINY, color=MUTED)
    for i, (name, col) in enumerate((("Clear", CLEAR), ("Refer", REFER), ("Alert", ALERT))):
        y = 38.4 - 3.3 * i
        rbox(ax, 89.6, y - 1.15, 8.9, 2.3, "white", col, lw=0.8, r=0.5, z=3)
        text(ax, 94.05, y - 0.02, name, size=FS_SMALL, color=col, weight="bold", z=9)
    for i, sline in enumerate(("cut-offs fitted", "without test", "children")):
        text(ax, 94.05, 27.4 - 1.25 * i, sline, size=FS_TINY, color=MUTED)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subject", default="ID-1323")
    ap.add_argument("--video-id", default="100-4914")
    ap.add_argument("--flow-npz", default=None, help="default: legacy test-only learned flow for the subject")
    ap.add_argument("--v3-npz", default=None, help="depth/audio source (default: data/pedrr_signals_v3)")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "manuscript_update" / "figs"))
    ap.add_argument("--name", default="Fig4_architecture")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    F.setup_fonts()
    stem = f"Pediatric-RR_{a.subject}_{a.video_id}.npz"
    flow = load_signal(Path(a.flow_npz) if a.flow_npz else ROOT / "data" / "pedrr_signals_learned_clean" / stem,
                       "flow")
    v3 = Path(a.v3_npz) if a.v3_npz else ROOT / "data" / "pedrr_signals_v3" / stem
    depth, audio = load_signal(v3, "depth"), load_signal(v3, "audio")

    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, UX)
    ax.set_ylim(0, UY)
    ax.axis("off")
    lane_a(ax, flow)
    lane_b_top(ax, depth, flow, audio)
    lane_b_encoder(ax)
    lane_b_training(ax)
    decision(ax)
    if a.check:
        F.check_layout(fig, ax)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        p = out / f"{a.name}.{ext}"
        fig.savefig(p, dpi=600, facecolor="white")
        print("wrote", p)
    plt.close(fig)


if __name__ == "__main__":
    main()
