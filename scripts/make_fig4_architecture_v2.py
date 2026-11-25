"""Fig. 4 (version 2): RespSalience beside the PRISM-Breath regression baseline, with PRISM-Breath's branch encoder.

Content is unchanged from version 1 (scripts/make_fig_architecture.py, commit 6dce5b9), which drew PRISM-Breath from
the code behind the published run and the saved config (src/core/prism_breath_model.py, variant prism_breath;
use_snr_fusion=False, num_experts=3, codebook 12, prototypes 6, seq_len 300, d_model 64); the clean rerun's
PRISM-Breath is that same configuration with fold-specific flow (outputs/rerun_cleanouter_v2/prism_config_frozen.yaml).
  branch encoder: conv k9 (32) -> conv k5 (64) -> mean of convs k3/7/15 -> gated scan (+residual) -> mean|max pool,
                  plus log|FFT| -> MLP (64) and 8 signal statistics -> MLP (32) -> linear -> e_m (64);
                  heads r_m (rate), lambda_m (scale, softplus), q_m (quality, sigmoid); GELU activations
  fusion:         s_m = mean agreement with the other branches; w = softmax(q_m s_m / lambda_m); rbar = sum w_m r_m;
                  [source/age-adapted e_m, 17 metadata] -> 3 experts gated by metadata -> z -> codebook (12)
                  -> + prototypes (6) -> z'
  heads:          r = rbar + correction(z', meta);  p = sigmoid(h(z', meta, r - tau_age))
What changed is the drawing (flat geometry, no badges or button shapes, training details moved to the caption) and
the data: the input glyphs are the example child's clean outer-fold signals (fold-specific learned flow; depth and
audio as copied into the same file), and the salience curve is the child's registered six-seed output.

    python scripts/make_fig4_architecture_v2.py --check      # writes outputs/manuscript_update/figs_v2/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import figstyle as S
from fig_data_example import SIG, load_example

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "manuscript_update" / "figs_v2"
FADED = "#c4c4c4"


def segment(x, t0=20.0, seconds=12.0, fs=25.0):
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise SystemExit("non-finite samples in an input glyph")
    x = (x - x.mean()) / (x.std() + 1e-12)
    i0, n = int(round(t0 * fs)), int(round(seconds * fs))
    seg = x[i0:i0 + n]
    return seg / max(np.abs(seg).max(), 1e-9)


def glyph(c, x0, x1, yc, amp, y, color, lw=0.5):
    c.ax.plot(np.linspace(x0, x1, len(y)), yc + amp * y, color=color, lw=lw, zorder=5, solid_joinstyle="round")


def lane_a(c, ex, flow):
    c.panel_label(0.3, 50.4, "a", "RespSalience: one input, one distribution over rates")
    yc, yt = 44.6, 48.0
    glyph(c, 1.2, 11.0, yc, 1.7, flow[:150], S.INK)
    c.text(6.1, yt, r"Learned flow $x(t)$", size=S.FS_SMALL)
    c.arrow([(11.6, yc), (13.6, yc)], color=S.OURS)
    c.box(14.0, yc - 2.4, 12.6, 4.8, ec=S.OURS, fc=S.OURS_XL, z=2)
    c.text(20.3, yc + 0.9, "1-D CNN", size=S.FS_SMALL)
    c.text(20.3, yc - 1.0, "six seeds per fold", size=S.FS_TINY, color=S.GREY_D)
    c.arrow([(27.0, yc), (29.4, yc)], color=S.OURS)
    a = c.data_axes(30.0, yc - 2.8, 14.0, 4.9)
    r, s, thr = ex["bins"], ex["salience"], ex["threshold"]
    a.fill_between(r[r >= thr], 0, s[r >= thr], color=S.OURS_L, lw=0)
    a.plot(r, s, color=S.OURS, lw=0.7)
    a.axvline(thr, color=S.GREY_D, lw=0.5, ls=(0, (2.5, 1.5)))
    a.set_xlim(6, 90)
    a.set_ylim(0, 1.15 * s.max())
    a.axis("off")
    a.plot([6, 90], [0, 0], color=S.GREY_M, lw=0.4, clip_on=False)
    c.text(37.0, yt, r"$\tilde s(r)$ over 169 rates", size=S.FS_SMALL)
    c.arrow([(44.6, yc), (46.6, yc)], color=S.OURS)
    c.box(47.0, yc - 2.4, 17.6, 4.8, ec=S.OURS, fc="white", lw=0.8, z=2)
    c.text(55.8, yc, r"$p=\Sigma_{r\geq\tau_{\mathrm{age}}}\,\tilde s(r)$", size=S.FS_SMALL)
    c.text(55.8, yt, "Distributional read-out", size=S.FS_SMALL, color=S.OURS)
    c.arrow([(64.6, yc), (86.6, yc)], color=S.OURS)
    c.text(75.6, yc + 1.1, r"score $p$", size=S.FS_TINY, color=S.OURS)


def lane_b(c, depth, flow, audio):
    c.panel_label(0.3, 38.6, "b", "PRISM-Breath (regression baseline): a fused rate, then a tachypnea head")
    # inputs and branch encoders
    rows = ((33.6, "depth", depth, True), (28.8, "flow", flow, True), (24.0, "audio", audio, False))
    for y, name, sig, on in rows:
        col = S.INK if on else FADED
        c.text(1.0, y, name, size=S.FS_TINY, color=S.GREY_D if on else FADED, ha="left")
        glyph(c, 4.6, 11.0, y, 1.1, sig, col, lw=0.45)
        c.arrow([(11.5, y), (13.0, y)], color=S.PRISM if on else FADED)
        c.box(13.3, y - 1.4, 11.0, 2.8, ec=S.PRISM if on else FADED, fc="white", z=2)
        c.text(18.8, y, "branch encoder", size=S.FS_TINY, color=S.INK if on else FADED)
        c.line([(24.3, y), (25.8, y)], color=S.PRISM if on else FADED, lw=0.6)
    c.text(18.8, 21.4, "zero weight on this cohort", size=S.FS_TINY, color=FADED, style="italic")
    c.text(6.0, 21.4, "12-s windows", size=S.FS_TINY, color=S.GREY_D)
    c.line([(25.8, 24.0), (25.8, 33.6)], color=S.PRISM, lw=0.6)
    c.arrow([(25.8, 33.0), (28.0, 33.0)], color=S.PRISM)
    c.arrow([(25.8, 25.0), (28.0, 25.0)], color=S.PRISM)
    c.text(27.9, 36.3, r"$\hat r_m,\lambda_m,q_m$", size=S.FS_TINY, color=S.GREY_D, ha="right")
    c.text(26.9, 26.2, r"$e_m$", size=S.FS_TINY, color=S.GREY_D)

    # reliability weighting of the branch rates
    c.box(28.2, 29.6, 18.6, 7.0, ec=S.PRISM, z=2)
    c.text(37.5, 35.3, "Reliability weighting", size=S.FS_SMALL)
    c.text(37.5, 33.2, r"$w_m=\mathrm{softmax}(q_m s_m/\lambda_m)$", size=S.FS_TINY)
    c.text(37.5, 31.4, r"$\bar r=\Sigma_m\, w_m \hat r_m$; $s_m$: branch agreement", size=S.FS_TINY)
    # latent fusion: three experts gated by metadata
    c.box(28.2, 19.6, 18.6, 8.6, ec=S.PRISM, z=2)
    c.text(37.5, 26.9, "Latent fusion", size=S.FS_SMALL)
    c.text(37.5, 25.2, "age/source adapter, 17 metadata", size=S.FS_TINY, color=S.GREY_D)
    for i in range(3):
        yy = 23.4 - 1.25 * i
        c.box(29.4, yy - 0.5, 6.4, 1.0, ec=S.GREY_M, fc=S.PRISM_XL, lw=0.4, z=3)
        c.text(32.6, yy, f"expert {i + 1}", size=S.FS_TINY - 0.5, color=S.INK)
        c.line([(35.8, yy), (38.0, 22.15)], color=S.GREY_M, lw=0.4)
    c.node(38.8, 22.15, 0.8, r"$\Sigma$", ec=S.PRISM, size=S.FS_TINY)
    c.text(38.8, 20.5, "gated", size=S.FS_TINY - 0.5, color=S.GREY_D)
    c.arrow([(39.6, 22.15), (42.6, 22.15)], color=S.PRISM)
    c.text(44.4, 22.15, r"$z$", size=S.FS_TINY)

    # codebook and prototypes
    c.arrow([(46.8, 26.4), (48.6, 26.4)], color=S.PRISM)
    c.box(48.8, 24.6, 8.6, 3.6, ec=S.PRISM, z=2)
    c.text(53.1, 27.0, "codebook", size=S.FS_TINY)
    c.text(53.1, 25.6, "12 codes", size=S.FS_TINY, color=S.GREY_D)
    c.arrow([(53.1, 24.6), (53.1, 23.4)], color=S.PRISM)
    c.box(48.8, 19.6, 8.6, 3.8, ec=S.PRISM, z=2)
    c.text(53.1, 22.2, "prototypes", size=S.FS_TINY)
    c.text(53.1, 20.7, r"6, added to $z$", size=S.FS_TINY, color=S.GREY_D)

    # heads
    c.line([(57.4, 21.5), (58.8, 21.5)], color=S.PRISM)
    c.line([(58.8, 21.5), (58.8, 31.2)], color=S.PRISM)
    c.arrow([(58.8, 31.2), (60.2, 31.2)], color=S.PRISM)
    c.arrow([(58.8, 23.0), (60.2, 23.0)], color=S.PRISM)
    c.text(58.0, 20.2, r"$z'$", size=S.FS_TINY)
    c.arrow([(46.8, 35.0), (60.2, 35.0)], color=S.PRISM)
    c.text(53.5, 36.0, r"$\bar r$", size=S.FS_TINY)
    c.box(60.4, 29.6, 19.6, 7.0, ec=S.REG, z=2)
    c.text(61.2, 35.3, "Rate head", size=S.FS_SMALL, color=S.REG, ha="left")
    c.text(61.2, 33.2, r"$\hat r=\bar r+\Delta(z',\mathrm{meta})$", size=S.FS_TINY, ha="left")
    c.text(61.2, 31.2, r"WHO rule: alert if $\hat r\geq\tau_{\mathrm{age}}$", size=S.FS_TINY, color=S.GREY_D,
           ha="left")
    c.arrow([(77.6, 29.6), (77.6, 28.2)], color=S.REG)
    c.text(77.0, 28.9, r"$\hat r-\tau_{\mathrm{age}}$", size=S.FS_TINY, color=S.REG, ha="right")
    c.box(60.4, 19.6, 19.6, 8.6, ec=S.REG, z=2)
    c.text(61.2, 26.8, "Tachypnea head", size=S.FS_SMALL, color=S.REG, ha="left")
    c.text(61.2, 24.9, r"$p=\sigma(h(z',\mathrm{meta},\hat r-\tau_{\mathrm{age}}))$", size=S.FS_TINY, ha="left")
    c.text(61.2, 22.5, r"AUROCs are computed from $p$", size=S.FS_TINY, color=S.GREY_D, ha="left")
    c.text(61.2, 20.7, "+ uncertainty and auxiliary heads", size=S.FS_TINY, color=S.GREY_D, ha="left")
    c.arrow([(80.0, 33.2), (86.6, 33.2)], color=S.REG)
    c.text(83.3, 34.2, r"$\hat r$", size=S.FS_TINY, color=S.REG)
    c.arrow([(80.0, 24.0), (86.6, 24.0)], color=S.REG)
    c.text(83.3, 25.0, r"$p$", size=S.FS_TINY, color=S.REG)


def lane_c(c):
    c.panel_label(0.3, 16.4, "c", "PRISM-Breath branch encoder (one per modality, separate weights)")
    yc = 8.4
    c.box(1.4, yc - 0.3, 5.0, 0.6, ec=S.PRISM, fc=S.PRISM_XL, z=3)
    c.text(0.9, yc - 1.4, r"$x_m$ (300)", size=S.FS_TINY, color=S.GREY_D, ha="left")
    c.arrow([(6.4, yc), (8.2, yc)], color=S.PRISM)
    stages = [  # x0, width, height, label inside, label below
        (8.4, 5.6, 2.6, "conv", r"$k$ 9, 32 ch"),
        (16.0, 5.6, 3.4, "conv", r"$k$ 5, 64 ch"),
        (23.6, 9.0, 3.4, "3 convs, mean", r"$k$ 3, 7, 15"),
        (34.6, 7.6, 3.4, "gated scan", "+ residual"),
        (44.2, 7.6, 3.4, "mean | max", "pooling"),
    ]
    prev = None
    for x0, w, h, inside, below in stages:
        c.box(x0, yc - h / 2, w, h, ec=S.PRISM, fc="white", z=3)
        c.text(x0 + w / 2, yc, inside, size=S.FS_TINY)
        c.text(x0 + w / 2, yc - h / 2 - 1.0, below, size=S.FS_TINY, color=S.GREY_D)
        if prev is not None:
            c.arrow([(prev, yc), (x0 - 0.2, yc)], color=S.PRISM)
        prev = x0 + w
    xj = 55.0
    c.arrow([(prev, yc), (xj - 0.8, yc)], color=S.PRISM)
    c.node(xj, yc, 0.75, r"$\oplus$", ec=S.PRISM, size=S.FS_SMALL)
    for yy, label in ((13.6, r"log$|$FFT$|$ $\to$ MLP (64)"), (3.2, r"8 statistics $\to$ MLP (32)")):
        c.line([(5.6, yc + (0.3 if yy > yc else -0.3)), (5.6, yy)], color=S.GREY_M, lw=0.5)
        c.arrow([(5.6, yy), (26.4, yy)], color=S.GREY_M, lw=0.5)
        c.box(26.6, yy - 0.9, 16.0, 1.8, ec=S.GREY_M, fc="white", lw=0.4, z=3)
        c.text(34.6, yy, label, size=S.FS_TINY)
        c.line([(42.6, yy), (xj, yy)], color=S.GREY_M, lw=0.5)
        c.arrow([(xj, yy), (xj, yc + (0.75 if yy > yc else -0.75))], color=S.GREY_M, lw=0.5)
    c.arrow([(xj + 0.75, yc), (57.8, yc)], color=S.PRISM)
    c.box(58.0, yc - 1.8, 0.8, 3.6, ec=S.PRISM, fc=S.PRISM_XL, z=3)
    c.text(58.4, yc + 2.8, r"$e_m$ (64)", size=S.FS_TINY)
    xv = 61.2
    c.line([(58.8, yc), (xv, yc)], color=S.PRISM)
    for yy, label in ((12.0, r"rate $\hat r_m$"), (8.4, r"scale $\lambda_m$ (softplus)"),
                      (4.8, r"quality $q_m$ (sigmoid)")):
        c.line([(xv, yc), (xv, yy)], color=S.PRISM)
        c.arrow([(xv, yy), (62.8, yy)], color=S.PRISM)
        c.box(63.0, yy - 1.0, 16.0, 2.0, ec=S.PRISM, fc="white", z=3)
        c.text(71.0, yy, label, size=S.FS_TINY)
    c.text(81.0, 9.6, "GELU activations", size=S.FS_TINY, color=S.GREY_D, ha="left")
    c.text(81.0, 7.9, "pretrained by masked-signal", size=S.FS_TINY, color=S.GREY_D, ha="left")
    c.text(81.0, 6.3, "reconstruction + contrastive", size=S.FS_TINY, color=S.GREY_D, ha="left")


def decision(c):
    c.box(86.8, 19.6, 12.6, 30.4, ec=S.GREY_L, z=1)
    c.text(93.1, 46.6, "Decision", size=S.FS_LAB)
    c.text(93.1, 44.6, "(both models)", size=S.FS_TINY, color=S.GREY_D)
    c.text(93.1, 31.0, "clear / refer / alert", size=S.FS_TINY)
    c.text(93.1, 28.6, "age-band cut-offs", size=S.FS_TINY, color=S.GREY_D)
    c.text(93.1, 27.0, "fitted on inner folds", size=S.FS_TINY, color=S.GREY_D)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--name", default="Fig4_architecture_v2")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    S.setup()
    ex = load_example()
    z = np.load(SIG / f"fold{ex['fold']}" / f"Pediatric-RR_{ex['subject']}_{ex['video']}.npz", allow_pickle=False)
    depth, flow, audio = segment(z["depth"]), segment(z["flow"]), segment(z["audio"])
    c = S.Canvas(7.16, 100.0, 52.0)
    lane_a(c, ex, flow)
    c.line([(0.3, 40.4), (86.0, 40.4)], color=S.GREY_XL, lw=0.5)
    lane_b(c, depth, flow, audio)
    c.line([(0.3, 18.2), (99.7, 18.2)], color=S.GREY_XL, lw=0.5)
    lane_c(c)
    decision(c)
    if a.check:
        c.check()
    for p in c.save(Path(a.out_dir), a.name):
        print("wrote", p)


if __name__ == "__main__":
    main()
