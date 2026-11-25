"""Fig. 2 (version 2): from chest video to the two read-outs, drawn with real data for one child.

(a) Signal extraction with the fold's learned extractor: a video frame, the optical flow the extractor reads, the
    EfficientPhys motion branch, and the clean waveform it produced for this child (outer-test signal of its fold).
(b) RespSalience: the 1-D CNN, this child's salience over rates (mean of the six seeds' normalised outputs, which
    reproduces the registered ensemble rate and score exactly; fig_data_example.py stops otherwise), and the two
    read-outs with this child's registered values and decisions.

Every architectural number comes from the frozen configs and the model code (extractor_config_frozen.yaml,
external/air-400/models/efficient_phys.py, respsalience_config_frozen.yaml, scripts/train_resp_salience_ssl.py).
The example child (ID-1323) was chosen for the figure on 2026-11-21, before any rerun result existed.

    python scripts/make_fig2_overview_v2.py --check          # writes outputs/manuscript_update/figs_v2/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import figstyle as S
from fig_data_example import load_example
from make_fig_pipeline_overview import flow_tiles, read_frames, video_path   # real frames and cached flow

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "manuscript_update" / "figs_v2"
SQ = 0.056                      # drawing units per pixel for the extractor's feature maps


def row_a(c: S.Canvas, frame, flow, ex, wave_start, wave_seconds):
    c.panel_label(0.3, 48.3, "a", "Signal extraction: one learned extractor per outer fold")
    yc, yt, ys = 37.0, 44.6, 30.4

    # video frame and optical flow (real)
    c.image(frame, 0.6, 33.0, 13.0, 8.0)
    c.text(7.1, yt, "Chest video")
    c.text(7.1, ys, "RGB, 25 fps", size=S.FS_TINY, color=S.GREY_D)
    c.arrow([(14.2, yc), (19.0, yc)])
    c.text(16.6, yc + 1.2, "body ROI", size=S.FS_TINY, color=S.GREY_D)
    c.image(flow, 19.6, 33.0, 8.0, 8.0)
    c.text(23.6, yt, "Optical flow")
    c.text(23.6, ys, r"$u$, $v$, $|f|$ at 96$\times$96", size=S.FS_TINY, color=S.GREY_D)
    c.arrow([(28.2, yc), (31.2, yc)])

    # EfficientPhys motion branch, flat feature maps sized by their spatial extent
    c.box(31.8, 31.6, 32.8, 11.2, ec=S.GREY_L)
    c.text(48.2, yt, "EfficientPhys motion branch")
    c.box(32.6, yc - 2.4, 2.6, 4.8, ec=S.FRONT, fc=S.FRONT_XL, z=3)
    c.text(33.9, yc + 0.9, r"$\Delta$", size=S.FS_SMALL, color=S.INK)
    c.text(33.9, yc - 1.0, "BN", size=S.FS_TINY, color=S.INK)
    maps = [(36.2, 96), (42.3, 94), None, (50.5, 47), (53.9, 45), None, (59.3, 22)]
    xs, prev = [], 35.2
    for m in maps:
        if m is None:
            continue
        x0, px = m
        s = SQ * px
        c.box(x0, yc - s / 2, s, s, ec=S.FRONT, fc=S.FRONT_XL, z=3)
        xs.append((x0, x0 + s))
    # connectors and attention masks
    c.line([(35.2, yc), (36.2, yc)], color=S.GREY_D, lw=0.5)
    c.line([(xs[0][1], yc), (xs[1][0], yc)], color=S.GREY_D, lw=0.5)
    c.line([(xs[1][1], yc), (48.1, yc)], color=S.GREY_D, lw=0.5)
    c.node(48.9, yc, 0.8, r"$\odot$", ec=S.FRONT)
    c.line([(49.7, yc), (xs[2][0], yc)], color=S.GREY_D, lw=0.5)
    c.line([(xs[2][1], yc), (xs[3][0], yc)], color=S.GREY_D, lw=0.5)
    c.line([(xs[3][1], yc), (57.0, yc)], color=S.GREY_D, lw=0.5)
    c.node(57.8, yc, 0.8, r"$\odot$", ec=S.FRONT)
    c.line([(58.6, yc), (xs[4][0], yc)], color=S.GREY_D, lw=0.5)
    c.text(48.9, yc + 1.9, "mask", size=S.FS_TINY, color=S.GREY_D)
    c.text(57.8, yc + 1.9, "mask", size=S.FS_TINY, color=S.GREY_D)
    # dense layers
    c.line([(xs[4][1], yc), (61.4, yc)], color=S.GREY_D, lw=0.5)
    c.box(61.4, yc - 2.1, 0.6, 4.2, ec=S.FRONT, fc=S.FRONT_XL, z=3)
    c.line([(62.0, yc), (62.9, yc)], color=S.GREY_D, lw=0.5)
    c.box(62.9, yc - 0.3, 0.6, 0.6, ec=S.FRONT, fc=S.FRONT_XL, z=3)
    c.text(62.5, yc + 3.3, "FC", size=S.FS_TINY, color=S.GREY_D)
    # dimension labels, one per stage
    c.text((xs[0][0] + xs[1][1]) / 2, 33.0, r"32$\times$96$^2$ $\to$ 94$^2$", size=S.FS_TINY, color=S.GREY_D)
    c.text((xs[2][0] + xs[3][1]) / 2, 33.0, r"64$\times$47$^2$ $\to$ 45$^2$", size=S.FS_TINY, color=S.GREY_D)
    c.text(59.9, 33.0, r"22$^2$", size=S.FS_TINY, color=S.GREY_D)
    c.text(62.75, 33.0, "128, 1", size=S.FS_TINY, color=S.GREY_D)
    c.arrow([(64.6, yc), (68.4, yc)])

    # the clean waveform this extractor produced for the child (real)
    a = c.data_axes(70.0, 34.0, 28.6, 8.2)
    fs = 25.0
    x = ex["waveform"]
    x = (x - x.mean()) / x.std()
    i0, n = int(round(wave_start * fs)), int(round(wave_seconds * fs))
    t = np.arange(n) / fs
    a.plot(t, x[i0:i0 + n], color=S.INK, lw=0.6)
    a.set_xlim(0, wave_seconds)
    a.set_xticks(np.arange(0, wave_seconds + 0.1, 4))
    a.spines["left"].set_visible(False)
    a.set_yticks([])
    a.set_ylim(-3.2, 3.2)
    a.set_xlabel("time (s)", fontsize=S.FS_TINY, labelpad=1.0)
    c.text(84.3, yt, r"Respiratory waveform $x(t)$")


def row_b(c: S.Canvas, ex):
    c.panel_label(0.3, 24.3, "b", "RespSalience: a distribution over rates, read out at the age threshold")
    yc, yt = 12.0, 20.6

    # input
    g = c.data_axes(0.8, 13.2, 10.4, 4.2)
    x = ex["waveform"]
    x = (x - x.mean()) / x.std()
    g.plot(np.arange(250) / 25.0, x[500:750], color=S.INK, lw=0.5)
    g.axis("off")
    c.text(6.0, yt, r"Input $x(t)$")
    c.text(6.0, 10.6, "detrend, band-pass", size=S.FS_TINY, color=S.GREY_D)
    c.text(6.0, 9.0, "0.1–1.7 Hz, z-score", size=S.FS_TINY, color=S.GREY_D)
    c.arrow([(11.6, yc), (12.6, yc)])

    # 1-D CNN: width ~ sequence length, height ~ sqrt(channels)
    blocks = [  # x0, width, channels, dims, operation
        (12.8, 8.0, 1, r"1$\times$1440", "input"),
        (22.4, 4.0, 32, r"32$\times$720", "k65, /2"),
        (28.6, 2.0, 64, r"64$\times$360", "k33, /2"),
        (33.8, 1.0, 128, r"128$\times$180", "k17, /2"),
        (38.9, 1.0, 128, r"128$\times$180", "k9"),
        (43.2, 0.5, 128, "128", "GAP"),
        (47.0, 0.5, 169, "169", r"FC, $\sigma$"),
    ]
    prev = None
    for x0, w, ch, dims, op in blocks:
        h = max(0.5, 0.64 * np.sqrt(ch))
        c.box(x0, yc - h / 2, w, h, ec=S.OURS, fc=S.OURS_XL, z=3)
        c.text(x0 + w / 2, 7.0, dims, size=S.FS_TINY, color=S.INK)
        c.text(x0 + w / 2, 5.4, op, size=S.FS_TINY, color=S.GREY_D)
        if prev is not None:
            c.line([(prev, yc), (x0, yc)], color=S.GREY_D, lw=0.5)
        prev = x0 + w
    c.text(30.1, yt, "1-D CNN")

    # this child's salience over rates (real)
    c.arrow([(prev, yc), (52.2, yc)])
    a = c.data_axes(53.2, 7.4, 21.6, 11.0)
    r, s = ex["bins"], ex["salience"]
    thr, rh, ref = ex["threshold"], ex["r_hat"], ex["reference"]
    top = s.max()
    a.fill_between(r[r >= thr], 0, s[r >= thr], color=S.OURS_L, lw=0, zorder=1)
    a.plot(r, s, color=S.OURS, lw=0.8, zorder=3)
    a.axvline(thr, color=S.GREY_D, lw=0.6, ls=(0, (3, 2)), zorder=2)
    a.set_xlim(6, 90)
    a.set_ylim(0, 1.3 * top)
    a.spines["left"].set_visible(False)
    a.set_yticks([])
    # x ticks: the axis ends, plus this child's estimate and reference rate (coloured tick labels)
    a.set_xticks([6, 30, rh, ref, 90])
    a.set_xticklabels(["6", "30", r"$\hat r$", "ref.", "90"])
    for lab, col in zip(a.get_xticklabels(), (S.INK, S.INK, S.REG, S.INK, S.INK)):
        lab.set_color(col)
    a.tick_params(axis="x", length=2.0)
    for v, col in ((rh, S.REG), (ref, S.INK)):
        a.plot([v], [0], marker="^", ms=3.2, color=col, clip_on=False, zorder=5, mec="none",
               transform=a.get_xaxis_transform())
    tau = a.text(thr + 1.0, 1.24 * top, r"$\tau = %d$" % thr, ha="left", va="top", fontsize=S.FS_TINY,
                 color=S.GREY_D)
    pl = a.text(73.0, 0.28 * top, r"$p$", ha="center", va="center", fontsize=S.FS_SMALL, color=S.OURS)
    c.texts += [tau, pl]
    a.set_xlabel("rate (breaths/min)", fontsize=S.FS_TINY, labelpad=1.0)
    hits = S.lines_cross_text(a, [tau, pl], [(r, s)])
    if hits:
        raise SystemExit(f"{hits} annotation(s) cross the salience curve")
    c.text(64.0, yt, r"Salience over rates, $\tilde s(r)$")

    # the two read-outs with this child's registered values
    xa = 75.4
    c.line([(xa, yc), (77.0, yc)], color=S.INK)
    c.line([(77.0, 7.2), (77.0, 16.8)], color=S.INK)
    c.arrow([(77.0, 16.8), (78.4, 16.8)])
    c.arrow([(77.0, 7.2), (78.4, 7.2)])
    rule_r = (r"$%.1f\geq\tau$: alert" if ex["who_alert"] else r"$%.1f<\tau$: no alert") % ex["r_hat"]
    rule_p = ((r"$%.2f\geq%.2f$ (cut-off): alert" if ex["alert"] else r"$%.2f<%.2f$ (cut-off): no alert")
              % (ex["p"], ex["cutoff"]))
    for y0, col, head, l1, l2 in (
            (16.8, S.REG, "Regression read-out", r"$\hat r=\Sigma_r\, r\,\tilde s(r)$", rule_r),
            (7.2, S.OURS, "Distributional read-out", r"$p=\Sigma_{r\geq\tau}\,\tilde s(r)$", rule_p)):
        c.line([(79.0, y0 - 3.3), (79.0, y0 + 2.6)], color=col, lw=1.2)
        c.text(80.0, y0 + 1.6, head, size=S.FS_LAB, color=col, ha="left")
        c.text(80.0, y0 - 0.5, l1, size=S.FS_SMALL, ha="left")
        c.text(80.0, y0 - 2.5, l2, size=S.FS_SMALL, ha="left", color=S.GREY_D)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frame-time", type=float, default=20.0)
    ap.add_argument("--crop", default="300,0,1700,860", help="x0,y0,x1,y1 source pixels (drops the ID banner)")
    ap.add_argument("--flow-chunk", type=int, default=2)
    ap.add_argument("--flow-frame", type=int, default=140)
    ap.add_argument("--wave-start", type=float, default=20.0)
    ap.add_argument("--wave-seconds", type=float, default=12.0)
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--name", default="Fig2_overview_v2")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    S.setup()
    ex = load_example()
    frame = read_frames(video_path(ex["subject"], ex["video"]), [a.frame_time],
                        tuple(int(v) for v in a.crop.split(",")), width_px=900)[0]
    flow = flow_tiles(ex["subject"], ex["video"], a.flow_chunk, [a.flow_frame], px=400)[0]
    c = S.Canvas(7.16, 100.0, 50.0)
    row_a(c, frame, flow, ex, a.wave_start, a.wave_seconds)
    c.line([(0.3, 26.2), (99.7, 26.2)], color=S.GREY_XL, lw=0.5)
    row_b(c, ex)
    if a.check:
        c.check()
    for p in c.save(Path(a.out_dir), a.name):
        print("wrote", p)


if __name__ == "__main__":
    main()
