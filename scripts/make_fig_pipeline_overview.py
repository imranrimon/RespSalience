"""Overview figure: video frames -> optical flow -> fold-specific EfficientPhys -> respiratory waveform ->
RespSalience 1-D CNN -> salience over rates -> regression vs distributional read-out.

Every architectural number is taken from the frozen rerun configs and the model code:
  outputs/rerun_cleanouter_v2/extractor_config_frozen.yaml, respsalience_config_frozen.yaml,
  external/air-400/models/efficient_phys.py, scripts/train_resp_salience_ssl.py.
The video frames, the optical flow and the waveform are real data for one child; the salience curve is
SCHEMATIC (the figure shows no result).  The waveform defaults to the legacy test-only learned-flow file;
after the clean outer extractors exist, pass --signal-npz with that child's clean fold signal.

Outputs PDF (vector; raster panels embedded), PNG at 600 dpi and SVG (editable text).  --check prints every
pair of overlapping text labels (and labels that leave the canvas or sit on an image).

Run from the repo root:
  python scripts/make_fig_pipeline_overview.py --out-dir outputs/manuscript_update/figs --check
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RERUN = ROOT / "outputs" / "rerun_cleanouter_v2"
CACHE = ROOT / "data" / "pedrr_learned_cache" / "full" / "PEDRR" / "4ab759328c87a63b22ebe41e6a33c41f4eddbf1602d2961c7b6b71889aef323e"

# ----------------------------------------------------------------------------- style
W_IN = 7.16                      # IEEE double-column width
UX, UY = 100.0, 54.0             # drawing units; 1 unit = W_IN / 100 inch on both axes
H_IN = W_IN * UY / UX

INK, MUTED, FAINT = "#1d2733", "#56606a", "#9aa3ab"
FRONT, FRONT_FILL, FRONT_BAND = "#2f6a8a", "#e6f0f5", "#f5f8fa"
RS, RS_FILL, RS_BAND = "#1f4e79", "#e4edf8", "#f4f7fc"
REG, REG_FILL = "#b9562a", "#fbefe8"
DIST, DIST_FILL = "#1f5a8a", "#e1ecf7"
CLEAR, REFER, ALERT = "#2f855a", "#b7790f", "#c0392b"
SLAB_2D, SLAB_1D, ATTN = "#9cc3dc", "#8fb3dd", "#e39a4c"

FS_HEAD, FS_LAB, FS_SMALL, FS_TINY = 7.4, 6.6, 6.0, 5.6
TEXTS = []                       # every label, for the overlap check


def setup_fonts():
    plt.rcParams.update({
        "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False,
    })


# ----------------------------------------------------------------------------- primitives
def rbox(ax, x, y, w, h, fc, ec, lw=0.7, r=0.8, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z, joinstyle="round"))


def arrow(ax, pts, color=INK, lw=0.8, ms=5.5, z=6):
    """Polyline arrow through pts; arrowhead at the last point."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=z))


def text(ax, x, y, s, size=FS_LAB, color=INK, ha="center", va="center", weight="normal", style="normal", z=8,
         check=True, **kw):
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style, zorder=z,
                **kw)
    if check:
        TEXTS.append(t)
    return t


def shade(hex_color, f):
    """f > 0 lightens towards white, f < 0 darkens towards black."""
    c = np.array(matplotlib.colors.to_rgb(hex_color))
    return tuple(c + (1 - c) * f) if f >= 0 else tuple(c * (1 + f))


def cuboid(ax, x, y, w, h, d, color, z=4, lw=0.5):
    """Feature-map slab: front face (x, y, w, h) plus an oblique top and right face of depth d.
    Returns the right edge (including the oblique face)."""
    dx, dy = 0.62 * d, 0.50 * d
    ec = shade(color, -0.45)
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, fc=shade(color, 0.45), ec=ec, lw=lw, zorder=z, joinstyle="round"))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, fc=shade(color, -0.12), ec=ec, lw=lw, zorder=z, joinstyle="round"))
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec=ec, lw=lw, zorder=z + 0.1, joinstyle="round"))
    return x + w + dx


def image_stack(ax, imgs, x, y, w, h, off=0.8, z=3):
    """Draw imgs back-to-front; the LAST image is the front one, lower-left corner at (x, y)."""
    n = len(imgs)
    for i, im in enumerate(imgs):
        k = n - 1 - i
        x0, y0 = x + k * off, y + k * off
        ax.add_patch(Rectangle((x0 + 0.22, y0 - 0.22), w, h, fc="#000000", alpha=0.10, lw=0, zorder=z + 2 * i))
        ax.imshow(im, extent=(x0, x0 + w, y0, y0 + h), zorder=z + 2 * i + 1, interpolation="bilinear",
                  aspect="auto")
        ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec="white", lw=0.9, zorder=z + 2 * i + 1.2))
        ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=shade(INK, 0.35), lw=0.35, zorder=z + 2 * i + 1.3))


# ----------------------------------------------------------------------------- data
def video_path(subject, video_id):
    with open(RERUN / "inventory" / "video_files.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["subject_id"] == subject and row["video_id"] == video_id:
                return Path(row["abs_path"])
    raise SystemExit(f"{subject}/{video_id} not in inventory/video_files.csv")


def read_frames(path, times_s, crop, width_px=760):
    """Frames at the given times, cropped to (x0, y0, x1, y1) in source pixels (this removes the burned-in clip
    ID banner at the lower left), resized to width_px, RGB float in [0, 1]."""
    cap = cv2.VideoCapture(str(path))
    out = []
    for t in times_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        if not ok:
            raise SystemExit(f"cannot read {path} at {t} s")
        x0, y0, x1, y1 = crop
        fr = fr[y0:y1, x0:x1]
        hpx = int(round(width_px * fr.shape[0] / fr.shape[1]))
        fr = cv2.resize(fr, (width_px, hpx), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    cap.release()
    return out


def _colorwheel():
    ry, yg, gc, cb, bm, mr = 15, 6, 4, 11, 13, 6
    cw = np.zeros((ry + yg + gc + cb + bm + mr, 3))
    c = 0
    cw[c:c + ry, 0] = 255; cw[c:c + ry, 1] = np.floor(255 * np.arange(ry) / ry); c += ry
    cw[c:c + yg, 0] = 255 - np.floor(255 * np.arange(yg) / yg); cw[c:c + yg, 1] = 255; c += yg
    cw[c:c + gc, 1] = 255; cw[c:c + gc, 2] = np.floor(255 * np.arange(gc) / gc); c += gc
    cw[c:c + cb, 1] = 255 - np.floor(255 * np.arange(cb) / cb); cw[c:c + cb, 2] = 255; c += cb
    cw[c:c + bm, 2] = 255; cw[c:c + bm, 0] = np.floor(255 * np.arange(bm) / bm); c += bm
    cw[c:c + mr, 2] = 255 - np.floor(255 * np.arange(mr) / mr); cw[c:c + mr, 0] = 255
    return cw / 255.0


def flow_to_rgb(u, v, maxmag):
    """Middlebury colour coding (zero motion = white)."""
    cw = _colorwheel()
    n = len(cw)
    rad = np.sqrt(u ** 2 + v ** 2) / (maxmag + 1e-9)
    ang = np.arctan2(-v, -u) / np.pi
    fk = (ang + 1) / 2 * (n - 1)
    k0 = np.floor(fk).astype(int)
    k1 = (k0 + 1) % n
    f = fk - k0
    img = np.zeros(u.shape + (3,))
    for i in range(3):
        col = (1 - f) * cw[k0, i] + f * cw[k1, i]
        inside = rad <= 1
        col[inside] = 1 - rad[inside] * (1 - col[inside])
        col[~inside] *= 0.75
        img[..., i] = col
    return np.clip(img, 0, 1)


def flow_tiles(subject, video_id, chunk, frames, px=300):
    """The extractor's actual input: cached coarse-to-fine flow on the body ROI (channels u, v, |f|)."""
    a = np.load(CACHE / f"{subject}_{video_id}_input_{chunk:03d}.npy", mmap_mode="r")
    uv = np.asarray(a[:, :, :, :2], dtype=np.float32)
    uv = uv - np.median(uv, axis=(1, 2), keepdims=True)          # per-frame background motion -> white
    maxmag = float(np.percentile(np.sqrt((uv ** 2).sum(-1)), 99.0))
    out = []
    for fi in frames:
        rgb = flow_to_rgb(uv[fi, :, :, 0], uv[fi, :, :, 1], maxmag)
        out.append(np.clip(cv2.resize(rgb, (px, px), interpolation=cv2.INTER_CUBIC), 0, 1))
    return out


def waveform(npz_path, t0, seconds, fs=25.0):
    z = np.load(npz_path, allow_pickle=True)
    x = np.asarray(z["flow"], dtype=np.float64)
    if x.shape != (1440,) or not np.all(np.isfinite(x)):
        raise SystemExit(f"{npz_path}: expected 1440 finite flow samples, got {x.shape}")
    x = (x - x.mean()) / (x.std() + 1e-12)
    i0, n = int(round(t0 * fs)), int(round(seconds * fs))
    return np.arange(n) / fs, x[i0:i0 + n]


def schematic_salience():
    """Schematic s(r) on the 169-bin grid (6-90 breaths/min, step 0.5). NOT a model output."""
    r = np.arange(6.0, 90.0 + 1e-6, 0.5)
    s = (1.00 * np.exp(-0.5 * ((r - 29.0) / 5.5) ** 2) + 0.55 * np.exp(-0.5 * ((r - 47.0) / 3.6) ** 2)
         + 0.36 * np.exp(-0.5 * ((r - 64.0) / 4.8) ** 2) + 0.20 * np.exp(-0.5 * ((r - 76.0) / 6.0) ** 2) + 0.05)
    return r, s / s.max()


# ----------------------------------------------------------------------------- layout
def headers(ax):
    rbox(ax, 0.5, 29.2, 99.0, 24.3, FRONT_BAND, "#d5e1e8", lw=0.6, r=1.2, z=0)
    rbox(ax, 0.5, 0.5, 99.0, 27.9, RS_BAND, "#d3deec", lw=0.6, r=1.2, z=0)
    for y, col, num, label in ((51.9, FRONT, "1", "Signal extraction (one extractor per outer fold)"),
                               (26.8, RS, "2", "RespSalience: a distribution over rates, read out at the age threshold")):
        ax.add_patch(Circle((2.3, y), 0.95, fc=col, ec="none", zorder=9))
        text(ax, 2.3, y - 0.05, num, size=FS_SMALL, color="white", weight="bold", z=10, check=False)
        text(ax, 3.75, y, label, size=FS_HEAD, color=col, ha="left", weight="bold")


def row1(ax, frames, tiles, t, x):
    yc = 41.8
    # (a) video frames
    w = 11.5
    h = w * frames[0].shape[0] / frames[0].shape[1]
    image_stack(ax, frames, 2.2, yc - h / 2 - 0.8, w, h, off=0.8)
    text(ax, 2.2 + w / 2 + 0.8, 49.1, "Chest video", weight="bold")
    text(ax, 2.2 + w / 2 + 0.4, 35.3, "RGB, 25 fps", size=FS_SMALL, color=MUTED)
    text(ax, 2.2 + w / 2 + 0.4, 34.0, "57.6 s per child", size=FS_SMALL, color=MUTED)
    # body ROI + flow
    arrow(ax, [(15.75, yc), (21.15, yc)], color=FRONT)
    text(ax, 18.45, yc + 1.05, "body ROI", size=FS_TINY, color=MUTED)
    text(ax, 18.45, yc - 1.05, "YOLOv8m", size=FS_TINY, color=MUTED)
    s = 7.0
    image_stack(ax, tiles, 21.6, yc - s / 2 - 0.8, s, s, off=0.8)
    text(ax, 21.6 + s / 2 + 0.8, 49.1, "Optical flow", weight="bold")
    text(ax, 25.9, 35.3, "coarse-to-fine", size=FS_SMALL, color=MUTED)
    text(ax, 25.9, 34.0, r"$(u, v, |f|)$, 96$\times$96", size=FS_SMALL, color=MUTED)
    text(ax, 25.9, 32.7, r"180-frame chunks", size=FS_SMALL, color=MUTED)
    arrow(ax, [(30.55, yc), (32.75, yc)], color=FRONT)

    # (b) EfficientPhys motion branch
    x0, x1, y0, y1 = 32.9, 76.4, 30.5, 50.4
    rbox(ax, x0, y0, x1 - x0, y1 - y0, "white", FRONT, lw=0.8, r=1.0, z=1)
    text(ax, (x0 + x1) / 2, y1 - 1.2, "Learned flow extractor (EfficientPhys motion branch)", color=FRONT,
         weight="bold")
    ycn = 42.0
    rbox(ax, 33.8, ycn - 3.0, 2.5, 6.0, FRONT_FILL, FRONT, lw=0.6, r=0.5, z=3)
    text(ax, 35.05, ycn + 1.25, r"$\Delta_t$", color=FRONT)
    text(ax, 35.05, ycn - 1.25, "BN", size=FS_SMALL, color=FRONT)

    def slab(xl, side, d, lab):
        r = cuboid(ax, xl, ycn - side / 2, side * 0.36, side, d, SLAB_2D)
        text(ax, xl + side * 0.18 + 0.3 * d, ycn - side / 2 - 1.05, lab, size=FS_TINY, color=MUTED)
        return r

    def link(xa, xb, label=None):
        arrow(ax, [(xa, ycn), (xb, ycn)], color=FRONT, lw=0.6, ms=4)
        if label:
            text(ax, (xa + xb) / 2, ycn + 0.85, label, size=FS_TINY, color=MUTED)

    def mask(xm):
        ax.add_patch(Circle((xm, ycn), 0.95, fc="white", ec=ATTN, lw=0.8, zorder=7))
        text(ax, xm, ycn - 0.02, r"$\odot$", size=FS_LAB + 0.6, color=shade(ATTN, -0.35), z=8, check=False)
        text(ax, xm, ycn + 1.95, "mask", size=FS_TINY, color=shade(ATTN, -0.35))

    link(36.35, 37.75)
    r1 = slab(37.8, 6.4, 1.15, r"32$\times$96$^2$")
    r2 = slab(r1 + 1.45, 6.2, 1.15, r"32$\times$94$^2$")
    text(ax, (37.8 + r2) / 2, ycn + 4.6, r"TSM-conv $\times$2", size=FS_TINY, color=INK)
    link(r2 + 0.05, r2 + 0.7)
    mask(r2 + 1.65)
    link(r2 + 2.6, r2 + 5.2, "pool")
    xb = r2 + 5.25
    r3 = slab(xb, 3.75, 1.9, r"64$\times$47$^2$")
    r4 = slab(r3 + 1.75, 3.6, 1.9, r"64$\times$45$^2$")
    text(ax, (xb + r4) / 2, ycn + 4.6, r"TSM-conv $\times$2", size=FS_TINY, color=INK)
    link(r4 + 0.05, r4 + 0.7)
    mask(r4 + 1.65)
    link(r4 + 2.6, r4 + 5.2, "pool")
    r5 = slab(r4 + 5.25, 1.9, 1.9, r"64$\times$22$^2$")
    xf = r5 + 1.35
    link(r5 + 0.05, xf - 0.05)
    cuboid(ax, xf, ycn - 2.4, 0.5, 4.8, 0.5, SLAB_2D)
    text(ax, xf + 0.4, ycn + 3.45, "FC 128", size=FS_TINY, color=MUTED)
    link(xf + 0.85, xf + 2.0)
    cuboid(ax, xf + 2.05, ycn - 0.3, 0.6, 0.6, 0.5, SLAB_2D)
    text(ax, xf + 2.5, ycn + 1.45, "FC 1", size=FS_TINY, color=MUTED)
    # per-frame output -> waveform post-processing
    px0 = xf + 4.1
    link(xf + 2.95, px0 - 0.05)
    rbox(ax, px0, ycn - 3.0, x1 - 0.8 - px0, 6.0, FRONT_FILL, FRONT, lw=0.6, r=0.5, z=3)
    for i, sline in enumerate(("cumsum", "detrend", r"0.2$-$1.7 Hz")):
        text(ax, (px0 + x1 - 0.8) / 2, ycn + 1.75 - 1.75 * i, sline, size=FS_TINY, color=FRONT)
    text(ax, (x0 + x1) / 2, y0 + 2.45, r"TSM-conv: temporal shift, 3$\times$3 conv, tanh;  mask: 1$\times$1 conv, "
         r"sigmoid, normalised", size=FS_TINY, color=MUTED)
    text(ax, (x0 + x1) / 2, y0 + 1.1, "fit on the fold's training children only; PSD-MSE loss; final-epoch weights",
         size=FS_TINY, color=MUTED, style="italic")

    # (c) waveform
    arrow(ax, [(x1 + 0.05, yc), (78.25, yc)], color=FRONT)
    wx0, wx1, wy0, wy1 = 78.4, 99.0, 36.3, 47.4
    text(ax, (wx0 + wx1) / 2, 49.1, r"Respiratory waveform $x(t)$", weight="bold")
    rbox(ax, wx0, wy0, wx1 - wx0, wy1 - wy0, "white", "#c9d3da", lw=0.6, r=0.6, z=1)
    a0, a1, base = wx0 + 1.1, wx1 - 1.3, wy0 + 2.2
    amp = (wy1 - base - 1.3) / 2
    mid = base + 0.55 + amp
    ax.plot(a0 + (a1 - a0) * t / t[-1], mid + amp * x / max(np.abs(x).max(), 1e-9), color=FRONT, lw=0.75,
            zorder=5, solid_joinstyle="round")
    ax.plot([a0, a1], [base, base], color=FAINT, lw=0.5, zorder=4)
    for sec in range(0, int(round(t[-1])) + 1, 4):
        xx = a0 + (a1 - a0) * sec / t[-1]
        ax.plot([xx, xx], [base, base - 0.35], color=FAINT, lw=0.5, zorder=4)
        text(ax, xx, base - 1.05, f"{sec}" if xx < a1 - 0.1 else f"{sec} s", size=FS_TINY, color=MUTED)
    text(ax, (wx0 + wx1) / 2, 35.0, "1,440 samples = 57.6 s at 25 Hz", size=FS_SMALL, color=MUTED)
    text(ax, (wx0 + wx1) / 2, 33.7, f"({t[-1] + t[1]:.0f} s shown)", size=FS_SMALL, color=MUTED)


def row2(ax, t, x):
    yc = 14.2
    # input + preprocessing
    bx0, bx1, by0, by1 = 1.5, 11.3, 6.6, 22.6
    rbox(ax, bx0, by0, bx1 - bx0, by1 - by0, "white", RS, lw=0.7, r=0.7, z=2)
    text(ax, (bx0 + bx1) / 2, by1 - 1.2, "Input", size=FS_SMALL, color=RS, weight="bold")
    g0, g1, gm = bx0 + 1.0, bx1 - 1.0, by1 - 3.4
    k = min(len(t), 150)
    ax.plot(g0 + (g1 - g0) * t[:k] / t[k - 1], gm + 1.0 * x[:k] / max(np.abs(x[:k]).max(), 1e-9), color=FRONT,
            lw=0.6, zorder=5)
    text(ax, (bx0 + bx1) / 2, by1 - 5.55, r"$x(t)$ from step 1", size=FS_TINY, color=MUTED)
    for i, sline in enumerate(("detrend", "band-pass", r"0.1$-$1.7 Hz", "z-score")):
        text(ax, (bx0 + bx1) / 2, 14.6 - 1.45 * i, sline, size=FS_TINY, color=INK)
    arrow(ax, [(bx1 + 0.05, yc), (12.85, yc)], color=RS)

    # RespSalience 1-D CNN
    x0, x1, y0, y1 = 13.0, 49.6, 3.0, 24.6
    rbox(ax, x0, y0, x1 - x0, y1 - y0, "white", RS, lw=0.8, r=1.0, z=1)
    text(ax, (x0 + x1) / 2, y1 - 1.2, "RespSalience 1-D CNN", color=RS, weight="bold")

    def fmap(xl, length, ch, top, bot, d=0.9):
        w = 1.1 * np.log2(length / 90.0) + 0.55
        h = 0.75 + 1.05 * np.log2(ch) if ch > 1 else 0.6
        r = cuboid(ax, xl, yc - h / 2, w, h, d, SLAB_1D)
        text(ax, xl + w / 2 + 0.3 * d, yc + h / 2 + 0.5 * d + 0.95, top, size=FS_TINY, color=MUTED)
        if bot:
            text(ax, xl + w / 2, yc - h / 2 - 1.05, bot, size=FS_TINY, color=INK)
        return r

    def link(xa, xb):
        arrow(ax, [(xa, yc), (xb, yc)], color=RS, lw=0.6, ms=4)

    r = fmap(13.9, 1440, 1, r"1$\times$1440", "", d=0.5)
    for xl, (length, ch, top, bot) in zip((20.5, 26.3, 31.2, 36.4),
                                          ((720, 32, r"32$\times$720", r"$k$=65, /2"),
                                           (360, 64, r"64$\times$360", r"$k$=33, /2"),
                                           (180, 128, r"128$\times$180", r"$k$=17, /2"),
                                           (180, 128, r"128$\times$180", r"$k$=9"))):
        link(r + 0.05, xl - 0.05)
        r = fmap(xl, length, ch, top, bot)
    gx = r + 2.35
    link(r + 0.05, gx - 0.05)
    rg = cuboid(ax, gx, yc - 4.05, 0.5, 8.1, 0.45, SLAB_1D)
    text(ax, gx + 0.4, yc + 5.15, "128", size=FS_TINY, color=MUTED)
    text(ax, gx + 0.25, yc - 5.15, "GAP", size=FS_TINY, color=INK)
    fx = rg + 2.3
    link(rg + 0.05, fx - 0.05)
    rf = cuboid(ax, fx, yc - 4.9, 0.5, 9.8, 0.45, "#6e9bd0")
    text(ax, fx + 0.4, yc + 6.0, "169", size=FS_TINY, color=MUTED)
    text(ax, fx + 0.25, yc - 6.0, r"FC, $\sigma$", size=FS_TINY, color=INK)
    text(ax, (x0 + x1) / 2, y0 + 3.85, r"each conv: BN, ReLU;  /2: max-pool", size=FS_TINY, color=MUTED)
    text(ax, (x0 + x1) / 2, y0 + 2.5, r"training: BCE to a Gaussian $g(r)$ at the reference rate ($w$ = 2 breaths/min)",
         size=FS_TINY, color=MUTED, style="italic")
    text(ax, (x0 + x1) / 2, y0 + 1.15, "Adam, 70 epochs, final-epoch weights; six seeds per fold", size=FS_TINY,
         color=MUTED, style="italic")
    return x1, rf


def salience(ax, x_cnn, x_fc):
    r, s = schematic_salience()
    px0, px1, py0, py1 = x_cnn + 1.9, 74.2, 3.0, 22.0
    arrow(ax, [(x_fc + 0.1, 14.2), (px0 - 0.05, 14.2)], color=RS)
    text(ax, (px0 + px1) / 2, 23.4, r"Salience over rates $s(r)$", weight="bold")
    rbox(ax, px0, py0, px1 - px0, py1 - py0, "white", "#c4d0de", lw=0.6, r=0.6, z=1)
    a0, a1, base, top = px0 + 1.2, px1 - 1.2, py0 + 4.4, py1 - 3.0

    def X(v):
        return a0 + (a1 - a0) * (v - 6.0) / 84.0

    yy = base + (top - base) * s
    tau = 60.0
    m = r >= tau
    ax.fill_between(X(r[m]), base, yy[m], color=shade(DIST, 0.72), lw=0, zorder=3)
    ax.plot(X(r), yy, color=DIST, lw=1.0, zorder=5, solid_joinstyle="round")
    ax.plot([a0, a1], [base, base], color=FAINT, lw=0.5, zorder=4)
    for v in (6, 30, 60, 90):
        ax.plot([X(v), X(v)], [base, base - 0.35], color=FAINT, lw=0.5, zorder=4)
        text(ax, X(v), base - 1.05, f"{v}", size=FS_TINY, color=MUTED)
    text(ax, (a0 + a1) / 2, base - 2.4, "rate $r$ (breaths/min), 169 bins", size=FS_TINY, color=MUTED)
    ax.plot([X(tau), X(tau)], [base, top + 1.0], color=INK, lw=0.7, ls=(0, (2.2, 1.4)), zorder=6)
    text(ax, X(tau), top + 1.75, r"$\tau_{\mathrm{age}}$", size=FS_SMALL)
    sn = s / s.sum()
    rhat = float((sn * r).sum())
    ax.add_patch(Polygon([(X(rhat) - 0.55, base + 0.95), (X(rhat) + 0.55, base + 0.95), (X(rhat), base + 0.05)],
                         closed=True, fc=REG, ec="none", zorder=7))
    text(ax, X(rhat), base + 1.75, r"$\hat r$", size=FS_SMALL, color=REG)
    text(ax, X(75.0), base + 1.6, r"$p$", size=FS_SMALL, color=DIST, weight="bold")
    return px1


def readouts(ax, x_sal):
    bx0, bx1 = x_sal + 2.6, 99.0
    xv = x_sal + 1.3
    ax.plot([x_sal + 0.05, xv], [14.2, 14.2], color=MUTED, lw=0.8, solid_capstyle="butt", zorder=6)
    ax.add_patch(Circle((xv, 14.2), 0.22, fc=MUTED, ec="none", zorder=7))
    arrow(ax, [(xv, 14.2), (xv, 19.0), (bx0 - 0.05, 19.0)], color=REG, lw=0.7, ms=4.5)
    arrow(ax, [(xv, 14.2), (xv, 10.1), (bx0 - 0.05, 10.1)], color=DIST, lw=0.9, ms=5)
    # regression read-out
    rbox(ax, bx0, 15.6, bx1 - bx0, 7.0, REG_FILL, REG, lw=0.7, r=0.7, z=2)
    text(ax, bx0 + 1.1, 21.3, "Regression read-out", size=FS_SMALL, color=REG, weight="bold", ha="left")
    text(ax, bx0 + 1.1, 19.0, r"$\hat r=\Sigma_r\, r\,\tilde s(r)$", size=FS_SMALL, ha="left")
    text(ax, bx0 + 1.1, 16.95, r"alert if $\hat r\geq\tau_{\mathrm{age}}$ (WHO rule)", size=FS_SMALL, ha="left")
    # distributional read-out
    rbox(ax, bx0, 3.0, bx1 - bx0, 11.6, DIST_FILL, DIST, lw=1.0, r=0.7, z=2)
    text(ax, bx0 + 1.1, 13.3, "Distributional read-out (ours)", size=FS_SMALL, color=DIST, weight="bold",
         ha="left")
    text(ax, bx0 + 1.1, 11.1, r"$p=\Sigma_{r\geq\tau_{\mathrm{age}}}\,\tilde s(r)\in[0,1]$", size=FS_SMALL,
         ha="left")
    text(ax, bx0 + 1.1, 9.1, "age-band cut-offs fitted on inner folds", size=FS_TINY, color=MUTED, ha="left")
    cw, ch, gap, cy = 6.0, 2.2, 0.55, 5.55
    cx = bx0 + 1.1
    for name, col in (("Clear", CLEAR), ("Refer", REFER), ("Alert", ALERT)):
        rbox(ax, cx, cy, cw, ch, "white", col, lw=0.8, r=0.5, z=3)
        text(ax, cx + cw / 2, cy + ch / 2 - 0.02, name, size=FS_SMALL, color=col, weight="bold", z=9)
        cx += cw + gap
    text(ax, bx0 + 1.1, 4.1, r"clear if $p<t_{\mathrm{c}}$, alert if $p\geq t_{\mathrm{a}}$, else refer",
         size=FS_TINY, color=MUTED, ha="left")
    text(ax, 99.0, 1.55, r"$\tilde s=s/\Sigma_r s(r)$;  $\tau_{\mathrm{age}}$ = 60 / 50 / 40 breaths/min for "
         r"$<$2 / 2$-$12 / 12$-$60 months;  six seeds: $\hat r$ and $p$ averaged separately",
         size=FS_TINY, color=MUTED, ha="right")


# ----------------------------------------------------------------------------- QA
def check_layout(fig, ax):
    """Print overlapping labels, labels outside the canvas and labels drawn on top of an image."""
    rend = fig.canvas.get_renderer()
    boxes = [(t, t.get_window_extent(renderer=rend).expanded(1.02, 1.05)) for t in TEXTS if t.get_text().strip()]
    W, H = fig.bbox.width, fig.bbox.height
    n = 0
    for i, (ti, bi) in enumerate(boxes):
        if bi.x0 < 0 or bi.y0 < 0 or bi.x1 > W or bi.y1 > H:
            print(f"  OUTSIDE  {ti.get_text()!r}")
            n += 1
        for tj, bj in boxes[i + 1:]:
            if bi.overlaps(bj):
                print(f"  OVERLAP  {ti.get_text()!r}  <->  {tj.get_text()!r}")
                n += 1
        for im in ax.images:
            e = im.get_extent()
            ib = matplotlib.transforms.Bbox.from_extents(*ax.transData.transform((e[0], e[2])),
                                                         *ax.transData.transform((e[1], e[3])))
            if bi.overlaps(ib):
                print(f"  ON-IMAGE {ti.get_text()!r}")
                n += 1
                break
    print(f"layout check: {n} issue(s) among {len(boxes)} labels")
    return n


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subject", default="ID-1323")
    ap.add_argument("--video-id", default="100-4914")
    ap.add_argument("--frame-times", default="19.2,19.6,20.0", help="seconds; the last is the front frame")
    ap.add_argument("--crop", default="300,0,1700,860", help="x0,y0,x1,y1 in source pixels (drops the ID banner)")
    ap.add_argument("--flow-chunk", type=int, default=2)
    ap.add_argument("--flow-frames", default="120,130,140")
    ap.add_argument("--signal-npz", default=None,
                    help="waveform file (default: legacy test-only learned flow for the subject)")
    ap.add_argument("--wave-start", type=float, default=20.0, help="seconds into the 57.6 s window")
    ap.add_argument("--wave-seconds", type=float, default=12.0)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "manuscript_update" / "figs"))
    ap.add_argument("--name", default="Fig2_overview")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    setup_fonts()
    frames = read_frames(video_path(a.subject, a.video_id), [float(v) for v in a.frame_times.split(",")],
                         tuple(int(v) for v in a.crop.split(",")))
    tiles = flow_tiles(a.subject, a.video_id, a.flow_chunk, [int(v) for v in a.flow_frames.split(",")])
    npz = Path(a.signal_npz) if a.signal_npz else (
        ROOT / "data" / "pedrr_signals_learned_clean" / f"Pediatric-RR_{a.subject}_{a.video_id}.npz")
    t, x = waveform(npz, a.wave_start, a.wave_seconds)

    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, UX)
    ax.set_ylim(0, UY)
    ax.axis("off")

    headers(ax)
    row1(ax, frames, tiles, t, x)
    xc, xfc = row2(ax, t, x)
    xs = salience(ax, xc, xfc)
    readouts(ax, xs)

    if a.check:
        check_layout(fig, ax)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        p = out / f"{a.name}.{ext}"
        fig.savefig(p, dpi=600, facecolor="white")
        print("wrote", p)
    plt.close(fig)


if __name__ == "__main__":
    main()
