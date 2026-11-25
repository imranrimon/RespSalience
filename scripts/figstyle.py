"""Shared style and drawing primitives for the manuscript's schematic figures (Figs. 2-4, version 2).

One typeface (Arial), one restrained palette that matches the rerun's data figures (scripts/rerun_v2/rv2_paper.py:
RespSalience dark blue, regression burnt orange, PRISM-Breath grey), flat geometry (square corners, thin strokes,
no shadows, gradients, badges or pseudo-3-D blocks), and a layout check that reports overlapping or clipped labels.

Drawing happens on a unit canvas: the figure is UX units wide (1 unit = width_in / UX inches on both axes), so
positions are written in one coordinate system and data panels are placed with data_axes().
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

# ----------------------------------------------------------------------------- palette
INK = "#1a1a1a"          # text and primary strokes
GREY_D = "#4d4d4d"       # secondary text
GREY_M = "#7f7f7f"       # tertiary text, light strokes
GREY_L = "#b3b3b3"       # container strokes
GREY_XL = "#e6e6e6"      # faint fills
OURS = "#1f4e79"         # RespSalience / distributional read-out (rv2_paper.py)
OURS_L = "#bccadb"       # its light fill (probability mass)
OURS_XL = "#e3eaf2"      # its block fill
REG = "#b9562a"          # regression read-out (rv2_paper.py, Fig. 3)
REG_L = "#f1ddd2"
PRISM = "#6e6e6e"        # PRISM-Breath (rv2_paper.py uses grey)
PRISM_XL = "#ececec"
FRONT = "#5b6770"        # signal-extraction stage
FRONT_XL = "#e9ecee"

# ----------------------------------------------------------------------------- type sizes (pt, at print size)
FS_PANEL = 8.0           # "(a) Title"
FS_LAB = 7.0             # element labels
FS_SMALL = 6.5           # secondary labels
FS_TINY = 6.0            # dimension annotations (never smaller)
LW_BOX = 0.5             # container strokes
LW_LINE = 0.7            # arrows and connectors


def setup():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": FS_LAB,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": True,
        "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelsize": FS_SMALL, "axes.labelcolor": INK,
        "xtick.labelsize": FS_TINY, "ytick.labelsize": FS_TINY, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5,
        "lines.solid_capstyle": "round", "savefig.dpi": 600,
    })


class Canvas:
    """A figure whose base axes span the whole canvas in drawing units."""

    def __init__(self, width_in: float, ux: float, uy: float):
        self.ux, self.uy = ux, uy
        self.fig = plt.figure(figsize=(width_in, width_in * uy / ux))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, ux)
        self.ax.set_ylim(0, uy)
        self.ax.axis("off")
        self.texts, self.panels = [], []

    # ---------------------------------------------------------------- primitives
    def text(self, x, y, s, size=FS_LAB, color=INK, ha="center", va="center", weight="normal", style="normal",
             z=8, check=True, **kw):
        t = self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style,
                         zorder=z, **kw)
        if check:
            self.texts.append(t)
        return t

    def panel_label(self, x, y, letter, title):
        """'(a) Title' in the style of the rerun's data figures (regular weight, left-aligned)."""
        return self.text(x, y, f"({letter}) {title}", size=FS_PANEL, ha="left", va="baseline")

    def box(self, x, y, w, h, ec=GREY_L, fc="none", lw=LW_BOX, ls="-", z=1):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, joinstyle="miter"))

    def line(self, pts, color=INK, lw=LW_LINE, ls="-", z=5):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", dash_capstyle="butt")

    def arrow(self, pts, color=INK, lw=LW_LINE, head=4.2, z=6):
        """Polyline through pts with a small solid head at the last point."""
        if len(pts) > 2:
            self.line(pts[:-1], color=color, lw=lw, z=z)
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=head, color=color,
                                          lw=lw, shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter",
                                          capstyle="butt"))

    def node(self, x, y, r, symbol, ec=INK, fc="white", size=FS_SMALL, z=7):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=LW_BOX, zorder=z))
        return self.text(x, y, symbol, size=size, color=ec, z=z + 1, check=False)

    def image(self, img, x, y, w, h, border=GREY_M, z=3):
        self.ax.imshow(img, extent=(x, x + w, y, y + h), zorder=z, interpolation="lanczos", aspect="auto")
        self.box(x, y, w, h, ec=border, lw=0.4, z=z + 0.5)

    def data_axes(self, x, y, w, h):
        """Real axes occupying the unit rectangle (x, y, w, h)."""
        a = self.fig.add_axes([x / self.ux, y / self.uy, w / self.ux, h / self.uy])
        a.spines[["top", "right"]].set_visible(False)
        self.panels.append(a)
        return a

    # ---------------------------------------------------------------- QA and output
    def check(self) -> int:
        """Report overlapping labels, labels outside the canvas, labels on images, and labels that cross the
        drawn area of a data panel (its axes box)."""
        self.fig.canvas.draw()
        rend = self.fig.canvas.get_renderer()
        items = [(t, t.get_window_extent(renderer=rend)) for t in self.texts if t.get_text().strip()]
        W, H = self.fig.bbox.width, self.fig.bbox.height
        n = 0
        for i, (ti, bi) in enumerate(items):
            if bi.x0 < 0 or bi.y0 < 0 or bi.x1 > W or bi.y1 > H:
                print(f"  OUTSIDE   {ti.get_text()!r}"); n += 1
            for tj, bj in items[i + 1:]:
                if bi.overlaps(bj):
                    print(f"  OVERLAP   {ti.get_text()!r} <-> {tj.get_text()!r}"); n += 1
            for im in self.ax.images:
                e = im.get_extent()
                ib = matplotlib.transforms.Bbox.from_extents(*self.ax.transData.transform((e[0], e[2])),
                                                             *self.ax.transData.transform((e[1], e[3])))
                if bi.overlaps(ib):
                    print(f"  ON-IMAGE  {ti.get_text()!r}"); n += 1
                    break
            for a in self.panels:
                if ti.axes is a:          # a panel's own annotation is placed inside it on purpose
                    continue
                if bi.overlaps(a.get_window_extent(renderer=rend)):
                    print(f"  ON-PANEL  {ti.get_text()!r}"); n += 1
                    break
        print(f"layout check: {n} issue(s) among {len(items)} labels")
        return n

    def save(self, out_dir: Path, name: str):
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for ext in ("pdf", "png", "svg"):
            p = out_dir / f"{name}.{ext}"
            if p.exists():
                raise SystemExit(f"{p} exists; figures are never overwritten (choose a new --name)")
            self.fig.savefig(p, dpi=600, facecolor="white")
            written.append(p)
        plt.close(self.fig)
        return written


def panel_text_check(fig, axes_list, texts) -> int:
    """For free-standing data figures: overlapping texts (annotations, tick labels excluded) and texts outside."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = [(t, t.get_window_extent(renderer=rend)) for t in texts if t.get_text().strip()]
    W, H = fig.bbox.width, fig.bbox.height
    n = 0
    for i, (ti, bi) in enumerate(items):
        if bi.x0 < 0 or bi.y0 < 0 or bi.x1 > W or bi.y1 > H:
            print(f"  OUTSIDE   {ti.get_text()!r}"); n += 1
        for tj, bj in items[i + 1:]:
            if bi.overlaps(bj):
                print(f"  OVERLAP   {ti.get_text()!r} <-> {tj.get_text()!r}"); n += 1
    print(f"layout check: {n} issue(s) among {len(items)} labels")
    return n


def lines_cross_text(ax, texts, xy_lines) -> int:
    """Count texts whose box is crossed by any of the given data polylines (list of (x, y) arrays in data units)."""
    ax.figure.canvas.draw()
    rend = ax.figure.canvas.get_renderer()
    n = 0
    for t in texts:
        bb = t.get_window_extent(renderer=rend)
        for xs, ys in xy_lines:
            P = ax.transData.transform(np.column_stack([xs, ys]))
            inside = (P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) & (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1)
            if inside.any():
                print(f"  LINE-HIT  {t.get_text()!r}"); n += 1
                break
    return n
