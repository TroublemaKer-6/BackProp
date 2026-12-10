"""Figures for the B-Human perception walkthrough.

All figures are my own drawings, computed with the toy port in ../../bhuman_toy.py
on images that the toy camera renders. Run from the repository root:
    uv run --with matplotlib --with numpy \
        source/papers/robocup/bhuman-1-perception/figures/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
import bhuman_toy as bh  # noqa: E402

BLUE, ORANGE, GREEN = "#3b6fb6", "#e08a2c", "#3f9b6b"
GREY, RED, INK, YELLOW = "#8a8f98", "#c0392b", "#2b2f36", "#f2c94c"
GRASS, CYAN, PINK = "#3f8f55", "#4fc3f7", "#f06292"
CLASS_COL = {0: "#f39c12", 1: "#27e06e", 2: "#ffffff"}
PAL = ["#f2c94c", "#4fc3f7", "#f06292", "#ff9f43", "#b39ddb", "#80cbc4", "#ef9a9a", "#fff176"]
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "savefig.dpi": 170,
                     "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def arrow(ax, a, b, color=INK, lw=1.6, ms=12, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, shrinkA=0, shrinkB=0, **kw))


def show(ax, img, cam, title=None, **kw):
    ax.imshow(img, **kw)
    ax.set_xlim(0, cam.W)
    ax.set_ylim(cam.H, 0)
    bare(ax)
    if title:
        ax.set_title(title, fontsize=10)


def top(ax, P, *a, **kw):
    """Plot robot-relative ground points with forward up and left to the left."""
    P = np.atleast_2d(P)
    return ax.plot(-P[:, 1], P[:, 0], *a, **kw)


def ground_axes(ax, xlim, ylim, cam=None, grass=True):
    if grass:
        ax.set_facecolor(GRASS)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    robot(ax)


def robot(ax, size=230):
    ax.add_patch(Circle((0, 0), size * 0.55, color=ORANGE, ec="white", lw=0.8, zorder=9))
    ax.add_patch(Polygon([[0, size * 1.25], [-size * 0.42, size * 0.35], [size * 0.42, size * 0.35]], color=ORANGE,
                         ec="white", lw=0.8, zorder=9))


class Scene:
    """One camera frame and everything the toy pipeline computes from it."""

    def __init__(self, pose, tilt=0.40, seed=2):
        self.pose, self.cam = pose, bh.Camera(tilt=tilt)
        self.img = bh.render(self.cam, pose, seed=seed)
        self.yhs = bh.rgb_to_yhs(self.img)
        self.grid = bh.scan_grid(self.cam)
        self.bnd = bh.field_boundary(self.cam, pose)
        self.vert, self.hori = bh.scan_regions(self.cam, self.yhs, self.grid, self.bnd)
        self.sv, self.sh = bh.line_spots(self.cam, self.vert, self.hori, self.bnd)
        self.lv, self.cv = bh.cluster_spots(self.cam, self.yhs, self.sv, False)
        self.lh, self.ch = bh.cluster_spots(self.cam, self.yhs, self.sh, True)
        self.circle = self.best_circle()
        self.lines = [L for L in self.lv + self.lh if len(L["fld"]) >= 4
                      and np.linalg.norm(L["fld"][0] - L["fld"][-1]) >= 150]

    def circle_points(self, c, r):
        """The 72 test points of isCircleWhite: (angle, image point, white?)."""
        Y, _, S = self.yhs
        out = []
        for a in np.deg2rad(np.arange(0, 360, 5)):
            p = self.cam.robot_to_image(c + r * np.array([np.cos(a), np.sin(a)]))[0]
            if np.isnan(p).any() or not (1 <= p[0] < self.cam.W - 1 and 1 <= p[1] < self.cam.H - 1):
                continue
            u, v = int(p[0]), int(p[1])
            w = (Y[v - 1:v + 2, u - 1:u + 2].max() >= 140) and (S[v - 1:v + 2, u - 1:u + 2].min() <= 70)
            out.append((a, p, bool(w)))
        return out

    def best_circle(self):
        best = None
        for cc in self.cv + self.ch:
            if len(cc["fld"]) < 10 or abs(cc["r"] - bh.R_CIRCLE) > 150:
                continue
            pts = self.circle_points(cc["c"], cc["r"])
            if pts and np.mean([w for _, _, w in pts]) >= 0.6 and (best is None or len(cc["fld"]) > len(best["fld"])):
                best = cc
        return best

    def on_circle(self, L):
        c = self.circle
        return c is not None and all(abs(np.linalg.norm(c["c"] - f) - bh.R_CIRCLE) <= 150 for f in L["fld"])


def draw_grid(ax, sc, lw=0.7, alpha=0.9):
    ys, vertical, _ = sc.grid
    for y in ys:
        ax.plot([0, sc.cam.W], [y, y], color=CYAN, lw=lw * 0.6, alpha=alpha * 0.6)
    for x, top_, bottom in vertical:
        t = max(top_, bh.boundary_row(sc.bnd, x))
        ax.plot([x, x], [t, bottom], color=YELLOW, lw=lw, alpha=alpha)


def draw_regions(ax, sc, lw=1.6, horizontal=False):
    for x, y0, regs in sc.vert:
        for a, b, c in regs:
            ax.plot([x, x], [y0 + a, y0 + b], color=CLASS_COL[c], lw=lw, solid_capstyle="butt")
    if horizontal:
        for y, regs in sc.hori:
            for a, b, c in regs:
                ax.plot([a, b], [y, y], color=CLASS_COL[c], lw=lw * 0.6, solid_capstyle="butt", alpha=0.8)


def draw_spots(ax, sc, ms=4):
    for s in sc.sv:
        for u, v, _ in s:
            ax.plot(u, v, "o", color=PINK, ms=ms, mec=INK, mew=0.5)
    for s in sc.sh:
        for u, v, _ in s:
            ax.plot(u, v, "o", color=CYAN, ms=ms, mec=INK, mew=0.5)


def draw_result(ax, sc, lw=3):
    k = 0
    for L in sc.lines:
        P = np.array([L["fld"][0], L["fld"][-1]])
        if sc.on_circle(L):
            continue
        top(ax, P, "-", color=PAL[k % len(PAL)], lw=lw, solid_capstyle="round", zorder=5)
        top(ax, P, "o", color=PAL[k % len(PAL)], ms=5, mec=INK, mew=0.6, zorder=6)
        k += 1
    if sc.circle is not None:
        c, r = sc.circle["c"], sc.circle["r"]
        ax.add_patch(Circle((-c[1], c[0]), r, fill=False, color="white", lw=lw, zorder=4))
        ax.plot(-c[1], c[0], "+", color="white", ms=12, mew=2.5, zorder=6)


# ---------------------------------------------------------------- 1. the whole pipeline
def fig_pipeline(sc):
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 6.6))
    show(ax[0, 0], sc.img, sc.cam, "1  camera image")
    show(ax[0, 1], sc.img, sc.cam, "2  field boundary and scan grid")
    ax[0, 1].fill_between(sc.bnd[0], 0, sc.bnd[1], color="black", alpha=0.45, lw=0)
    ax[0, 1].plot(sc.bnd[0], sc.bnd[1], color=ORANGE, lw=2)
    draw_grid(ax[0, 1], sc)
    show(ax[0, 2], sc.img * 0.35, sc.cam, "3  regions on the scan lines")
    draw_regions(ax[0, 2], sc, horizontal=True)
    show(ax[1, 0], sc.img * 0.55, sc.cam, "4  line spots")
    draw_spots(ax[1, 0], sc, ms=4.5)
    a = ax[1, 1]
    ground_axes(a, (-3300, 3300), (-300, 6300))
    k = 0
    for L in sc.lv + sc.lh:
        if len(L["fld"]) >= 2:
            top(a, np.array(L["fld"]), "o", color=PAL[k % len(PAL)], ms=3.5, mec=INK, mew=0.3)
            k += 1
        else:
            top(a, np.array(L["fld"]), "o", color="#cfd8dc", ms=2.5)
    a.set_title("5  spots on the ground, grouped", fontsize=10)
    a = ax[1, 2]
    ground_axes(a, (-3300, 3300), (-300, 6300))
    draw_result(a, sc)
    a.set_title("6  lines and centre circle", fontsize=10)
    fig.subplots_adjust(wspace=0.05, hspace=0.16)
    save(fig, "pipeline.png")


# ---------------------------------------------------------------- 2. Y, H, S
def fig_yhs(sc):
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 2.7))
    show(ax[0], sc.img, sc.cam, "camera image")
    show(ax[1], sc.yhs[0], sc.cam, "Y: luminance", cmap="gray", vmin=0, vmax=255)
    show(ax[2], sc.yhs[1], sc.cam, "H: hue", cmap="hsv", vmin=0, vmax=255)
    show(ax[3], sc.yhs[2], sc.cam, "S: saturation", cmap="magma", vmin=0, vmax=255)
    fig.subplots_adjust(wspace=0.04)
    save(fig, "yhs.png")


# ---------------------------------------------------------------- 3. pixel <-> ground
def fig_projection(sc):
    cam = sc.cam
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.1), gridspec_kw={"width_ratios": [1.25, 1]})
    a = ax[0]
    a.add_patch(Rectangle((-500, -160), 5200, 160, color=GRASS))
    a.plot([0, 0], [0, 560], color=INK, lw=5, solid_capstyle="round")
    a.plot([0, 20], [560, 1000], color=INK, lw=7, solid_capstyle="round")
    c = np.array([cam.t[0], cam.t[2]])
    a.add_patch(Circle((20, 1040), 100, color=INK))
    fwd = np.array([cam.R[0, 0], cam.R[2, 0]])
    up = np.array([cam.R[0, 2], cam.R[2, 2]])
    f_draw = 520.0
    half = f_draw * np.tan(np.deg2rad(63.6 / 2))
    p0, p1 = c + fwd * f_draw + up * half, c + fwd * f_draw - up * half
    a.plot([p0[0], p1[0]], [p0[1], p1[1]], color=BLUE, lw=3, solid_capstyle="butt", zorder=5)
    for p in (p0, p1):
        d = p - c
        t = 4700 / d[0] if d[1] >= 0 else min(-c[1] / d[1], 4700 / d[0])
        a.plot([c[0], c[0] + d[0] * t], [c[1], c[1] + d[1] * t], color=BLUE, lw=0.8, alpha=0.6)
    horizon = c + fwd * f_draw + up * (f_draw * np.tan(-np.arcsin(-cam.R[2, 0]))) * 0
    for dist, col in ((1500.0, YELLOW), (3500.0, PINK)):
        d = np.array([dist, 0]) - c
        hit = c + d * (f_draw / (d @ fwd))
        a.plot([c[0], dist], [c[1], 0], color=col, lw=1.8, zorder=4)
        a.plot(*hit, "s", color=col, ms=6, mec=INK, mew=0.8, zorder=6)
        a.plot(dist, 0, "o", color=col, ms=9, mec="white", mew=1.4, zorder=6, clip_on=False)
    a.plot([c[0], c[0] + 4500], [c[1], c[1]], color=GREY, lw=1, ls="--")
    a.text(4600, c[1] + 50, "horizon", color=GREY, ha="right", fontsize=9)
    a.text(p0[0] + 40, p0[1] + 30, "image", color=BLUE, fontsize=9)
    a.annotate("", (-260, 0), (-260, c[1]), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
    a.text(-330, c[1] / 2, "h", color=INK, ha="right", va="center", fontsize=11, style="italic")
    a.set_xlim(-500, 4700)
    a.set_ylim(-160, 1500)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from the side: one ray for each pixel", fontsize=10)
    a = ax[1]
    show(a, sc.img * 0.75, cam, "the ground distance of each pixel")
    ang = np.linspace(-1.2, 1.2, 240)
    for dist, col in ((1000, "#fff59d"), (1500, YELLOW), (2500, "#ffb74d"), (3500, PINK), (5000, "#ce93d8"),
                      (8000, "#90caf9")):
        P = cam.robot_to_image(np.column_stack([dist * np.cos(ang), dist * np.sin(ang)]))
        a.plot(P[:, 0], P[:, 1], color=col, lw=1.6)
        m = cam.robot_to_image([[dist * np.cos(0.32), dist * np.sin(0.32)]])[0]
        a.text(m[0], m[1] - 4, f"{dist / 1000:g} m", color=col, fontsize=8.5, ha="center", va="bottom")
    a.axhline(cam.horizon_row(), color="white", lw=1, ls="--")
    save(fig, "projection.png")


# ---------------------------------------------------------------- 4. field boundary
def fig_boundary(sc):
    cam = sc.cam
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.3), gridspec_kw={"width_ratios": [1, 0.6, 1]})
    small = sc.img[cam.H // 60::cam.H // 30][:30, cam.W // 80::cam.W // 40][:, :40]
    ax[0].imshow(small, interpolation="nearest")
    bare(ax[0])
    ax[0].set_title("network input: 40 × 30 pixels", fontsize=10)
    a = ax[1]
    frac = sc.bnd[1] / cam.H
    a.bar(np.arange(40), frac, color=ORANGE, width=0.8)
    a.set_ylim(1, 0)
    a.set_xlim(-1, 40)
    a.set_yticks([0, 0.5, 1])
    a.set_xticks([])
    a.set_xlabel("40 output numbers")
    a.set_ylabel("fraction of the image height")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    show(ax[2], sc.img, cam, "the boundary in the full image")
    ax[2].fill_between(sc.bnd[0], 0, sc.bnd[1], color="black", alpha=0.5, lw=0)
    ax[2].plot(sc.bnd[0], sc.bnd[1], "-o", color=ORANGE, lw=1.6, ms=3.5)
    save(fig, "boundary.png")


# ---------------------------------------------------------------- 5. scan grid
def fig_scan_grid(sc):
    cam = sc.cam
    ys, vertical, full = sc.grid
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    show(ax[0], sc.img * 0.8, cam, "the scan grid in the image")
    draw_grid(ax[0], sc, lw=1.0)
    a = ax[1]
    a.set_facecolor(GRASS)
    d_low = cam.image_to_robot(np.column_stack([np.full(len(ys), cam.cx), ys + 0.5]))[:, 0]
    d_full = cam.image_to_robot(np.column_stack([np.full(len(full), cam.cx), full + 0.5]))[:, 0]
    for d in d_full:
        a.plot([-0.55, -0.05], [d / 1000, d / 1000], color="white", lw=0.5, alpha=0.8)
    for d in d_low:
        a.plot([0.05, 0.55], [d / 1000, d / 1000], color=CYAN, lw=0.9)
    a.set_xlim(-0.7, 0.7)
    a.set_ylim(0, 7)
    a.set_xticks([-0.3, 0.3])
    a.set_xticklabels(["every useful row", "rows that are scanned"])
    a.set_ylabel("distance on the ground (m)")
    a.tick_params(axis="x", length=0)
    for s in ("top", "right", "bottom"):
        a.spines[s].set_visible(False)
    a.set_title("where the rows touch the ground", fontsize=10)
    save(fig, "scan_grid.png")
    print("  grid: horizontal", len(ys), "vertical", len(vertical), "full", len(full),
          "lengths", sorted({b for _, _, b in vertical}))


# ---------------------------------------------------------------- 6. regions on one scan line
def fig_regions(sc):
    cam = sc.cam
    Y, H, S = sc.yhs
    idx = int(np.argmin([abs(x - 300) for x, _, _ in sc.vert]))
    x, y0, regs = sc.vert[idx]
    y1 = y0 + regs[-1][1]
    n = y1 - y0
    _, g = bh.regions_1d(Y[y0:y1, x], H[y0:y1, x], S[y0:y1, x])
    fig = plt.figure(figsize=(12.5, 5.2))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.45, 1], height_ratios=[0.5, 1.5, 1.1, 0.28], hspace=0.12, wspace=0.08)
    a0 = fig.add_subplot(gs[0, 0])
    strip = sc.img[y0:y1, x - 12:x + 13].transpose(1, 0, 2)[:, ::-1]     # bottom of the image on the left
    a0.imshow(strip, aspect="auto", extent=(0, n, 0, 25))
    a0.axhline(12.5, color=YELLOW, lw=1)
    bare(a0)
    a0.set_title("one vertical scan line, from the bottom of the image (left) to the field boundary (right)",
                 fontsize=10)
    t = np.arange(n) + 0.5
    a1 = fig.add_subplot(gs[1, 0])
    a1.plot(t, Y[y0:y1, x][::-1], color=INK, lw=1.6, label="Y")
    a1.plot(t, S[y0:y1, x][::-1], color=PINK, lw=1.2, label="S")
    a1.plot(t, H[y0:y1, x][::-1], color=GREEN, lw=1.2, label="H")
    a1.set_xlim(0, n)
    a1.set_ylim(0, 260)
    a1.set_xticks([])
    a1.legend(loc="center left", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.02, 0.62))
    a2 = fig.add_subplot(gs[2, 0])
    gg = -g[::-1]
    a2.fill_between(t, gg, color=GREY, alpha=0.5, lw=0)
    a2.plot(t, gg, color=INK, lw=1)
    for th in (13, -13):
        a2.axhline(th, color=RED, lw=1, ls="--")
    a2.set_xlim(0, n)
    a2.set_xticks([])
    a2.set_ylabel("gradient of Y")
    a3 = fig.add_subplot(gs[3, 0])
    for a, b, c in regs:
        a3.add_patch(Rectangle((n - b, 0), b - a, 1, color=CLASS_COL[c], ec=INK, lw=0.8))
        for ax_ in (a1, a2):
            ax_.axvline(n - b, color=RED, lw=0.6, alpha=0.6)
    a3.set_xlim(0, n)
    a3.set_ylim(0, 1)
    a3.set_facecolor("#dddddd")
    bare(a3)
    for ax_ in (a1, a2):
        for s in ("top", "right"):
            ax_.spines[s].set_visible(False)
    a4 = fig.add_subplot(gs[:, 1])
    show(a4, sc.img * 0.35, cam, "all scan lines, coloured by class")
    draw_regions(a4, sc, lw=1.7, horizontal=True)
    a4.plot([x, x], [y0, y1], color=YELLOW, lw=0.8)
    a4.plot(x, y1 - 4, "^", color=YELLOW, ms=7)
    save(fig, "regions.png")


# ---------------------------------------------------------------- 7. line spots
def fig_spots(sc):
    cam = sc.cam
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    a = ax[0]
    x0, x1, y0, y1 = 110, 370, 150, 275
    a.imshow(sc.img * 0.6)
    for x, yy, regs in sc.vert:
        if not (x0 <= x <= x1):
            continue
        for r0, r1, c in regs:
            a.plot([x, x], [yy + r0, yy + r1], color=CLASS_COL[c], lw=2.2 if c == 2 else 0.9,
                   alpha=1 if c == 2 else 0.55, solid_capstyle="butt")
    for y, regs in sc.hori:
        if not (y0 <= y <= y1):
            continue
        for r0, r1, c in regs:
            if c == 2:
                a.plot([r0, r1], [y, y], color="white", lw=1.6, solid_capstyle="butt")
    draw_spots(a, sc, ms=6)
    a.set_xlim(x0, x1)
    a.set_ylim(y1, y0)
    bare(a)
    a.set_title("white regions between green ones, and their middle points", fontsize=10)
    a = ax[1]
    rows = np.arange(int(cam.horizon_row()) + 12, cam.H)
    exp = []
    for r in rows:
        f = cam.image_to_robot([cam.cx, r + 0.5])[0]
        side = np.array([-f[1], f[0]]) / np.linalg.norm(f) * bh.LINE_W
        exp.append(np.linalg.norm(cam.robot_to_image(f + side)[0] - [cam.cx, r + 0.5]))
    exp = np.array(exp)
    a.fill_betweenx(rows, np.maximum(exp - 20, 0), exp + 20, color=CYAN, alpha=0.25, lw=0)
    a.plot(exp, rows, color=CYAN, lw=2)
    for (y, _), s in zip(sc.hori, sc.sh):
        for u, v, w in s:
            a.plot(w, v, "o", color=CYAN, ms=5, mec=INK, mew=0.6)
    a.set_ylim(cam.H, rows[0])
    a.set_xlim(0, 48)
    a.set_xlabel("width of the white region (pixels)")
    a.set_ylabel("image row")
    a.grid(alpha=0.25)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_title("the width test of the horizontal scan lines", fontsize=10)
    save(fig, "spots.png")


# ---------------------------------------------------------------- 8. clustering and fitting on the ground
def fig_fitting(sc):
    order = [(sid, sp) for sid, row in enumerate(sc.sv) for sp in row]
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.9))
    xlim, ylim = (-2300, 2300), (1500, 6000)
    stages = [len(order) // 5, len(order) // 2, len(order)]
    for a, upto in zip(ax[:3], stages):
        ground_axes(a, xlim, ylim)
        rows = [[] for _ in sc.sv]
        for sid, sp in order[:upto]:
            rows[sid].append(sp)
        lines, circles = bh.cluster_spots(sc.cam, sc.yhs, rows, False)
        rest = np.array([sc.cam.image_to_robot(sp[:2])[0] for _, sp in order[upto:]]).reshape(-1, 2)
        top(a, rest, "o", color="white", ms=2.5, alpha=0.35)
        k = 0
        for L in lines:
            P = np.array(L["fld"])
            if len(P) >= 2:
                col = PAL[k % len(PAL)]
                k += 1
                top(a, P, "o", color=col, ms=4, mec=INK, mew=0.4, zorder=5)
                n0, d = L["n0"], L["d"]
                dirv = np.array([-n0[1], n0[0]])
                tt = (P - n0 * d) @ dirv
                ends = n0 * d + np.outer([tt.min() - 150, tt.max() + 150], dirv)
                top(a, ends, "-", color=col, lw=1.3, zorder=4)
            else:
                top(a, P, "o", color="white", ms=4, mec=INK, mew=0.4, zorder=5)
        cs = [c for c in circles if len(c["fld"]) >= 5 and c["r"] < 4000]
        if cs:
            c = max(cs, key=lambda c: len(c["fld"]))
            a.add_patch(Circle((-c["c"][1], c["c"][0]), c["r"], fill=False, color="white", lw=1.6, ls="--", zorder=3))
            a.plot(-c["c"][1], c["c"][0], "+", color="white", ms=10, mew=2)
        a.set_title(f"after {upto} spots", fontsize=10)
    a = ax[3]
    ground_axes(a, xlim, ylim)
    draw_result(a, sc, lw=2.6)
    c = bh.to_robot(sc.pose, [0, 0])
    a.set_title("result", fontsize=10)
    fig.subplots_adjust(wspace=0.05)
    save(fig, "fitting.png")
    if sc.circle is not None:
        print("  circle found", sc.circle["c"].round(), round(sc.circle["r"]), "true centre", c.round(),
              "spots", len(sc.circle["fld"]))


# ---------------------------------------------------------------- 9. the circle is checked in the image
def fig_circle_check(sc, sc_bad):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))
    for a, s, title in ((ax[0], sc, "a circle candidate that is kept"),
                        (ax[1], sc_bad, "a circle candidate that is thrown away")):
        show(a, s.img * 0.6, s.cam, title)
        if s is sc:
            c, r = s.circle["c"], s.circle["r"]
        else:
            cands = [cc for cc in s.cv + s.ch if len(cc["fld"]) >= 8 and np.isfinite(cc["r"])]
            print("  wrong circle candidates (spots, radius):", [(len(q["fld"]), round(q["r"])) for q in cands])
            cc = min(cands, key=lambda q: abs(q["r"] - bh.R_CIRCLE))
            c, r = cc["c"], cc["r"]
        pts = s.circle_points(c, r)
        ang = np.linspace(0, 2 * np.pi, 400)
        P = s.cam.robot_to_image(c + r * np.column_stack([np.cos(ang), np.sin(ang)]))
        a.plot(P[:, 0], P[:, 1], color="white", lw=0.8, ls="--", alpha=0.8)
        for _, p, w in pts:
            a.plot(p[0], p[1], "o", color="#27e06e" if w else RED, ms=7, mec="white", mew=0.8)
        ratio = np.mean([w for _, _, w in pts])
        a.text(12, 462, f"{sum(w for _, _, w in pts)} of {len(pts)} points are white  ({ratio:.0%})",
               color="white", fontsize=10, va="bottom")
    fig.subplots_adjust(wspace=0.04)
    save(fig, "circle_check.png")


# ---------------------------------------------------------------- 10. intersection patches
def fig_patches(sc):
    cam, pose = sc.cam, sc.pose
    Y = sc.yhs[0]
    corners = [((bh.X_PENALTY_AREA, -bh.Y_PENALTY_AREA), "L"), ((bh.X_GOAL_LINE, -bh.Y_PENALTY_AREA), "T"),
               ((bh.X_GOAL_LINE, -bh.Y_TOUCH), "L"), ((bh.X_PENALTY_AREA, bh.Y_PENALTY_AREA), "L"),
               ((bh.X_GOAL_AREA, -bh.Y_GOAL_AREA), "L"), ((bh.X_GOAL_LINE, -bh.Y_GOAL_AREA), "T"),
               ((bh.X_GOAL_LINE, bh.Y_GOAL_AREA), "T"), ((bh.X_GOAL_AREA, bh.Y_GOAL_AREA), "L")]
    found = []
    for p, typ in corners:
        rel = bh.to_robot(pose, np.array(p, float))
        uv = cam.robot_to_image(rel)[0]
        if np.isnan(uv).any() or not (16 <= uv[0] < cam.W - 16 and 16 <= uv[1] < cam.H - 16):
            continue
        dist = np.linalg.norm(rel)
        resize = int(np.clip(np.ceil(4500 / dist), 2, 8))
        found.append((dist, uv, typ, resize))
    found.sort(key=lambda f: f[0])
    found = found[:4]
    fig = plt.figure(figsize=(12.5, 4.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[2.67, 1, 1, 0.02], wspace=0.08, hspace=0.25)
    a = fig.add_subplot(gs[:, 0])
    show(a, sc.img * 0.8, cam, "candidates and the image area of each patch")
    for i, (dist, uv, typ, resize) in enumerate(found):
        w, h = 32 * resize, 16 * resize
        col = PAL[i]
        a.add_patch(Rectangle((uv[0] - w / 2, uv[1] - h / 2), w, h, fill=False, ec=col, lw=2))
        a.plot(*uv, "+", color=col, ms=9, mew=2)
        xs = np.clip((uv[0] - w / 2 + (np.arange(32) + 0.5) * w / 32).astype(int), 0, cam.W - 1)
        ys = (uv[1] - h / 2 + (np.arange(32) + 0.5) * h / 32).astype(int)
        patch = np.full((32, 32), 128.0)
        ok_y = (ys >= 0) & (ys < cam.H)
        ok_x = ((uv[0] - w / 2 + (np.arange(32) + 0.5) * w / 32) >= 0) & \
               ((uv[0] - w / 2 + (np.arange(32) + 0.5) * w / 32) < cam.W)
        patch[np.ix_(ok_y, ok_x)] = Y[np.ix_(ys[ok_y], xs[ok_x])]
        b = fig.add_subplot(gs[i // 2, 1 + i % 2])
        b.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        b.set_xticks([])
        b.set_yticks([])
        for s in b.spines.values():
            s.set_color(col)
            s.set_linewidth(3)
        b.set_title(f"{typ}   {dist / 1000:.1f} m   {w} × {h} px", fontsize=9)
    save(fig, "patches.png")


# ---------------------------------------------------------------- 11. measurement covariance
def fig_covariance():
    cam = bh.Camera(tilt=0.40)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.0))
    for a, sigma, title in ((ax[0], (0.02, 0.06), "while the robot walks"),
                            (ax[1], (0.02, 0.04), "while the robot stands")):
        ground_axes(a, (-4600, 4600), (-500, 7600))
        for r in (2000, 4000, 6000):
            a.add_patch(Circle((0, 0), r, fill=False, color="white", lw=0.6, alpha=0.5, ls=":"))
            a.text(60, r + 70, f"{r // 1000} m", color="white", fontsize=8, alpha=0.9)
        for d in (1000, 2000, 3000, 4000, 5000, 6000):
            for ang in np.deg2rad([-36, -18, 0, 18, 36]):
                p = d * np.array([np.cos(ang), np.sin(ang)])
                C = bh.measurement_cov(cam, p, sigma)
                w, v = np.linalg.eigh(C)
                # drawing coordinates are (-y, x): rotate the major axis accordingly
                major = v[:, 1]
                angle = np.degrees(np.arctan2(major[0], -major[1]))
                a.add_patch(Ellipse((-p[1], p[0]), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]), angle=angle, fc=YELLOW,
                                    ec=INK, lw=0.6, alpha=0.85, zorder=5))
        a.set_title(title, fontsize=10)
    fig.subplots_adjust(wspace=0.04)
    save(fig, "covariance.png")
    for d in (1000, 3000, 6000):
        C = bh.measurement_cov(cam, np.array([d, 0.0]))
        print(f"  cov at {d}: along {np.sqrt(C[0, 0]):.0f} mm, across {np.sqrt(C[1, 1]):.0f} mm")


# ---------------------------------------------------------------- 12. penalty mark
def fig_penalty_mark():
    pose = (2700.0, -700.0, np.deg2rad(14))
    sc = Scene(pose, tilt=0.50, seed=5)
    cam = sc.cam
    Y = sc.yhs[0]
    rel = bh.to_robot(pose, bh.MARKS[0])
    uv = cam.robot_to_image(rel)[0]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1.33, 1, 1]})
    show(ax[0], sc.img, cam, "camera image")
    # expected size of the mark: 100 mm along the viewing ray, 2 x 50 mm sideways
    d = rel / np.linalg.norm(rel)
    eh = np.linalg.norm(cam.robot_to_image(rel + d * 50)[0] - cam.robot_to_image(rel - d * 50)[0])
    ew = 2 * np.linalg.norm(cam.robot_to_image(rel + np.array([-d[1], d[0]]) * 50)[0] - uv)
    r_ball = np.linalg.norm(cam.robot_to_image(rel + np.array([-d[1], d[0]]) * 110, z=110)[0]
                            - cam.robot_to_image(rel, z=110)[0])
    area = int(r_ball * 3.5)
    area += (-area) % 4
    ax[0].add_patch(Rectangle((uv[0] - area / 2, uv[1] - area / 2), area, area, fill=False, ec=YELLOW, lw=2))
    a = ax[1]
    m = 60
    a.imshow(sc.img * 0.7)
    low = [v for v in sc.vert if abs(v[0] - uv[0]) < m]
    for x, y0, regs in low:
        for r0, r1, c in regs:
            a.plot([x, x], [y0 + r0, y0 + r1], color=CLASS_COL[c], lw=3 if c != 1 else 1, solid_capstyle="butt")
    a.add_patch(Rectangle((uv[0] - ew / 2, uv[1] - eh / 2), ew, eh, fill=False, ec=PINK, lw=2))
    a.set_xlim(uv[0] - m, uv[0] + m)
    a.set_ylim(uv[1] + m * 0.75, uv[1] - m * 0.75)
    bare(a)
    a.set_title("regions that are not field, and the expected size", fontsize=10)
    idx = (np.arange(32) + 0.5) * area / 32 - area / 2
    xs = np.clip((uv[0] + idx).astype(int), 0, cam.W - 1)
    ys = np.clip((uv[1] + idx).astype(int), 0, cam.H - 1)
    patch = Y[np.ix_(ys, xs)]
    mx = np.sort(patch.ravel())[::-1][int(0.02 * patch.size)]
    patch = np.minimum(patch, mx) * 255 / mx
    ax[2].imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax[2].set_xticks([])
    ax[2].set_yticks([])
    for s in ax[2].spines.values():
        s.set_color(YELLOW)
        s.set_linewidth(3)
    ax[2].set_title(f"network input: {area} × {area} px → 32 × 32", fontsize=10)
    save(fig, "penalty_mark.png")
    print("  mark at", np.linalg.norm(rel).round(), "mm; expected", round(ew, 1), "x", round(eh, 1), "px; ball r", round(r_ball, 1))


# ---------------------------------------------------------------- 13. ball and robot detector
def fig_detector():
    pose = (-1500.0, 600.0, np.deg2rad(-8))
    cam = bh.Camera(tilt=0.36)
    img = bh.render(cam, pose, seed=7)
    ball = np.array([2300.0, -450.0])
    rb = 110.0
    bc = cam.robot_to_image(ball, z=rb)[0]
    br = np.linalg.norm(cam.robot_to_image(ball + [0, rb], z=rb)[0] - bc)
    foot = np.array([3600.0, 900.0])
    f_uv = cam.robot_to_image(foot)[0]
    h_uv = cam.robot_to_image(foot, z=1180.0)[0]
    rw = (f_uv[1] - h_uv[1]) * 0.36
    fig = plt.figure(figsize=(12.5, 4.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.08, 1.05, 1.1], height_ratios=[1, 0.62], wspace=0.12, hspace=0.2)

    def actors(a, lw=1.0):
        a.add_patch(FancyBboxPatch((f_uv[0] - rw / 2, h_uv[1] + rw * 0.55), rw, f_uv[1] - h_uv[1] - rw * 0.55,
                                   boxstyle=f"round,pad=0,rounding_size={rw * 0.3}", fc="#22252b", ec="#555", lw=lw))
        a.add_patch(Circle((f_uv[0], h_uv[1] + rw * 0.32), rw * 0.32, fc="#22252b", ec="#555", lw=lw))
        a.add_patch(Rectangle((f_uv[0] - rw / 2, h_uv[1] + rw * 0.8), rw, rw * 0.55, fc=RED, ec="none"))
        a.add_patch(Circle(bc, br, fc="#f5f5f5", ec="#333", lw=lw))
        for dx, dy in ((0.0, 0.0), (0.55, 0.45), (-0.6, 0.3), (0.1, -0.7)):
            a.add_patch(Circle(bc + br * np.array([dx, dy]), br * 0.27, fc="#333", ec="none"))

    a = fig.add_subplot(gs[:, 0])
    canvas = np.full((cam.W, cam.W, 3), 114 / 255)
    canvas[:cam.H] = img
    a.imshow(canvas)
    actors(a)
    box_ball = (bc[0] - br * 1.08, bc[1] - br * 1.08, 2.16 * br, 2.16 * br)
    box_robot = (f_uv[0] - rw * 0.56, h_uv[1] - 3, rw * 1.12, f_uv[1] - h_uv[1] + 6)
    a.add_patch(Rectangle(box_ball[:2], *box_ball[2:], fill=False, ec=YELLOW, lw=2))
    a.add_patch(Rectangle(box_robot[:2], *box_robot[2:], fill=False, ec=CYAN, lw=2))
    a.set_xlim(0, cam.W)
    a.set_ylim(cam.W, 0)
    bare(a)
    a.text(cam.W / 2, (cam.H + cam.W) / 2, "filled with 114", color="white", ha="center", va="center", fontsize=10)
    a.set_title("network input: 640 × 640, image at the top", fontsize=10)

    a = fig.add_subplot(gs[:, 1])
    m = 52
    a.imshow(img)
    actors(a, lw=1.5)
    x0, y0 = bc[0] - m, bc[1] - m
    for s, col, lw in ((8, "white", 0.5), (16, CYAN, 0.9), (32, PINK, 1.4)):
        for g in np.arange(0, cam.W + 1, s):
            a.plot([g, g], [0, cam.H], color=col, lw=lw, alpha=0.8)
            a.plot([0, cam.W], [g, g], color=col, lw=lw, alpha=0.8)
    s = 16
    k, j = int(bc[0] // s), int(bc[1] // s)
    a.add_patch(Rectangle((k * s, j * s), s, s, fc=YELLOW, alpha=0.45, ec=YELLOW, lw=2))
    a.plot(k * s, j * s, "o", color=YELLOW, ms=7, mec=INK)
    arrow(a, (k * s, j * s), tuple(bc), color=YELLOW, lw=2)
    a.add_patch(Rectangle(box_ball[:2], *box_ball[2:], fill=False, ec=YELLOW, lw=2.5))
    a.set_xlim(x0, x0 + 2 * m)
    a.set_ylim(y0 + 2 * m, y0)
    bare(a)
    a.set_title("three grids: cells of 8, 16 and 32 pixels", fontsize=10)

    a = fig.add_subplot(gs[0, 2])
    a.add_patch(Rectangle((-300, -160), 3400, 160, color=GRASS))
    a.plot([0, 0], [0, 560], color=INK, lw=5, solid_capstyle="round")
    a.plot([0, 20], [560, 1000], color=INK, lw=7, solid_capstyle="round")
    a.add_patch(Circle((20, 1040), 100, color=INK))
    c = np.array([cam.t[0], cam.t[2]])
    d = np.linalg.norm(ball)
    a.add_patch(Circle((d, rb), rb, fc="#f5f5f5", ec="#333", lw=1.2, zorder=5))
    a.plot([-300, 3100], [rb, rb], color=YELLOW, lw=1.2, ls="--")
    dirv = np.array([d, rb]) - c
    a.plot([c[0], c[0] + dirv[0] * 1.0], [c[1], c[1] + dirv[1] * 1.0], color=YELLOW, lw=2)
    t = -c[1] / dirv[1]
    a.plot([c[0] + dirv[0], c[0] + dirv[0] * t], [rb, 0], color=RED, lw=1.4, ls=":")
    a.plot(c[0] + dirv[0] * t, 0, "x", color=RED, ms=9, mew=2.2, zorder=6, clip_on=False)
    a.plot(d, rb, "o", color=YELLOW, ms=6, mec=INK, zorder=7)
    a.set_xlim(-300, 3100)
    a.set_ylim(-160, 1300)
    a.set_aspect("equal")
    bare(a)
    a.set_title("ball: cut the ray at the height of the ball centre", fontsize=10)

    a = fig.add_subplot(gs[1, 2])
    a.add_patch(Rectangle((-300, -160), 4700, 160, color=GRASS))
    a.plot([0, 0], [0, 560], color=INK, lw=4, solid_capstyle="round")
    a.plot([0, 20], [560, 1000], color=INK, lw=6, solid_capstyle="round")
    a.add_patch(Circle((20, 1040), 100, color=INK))
    dr = 3600.0
    a.add_patch(FancyBboxPatch((dr - 130, 0), 260, 960, boxstyle="round,pad=0,rounding_size=90", fc="#22252b",
                               ec="#555"))
    a.add_patch(Circle((dr, 1070), 110, fc="#22252b", ec="#555"))
    a.plot([c[0], dr - 130], [c[1], 0], color=CYAN, lw=2)
    a.plot(dr - 130, 0, "o", color=CYAN, ms=7, mec=INK, zorder=6, clip_on=False)
    arrow(a, (dr - 130, -80), (dr - 5, -80), color="white", lw=1.6, ms=9)
    a.plot(dr - 5, 0, "o", color="white", ms=7, mec=INK, zorder=6, clip_on=False)
    a.set_xlim(-300, 4400)
    a.set_ylim(-160, 1300)
    a.set_aspect("equal")
    bare(a)
    a.set_title("robot: project the foot point", fontsize=10)
    save(fig, "detector.png")
    print("  ball error if cut at the ground:", round(c[0] + dirv[0] * t - d), "mm at", round(d), "mm")


if __name__ == "__main__":
    A = Scene((-3300.0, -1700.0, np.deg2rad(27)), tilt=0.40)
    B = Scene((2400.0, -900.0, np.deg2rad(-28)), tilt=0.42)
    fig_pipeline(A)
    fig_yhs(A)
    fig_projection(A)
    fig_boundary(A)
    fig_scan_grid(A)
    fig_regions(A)
    fig_spots(A)
    fig_fitting(A)
    fig_circle_check(A, B)
    fig_patches(Scene((2750.0, -1750.0, np.deg2rad(-22)), tilt=0.52, seed=4))
    fig_covariance()
    fig_penalty_mark()
    fig_detector()
