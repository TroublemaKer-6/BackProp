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
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
import bhuman_toy as bh  # noqa: E402

# The colours of the page: cream and three blues on white paper, with grey and a dark ink for guides and text.
# Green is used for one thing only, the field: the grass, the class "field" and the field colour of an image.
PAPER, CREAM, SKY, MID, NAVY = "#ffffff", "#f0efe0", "#83d7ea", "#4688bd", "#304b8e"
GREY, INK = "#8a8f98", "#2b2f36"
GRASS, FIELD_GREEN = "#3f8f55", "#3f9b6b"
PALE_NAVY = "#8796c2"                                    # a lighter navy, for a second arrow beside a navy one
CLASS_COL = {0: MID, 1: "#27e06e", 2: "#ffffff"}         # no class, field, white
# groups that only have to differ from their neighbours (candidates, pieces): the palette and tints of it
PAL = [CREAM, SKY, NAVY, "#a9c9e6", "#1c2d5a", "#c9eef6", MID, "#d8d5b5"]
TINT = LinearSegmentedColormap.from_list("tint", [NAVY, MID, SKY, CREAM])   # a scale for pictures of one number


def tint(colour, t):
    """The colour mixed with white: t = 0 is the colour, t = 1 is white."""
    c = np.array(to_rgb(colour))
    return tuple(c + (1 - c) * t)


def halo(width=2.5, colour="white"):
    """A light edge around a dark stroke, so that it can be seen on the camera image and on the grass."""
    return [pe.withStroke(linewidth=width, foreground=colour)]

plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "savefig.dpi": 170,
                     "savefig.bbox": "tight"})


def save(fig, name, face="white"):
    fig.savefig(HERE / name, facecolor=face)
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
    ax.add_patch(Circle((0, 0), size * 0.55, color=NAVY, ec="white", lw=0.8, zorder=9))
    ax.add_patch(Polygon([[0, size * 1.25], [-size * 0.42, size * 0.35], [size * 0.42, size * 0.35]], color=NAVY,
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
        ax.plot([0, sc.cam.W], [y, y], color=SKY, lw=lw * 0.6, alpha=alpha * 0.6)
    for x, top_, bottom in vertical:
        t = max(top_, bh.boundary_row(sc.bnd, x))
        ax.plot([x, x], [t, bottom], color=CREAM, lw=lw, alpha=alpha)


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
            ax.plot(u, v, "o", color=NAVY, ms=ms, mec="white", mew=0.7)
    for s in sc.sh:
        for u, v, _ in s:
            ax.plot(u, v, "o", color=SKY, ms=ms, mec=INK, mew=0.5)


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
    ax[0, 1].plot(sc.bnd[0], sc.bnd[1], color=CREAM, lw=2)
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
    show(ax[2], sc.yhs[1], sc.cam, "H: hue", cmap=TINT, vmin=0, vmax=255)
    show(ax[3], sc.yhs[2], sc.cam, "S: saturation", cmap=TINT, vmin=0, vmax=255)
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
    a.plot([p0[0], p1[0]], [p0[1], p1[1]], color=NAVY, lw=3, solid_capstyle="butt", zorder=5)
    for p in (p0, p1):
        d = p - c
        t = 4700 / d[0] if d[1] >= 0 else min(-c[1] / d[1], 4700 / d[0])
        a.plot([c[0], c[0] + d[0] * t], [c[1], c[1] + d[1] * t], color=GREY, lw=0.8, alpha=0.8)
    horizon = c + fwd * f_draw + up * (f_draw * np.tan(-np.arcsin(-cam.R[2, 0]))) * 0
    for dist in (1500.0, 3500.0):
        d = np.array([dist, 0]) - c
        hit = c + d * (f_draw / (d @ fwd))
        a.plot([c[0], dist], [c[1], 0], color=MID, lw=1.8, zorder=4)
        a.plot(*hit, "s", color=CREAM, ms=6, mec=INK, mew=0.8, zorder=6)
        a.plot(dist, 0, "o", color=CREAM, ms=9, mec=INK, mew=1.0, zorder=6, clip_on=False)
        a.text(dist + 150, -85, f"{dist / 1000:g} m", color="white", fontsize=8.5, ha="left", va="center")
    a.plot([c[0], c[0] + 4500], [c[1], c[1]], color=GREY, lw=1, ls="--")
    a.text(4600, c[1] + 50, "horizon", color=GREY, ha="right", fontsize=9)
    a.text(p0[0] + 40, p0[1] + 30, "image", color=NAVY, fontsize=9)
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
    for dist, col in zip((1000, 1500, 2500, 3500, 5000, 8000), TINT(np.linspace(1.0, 0.62, 6))):   # near: cream
        P = cam.robot_to_image(np.column_stack([dist * np.cos(ang), dist * np.sin(ang)]))
        a.plot(P[:, 0], P[:, 1], color=col, lw=1.6)
        m = cam.robot_to_image([[dist * np.cos(0.32), dist * np.sin(0.32)]])[0]
        a.text(m[0], m[1] - 4, f"{dist / 1000:g} m", color=col, fontsize=8.5, ha="center", va="bottom")
    a.axhline(cam.horizon_row(), color="white", lw=1, ls="--")
    save(fig, "projection.png")


# ---------------------------------------------------------------- 4. field boundary
def fig_camera_chain():
    """The chain ground -> torso -> neck -> head joints -> camera, with the K1 dimensions."""
    from matplotlib.patches import Arc
    BODY = "#c9ccd3"
    neck_off, cam_off = np.array([5.6, 324.9]), np.array([60.1, 92.8])   # K1 robotDimensions.cfg (forward, up)
    hip_h = 474.7                                          # K1 leg lengths, standing
    th_t, th_p = np.deg2rad(14), np.deg2rad(26)            # torso lean and head pitch, for the drawing

    def ax_x(th):
        return np.array([np.cos(th), -np.sin(th)])

    def ax_z(th):
        return np.array([np.sin(th), np.cos(th)])

    def triad(a, o, th, size=150, col=INK, lw=1.6):
        arrow(a, o, o + size * ax_x(th), color=col, lw=lw, ms=9, zorder=8)
        arrow(a, o, o + size * ax_z(th), color=col, lw=lw, ms=9, zorder=8)

    fig = plt.figure(figsize=(12, 6.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], height_ratios=[1, 1], wspace=0.04, hspace=0.16)
    # ---- 1. side view of the whole chain
    a = fig.add_subplot(gs[:, 0])
    G = np.array([0.0, 0.0])
    H = np.array([-25.0, hip_h])
    N = H + neck_off[0] * ax_x(th_t) + neck_off[1] * ax_z(th_t)
    th_c = th_t + th_p
    C = N + cam_off[0] * ax_x(th_c) + cam_off[1] * ax_z(th_c)
    a.add_patch(Rectangle((-600, -150), 2600, 150, color=GRASS))
    a.plot([35, 70, H[0]], [0, 290, H[1]], color=BODY, lw=13, solid_capstyle="round", solid_joinstyle="round")
    a.plot([-20, 120], [14, 14], color=BODY, lw=11, solid_capstyle="round")
    a.plot([H[0], N[0]], [H[1], N[1]], color=BODY, lw=22, solid_capstyle="round")
    a.add_patch(Circle(N + 75 * ax_z(th_c) + 5 * ax_x(th_c), 95, color=BODY))
    # viewing ray
    hit = C[0] + C[1] / np.tan(th_c)
    a.plot([C[0], hit], [C[1], 0], color=MID, lw=2.2, zorder=4)
    a.plot(hit, 0, "o", color=CREAM, ms=10, mec=INK, mew=1.0, zorder=7)
    # the links
    a.plot([H[0], H[0]], [H[1], H[1] + 300], color=GREY, lw=1, ls="--")
    a.add_patch(Arc(H, 440, 440, theta1=90 - np.degrees(th_t), theta2=90, color=NAVY, lw=2.2, zorder=6))
    a.text(H[0] - 22, H[1] + 215, "IMU", color=NAVY, fontsize=10, ha="right", va="center")
    arrow(a, G, H, color=NAVY, lw=3.2, ms=15, zorder=6)
    arrow(a, H, N, color=PALE_NAVY, lw=3.2, ms=15, zorder=6)
    e = N + 250 * ax_z(th_t)
    a.plot([N[0], e[0]], [N[1], e[1]], color=GREY, lw=1, ls="--")
    a.add_patch(Arc(N, 400, 400, theta1=90 - np.degrees(th_c), theta2=90 - np.degrees(th_t), color=INK, lw=2.2,
                    zorder=6))
    q = N + 235 * ax_z((th_t + th_c) / 2)
    a.text(q[0], q[1], "pitch", color=INK, fontsize=10, ha="center", va="bottom")
    arrow(a, N, C, color=NAVY, lw=3.2, ms=13, zorder=7)
    triad(a, G, 0)
    triad(a, H, th_t, size=120)
    triad(a, C, th_c, size=125)
    for o in (G, H, N):
        a.plot(*o, "o", color="white", ms=7, mec=INK, mew=1.4, zorder=9)
    a.plot(*C, "o", color=CREAM, ms=9, mec=INK, mew=1.2, zorder=9)
    a.text(G[0] - 45, 60, "ground", color=INK, fontsize=10, ha="right", va="bottom")
    a.text(-70, hip_h * 0.5, r"$T_{\mathrm{torso}}$", color=NAVY, fontsize=13, ha="right", va="center")
    q = (H + N) / 2
    a.text(q[0] + 60, q[1] - 20, r"$t_{\mathrm{neck}}$", color=PALE_NAVY, fontsize=13, ha="left", va="center")
    a.text(N[0] - 120, N[1] + 95, r"$t_{\mathrm{cam}}$", color=NAVY, fontsize=13, ha="right", va="center")
    a.text(H[0] - 35, H[1] + 10, "torso", color=INK, fontsize=10, ha="right", va="center")
    a.text(N[0] - 115, N[1] - 5, "neck", color=INK, fontsize=10, ha="right", va="center")
    a.text(C[0] + 115, C[1] + 60, "camera", color=INK, fontsize=10, ha="left", va="center")
    # the result: t and R
    a.annotate("", C + np.array([14, -22]), G + np.array([28, 6]),
               arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, ls=(0, (4, 3)), mutation_scale=13,
                               connectionstyle="arc3,rad=0.38"))
    a.text(440, 470, "$t$", color=INK, fontsize=14, ha="left", va="center")
    q = C + 170 * ax_x(th_c) + 55 * ax_z(th_c)
    a.text(q[0], q[1], "$R$", color=INK, fontsize=14, ha="left", va="bottom")
    a.set_xlim(-440, 830)
    a.set_ylim(-120, 1095)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from the side: four links from the ground to the camera", fontsize=10)
    # ---- 2. top view: head yaw
    a = fig.add_subplot(gs[0, 1])
    yaw = np.deg2rad(38)
    off = np.array([42.9, -13.9])
    rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    a.add_patch(Ellipse((-5, 0), 150, 330, color=BODY))
    a.add_patch(Ellipse(rz @ np.array([10, 0]), 190, 160, angle=np.degrees(yaw), fc="#e3e5ea", ec=BODY, lw=1.5))
    a.plot([0, 330], [0, 0], color=GREY, lw=1, ls="--")
    cz = rz @ off
    fw = rz @ np.array([1.0, 0.0])
    a.add_patch(Arc((0, 0), 360, 360, theta1=0, theta2=np.degrees(yaw), color=INK, lw=2.2, zorder=6))
    a.text(200, 62, "yaw", color=INK, fontsize=10, ha="left", va="center")
    a.plot([0, 260 * fw[0]], [0, 260 * fw[1]], color=GREY, lw=1, ls="--")
    arrow(a, (0, 0), cz, color=NAVY, lw=3.2, ms=11, zorder=7)
    arrow(a, cz, cz + 250 * fw, color=MID, lw=2.6, ms=14, zorder=6)
    a.plot(0, 0, "o", color="white", ms=7, mec=INK, mew=1.4, zorder=9)
    a.plot(*cz, "o", color=CREAM, ms=9, mec=INK, mew=1.2, zorder=9)
    a.text(-20, -25, "neck", color=INK, fontsize=10, ha="right", va="top")
    a.set_xlim(-330, 420)
    a.set_ylim(-190, 290)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from above: the head yaw", fontsize=10)
    # ---- 3. the torso matrix from the two soles
    a = fig.add_subplot(gs[1, 1])
    a.add_patch(Rectangle((-520, -90), 1200, 90, color=GRASS))
    Hc = np.array([10.0, 545.0])
    back, front, lift = -150.0, 170.0, 75.0
    a.plot([back, back + 60, Hc[0]], [14, 285, Hc[1]], color=BODY, lw=11, solid_capstyle="round",
           solid_joinstyle="round")
    a.plot([back - 55, back + 85], [12, 12], color=BODY, lw=10, solid_capstyle="round")
    a.plot([front, front - 10, Hc[0]], [lift + 14, 330, Hc[1]], color="#dfe1e6", lw=11, solid_capstyle="round",
           solid_joinstyle="round")
    a.plot([front - 55, front + 85], [lift + 12, lift + 12], color="#dfe1e6", lw=10, solid_capstyle="round")
    a.plot([Hc[0], Hc[0] + 60], [Hc[1], Hc[1] + 230], color=BODY, lw=20, solid_capstyle="round")
    a.plot([-420, 520], [Hc[1], Hc[1]], color=GREY, lw=1, ls="--")
    a.plot([front - 70, 520], [lift, lift], color=GREY, lw=1, ls="--")
    a.annotate("", (-330, 0), (-330, Hc[1]), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=2.4))
    a.annotate("", (430, lift), (430, Hc[1]), arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.6))
    mid = (back + front) / 2
    arrow(a, (mid, 0), Hc, color=NAVY, lw=3.2, ms=15, zorder=6)
    triad(a, np.array([mid, 0.0]), 0, size=110)
    a.plot(mid, 0, "o", color="white", ms=7, mec=INK, mew=1.4, zorder=9)
    a.plot(*Hc, "o", color="white", ms=7, mec=INK, mew=1.4, zorder=9)
    a.plot([back, front], [-45, -45], color="white", lw=1.2)
    for x in (back, mid, front):
        a.plot([x, x], [-60, -30], color="white", lw=1.2)
    a.text(-350, Hc[1] / 2, "foot on\nthe ground", color=NAVY, fontsize=9.5, ha="right", va="center")
    a.text(450, (lift + Hc[1]) / 2, "lifted\nfoot", color=GREY, fontsize=9.5, ha="left", va="center")
    a.text(Hc[0] + 70, Hc[1] * 0.42, r"$T_{\mathrm{torso}}$", color=NAVY, fontsize=13, ha="left", va="center")
    a.set_xlim(-620, 680)
    a.set_ylim(-90, 800)
    a.set_aspect("equal")
    bare(a)
    a.set_title("the torso matrix, from the two feet", fontsize=10)
    save(fig, "camera_chain.png")
    print(f"  camera_chain: camera at {np.round(C)}, ray lands at {hit:.0f} mm")


def fig_focal():
    """The focal length: the distance from the pinhole to the image, counted in pixels. Top views."""
    from matplotlib.patches import Arc
    cam = bh.Camera()
    f, hw = cam.f, cam.W / 2
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [660, 1090], "wspace": 0.05})
    # 1. the triangle that defines f
    a = ax[0]
    a.add_patch(Polygon([[0, 0], [f, hw], [f, -hw]], fc=NAVY, alpha=0.10, ec="none"))
    a.plot([0, f], [0, hw], color=NAVY, lw=1)
    a.plot([0, f], [0, -hw], color=NAVY, lw=1)
    a.plot([f, f], [-hw, hw], color=NAVY, lw=4, solid_capstyle="butt", zorder=4)
    for y in np.arange(-hw, hw + 1, 40):
        a.plot([f - 9, f + 9], [y, y], color=NAVY, lw=0.8, zorder=4)
    a.plot([0, f], [0, 0], color=GREY, lw=1, ls="--")
    off = 190.0
    a.plot([0, f], [0, off], color=MID, lw=3, zorder=5)
    a.plot(f, off, "o", color=CREAM, ms=10, mec=INK, mew=1, zorder=7)
    arrow(a, (f, 0), (f, off - 8), color=SKY, lw=4, ms=12, zorder=6)
    a.text(f - 16, off * 0.45, "$c_x - x$", color=NAVY, fontsize=12, ha="right", va="center")
    a.add_patch(Circle((0, 0), 11, color=INK, zorder=8))
    a.annotate("", (0, -hw - 45), (f, -hw - 45), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4))
    a.text(f / 2, -hw - 55, "$f$ = 387 pixels", color=INK, fontsize=12, ha="center", va="top")
    a.annotate("", (f + 55, -hw), (f + 55, hw), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.4))
    a.text(f + 70, 0, "$w$ = 640\npixels", color=NAVY, fontsize=11, ha="left", va="center")
    al = np.degrees(np.arctan(hw / f))
    a.add_patch(Arc((0, 0), 190, 190, theta1=-al, theta2=al, color=INK, lw=1.2))
    a.text(-14, 62, r"$\alpha$", color=INK, fontsize=13, ha="right", va="center")
    a.text(f, hw + 14, "image", color=NAVY, fontsize=9, ha="center", va="bottom")
    a.set_xlim(-70, 590)
    a.set_ylim(-hw - 105, hw + 50)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from above: the pinhole and the image", fontsize=10)
    # 2. the same image width, farther from the pinhole
    a = ax[1]
    f2 = hw / np.tan(np.deg2rad(20))
    for ff, col, lab in ((f, NAVY, r"$f$ = 387, $\alpha$ = 79°"), (f2, MID, r"$f$ = 879, $\alpha$ = 40°")):
        a.add_patch(Polygon([[0, 0], [1040, 1040 * hw / ff], [1040, -1040 * hw / ff]], fc=col, alpha=0.10, ec="none"))
        a.plot([0, 1040], [0, 1040 * hw / ff], color=col, lw=1)
        a.plot([0, 1040], [0, -1040 * hw / ff], color=col, lw=1)
        a.plot([ff, ff], [-hw, hw], color=col, lw=4, solid_capstyle="butt", zorder=4)
        a.text(ff + 6, -hw - 16, lab, color=col, fontsize=10.5, ha="right", va="top")
    a.plot([0, 1040], [0, 0], color=GREY, lw=1, ls="--")
    a.add_patch(Circle((0, 0), 11, color=INK, zorder=8))
    a.set_xlim(-50, 1040)
    a.set_ylim(-hw - 105, hw + 50)
    a.set_aspect("equal")
    bare(a)
    a.set_title("the same 640 pixels, farther away: a narrower view", fontsize=10)
    save(fig, "focal.png")
    print(f"  focal: f {f:.1f}, f2 {f2:.1f}")


def fig_ray(sc):
    """Image to ground in three drawings: the pixel, the direction in the camera, the ray to the ground."""
    from matplotlib.patches import Arc
    cam = bh.Camera(tilt=0.62)
    img = bh.render(cam, sc.pose, seed=2)
    px = np.array([150.0, 165.0])
    L, U = (cam.cx - px[0]) / cam.f, (cam.cy - px[1]) / cam.f
    fig = plt.figure(figsize=(10.5, 7.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.82], width_ratios=[1, 1.12], hspace=0.16, wspace=0.06)
    # 1. the image
    a = fig.add_subplot(gs[0, 0])
    show(a, img * 0.8, cam, "the image: how far is the pixel from the centre")
    a.plot([cam.cx - 14, cam.cx + 14], [cam.cy, cam.cy], color="white", lw=1.6)
    a.plot([cam.cx, cam.cx], [cam.cy - 14, cam.cy + 14], color="white", lw=1.6)
    arrow(a, (cam.cx, cam.cy), (px[0], cam.cy), color=NAVY, lw=3, ms=14, zorder=5, path_effects=halo(5.5))
    arrow(a, (px[0], cam.cy), (px[0], px[1]), color=NAVY, lw=3, ms=14, zorder=5, path_effects=halo(5.5))
    a.plot(*px, "o", color=CREAM, ms=10, mec=INK, mew=1.2, zorder=7)
    a.text((cam.cx + px[0]) / 2, cam.cy + 12, "$c_x - x$", color="white", fontsize=12, ha="center", va="top")
    a.text(px[0] - 12, (cam.cy + px[1]) / 2, "$c_y - y$", color="white", fontsize=12, ha="right", va="center")
    arrow(a, (22, 22), (92, 22), color="white", lw=1.4, ms=10)
    arrow(a, (22, 22), (22, 92), color="white", lw=1.4, ms=10)
    a.text(100, 22, "$x$", color="white", fontsize=12, va="center")
    a.text(22, 100, "$y$", color="white", fontsize=12, ha="center", va="top")
    # 2. the direction in the camera frame, oblique view
    a = fig.add_subplot(gs[0, 1])

    def pr(F, Lf, Up):
        return np.array([F + 0.50 * Lf, Up + 0.42 * Lf])

    hw, hh = cam.cx / cam.f, cam.cy / cam.f
    a.add_patch(Polygon([pr(1, hw, hh), pr(1, -hw, hh), pr(1, -hw, -hh), pr(1, hw, -hh)], fc=NAVY, alpha=0.13,
                        ec="none"))
    a.add_patch(Polygon([pr(1, hw, hh), pr(1, -hw, hh), pr(1, -hw, -hh), pr(1, hw, -hh)], fill=False, ec=NAVY,
                        lw=2))
    for q, lab, off, ha in ((pr(1.75, 0, 0), "forward", (0.03, 0), "left"), (pr(0, 0.55, 0), "left", (-0.02, 0.02), "right"),
                            (pr(0, 0, 0.8), "up", (0, 0.04), "center")):
        arrow(a, pr(0, 0, 0), q, color=GREY, lw=1, ms=9)
        a.text(q[0] + off[0], q[1] + off[1], lab, color=GREY, fontsize=9, ha=ha, va="center" if off[1] == 0 else "bottom")
    arrow(a, pr(0, 0, 0), pr(1, 0, 0), color=INK, lw=3, ms=14, zorder=5)
    arrow(a, pr(1, 0, 0), pr(1, L, 0), color=NAVY, lw=3, ms=14, zorder=5)
    arrow(a, pr(1, L, 0), pr(1, L, U), color=NAVY, lw=3, ms=14, zorder=5)
    arrow(a, pr(0, 0, 0), pr(1, L, U), color=MID, lw=3.4, ms=16, zorder=6)
    a.plot(*pr(1, L, U), "o", color=CREAM, ms=10, mec=INK, mew=1.0, zorder=7)
    a.add_patch(Circle(pr(0, 0, 0), 0.06, color=INK, zorder=8))
    a.text(0.42, -0.06, "1", color=INK, fontsize=12, ha="center", va="top")
    q = (pr(1, 0, 0) + pr(1, L, 0)) / 2
    a.text(1.37, -0.07, "$(c_x - x)/f$", color=NAVY, fontsize=11, ha="right", va="top")
    q = (pr(1, L, 0) + pr(1, L, U)) / 2
    a.text(q[0] + 0.05, q[1], "$(c_y - y)/f$", color=NAVY, fontsize=11, ha="left", va="center")
    q = pr(1, L, U) * 0.5
    a.text(q[0] - 0.02, q[1] + 0.07, r"$d_{\mathrm{cam}}$", color=INK, fontsize=13, ha="right", va="bottom")
    q = pr(1, -hw, -hh)
    a.text(q[0] + 0.09, q[1] + 0.12, "image", color=NAVY, fontsize=9, ha="left", va="bottom")
    a.set_xlim(-0.35, 2.15)
    a.set_ylim(-1.05, 1.1)
    a.set_aspect("equal")
    bare(a)
    a.set_title("in the camera: a direction", fontsize=10)
    # 3. side view along the ray: turn with R, then follow the ray to the ground
    a = fig.add_subplot(gs[1, :])
    d = cam.R @ np.array([1.0, L, U])
    dh, dz, h = np.hypot(d[0], d[1]), d[2], cam.t[2]
    dist = h / -dz * dh
    S = 1150.0
    a.add_patch(Rectangle((-900, -260), 5000, 260, color=GRASS))
    a.plot([-60, -60], [0, 560], color=INK, lw=5, solid_capstyle="round")
    a.plot([-60, -40], [560, h - 60], color=INK, lw=7, solid_capstyle="round")
    a.add_patch(Circle((-40, h), 100, color=INK))
    a.plot([0, 1700], [h, h], color=GREY, lw=1, ls="--")
    a.add_patch(Arc((0, h), 900, 900, theta1=-np.degrees(cam.tilt), theta2=0, color=GREY, lw=1.4))
    ca = np.array([np.cos(cam.tilt), -np.sin(cam.tilt)])
    cn = np.array([ca[1], -ca[0]])
    e = np.array([0, h]) + 780 * ca
    a.plot([0, e[0]], [h, e[1]], color=GREY, lw=1.4)
    b0, b1 = e + 780 * hh * cn, e - 780 * hh * cn
    a.plot([b0[0], b1[0]], [b0[1], b1[1]], color=NAVY, lw=3, solid_capstyle="butt", zorder=5)
    a.text(b0[0] + 90, b0[1] - 10, "image", color=NAVY, fontsize=9, ha="left", va="bottom")
    a.text(530, h - 75, "$R$", color=GREY, fontsize=13, ha="left", va="center")
    a.plot([0, dist], [h, 0], color=MID, lw=1.8, ls=(0, (4, 3)), zorder=4)
    tip = np.array([S * dh, h + S * dz])
    arrow(a, (0, h), tip, color=MID, lw=3.6, ms=18, zorder=6)
    a.plot([tip[0], tip[0]], [h, tip[1]], color=NAVY, lw=3, solid_capstyle="butt", zorder=5)
    a.text(tip[0] + 45, (h + tip[1]) / 2 + 20, "$d_z$", color=NAVY, fontsize=13, ha="left", va="center")
    a.text(S * dh * 0.84, h + S * dz * 0.84 - 60, "$d$", color=INK, fontsize=13, ha="right", va="top")
    a.text(20, h + 110, "$t$", color=INK, fontsize=13, ha="left", va="bottom")
    a.annotate("", (-380, 0), (-380, h), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.8))
    a.text(-450, h / 2, "$t_z$", color=NAVY, ha="right", va="center", fontsize=13)
    a.plot(dist, 0, "o", color=CREAM, ms=11, mec=INK, mew=1.0, zorder=7, clip_on=False)
    a.text(dist, -70, "$p$", color="white", fontsize=14, ha="center", va="top")
    a.set_xlim(-900, 3500)
    a.set_ylim(-260, 1380)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from the side: turn the direction with $R$, then follow it down to the ground", fontsize=10)
    save(fig, "ray.png")
    print(f"  ray: pixel {px}, left {L:.2f}, up {U:.2f}, d {np.round(d, 2)}, ground distance {dist:.0f} mm")


def fig_boundary(sc):
    cam = sc.cam
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.3), gridspec_kw={"width_ratios": [1, 0.6, 1]})
    small = sc.img[cam.H // 60::cam.H // 30][:30, cam.W // 80::cam.W // 40][:, :40]
    ax[0].imshow(small, interpolation="nearest")
    bare(ax[0])
    ax[0].set_title("network input: 40 × 30 pixels", fontsize=10)
    a = ax[1]
    frac = sc.bnd[1] / cam.H
    a.bar(np.arange(40), frac, color=MID, width=0.8)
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
    ax[2].plot(sc.bnd[0], sc.bnd[1], "-o", color=CREAM, lw=1.6, ms=3.5)
    save(fig, "boundary.png")


def fig_boundary_real():
    """The release's field boundary network on one real camera frame.

    figures/real_boundary_input.png is the 40 x 30 input, sampled from the frame on the grid of
    PatchUtilities::extractInput. figures/real_boundary.json holds the 40 outputs of
    Config/NeuralNets/FieldBoundary/net.onnx for it (run once with onnxruntime). figures/real_frame.jpg is the
    frame for display, with the part above the field blurred so that nobody can be recognised.
    """
    import json
    from PIL import Image
    small = np.asarray(Image.open(HERE / "real_boundary_input.png").convert("RGB"))
    data = json.loads((HERE / "real_boundary.json").read_text())
    out = np.clip(np.array(data["output"]), 0, 1)
    W_, H_ = data["width"], data["height"]
    frame = np.asarray(Image.open(HERE / "real_frame.jpg").convert("RGB"))
    # the image point of each output, as in FieldBoundaryProvider::predictSpots
    x_scale = W_ // 40
    xs = np.arange(40) * x_scale + (W_ % 40 + x_scale) // 2
    ys = (H_ % 30) // 2 + out * (H_ - H_ % 30 - 1)
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1, 0.6, 1]})
    ax[0].imshow(small, interpolation="nearest")
    bare(ax[0])
    ax[0].set_title("network input: 40 \u00d7 30 pixels", fontsize=10)
    a = ax[1]
    a.bar(np.arange(40), out, color=MID, width=0.8)
    a.set_ylim(1, 0)
    a.set_xlim(-1, 40)
    a.set_yticks([0, 0.5, 1])
    a.set_xticks([])
    a.set_xlabel("40 output numbers")
    a.set_ylabel("fraction of the image height")
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a = ax[2]
    a.imshow(frame)
    bare(a)
    a.set_title("the boundary in the full image", fontsize=10)
    a.fill_between(xs, 0, ys, color="black", alpha=0.5, lw=0)
    a.plot(xs, ys, "-o", color=CREAM, lw=1.6, ms=3.5)
    a.set_xlim(0, W_)
    a.set_ylim(H_, 0)
    save(fig, "boundary_real.png")


def fig_boundary_net(sc):
    """The field boundary network, read from Config/NeuralNets/FieldBoundary/net.h5 of the release.

    Left: the blocks of numbers from the image to the 40 outputs, to one scale. Four stages halve the rows and
    keep the 40 columns; a last 2 x 1 convolution leaves one number per column. Right: the three paths of
    stage 3, to a larger scale. Block sizes are the real tensor sizes; no network is run here.
    """
    cam = sc.cam
    small = sc.img[cam.H // 60::cam.H // 30][:30, cam.W // 80::cam.W // 40][:, :40]
    frac = np.asarray(sc.bnd[1]) / cam.H
    fig, a = plt.subplots(figsize=(9.0, 5.6))
    small_font = 8.5

    def slab(x, y, w, h, dep, rows=0, shades=(0.85,)):
        """A block of numbers: rows up, columns across, channels to the back. One shade for each part of the depth."""
        n = len(shades)
        for k, t in enumerate(shades):
            d0, d1 = dep * k / n, dep * (k + 1) / n
            a.add_patch(Polygon([[x + d0, y + h + d0], [x + d1, y + h + d1], [x + w + d1, y + h + d1],
                                 [x + w + d0, y + h + d0]], fc=tint(MID, t - 0.14), ec=NAVY, lw=0.7, zorder=3))
            a.add_patch(Polygon([[x + w + d0, y + d0], [x + w + d1, y + d1], [x + w + d1, y + h + d1],
                                 [x + w + d0, y + h + d0]], fc=tint(MID, t - 0.26), ec=NAVY, lw=0.7, zorder=3))
        a.add_patch(Rectangle((x, y), w, h, fc=tint(MID, shades[0]), ec="none", zorder=3))
        for k in range(1, rows):
            a.plot([x, x + w], [y + h * k / rows] * 2, color="white", lw=0.6, zorder=3.1)
        a.add_patch(Rectangle((x, y), w, h, fill=False, ec=NAVY, lw=1.1, zorder=3.3))

    # ---- left: the whole network, from the image down to one row
    DL, col = 0.07, 13                                   # depth of one channel; the marked column
    rows, chans = [30, 15, 8, 4, 2], [3, 48, 48, 48, 48]
    y = 0.0
    a.text(20, 2.2, "40 columns", color=INK, fontsize=9.5, ha="center", va="bottom")
    for i, (r, c) in enumerate(zip(rows, chans)):
        dep = c * DL
        slab(0, y - r, 40, r, dep, rows=r if i else 0)
        if i == 0:
            a.imshow(small, extent=(0, 40, y - r, y), interpolation="nearest", zorder=3.2)
        a.add_patch(Rectangle((col, y - r), 1, r, fc="none" if i == 0 else CREAM, ec=CREAM if i == 0 else INK,
                              lw=1.4 if i == 0 else 0.6, zorder=3.4))
        a.text(-3, y - r / 2, f"{r} rows", color=INK, fontsize=9.5, ha="right", va="center")
        a.text(40 + dep + 2.5, y - r / 2 + dep / 2, f"{c} channels" if i < 2 else f"{c}", color=NAVY,
               fontsize=9.5, ha="left", va="center")
        last = i == len(rows) - 1
        arrow(a, (20, y - r - 1.5), (20, y - r - 7.5), color=INK, lw=1.4, ms=10)
        a.text(23, y - r - 4.3, "last convolution" if last else f"stage {i + 1}", color=INK, fontsize=small_font,
               ha="left", va="center")
        if i == 2:
            y_zoom = y - r - 4.3
        y = y - r - 9 - (0 if last else chans[i + 1] * DL)
    for k in range(40):
        a.add_patch(Rectangle((k, y - 1), 1, 1, fc=TINT(0.95 - 0.6 * frac[k] / frac.max()), ec="white", lw=0.3,
                              zorder=3))
    a.add_patch(Rectangle((0, y - 1), 40, 1, fill=False, ec=NAVY, lw=1.1, zorder=3.3))
    a.add_patch(Rectangle((col, y - 1), 1, 1, fill=False, ec=INK, lw=1.0, zorder=3.4))
    a.text(-3, y - 0.5, "1 row", color=INK, fontsize=9.5, ha="right", va="center")
    a.text(42.5, y - 0.5, "40 numbers", color=NAVY, fontsize=9.5, ha="left", va="center")
    y_end = y - 1

    # ---- right: stage 3, drawn larger. u goes right and v goes down, in rows of this stage.
    Z, DR, W = 1.15, 0.12, 12                            # scale; depth of one channel; width of a block
    PX, PY = 88.0, -6.5
    X = lambda u: PX + Z * u                             # noqa: E731
    Y = lambda v: PY + Z * v                             # noqa: E731
    f0, f1 = (X(-13), Y(-99)), (X(92), Y(12))
    # the frame of the larger drawing, a small frame around the arrow of stage 3, and one line that joins them
    a.add_patch(FancyBboxPatch(f0, f1[0] - f0[0], f1[1] - f0[1], boxstyle="round,pad=0,rounding_size=3", fc="white",
                               ec=GREY, lw=1.1, zorder=0))
    a.add_patch(FancyBboxPatch((16.5, y_zoom - 3.7), 22.5, 7.4, boxstyle="round,pad=0,rounding_size=1.5",
                               fc="none", ec=GREY, lw=1.1, zorder=2))
    a.plot([39.0, f0[0]], [y_zoom, y_zoom], color=GREY, lw=1.1, zorder=1, solid_capstyle="butt")
    a.text(X(-9), Y(7.5), "inside stage 3", color=INK, fontsize=10, ha="left", va="center")

    def block(u, top, r, c, shades=(0.85,), label=None, rows_label=False):
        """A block whose top face begins at v = top. Returns v of its lower edge."""
        dep = c * DR
        v0 = top - dep                                   # top edge of the front
        slab(X(u), Y(v0 - r), Z * W, Z * r, Z * dep, rows=r, shades=shades)
        a.text(X(u + W + dep + 1.5), Y(v0 - r / 2 + dep / 2), label or f"{c}", color=NAVY, fontsize=9.5,
               ha="left", va="center")
        if rows_label:
            a.text(X(u - 1.5), Y(v0 - r / 2), f"{r} rows", color=INK, fontsize=9.5, ha="right", va="center")
        return v0 - r

    def step(u, v_from, v_to, words):
        arrow(a, (X(u + W / 2), Y(v_from - 1.3)), (X(u + W / 2), Y(v_to + 1.0)), color=INK, lw=1.4, ms=10)
        a.text(X(u + W / 2 + 2.0), Y((v_from + v_to) / 2 - 0.2), words, color=INK, fontsize=small_font, ha="left",
               va="center", linespacing=1.25)

    U = [0, 30, 60]                                      # left edges of the three paths
    ONE, THREE, HALF = "1 × 1 conv.", "3 × 3 conv.", "\nevery 2nd row"
    v_in = block(U[1], 6, 8, 48, label="48 channels", rows_label=True)
    v_bus, L1, L2, L3 = v_in - 4.0, v_in - 13.5, v_in - 34.0, v_in - 55.5
    a.plot([X(U[1] + W / 2)] * 2, [Y(v_in - 1.0), Y(v_bus)], color=INK, lw=1.4, zorder=2)
    a.plot([X(U[0] + W / 2), X(U[2] + W / 2)], [Y(v_bus)] * 2, color=INK, lw=1.4, zorder=2,
           solid_capstyle="round")
    for u, words in zip(U, [ONE, ONE, "largest of 3 × 3" + HALF]):
        step(u, v_bus + 1.3, L1, words)
    # path 1: fewer channels, then two looks at the neighbours
    v = block(U[0], L1, 8, 4)
    step(U[0], v, L2, THREE)
    v = block(U[0], L2, 8, 8)
    step(U[0], v, L3, THREE + HALF)
    # path 2: fewer channels, then one look at the neighbours
    v = block(U[1], L1, 8, 8)
    step(U[1], v, L3, THREE + HALF)
    # path 3: the largest value among the neighbours, then fewer channels
    v = block(U[2], L1, 4, 48)
    step(U[2], v, L3, ONE)
    shades = (0.85, 0.7, 0.55)
    v_out = [block(u, L3, 4, 16, shades=(s,)) for u, s in zip(U, shades)]
    v_join = min(v_out) - 4.0
    for u, v in zip(U, v_out):
        a.plot([X(u + W / 2)] * 2, [Y(v - 1.0), Y(v_join)], color=INK, lw=1.4, zorder=2)
    a.plot([X(U[0] + W / 2), X(U[2] + W / 2)], [Y(v_join)] * 2, color=INK, lw=1.4, zorder=2,
           solid_capstyle="round")
    arrow(a, (X(U[1] + W / 2), Y(v_join)), (X(U[1] + W / 2), Y(v_join - 7.0)), color=INK, lw=1.4, ms=10)
    v_last = block(U[1], v_join - 8.0, 4, 48, shades=shades, label="16 + 16 + 16 = 48", rows_label=True)

    a.set_xlim(-17, f1[0] + 1)
    a.set_ylim(min(y_end, f0[1]) - 2, f1[1] + 1)
    a.set_aspect("equal")
    bare(a)
    save(fig, "boundary_net.png")
    print("  stack ends at", round(y_end, 1), "; stage panel from", round(f1[1], 1), "to", round(f0[1], 1),
          "; last block ends at v =", round(v_last, 1))


# ---- the field boundary paper (Hasselbring and Baude 2021): drawings of its parts on the toy images
def _in_polygon(shape, poly):
    from matplotlib.path import Path as MPath
    H_, W_ = shape
    u, v = np.meshgrid(np.arange(W_) + 0.5, np.arange(H_) + 0.5)
    return MPath(poly).contains_points(np.column_stack([u.ravel(), v.ravel()])).reshape(H_, W_)


def _green_table(img):
    """A fixed colour table for green: bright enough in G and clearly more G than R and B."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (g > 0.30) & (g - r > 0.15) & (g - b > 0.10)


def _score_spots(mask, xs):
    """B-Human 2019 (code release, section 4.1.7.1): go up each column from the bottom, +1 for a field pixel and -1
    for any other; the candidate spot is the row where this score is largest. Returns the spots and the scores."""
    spots, scores = [], []
    for x in xs.astype(int):
        col = mask[::-1, x]                                  # bottom to top
        score = np.cumsum(np.where(col, 1, -1))
        spots.append(mask.shape[0] - 1 - int(np.argmax(score)))
        scores.append(score[::-1])                           # back to rows from the top
    return np.array(spots, float), scores


SHADOW = [(30, 70), (300, 60), (330, 330), (10, 350)]     # a hard shadow over the left part of scene A


def fig_boundary_classic(sc):
    cam = sc.cam
    img = sc.img.copy()
    img[_in_polygon(img.shape[:2], SHADOW)] *= 0.38
    mask = _green_table(img)
    spots, scores = _score_spots(mask, sc.bnd[0])
    k_clear, k_shadow = 32, 8                                # one column in the light, one in the shadow
    fig, ax = plt.subplots(1, 4, figsize=(13.0, 2.9), gridspec_kw={"width_ratios": [1, 1, 0.62, 1], "wspace": 0.12})
    show(ax[0], img, cam, "a hard shadow")
    m = np.zeros(img.shape)
    m[:] = to_rgb(MID)
    m[mask] = to_rgb(CLASS_COL[1])
    show(ax[1], m, cam, "green by a fixed table")
    a = ax[2]
    rows = np.arange(cam.H)
    for k, colour in [(k_clear, NAVY), (k_shadow, CREAM)]:
        x = sc.bnd[0][k]
        fx = halo(3.5, INK) if colour == CREAM else None
        ax[1].plot([x, x], [cam.H - 1, 0], color=colour, lw=2.2, path_effects=fx)
        a.plot(scores[k], rows, color=colour, lw=2.2, path_effects=fx)
        a.plot(scores[k].max(), spots[k], "o", color=colour, mec=INK, ms=7, mew=0.8, zorder=5)
    a.set_ylim(cam.H, 0)
    a.set_yticks([])
    a.axvline(0, color=GREY, lw=0.8)
    a.set_xlabel("score, from the bottom up")
    a.set_title("score of 2 columns", fontsize=10)
    for s_ in ("top", "right", "left"):
        a.spines[s_].set_visible(False)
    show(ax[3], img, cam, "highest score in each column")
    ax[3].plot(sc.bnd[0], sc.bnd[1], "--", color=SKY, lw=2.0)
    ax[3].plot(sc.bnd[0], spots, "o", color=CREAM, mec=INK, ms=4.5, mew=0.7)
    fig.canvas.draw()                                        # give the score panel the height of the images
    p0, p2 = ax[0].get_position(), ax[2].get_position()
    ax[2].set_position([p2.x0, p0.y0, p2.width, p0.height])
    save(fig, "boundary_classic.png")
    bad = np.abs(spots - sc.bnd[1]) > 15
    print("  classic: columns more than 15 px off:", int(bad.sum()), "of 40; clear spot", spots[k_clear],
          "true", sc.bnd[1][k_clear], "; shadow spot", spots[k_shadow], "true", sc.bnd[1][k_shadow])


def _label_lines(sc, picks=((3, 18), (28, 37))):
    """Two lines through two picked points each, as in the paper's labelling tool."""
    xs, ys = sc.bnd
    lines = []
    for i, j in picks:
        m = (ys[j] - ys[i]) / (xs[j] - xs[i])
        lines.append((m, ys[i] - m * xs[i], (xs[i], ys[i]), (xs[j], ys[j])))
    (m1, b1, *_), (m2, b2, *_) = lines
    xc = (b2 - b1) / (m1 - m2)
    return lines, (xc, m1 * xc + b1)


def fig_boundary_label(sc):
    cam = sc.cam
    lines, (xc, yc) = _label_lines(sc)
    (m1, b1, *_), (m2, b2, *_) = lines
    xs = sc.bnd[0]
    target = np.where(xs < xc, m1 * xs + b1, m2 * xs + b2)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1, 0.62]})
    a = ax[0]
    show(a, sc.img, cam, "the label: two lines")
    a.plot([0, xc], [b1, yc], color=SKY, lw=2.2)
    a.plot([xc, cam.W], [yc, m2 * cam.W + b2], color=SKY, lw=2.2)
    for _, _, p, q in lines:
        a.plot(*zip(p, q), "o", color=CREAM, mec=INK, ms=6, mew=0.8, zorder=5)
    for (x, y), word, ha in [((0, b1), "left", "left"), ((xc, yc), "corner", "center"),
                             ((cam.W, m2 * cam.W + b2), "right", "right")]:
        a.plot(x, y, "o", color=NAVY, mec="white", ms=9, mew=1.4, zorder=6, clip_on=False)
        a.text(x + (8 if ha == "left" else -8 if ha == "right" else 0), y - 22, word, color="white", fontsize=9.5,
               ha=ha, va="bottom", path_effects=halo(2.5, INK))
    a = ax[1]
    a.bar(np.arange(40), target / cam.H, color=MID, width=0.8)
    a.set_ylim(1, 0)
    a.set_xlim(-1, 40)
    a.set_yticks([0, 0.5, 1])
    a.set_xticks([])
    a.set_xlabel("40 targets")
    a.set_ylabel("fraction of the image height")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    save(fig, "boundary_label.png")
    print(f"  label: left {b1:.0f}, corner ({xc:.0f}, {yc:.0f}), right {m2 * cam.W + b2:.0f}")


def _box_blur_x(img, k=31):
    c = np.cumsum(np.pad(img, ((0, 0), (k // 2 + 1, k // 2), (0, 0)), mode="edge"), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


def fig_boundary_data(sc):
    """Top: the six changes made to each training image, each with its moved label. Bottom: the split."""
    cam = sc.cam
    img, (xs, ys) = sc.img, sc.bnd
    rng = np.random.default_rng(5)
    H_, W_ = cam.H, cam.W
    shadow = img.copy()
    poly = [(380, 40), (560, 90), (520, 300), (330, 260)]
    shadow[_in_polygon(img.shape[:2], poly)] *= 0.4
    c0, c1, r0 = 120, 520, 40                               # the crop: columns 120 to 520, rows 40 to 340
    views = [("flip", img[:, ::-1], (W_ - xs)[::-1], ys[::-1], (0, W_, H_, 0)),
             ("crop", img[r0:r0 + 300, c0:c1], xs, ys, (c0, c1, r0 + 300, r0)),
             ("noise", np.clip(img + 0.09 * rng.standard_normal(img.shape), 0, 1), xs, ys, (0, W_, H_, 0)),
             ("brighter", np.clip(img + 0.22, 0, 1), xs, ys, (0, W_, H_, 0)),
             ("motion blur", _box_blur_x(img), xs, ys, (0, W_, H_, 0)),
             ("hard shadow", shadow, xs, ys, (0, W_, H_, 0))]
    fig = plt.figure(figsize=(12.5, 3.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.36], hspace=0.3, wspace=0.08)
    for k, (word, im, lx, ly, ext) in enumerate(views):
        a = fig.add_subplot(gs[0, k])
        a.imshow(im, extent=ext)
        a.plot(lx, ly, color=SKY, lw=2.0)
        a.set_xlim(ext[0], ext[1])
        a.set_ylim(ext[2], ext[3])
        bare(a)
        a.set_title(word, fontsize=10)
    a = fig.add_subplot(gs[1, :])
    parts = [(28641, MID, "28 641 real", "training"), (4219, SKY, "4 219 rendered", None),
             (3449, NAVY, "3 449", "validation"), (4309, CREAM, "4 309", "test")]
    x = 0
    for n, colour, below, above in parts:
        a.add_patch(Rectangle((x, 0), n, 1, fc=colour, ec="white" if colour != CREAM else INK, lw=1.0))
        a.text(x + n / 2, -0.25, below, ha="center", va="top", fontsize=9, color=INK)
        if above:
            span = n + (4219 if above == "training" else 0)
            a.text(x + span / 2, 1.25, above, ha="center", va="bottom", fontsize=9.5, color=INK)
        x += n
    a.text(28641 + 4219 + 3449 / 2, -1.1, "a new place", ha="center", va="top", fontsize=8.5, color=GREY)
    a.text(x - 4309 / 2, -1.1, "more new places", ha="center", va="top", fontsize=8.5, color=GREY)
    a.set_xlim(-200, x + 200)
    a.set_ylim(-1.8, 2.0)
    bare(a)
    save(fig, "boundary_data.png")


def _paint_robot(img, x0, top, w):
    """A plain dark figure standing in front of the boundary: body and head, no detail."""
    H_, W_ = img.shape[:2]
    u, v = np.meshgrid(np.arange(W_) + 0.5, np.arange(H_) + 0.5)
    body = (u > x0) & (u < x0 + w) & (v > top + 0.55 * w) & (v < top + 2.6 * w)
    head = (u - (x0 + w / 2)) ** 2 + (v - (top + 0.3 * w)) ** 2 < (0.28 * w) ** 2
    out = img.copy()
    out[body | head] = (0.16, 0.17, 0.20)
    out[body & (v < top + 1.3 * w)] = (0.80, 0.82, 0.86)   # a light jersey
    return out


def fig_boundary_uncert(sc):
    cam = sc.cam
    img = _paint_robot(sc.img, 215, 40, 80)
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.6), gridspec_kw={"width_ratios": [1, 0.85]})
    a = ax[0]
    show(a, img, cam, "one bell for each column")
    rows = np.arange(cam.H)
    for k, mu_off, sigma in [(4, 0, 7), (15, 30, 55), (30, 0, 7)]:
        x, mu = sc.bnd[0][k], sc.bnd[1][k] + mu_off
        bell = np.exp(-0.5 * ((rows - mu) / sigma) ** 2)
        keep = bell > 0.01
        a.fill_betweenx(rows[keep], x, x + 70 * bell[keep], color=SKY, alpha=0.85, lw=0)
        a.plot(x + 70 * bell[keep], rows[keep], color=NAVY, lw=1.2)
        a.plot([x, x], [rows[keep][0], rows[keep][-1]], color=NAVY, lw=1.0)
        a.plot(x, mu, "o", color=CREAM, mec=INK, ms=6, mew=0.8, zorder=5)
    a = ax[1]
    w = np.geomspace(1, 120, 400)
    for e, colour in [(0.05, NAVY), (0.2, MID)]:
        loss = -np.log(w) + 0.5 * e ** 2 * w ** 2
        a.plot(w, loss, color=colour, lw=2.0)
        a.plot(1 / e, -np.log(1 / e) + 0.5, "o", color=CREAM, mec=INK, ms=7, mew=0.8, zorder=5)
        tx, ty, ha = (1 / e, -np.log(1 / e) + 0.5 - 0.35, "center") if e < 0.1 else (10.5, -1.3, "left")
        a.text(tx, ty, f"error {e}\nbest ω = {1 / e:.0f}", color=colour, fontsize=9, ha=ha,
               va="top" if e < 0.1 else "center")
    a.set_xscale("log")
    a.set_xticks([1, 5, 10, 20, 50, 100])
    a.set_xticklabels(["1", "5", "10", "20", "50", "100"])
    a.set_ylim(-4.2, 1.5)
    a.set_xlabel("ω, how sure")
    a.set_ylabel("loss")
    a.set_title("loss of one column", fontsize=10)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    save(fig, "boundary_uncert.png")


def _fit_line(x, mu, om):
    """FitLine of the paper: weighted least squares with weights omega squared. Returns (m, b, cost)."""
    w = om ** 2
    A = np.column_stack([x, np.ones_like(x)]) * np.sqrt(w)[:, None]
    m, b = np.linalg.lstsq(A, mu * np.sqrt(w), rcond=None)[0]
    return m, b, float(np.sum(w * (m * x + b - mu) ** 2))


def fig_boundary_fit(sc):
    """Algorithm 1 of the paper, run on made-up network outputs: the true boundary of scene B with small errors,
    arcs at both edges and a robot in front of four columns, where the network is unsure."""
    rng = np.random.default_rng(3)
    x, truth = sc.bnd
    N = len(x)
    sig = np.full(N, 5.0)
    off = rng.normal(0, 4, N)
    edge = np.array([16, 8, 3])
    off[:3] += edge
    off[-3:] += edge[::-1]
    sig[:3], sig[-3:] = [18, 11, 7], [7, 11, 18]
    off[30:34] += [28, 36, 34, 25]
    sig[30:34] = 40
    mu, om = truth + off, 1 / sig
    m0, b0, c0 = _fit_line(x, mu, om)
    costs = []
    for i in range(2, N - 1):                                # the paper's i = 2 .. N - 2, X_1..i and X_i+1..N
        costs.append((i, _fit_line(x[:i], mu[:i], om[:i]), _fit_line(x[i:], mu[i:], om[i:])))
    tot = np.array([ca[2] + cb[2] for _, ca, cb in costs])
    ib = int(np.argmin(tot))
    i_best, la, lb = costs[ib]

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.3), gridspec_kw={"width_ratios": [1, 1, 0.8], "wspace": 0.3})
    for a, title in zip(ax[:2], ["one line", "two lines, best split"]):
        a.scatter(x, mu, s=900 * om ** 2 + 6, color=MID, edgecolor=NAVY, lw=0.6, zorder=3)
        a.set_xlim(0, sc.cam.W)
        a.set_ylim(260, 80)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(title, fontsize=10)
        for s in a.spines.values():
            s.set_color(GREY)
    xx = np.array([0, sc.cam.W])
    ax[0].plot(xx, m0 * xx + b0, color=NAVY, lw=2.0)
    xs_a, xs_b = np.array([0, x[i_best]]), np.array([x[i_best - 1], sc.cam.W])
    ax[1].plot(xs_a, la[0] * xs_a + la[1], color=NAVY, lw=2.0)
    ax[1].plot(xs_b, lb[0] * xs_b + lb[1], color=NAVY, lw=2.0)
    ax[1].axvline((x[i_best - 1] + x[i_best]) / 2, color=GREY, lw=1.0, ls=":")
    a = ax[2]
    ii = np.array([c[0] for c in costs])
    a.plot(ii, tot, color=MID, lw=2.0)
    a.axhline(c0, color=NAVY, lw=1.4, ls="--")
    a.text(N / 2, c0 / 1.12, "one line", color=NAVY, fontsize=9, ha="center", va="top")
    a.plot(i_best, tot[ib], "o", color=CREAM, mec=INK, ms=7, mew=0.8, zorder=5)
    a.set_yscale("log")
    a.set_yticks([30, 50, 100, 150])
    a.set_yticklabels(["30", "50", "100", "150"])
    a.minorticks_off()
    a.set_xlabel("split after point i")
    a.set_ylabel("cost")
    a.set_title("cost of each split", fontsize=10)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    save(fig, "boundary_fit.png")
    print(f"  fit: one line cost {c0:.1f}, best split i = {i_best} cost {tot[ib]:.1f}; true corner at column",
          int(np.argmin(truth)))


def fig_boundary_results():
    """Tables 1 to 3 of the paper as pictures. Errors are fractions of the image height; shown in input rows."""
    Ns = np.array([8, 16, 24])
    rows = 30
    t1 = {"grey": [0.05708, 0.05412, 0.03998], "colour": [0.03108, 0.02357, 0.02355],
          "grey u": [0.06061, 0.05110, 0.04734], "colour u": [0.03800, 0.03168, 0.02781]}
    t2 = {"grey": [0.05271, 0.05060, 0.03718], "colour": [0.02907, 0.02226, 0.02226],
          "grey u": [0.05293, 0.04431, 0.04123], "colour u": [0.03374, 0.02727, 0.02436],
          "colour u unweighted": [0.03665, 0.03037, 0.02668]}
    t3 = [0.573, 1.557, 3.223]                               # colour, without uncertainty
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4), gridspec_kw={"width_ratios": [1, 1, 0.7]})
    for a, suffix, title in [(ax[0], "", "one number per column"), (ax[1], " u", "with uncertainty")]:
        for key, colour in [("colour", NAVY), ("grey", GREY)]:
            k = key + suffix
            a.plot(Ns, np.array(t1[k]) * rows, "-o", color=colour, lw=1.8, ms=6)
            a.plot(Ns, np.array(t2[k]) * rows, "--o", color=colour, lw=1.4, ms=6, mfc="white")
            a.text(24.8, t1[k][-1] * rows, key if key == "grey" else "colour", color=colour, fontsize=9,
                   va="center")
        if suffix:
            a.plot(Ns, np.array(t2["colour u unweighted"]) * rows, ":o", color=MID, lw=1.6, ms=5, mfc="white",
                   label="line fit, equal weights")
            a.legend(frameon=False, fontsize=8.5, loc="lower left")
        else:
            a.plot(16, t1["colour"][1] * rows, "o", ms=15, mfc="none", mec=CREAM, mew=3, zorder=0)
            a.plot(16, t1["colour"][1] * rows, "o", ms=17, mfc="none", mec=INK, mew=0.6, zorder=0)
        a.set_xticks(Ns)
        a.set_xlim(6, 28.5)
        a.set_ylim(0, 1.95)
        a.set_xlabel("N, channels of each path")
        a.set_title(title, fontsize=10)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].set_ylabel("mean error, input rows")
    ax[0].plot([], [], "-o", color=INK, label="network")
    ax[0].plot([], [], "--o", color=INK, mfc="white", label="line fit")
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    a = ax[2]
    a.bar([0, 1, 2], t3, color=[SKY, MID, SKY], width=0.6, edgecolor=NAVY, lw=0.8)
    for k, t in enumerate(t3):
        a.text(k, t + 0.08, f"{t:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    a.set_xticks([0, 1, 2])
    a.set_xticklabels(["N = 8", "16", "24"])
    a.set_ylabel("ms on the NAO")
    a.set_title("time", fontsize=10)
    a.set_ylim(0, 3.8)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    save(fig, "boundary_results.png")


# ---------------------------------------------------------------- 5. scan grid
def fig_grid_density():
    """How far apart may two scan lines be on the ground? Top views of a 50 mm field line."""
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9), gridspec_kw={"wspace": 0.08})
    lo, hi = 52.0, 102.0
    cases = ((90.0, 30.0, "90 mm apart: the line is missed"),
             (45.0, 30.0, "45 mm apart: always one hit"),
             (15.0, 0.0, "15 mm apart: more hits, no gain"))
    for a, (step, first, title) in zip(ax, cases):
        a.set_facecolor(GRASS)
        a.add_patch(Rectangle((14, lo), 232, hi - lo, fc="white", ec="none", zorder=2))
        ys = np.arange(first, 216, step)
        for y in ys:
            hit = lo <= y <= hi
            a.plot([0, 260], [y, y], color=NAVY if hit else SKY, lw=3.2 if hit else 1.8, zorder=4,
                   solid_capstyle="butt")
        a.annotate("", (282, lo), (282, hi), arrowprops=dict(arrowstyle="<->", color="white", lw=1.3), zorder=6)
        a.text(292, (lo + hi) / 2, "50", color="white", fontsize=10, ha="left", va="center", zorder=6)
        y0 = ys[ys > hi][0] if step > 20 else ys[-2]
        a.annotate("", (282, y0), (282, y0 + step), arrowprops=dict(arrowstyle="<->", color="white", lw=1.3),
                   zorder=6)
        a.text(292, y0 + step / 2, f"{step:g}", color="white", fontsize=10, ha="left", va="center", zorder=6)
        a.set_xlim(-10, 330)
        a.set_ylim(-12, 228)
        a.set_aspect("equal")
        bare(a)
        a.set_title(title, fontsize=10)
    save(fig, "grid_density.png")


def fig_full_rows(sc):
    """Equal steps on the ground are unequal steps in the image; the list fullResY of the toy camera."""
    cam = sc.cam
    ys, vertical, full = sc.grid
    full = np.asarray(full)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.06})
    # ---- 1. side view: equal steps on the ground, seen through the image
    a = ax[0]
    c = np.array([cam.t[0], cam.t[2]])
    fwd = np.array([cam.R[0, 0], cam.R[2, 0]])
    up = np.array([cam.R[0, 2], cam.R[2, 2]])
    f_draw = 1000.0
    half = f_draw * (cam.H / 2) / cam.f
    a.add_patch(Rectangle((-500, -170), 5200, 170, color=GRASS))
    a.plot([0, 0], [0, 560], color=INK, lw=5, solid_capstyle="round")
    a.plot([0, 20], [560, 1000], color=INK, lw=7, solid_capstyle="round")
    a.add_patch(Circle((20, 1040), 100, color=INK))
    p0, p1 = c + fwd * f_draw + up * half, c + fwd * f_draw - up * half
    a.plot([p0[0], p1[0]], [p0[1], p1[1]], color=NAVY, lw=3, solid_capstyle="butt", zorder=5)
    near = cam.image_to_robot([[cam.cx, cam.H - 1]])[0, 0]
    step = 330.0
    dists = near + step * np.arange(0, 11)
    hits = []
    for dist in dists:
        d = np.array([dist, 0]) - c
        hit = c + d * (f_draw / (d @ fwd))
        hits.append(hit)
        a.plot([c[0], dist], [c[1], 0], color=MID, lw=1.1, alpha=0.9, zorder=4)
        a.plot(dist, 0, "o", color=CREAM, ms=7, mec=INK, mew=0.8, zorder=6, clip_on=False)
        a.plot(*hit, "o", color=CREAM, ms=6, mec=INK, mew=0.8, zorder=7)
    for k in (0, 9):
        a.plot([hits[k][0], hits[k + 1][0]], [hits[k][1], hits[k + 1][1]], color=SKY, lw=7,
               solid_capstyle="butt", zorder=6)
    a.annotate("", (dists[0], -85), (dists[1], -85), arrowprops=dict(arrowstyle="<->", color="white", lw=1.2))
    a.annotate("", (dists[9], -85), (dists[10], -85), arrowprops=dict(arrowstyle="<->", color="white", lw=1.2))
    a.text(p0[0] + 30, p0[1] + 30, "image", color=NAVY, fontsize=9)
    a.set_xlim(-400, 4550)
    a.set_ylim(-170, 1420)
    a.set_aspect("equal")
    bare(a)
    a.set_title("the same step on the ground (white) is a different step in the image (light blue)", fontsize=10)
    # ---- 2. the list of rows in the toy image
    a = ax[1]
    show(a, sc.img * 0.7, cam, "the rows of the list in the toy image")
    for y in full:
        a.plot([70, cam.W], [y + 0.5, y + 0.5], color="white", lw=0.55, alpha=0.85)
    gaps = full[:-1] - full[1:]
    first_single = full[np.argmax(gaps == 1)]
    a.annotate("", (36, first_single), (36, full[-1]), arrowprops=dict(arrowstyle="<->", color=SKY, lw=1.6))
    a.annotate("", (36, cam.H - 1), (36, first_single), arrowprops=dict(arrowstyle="<->", color=CREAM, lw=1.6))
    a.text(30, (first_single + full[-1]) / 2, "every row", color=SKY, fontsize=9.5, rotation=90, ha="right",
           va="center")
    a.text(30, (cam.H - 1 + first_single) / 2, "one row per 45 mm", color=CREAM, fontsize=9.5, rotation=90,
           ha="right", va="center")
    save(fig, "full_rows.png")
    d1 = cam.image_to_robot([[cam.cx, first_single]])[0, 0]
    print(f"  full rows: {len(full)} rows, first gaps {gaps[:4]}, every row above row {first_single} "
          f"(ground distance {d1:.0f} mm), top row {full[-1]}")


def fig_two_directions():
    """Why the grid has two directions: the spots that each direction finds on the same toy image."""
    sc = Scene((250.0, -3300.0, np.deg2rad(90)), tilt=0.40)
    cam = sc.cam
    ys, vertical, _ = sc.grid
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))
    box = dict(boxstyle="round,pad=0.25", fc="#10301c", ec="none", alpha=0.9)

    def pts(spots):
        return np.array([[u, v] for s in spots for u, v, _ in s])

    def near(P, target):
        return P[np.argmin(np.linalg.norm(P - np.array(target), axis=1))]

    def note(a, txt, xy, at, col="white"):
        a.annotate(txt, xy=xy, xytext=at, ha="center", va="center", fontsize=9.5, color=col, bbox=box,
                   arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2, shrinkB=5, mutation_scale=10), zorder=9)

    PV, PH = pts(sc.sv), pts(sc.sh)
    on_line = near(PH, (262, 425))                       # a point of the halfway line, which runs up the image
    flat = near(PV, (300, 345))                          # a point of the flat near side of the circle
    top_row = min(PV[:, 1].min(), PH[:, 1].min()) - 28

    a = ax[0]
    a.imshow(sc.img * 0.62)
    for x, t, b in vertical:
        a.plot([x, x], [max(t, bh.boundary_row(sc.bnd, x)), b], color=CREAM, lw=0.7, alpha=0.75)
    for x, yy, regs in sc.vert:
        for r0, r1, c in regs:
            if c == 2:
                a.plot([x, x], [yy + r0, yy + r1], color="white", lw=2.0, solid_capstyle="butt")
    a.plot(PV[:, 0], PV[:, 1], "o", color=NAVY, ms=5, mec="white", mew=0.7, zorder=6)
    note(a, "found: the scan lines cross it", near(PV, (430, 330)), (505, 425), CREAM)
    note(a, "missed: it runs along the scan lines", on_line + [0, 6], (158, 452))
    a.set_title("vertical scan lines: columns of the image", fontsize=10)

    a = ax[1]
    a.imshow(sc.img * 0.62)
    for y in ys:
        if y > top_row + 20:
            a.plot([0, cam.W], [y, y], color=SKY, lw=0.7, alpha=0.75)
    for y, regs in sc.hori:
        for r0, r1, c in regs:
            if c == 2:
                a.plot([r0, r1], [y, y], color="white", lw=2.0, solid_capstyle="butt")
    a.plot(PH[:, 0], PH[:, 1], "o", color=SKY, ms=5, mec=INK, mew=0.5, zorder=6)
    note(a, "found: the scan lines cross it", on_line, (480, 440), SKY)
    note(a, "missed: it runs along the scan lines", flat, (178, 392))
    a.set_title("horizontal scan lines: rows of the image", fontsize=10)

    for a in ax:
        a.set_xlim(0, cam.W)
        a.set_ylim(cam.H, top_row)
        bare(a)
    fig.subplots_adjust(wspace=0.04)
    save(fig, "two_directions.png")


def fig_scan_grid(sc):
    cam = sc.cam
    ys, vertical, full = sc.grid
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    show(ax, sc.img * 0.8, cam, "the scan grid in the image")
    draw_grid(ax, sc, lw=1.0)
    save(fig, "scan_grid.png")
    print("  grid: horizontal", len(ys), "vertical", len(vertical), "full", len(full),
          "lengths", sorted({b for _, _, b in vertical}))


# ---------------------------------------------------------------- 6. regions on one scan line
def fig_region_stages(sc):
    """The three stages of the regionizer on five neighbouring vertical scan lines of the toy image.

    Stage 1 uses the toy's 1-D filter. The grouping of stage 2 and the limits of stage 3 are computed
    here for the drawing, with the limits of the release (20, 20, 26); the toy port has no grouping.
    """
    cam = sc.cam
    Y, H, S = sc.yhs
    mid = int(np.argmin([abs(x - 300) for x, _, _ in sc.vert]))
    lines = sc.vert[mid - 2:mid + 3]
    lo, hi = 150, 272                       # image rows of the window; drawn with the image bottom on the left

    def rep(x, a, b):
        """Representative pixel rows of a region (the toy's rule) -> (Y, H, S, rgb)."""
        if b - a > 4:
            sl = slice(a + 1, b - 1)
            return Y[sl, x].mean(), H[sl, x].mean(), S[sl, x].mean(), sc.img[sl, x].mean(0)
        k = a + int(np.argmax(Y[a:b, x]))
        return Y[k, x], H[k, x], S[k, x], sc.img[k, x]

    regs = []                               # (line, row0, row1, class, Y, H, S, rgb)
    for k, (x, y0, rr) in enumerate(lines):
        for a, b, c in rr:
            regs.append((k, y0 + a, y0 + b, c) + rep(x, y0 + a, y0 + b))
    parent = list(range(len(regs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = []
    for i, p_ in enumerate(regs):
        for j in range(i + 1, len(regs)):
            q = regs[j]
            touch = (p_[0] == q[0] and p_[2] == q[1]) or (abs(p_[0] - q[0]) == 1 and p_[1] < q[2] and q[1] < p_[2])
            similar = abs(p_[4] - q[4]) < 20 and abs(p_[5] - q[5]) < 20 and abs(p_[6] - q[6]) < 26
            if touch and similar and p_[3] != 2 and q[3] != 2:
                parent[find(i)] = find(j)
                links.append((i, j))
    roots = sorted({find(i) for i in range(len(regs))}, key=lambda r_: -sum(q[2] - q[1] for n, q in enumerate(regs)
                                                                            if find(n) == r_))
    gid = {r_: n for n, r_ in enumerate(roots)}
    size = {r_: sum(q[2] - q[1] for n, q in enumerate(regs) if find(n) == r_) for r_ in roots}

    fig = plt.figure(figsize=(12.5, 8.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.75], hspace=0.16)

    # ---- stage 1, the whole scan line: image strip and the three channels, with the edges
    x, y0, rr = lines[2]
    a_, b_ = 240, 277
    yend = y0 + rr[-1][1]
    nf = yend - y0
    sub = outer[0].subgridspec(2, 1, height_ratios=[0.36, 1.3], hspace=0.08)
    ax0, ax1 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    strip = sc.img[y0:yend, x - 12:x + 13].transpose(1, 0, 2)[:, ::-1]     # bottom of the image on the left
    ax0.imshow(strip, aspect="auto", extent=(0, nf, 0, 25))
    ax0.axhline(12.5, color=CREAM, lw=1)
    ax0.add_patch(Rectangle((yend - b_, 0.6), b_ - a_, 23.8, fc="none", ec=CREAM, lw=2.2, zorder=5))
    bare(ax0)
    ax0.set_title("one vertical scan line, from the bottom of the image (left) to the field boundary (right)",
                  fontsize=10)
    tf = np.arange(nf) + 0.5
    ax1.axvspan(yend - b_, yend - a_, color=SKY, alpha=0.3, lw=0)
    for chan, col, lw_, name, ty in ((Y, INK, 1.6, "luminance Y", 62), (S, MID, 1.2, "saturation S", 146),
                                     (H, GREY, 1.2, "hue H", 190)):
        ax1.plot(tf, chan[y0:yend, x][::-1], color=col, lw=lw_)
        ax1.text(3, ty, name, color=col, fontsize=9, ha="left", va="center")
    for a, b, c in rr[:-1]:
        ax1.axvline(nf - b, color=NAVY, lw=0.8, alpha=0.7)
    ax1.text(yend - a_ + 3, 250, "drawn larger below", color=INK, fontsize=8.5, ha="left", va="top")
    ax1.set_xlim(0, nf)
    ax1.set_ylim(0, 260)
    ax1.set_xticks([])
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # ---- stage 1, the part in the frame: how the release's far filter (3 x 3) is applied, on real pixels
    # (ScanLineRegionizer::scanVertical, the part after "switch to 3x3 filter")
    r_hi, r_lo = b_ + 1, a_                           # image rows; cell k shows row r_hi - k
    n = r_hi - r_lo + 1
    Yf = Y.astype(float)
    rows = np.arange(r_lo - 2, r_hi + 3)
    gh = {r: Yf[r, x - 1] + 2 * Yf[r, x] + Yf[r, x + 1] for r in rows}             # across: weights 1, 2, 1
    grad = {r: (gh[r + 1] - gh[r - 1]) / 4 for r in rows[1:-1]}                     # along: weights 1, 0, -1
    full = np.asarray(sc.grid[2])
    grid = [int(r) for r in full if r_lo + 1 < r < r_hi - 1]                              # grid points, from the bottom up
    gval = {r: (gh[r + 1] + 2 * gh[r] + gh[r - 1]) / 16 for r in grid}              # along: weights 1, 2, 1
    sub = outer[1].subgridspec(3, 1, height_ratios=[1.25, 0.5, 1.0], hspace=0.42)
    ax0, ax1, ax2 = (fig.add_subplot(sub[i]) for i in range(3))
    kx = lambda r: r_hi - r + 0.5                                                   # cell centre of an image row

    def stamp(a, c, y0_, h, weights, col="white", fs=8.5):
        """Write a 3 x 3 block of weights into the cells around column c; rows of `weights` go top to bottom."""
        for j, row_ in enumerate(weights):
            for dk, wgt in zip((-1, 0, 1), row_):
                a.text(c + dk, y0_ + h * (2.5 - j) / 3, str(wgt).replace("-", "\u2212"), color=col, fontsize=fs,
                       ha="center", va="center", fontweight="bold")

    # step 1: the pixels beside the scan line, and a 3 x 3 block around each grid point
    ax0.imshow(sc.img[r_lo:r_hi + 1, x - 1:x + 2][::-1].transpose(1, 0, 2), aspect="auto", extent=(0, n, 0, 3),
               interpolation="nearest")
    for k in range(n + 1):
        ax0.plot([k, k], [0, 3], color="white", lw=0.4)
    for j in (1, 2):
        ax0.plot([0, n], [j, j], color="white", lw=0.4)
    ax0.add_patch(Rectangle((0, 0), n, 3, fc="none", ec=CREAM, lw=2.2, zorder=4, clip_on=False))
    edges = []
    for i, r in enumerate(grid):
        c = kx(r)
        ax0.add_patch(Rectangle((c - 1.42, 0.06), 2.84, 2.88, fc="none", ec=INK, lw=1.8, zorder=5))
        ax0.plot([c, c], [-0.08, -0.3], color=INK, lw=1.0, clip_on=False)
        ax0.text(c, -0.4, f"{gval[r]:.0f}", ha="center", va="top", fontsize=9.5, color=INK)
        if i == 1:
            stamp(ax0, c, 0, 3, ((1, 2, 1), (2, 4, 2), (1, 2, 1)))
    ax0.text(-0.3, -0.4, "average", ha="right", va="top", fontsize=9, color=INK)
    ax0.set_xlim(0, n)
    ax0.set_ylim(-1.0, 3)
    bare(ax0)
    ax0.set_title("the part in the cream frame.   Step 1: at each grid point, average the 3 \u00d7 3 pixels around it "
                  "(the numbers in one block are the weights)", fontsize=10, loc="left")
    # step 2: compare neighbouring grid points
    for i, r in enumerate(grid[:-1]):
        r2 = grid[i + 1]
        diff = gval[r] - gval[r2]
        hit = abs(diff) >= 13
        c, c2 = kx(r), kx(r2)
        col = NAVY if hit else GREY
        ax1.text(c, 1.0, f"{gval[r]:.0f}", ha="center", va="center", fontsize=9.5, color=INK)
        ax1.annotate("", (c2 - 0.75, 1.0), (c + 0.75, 1.0),
                     arrowprops=dict(arrowstyle="-", color=col, lw=2.2 if hit else 0.9))
        ax1.text((c + c2) / 2, 0.72, f"{int(round(diff)):+d}".replace("-", "\u2212").replace("+0", "0"),
                 ha="center", va="top", fontsize=10 if hit else 8, color=col, fontweight="bold" if hit else "normal")
        if hit:                                       # the largest change since the last grid point
            cand = [y for y in range(r - (1 if i else 0), r2 - 1, -1)]
            e = max(cand, key=lambda y: grad[y]) if diff > 0 else min(cand, key=lambda y: grad[y])
            edges.append((r, r2, e))
    ax1.text(kx(grid[-1]), 1.0, f"{gval[grid[-1]]:.0f}", ha="center", va="center", fontsize=9.5, color=INK)
    ax1.text(-0.3, 1.0, "average", ha="right", va="center", fontsize=9, color=INK)
    ax1.text(-0.3, 0.72, "difference", ha="right", va="top", fontsize=9, color=GREY)
    ax1.set_xlim(0, n)
    ax1.set_ylim(0.0, 1.4)
    bare(ax1)
    ax1.set_title("Step 2: subtract each average from the one before it. A difference of 13 or more (dark blue) means: "
                  "there is an edge between these two", fontsize=10, loc="left", pad=2)
    # step 3: the change from pixel to pixel
    ax2.bar([kx(r) for r in range(r_lo, r_hi + 1)], [grad[r] for r in range(r_lo, r_hi + 1)], width=0.8, color=GREY)
    ax2.axhline(0, color=INK, lw=0.6)
    for r, r2, e in edges:
        ax2.axvspan(kx(r), kx(r2), color=SKY, alpha=0.22, lw=0)
        ax2.bar(kx(e), grad[e], width=0.8, color=NAVY)
        ax0.plot([r_hi - e + 1] * 2, [0, 3], color=NAVY, lw=2.6, zorder=6, path_effects=halo(4.6))
        ax2.axvline(r_hi - e + 1, color=NAVY, lw=2.0)
    for j in range(3):                                # the weights of the change, drawn as a small block
        for dk in range(3):
            ax2.add_patch(Rectangle((2 + dk, 18 + 40 * j), 1, 40, fc=NAVY, ec="white", lw=0.6, zorder=3))
    stamp(ax2, 3.5, 18, 120, ((1, 0, -1), (2, 0, -2), (1, 0, -1)))
    ax2.text(5.4, 78, "weights of the change:\nthe pixels before minus the pixels after", ha="left", va="center",
             fontsize=9, color=INK)
    ax2.set_xlim(0, n)
    ax2.set_ylim(-150, 150)
    ax2.set_xticks([])
    ax2.set_ylabel("change")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("Step 3: between those two grid points, the edge (dark blue line) is put at the pixel where the "
                  "luminance changes most", fontsize=10, pad=4, loc="left")
    save(fig, "region_stage1.png")

    # ---- helpers for the block drawings
    def blocks(a, colour, edge=None, lw=0.8):
        for i, (k, r0, r1, c, yy, hh, ss, rgb) in enumerate(regs):
            u0, u1 = hi - min(r1, hi), hi - max(r0, lo)
            if u1 <= u0:
                continue
            a.add_patch(Rectangle((u0, 4 - k - 0.38), u1 - u0, 0.76, fc=colour(i), ec=edge(i) if edge else INK,
                                  lw=lw if not edge else 2.2, zorder=3))
        a.set_xlim(-1, hi - lo + 1)
        a.set_ylim(-0.75, 4.75)
        bare(a)

    def centre(i):
        k, r0, r1 = regs[i][:3]
        return hi - (max(r0, lo) + min(r1, hi)) / 2, 4 - k

    # ---- stage 2
    fig = plt.figure(figsize=(12.5, 2.6))
    sub = fig.add_gridspec(1, 2, wspace=0.06)
    a = fig.add_subplot(sub[0])
    blocks(a, lambda i: np.clip(regs[i][7], 0, 1))
    a.set_title("five scan lines side by side; each piece gets one colour", fontsize=10)
    a = fig.add_subplot(sub[1])
    groups = [MID, SKY, NAVY, tint(NAVY, 0.6)]
    blocks(a, lambda i: np.clip(regs[i][7], 0, 1),
           edge=lambda i: groups[gid[find(i)] % len(groups)] if size[find(i)] > (regs[i][2] - regs[i][1]) else INK)
    for i, j in links:
        if regs[i][0] != regs[j][0] and min(regs[i][2], regs[j][2], hi) > max(regs[i][1], regs[j][1], lo):
            (ux, uy), (vx, vy) = centre(i), centre(j)
            m = hi - (max(regs[i][1], regs[j][1], lo) + min(regs[i][2], regs[j][2], hi)) / 2
            a.plot([m, m], [uy, vy], color=groups[gid[find(i)] % len(groups)], lw=2.2, zorder=4)
    a.set_title("pieces that touch and look alike become one group", fontsize=10)
    save(fig, "region_stage2.png")

    # ---- stage 3
    fig = plt.figure(figsize=(12.5, 4.6))
    sub = fig.add_gridspec(1, 2, wspace=0.1, width_ratios=[1, 1.45])
    a = fig.add_subplot(sub[0])
    big = [q for n_, q in enumerate(regs) if q[3] == 1 and size[find(n_)] > 150]
    fy = (min(q[4] for q in big), max(q[4] for q in big))
    fs = (min(q[6] for q in big), max(q[6] for q in big))
    a.add_patch(Rectangle((fs[0], fy[0]), fs[1] - fs[0], fy[1] - fy[0], fc=FIELD_GREEN, alpha=0.18, ec=FIELD_GREEN, lw=1.4))
    a.add_patch(Rectangle((0, fy[1]), fs[0], 255 - fy[1], fc="#f1f1f1", ec=GREY, lw=1.0, ls="--"))
    a.text(fs[0] / 2 + 12, 150, "white: brighter and\nless colourful\nthan the field", color=INK, fontsize=9,
           ha="center", va="center")
    a.text((fs[0] + fs[1]) / 2, fy[0] - 14, "field colour\nof this image", color=FIELD_GREEN, fontsize=9, ha="center",
           va="top")
    for q in regs:
        a.scatter(q[6], q[4], s=18 + 4 * min(q[2] - q[1], 60), color=[np.clip(q[7], 0, 1)], ec=INK, lw=0.7, zorder=5)
    a.set_xlim(0, 150)
    a.set_ylim(40, 255)
    a.set_xlabel("saturation S")
    a.set_ylabel("luminance Y")
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.set_title("one dot for each piece", fontsize=10)
    a = fig.add_subplot(sub[1])
    show(a, sc.img * 0.5, cam, "the result: every scan line of the image, green where it is field, white where it is line")
    draw_regions(a, sc, lw=1.5, horizontal=True)
    save(fig, "region_stage3.png")
    print("  stages: groups", {gid[r_]: size[r_] for r_ in roots[:6]}, "field Y", np.round(fy), "S", np.round(fs))


def fig_stage3_steps():
    """The five steps of stage 3 on a made-up scan line: which regions get a class in which step."""
    dark, light = (0.14, 0.45, 0.22), (0.20, 0.54, 0.27)
    pale, shadow, leg = (0.90, 0.90, 0.86), (0.08, 0.27, 0.13), (0.13, 0.13, 0.15)
    # (width in pixels, colour, kind)
    regs = [(150, dark, "big"), (14, pale, "white"), (120, light, "big"), (10, pale, "white"),
            (18, dark, "small"), (8, pale, "white"), (95, dark, "big"), (8, shadow, "gap"),
            (75, light, "big"), (42, leg, "other"), (60, dark, "big")]
    x0 = np.r_[0, np.cumsum([w for w, _, _ in regs])]
    total = x0[-1]
    field, white = CLASS_COL[1], CLASS_COL[2]
    steps = [("after stage 2: regions, no classes yet", set()),
             ("1  large and green: field", {"big"}),
             ("2  measure the field colour", None),
             ("3  small, but the same colour: field", {"small"}),
             ("4  brighter and paler than the field: white", {"white"}),
             ("5  short gap inside the field: closed", {"gap"})]
    fig, a = plt.subplots(figsize=(12.5, 5.4))
    done = set()
    row = len(steps) - 1
    for name, kinds in steps:
        a.text(-12, row, name, ha="right", va="center", fontsize=10, color=INK)
        if kinds is None:                                   # the measuring step: a swatch of the carpet colours
            sw0, sw1 = 250, 400
            grad = np.linspace(0, 1, 60)[None, :, None]
            a.imshow(np.array(dark) * (1 - grad) + np.array(light) * grad, extent=(sw0, sw1, row - 0.3, row + 0.3),
                     aspect="auto", zorder=3)
            a.add_patch(Rectangle((sw0, row - 0.3), sw1 - sw0, 0.6, fc="none", ec=INK, lw=1.0, zorder=4))
            a.text(sw0 - 6, row, "darkest carpet", ha="right", va="center", fontsize=9, color=GREY)
            a.text(sw1 + 6, row, "brightest carpet", ha="left", va="center", fontsize=9, color=GREY)
            for k, (w, c, kind) in enumerate(regs):
                if kind == "big":
                    m = x0[k] + w / 2
                    arrow(a, (m, row + 0.68), (min(max(m, sw0 + 8), sw1 - 8), row + 0.34), color=GREY, lw=1.0, ms=9)
            row -= 1
            continue
        done |= kinds
        for k, (w, c, kind) in enumerate(regs):
            known = kind in done
            fc = c if not known else (white if kind == "white" else field)
            a.add_patch(Rectangle((x0[k], row - 0.3), w, 0.6, fc=fc, ec=INK, lw=0.7, zorder=3,
                                  hatch=None if known or not done else "///", alpha=1.0))
            if kind in kinds:
                a.add_patch(Rectangle((x0[k], row - 0.3), w, 0.6, fc="none", ec=NAVY, lw=2.4, zorder=5))
        row -= 1
    k = [kind for _, _, kind in regs].index("other")
    a.text(x0[k] + regs[k][0] / 2, -0.42, "no class", ha="center", va="top", fontsize=9, color=GREY)
    a.set_xlim(-250, total + 4)
    a.set_ylim(-0.75, len(steps) - 0.45)
    bare(a)
    save(fig, "stage3_steps.png")


# ---------------------------------------------------------------- 7. line spots
def fig_spot_tests():
    """One small drawing for tests 4 and 6 that make a white region a line spot (made-up regions)."""
    FIELD, WHITE, NONE, JUNK = "#4f9d62", "#ffffff", "#3a3f47", "#b9b48a"
    OK, BAD = NAVY, GREY

    def bar(a, y, segs, h=0.5, x=0.0):
        """Draw one scan line as coloured regions; returns the left end of every region and the right end."""
        xs = [x]
        for w_, col in segs:
            a.add_patch(Rectangle((xs[-1], y), w_, h, fc=col, ec=INK, lw=0.8, zorder=3))
            xs.append(xs[-1] + w_)
        return xs

    def mark(a, x, y, ok):
        a.text(x, y, "\u2713" if ok else "\u2717", color=OK if ok else BAD, fontsize=17, fontweight="bold",
               ha="center", va="center")

    def span(a, x0, x1, y, text, col=INK, below=True, fs=9):
        a.annotate("", (x0, y), (x1, y), arrowprops=dict(arrowstyle="<->", color=col, lw=1.2, shrinkA=0, shrinkB=0))
        a.text((x0 + x1) / 2, y - 0.07 if below else y + 0.07, text, color=col, fontsize=fs, ha="center",
               va="top" if below else "bottom")

    def panel(height=1.9):
        fig, a = plt.subplots(figsize=(6.6, height))
        a.set_xlim(-6, 226)
        a.set_ylim(0, 3)
        bare(a)
        return fig, a

    # 4. the expected width
    fig, a = panel()
    xs = bar(a, 1.75, [(78, FIELD), (38, WHITE), (84, FIELD)])            # 2 units for one pixel
    span(a, xs[1], xs[2], 1.55, "1 m away: w = 19 pixels")
    xs = bar(a, 0.55, [(93, FIELD), (8, WHITE), (99, FIELD)])
    span(a, xs[1], xs[2], 0.35, "5 m away: w = 4 pixels")
    save(fig, "spot_test4.png")

    # 6. the width, horizontal scan lines only
    fig, a = panel()
    w_ = 14
    xs = bar(a, 1.75, [(75, FIELD), (30, WHITE), (95, FIELD)])
    span(a, xs[1], xs[1] + w_, 1.55, "w = 14 pixels")
    a.text((xs[1] + xs[2]) / 2, 2.0, "30", ha="center", va="center", fontsize=9.5, color=INK, zorder=4)
    mark(a, 213, 2.0, True)
    xs = bar(a, 0.55, [(60, FIELD), (64, WHITE), (76, FIELD)])
    span(a, xs[1], xs[1] + w_, 0.35, "w = 14 pixels")
    a.text((xs[1] + xs[2]) / 2, 0.8, "64 pixels wide", ha="center", va="center", fontsize=9.5, color=INK, zorder=4)
    mark(a, 213, 0.8, False)
    save(fig, "spot_test6.png")


def fig_green_around(rows=(100, 145, 205)):
    """Test 5 of the line spots on a real camera image: enough green on both sides of a white region.

    The image is a crop of a robot camera frame (figures/real_field.jpg). It has no calibration here, so
    the classes come from a simple colour threshold and w is read off the left field line on the same row.
    """
    import matplotlib.colors as mcolors
    from PIL import Image
    img = np.asarray(Image.open(HERE / "real_field.jpg").convert("RGB")).astype(float) / 255
    hsv = mcolors.rgb_to_hsv(img)
    hue, sat, val = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    white = (val > 0.68) & (sat < 0.28)
    green = (hue > 70) & (hue < 170) & (sat > 0.12) & (val > 0.2) & ~white
    W_ = img.shape[1]
    OK, BAD = NAVY, MID

    def runs(cls):
        out, s0 = [], 0
        for x in range(1, W_ + 1):
            if x == W_ or cls[x] != cls[s0]:
                out.append((s0, x, int(cls[s0])))
                s0 = x
        return out

    def regions(y):
        """Regions of one row: 1 field, 2 white, 0 none. A short run between two regions is the blurred
        border; it is split in the middle, where the release would put the edge."""
        cls = np.where(white[y], 2, np.where(green[y], 1, 0))
        for _ in range(3):
            r = runs(cls)
            for i in range(1, len(r) - 1):
                x0, x1, c = r[i]
                if x1 - x0 <= 6 and c != r[i - 1][2] and c != r[i + 1][2] and (c == 0 or x1 - x0 <= 2):
                    m_ = (x0 + x1) // 2 if r[i - 1][2] != r[i + 1][2] else x1
                    cls[x0:m_], cls[m_:x1] = r[i - 1][2], r[i + 1][2]
        return runs(cls)

    names = {100: ("field line",) * 3, 145: ("field line",) * 3, 205: ("field line", "ball", "field line")}
    fig = plt.figure(figsize=(12.5, 6.0))
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[1, 1.5], wspace=0.06, hspace=3.0, top=0.82, bottom=0.2)
    a0 = fig.add_subplot(gs[:, 0])
    a0.imshow(img)
    bare(a0)
    a0.set_title("a camera image with three horizontal scan lines", fontsize=10)
    for n_, y in enumerate(rows):
        name = "ABC"[n_]
        a0.plot([0, W_ - 1], [y, y], color=CREAM, lw=1.0)
        a0.text(8, y - 4, name, color=CREAM, fontsize=12, fontweight="bold", va="bottom")
        reg = regions(y)
        whites = [i for i, r in enumerate(reg) if r[2] == 2 and 0 < i < len(reg) - 1]
        w_ = reg[whites[0]][1] - reg[whites[0]][0]                   # the left field line is seen almost straight on
        a = fig.add_subplot(gs[n_, 1])
        a.imshow(img[y:y + 1], extent=(0, W_, 0, 1), aspect="auto", interpolation="nearest")     # one row only
        for i in whites:
            x0, x1, _ = reg[i]
            bef, aft = reg[i - 1], reg[i + 1]
            ok_b = bef[2] == 1 and (bef[1] - bef[0] >= 4 * w_ or bef[0] == 0)
            ok_a = aft[2] == 1 and (aft[1] - aft[0] >= 4 * w_ or aft[1] == W_)
            a.add_patch(Rectangle((x0, 0), x1 - x0, 1, fc="none", ec=INK, lw=1.6, zorder=5, clip_on=False))
            for lvl, ok_, (p0, p1) in ((-0.25, ok_b, (max(x0 - 4 * w_, 0), x0)),
                                       (-0.5, ok_a, (x1, min(x1 + 4 * w_, W_)))):
                a.annotate("", (p0, lvl), (p1, lvl), annotation_clip=False,
                           arrowprops=dict(arrowstyle="<->", color=OK if ok_ else BAD, lw=1.8, shrinkA=0, shrinkB=0,
                                           ls="-" if ok_ else (0, (2.5, 1.5))))
            ok = ok_b and ok_a
            if ok and aft[1] == W_ and aft[1] - aft[0] < 4 * w_:      # the border rule decided
                a.text(W_, -0.72, f"only {aft[1] - aft[0]} pixels, but cut off by the image border: accepted",
                       color=OK, fontsize=9, ha="right", va="top", clip_on=False)
            if ok and bef[0] == 0 and bef[1] - bef[0] < 4 * w_:
                a.text(0, -0.72, f"only {bef[1] - bef[0]} pixels, but cut off by the image border: accepted",
                       color=OK, fontsize=9, ha="left", va="top", clip_on=False)
            what = names.get(y, ("",) * 9)[whites.index(i)]
            k_ = whites.index(i)
            mids = [(reg[j][0] + reg[j][1]) / 2 for j in whites]
            ha = "center"
            if k_ + 1 < len(mids) and mids[k_ + 1] - mids[k_] < 90:
                ha = "right"
            elif k_ > 0 and mids[k_] - mids[k_ - 1] < 90:
                ha = "left"
            tx = {"center": (x0 + x1) / 2, "right": x1 + 2, "left": x0 - 2}[ha]
            a.text(tx, 1.12, f"{what}\n{'kept' if ok else 'thrown away'}", color=OK if ok else BAD, fontsize=9,
                   fontweight="bold", ha=ha, va="bottom", clip_on=False, linespacing=1.15)
        for r_, ha_, tx_ in ((reg[0], "left", 0), (reg[-1], "right", W_)):      # the first and the last region
            if r_[2] == 2 and r_[1] - r_[0] > 5:
                a.add_patch(Rectangle((r_[0], 0), r_[1] - r_[0], 1, fc="none", ec=GREY, lw=1.6, ls="--", zorder=5,
                                      clip_on=False))
                a.text(tx_, 1.12, "first region\nnever tested" if tx_ == 0 else "last region\nnever tested", color=GREY,
                       fontsize=9, fontweight="bold", ha=ha_, va="bottom", clip_on=False, linespacing=1.15)
        a.add_patch(Rectangle((0, -1.0), W_, 0.02, fc="none", ec="none", clip_on=False))   # keeps room for the arrows
        a.set_xlim(0, W_)
        a.set_ylim(0, 1)
        bare(a)
        a.set_title(f"scan line {name}: its one row of pixels, drawn taller.  w = {w_} pixels, each arrow is "
                    f"4 w = {4 * w_} pixels",
                    fontsize=10, loc="left", pad=34)
        print(f"  green around, row {y}: w {w_}", [(a_, b_, "NFW"[c]) for a_, b_, c in reg])
    save(fig, "green_around.png")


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
    a.set_title("the line spots: each dot is the middle of one white region", fontsize=10)
    box = dict(boxstyle="round,pad=0.25", fc="#10301c", ec="none", alpha=0.85)

    def nearest(spots, target):
        P = np.array([[u, v] for s in spots for u, v, _ in s if x0 < u < x1 and y0 < v < y1])
        return P[np.argmin(np.linalg.norm(P - target, axis=1))]

    for spots, target, at, col, txt in (
            (sc.sv, (262, 181), (262, 203), "white", "dark blue: from a vertical scan line"),
            (sc.sh, (160, 222), (236, 232), SKY, "light blue: from a horizontal scan line")):
        q = nearest(spots, np.array(target))
        a.annotate(txt, xy=q, xytext=at, ha="center", va="center", fontsize=9, color=col, bbox=box,
                   arrowprops=dict(arrowstyle="-", color=col, lw=1.0, shrinkB=4), zorder=8)
    a = ax[1]
    rows = np.arange(int(cam.horizon_row()) + 12, cam.H)
    exp = []
    for r in rows:
        f = cam.image_to_robot([cam.cx, r + 0.5])[0]
        side = np.array([-f[1], f[0]]) / np.linalg.norm(f) * bh.LINE_W
        exp.append(np.linalg.norm(cam.robot_to_image(f + side)[0] - [cam.cx, r + 0.5]))
    exp = np.array(exp)
    a.fill_betweenx(rows, np.maximum(exp - 20, 0), exp + 20, color=SKY, alpha=0.3, lw=0)
    a.plot(exp, rows, color=MID, lw=2)
    dots = np.array([[w, v] for s in sc.sh for _, v, w in s])
    a.plot(dots[:, 0], dots[:, 1], "o", color=SKY, ms=5, mec=INK, mew=0.6)
    a.set_ylim(cam.H, rows[0])
    a.set_xlim(0, 48)
    a.set_xlabel("width of the white region (pixels)")
    a.set_ylabel("image row")
    a.grid(alpha=0.25)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_title("test 6 for the light blue spots: is the white region about w wide?", fontsize=10)
    note = dict(fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.9, shrinkB=3))
    k = int(np.argmin(np.abs(rows - 430)))
    a.annotate("w: the width a 50 mm line\nshould have in this row", xy=(exp[k], rows[k]), xytext=(1.2, 385),
               ha="left", va="center", **note)
    k = int(np.argmin(np.abs(rows - 330)))
    a.annotate("pale band: allowed,\nat most 20 pixels from w", xy=(exp[k] + 14, rows[k]), xytext=(33, 265),
               ha="left", va="center", **note)
    d = dots[np.argmax(dots[:, 0] - 0.01 * dots[:, 1])]
    a.annotate("one dot: one white region\nof a light blue spot", xy=d, xytext=(26, 105), ha="left", va="center", **note)
    save(fig, "spots.png")


def fig_spot_flow():
    """What happens to one new spot: a flow chart on the left, the same tests as drawings on the right."""
    field, stripe, lone, fresh = "#4f9d62", "#eef0ea", MID, CREAM
    PW, PH = 34.0, 12.0                                  # one drawing
    XD, XA, XRAIL, XP = 25.0, 67.0, 83.5, 88.0           # decisions, actions, the line to the end, drawings
    DW, DH, AW, AH = 46.0, 18.0, 26.0, 7.0
    H = 118.0
    yS, y1, yj, y2, yb, yc, y3, y4, yE = (H - 3, H - 19.5, H - 31.5, H - 44, H - 57, H - 71.5, H - 86,
                                          H - 104, H - 114.5)
    fig, a = plt.subplots(figsize=((XP + PW + 0.6) / 10, H / 10))
    fs = 9.5

    # ---- the shapes of a flow chart
    def words(cx, cy, txt):
        a.text(cx, cy, txt, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.3, zorder=4)

    def badge(x, y, n):
        a.add_patch(Circle((x, y), 1.75, fc=INK, ec="white", lw=1.0, zorder=10))
        a.text(x, y - 0.05, str(n), ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=11)

    def terminator(cx, cy, txt, w=24.0, h=5.0):
        a.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                   fc="white", ec=NAVY, lw=2.0, zorder=3))
        words(cx, cy, txt)

    def process(cx, cy, txt, w=AW, h=AH, n=None):
        a.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec=NAVY, lw=2.0, zorder=3))
        words(cx, cy, txt)
        if n:
            badge(cx - w / 2, cy + h / 2, n)

    def decision(cx, cy, txt, w=DW, h=DH, n=None):
        a.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], closed=True,
                            fc="white", ec=MID, lw=2.0, zorder=3))
        words(cx, cy, txt)
        if n:
            badge(cx - w / 4, cy + h / 4, n)

    def flow(*P, txt=None, at=None, head=True):
        P = np.array(P, float)
        a.plot(P[:, 0], P[:, 1], color=INK, lw=1.5, solid_capstyle="butt", zorder=2)
        if head:
            arrow(a, tuple(P[-2] + 0.6 * (P[-1] - P[-2])), tuple(P[-1]), lw=1.5, ms=13, zorder=2)
        if txt:
            a.text(at[0], at[1], txt, ha="center", va="center", fontsize=fs, color=INK)

    terminator(XD, yS, "    a new spot")
    a.plot(XD - 6.6, yS, "o", color=CREAM, ms=8.5, mec=INK, mew=1.4, zorder=5)
    flow((XD, yS - 2.5), (XD, y1 + DH / 2))

    decision(XD, y1, "at most 150 mm from\na circle candidate?", n=1)
    flow((XD + DW / 2, y1), (XA - AW / 2, y1), txt="yes", at=(XD + DW / 2 + 2.6, y1 + 1.3))
    process(XA, y1, "it joins the circle;\nthe circle is fitted again")
    flow((XA, y1 - AH / 2), (XA, yj), (XD, yj))
    flow((XD, y1 - DH / 2), (XD, y2 + DH / 2), txt="no", at=(XD - 2.0, y1 - DH / 2 - 1.5))

    decision(XD, y2, "at most 50 mm from a line\ncandidate with 2 or more spots,\nand white in between?", n=2)
    flow((XD + DW / 2, y2), (XA - AW / 2, y2), txt="yes", at=(XD + DW / 2 + 2.6, y2 + 1.3))
    process(XA, y2, "it joins the line;\nthe line is fitted again")
    flow((XA, y2 - AH / 2), (XA, yb + 5.5))
    decision(XA, yb, "did it join\na circle in 1?", w=AW, h=11.0)
    flow((XA + AW / 2, yb), (XRAIL, yb), txt="yes", at=(XA + AW / 2 + 1.5, yb + 1.4), head=False)
    flow((XA, yb - 5.5), (XA, yc + 4.75), txt="no", at=(XA - 2.0, yb - 7.4))
    process(XA, yc, "try a new circle through\nthe spots of this line;\nkeep it if its mean error\nis at most 150 mm", h=9.5)
    flow((XA + AW / 2, yc), (XRAIL, yc), head=False)
    flow((XD, y2 - DH / 2), (XD, y3 + DH / 2), txt="no", at=(XD - 2.0, y2 - DH / 2 - 1.5))

    decision(XD, y3, "a single spot on the scan line\nbefore, in the right direction,\nand white in between?", n=3)
    flow((XD + DW / 2, y3), (XA - AW / 2, y3), txt="yes", at=(XD + DW / 2 + 2.6, y3 + 1.3))
    process(XA, y3, "the two spots are\na line candidate now")
    flow((XA + AW / 2, y3), (XRAIL, y3), head=False)
    flow((XD, y3 - DH / 2), (XD, y4 + AH / 2), txt="no", at=(XD - 2.0, y3 - DH / 2 - 1.5))

    process(XD, y4, "it is a new line candidate\nwith one spot", w=34.0, n=4)
    flow((XD, y4 - AH / 2), (XD, yE + 2.5))
    terminator(XD, yE, "the next spot")
    flow((XRAIL, yb), (XRAIL, yE), (XD + 12.0, yE))

    # ---- the drawings
    def panel(cy, n=None):
        x, y = XP, cy - PH / 2
        box = Rectangle((x, y), PW, PH, fc=field, ec=INK, lw=1.2, zorder=1)
        a.add_patch(box)
        if n:
            badge(x, y + PH, n)

        def put(art):
            art.set_clip_path(box)
            return art

        def strip(P, half, **kw):                           # a band of constant width along the points P
            P = np.asarray(P, float) + [x, y]
            d = np.gradient(P, axis=0)
            n_ = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
            put(a.add_patch(Polygon(np.r_[P + half * n_, (P - half * n_)[::-1]], closed=True, lw=0, **kw)))

        def fit(P, **kw):
            P = np.asarray(P, float) + [x, y]
            put(a.plot(P[:, 0], P[:, 1], color=INK, lw=1.1, ls=(0, (4, 2.5)), zorder=5, **kw)[0])

        def spot(q, col, new=False):
            put(a.plot(q[0] + x, q[1] + y, "o", color=col, ms=9.5 if new else 8,
                       mec="white" if col in (NAVY, MID) else INK, mew=1.5 if new else 0.9, zorder=7)[0])

        def label(q, txt, **kw):
            kw = {"ha": "center", "va": "center", "fontsize": 8, "color": "white", **kw}
            a.text(q[0] + x, q[1] + y, txt, zorder=8, **kw)

        def span(p_, q, color="white", lw=1.0, ms=7):       # a small double arrow from p_ to q
            arrow(a, (p_[0] + x, p_[1] + y), (q[0] + x, q[1] + y), color=color, lw=lw, ms=ms, style="<|-|>",
                  zorder=8)

        return strip, fit, spot, label, span

    def arc(c, r, a0, a1, n=60):
        t = np.deg2rad(np.linspace(a0, a1, n))
        return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]

    def on(c, r, deg, off=0.0):
        t = np.deg2rad(deg)
        return np.array([c[0] + (r + off) * np.cos(t), c[1] + (r + off) * np.sin(t)])

    # 1: blue spots of a circle candidate, the new spot inside the band of 150 mm
    c, r = (17.0, -7.0), 15.0
    strip, fit, spot, label, span = panel(y1, 1)
    strip(arc(c, r, 0, 180), 3.0, fc=CREAM, alpha=0.5, zorder=2)
    strip(arc(c, r, 0, 180), 0.5, fc=stripe, zorder=3)
    fit(arc(c, r, 0, 180))
    for deg in (140, 118, 96, 74):
        spot(on(c, r, deg), SKY)
    spot(on(c, r, 44, 1.7), CREAM, new=True)
    span(on(c, r, 107), on(c, r, 107, 3.0), color=INK, lw=1.6, ms=8)
    label((7.6, 10.4), "150 mm")

    # 2: pink spots of a line candidate, the new spot inside the band of 50 mm, white up to it
    p0, p1 = np.array([-3.0, 6.4]), np.array([37.0, 8.8])
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([-d[1], d[0]])
    at = lambda t, off=0.0: p0 + t * (p1 - p0) + off * nrm          # noqa: E731
    strip, fit, spot, label, span = panel(y2, 2)
    strip([p0, p1], 3.0, fc=CREAM, alpha=0.5, zorder=2)    # drawn larger than in 1, so the band is easy to see
    strip([p0, p1], 1.5, fc=stripe, zorder=3)
    fit([p0, p1])
    for t in (0.33, 0.45, 0.57):
        spot(at(t), NAVY)
    spot(at(0.80, 0.7), CREAM, new=True)
    span(at(0.585, -4.0), at(0.79, -4.0))
    label(at(0.69, -5.3), "white?")
    span(at(0.17, 0.0), at(0.17, -3.0), color=INK, lw=1.6, ms=8)
    label(at(0.255, -1.6), "50 mm", ha="left", color=INK)

    # the new circle through the spots of the line
    c2, r2 = (17.0, -22.5), 30.0
    strip, fit, spot, label, span = panel(yc)
    strip(arc(c2, r2, 50, 130), 1.0, fc=stripe, zorder=3)
    fit(arc(c2, r2, 50, 130))
    for deg in (107, 98, 89):
        spot(on(c2, r2, deg), NAVY)
    spot(on(c2, r2, 76, 0.4), NAVY)

    # 3: one single spot on the scan line before
    q0, q1 = np.array([14.6, -1.0]), np.array([19.4, 13.0])
    up = lambda yy: q0 + (yy - q0[1]) / (q1[1] - q0[1]) * (q1 - q0)   # noqa: E731
    strip, fit, spot, label, span = panel(y3, 3)
    strip([q0, q1], 1.0, fc=stripe, zorder=3)
    for yy, txt in ((3.0, "scan line before"), (9.0, "this scan line")):
        a.plot([XP, XP + PW], [y3 - PH / 2 + yy, y3 - PH / 2 + yy], color=SKY, lw=1.0, zorder=4)
        label((PW - 0.8, yy + 1.0), txt, ha="right", color=tint(SKY, 0.6))
    spot(up(3.0), lone)
    spot(up(9.0), CREAM, new=True)
    span(up(3.0) + [-3.2, 0.3], up(9.0) + [-3.2, -0.3])
    label((up(3.0) + up(9.0)) / 2 + [-6.4, 0], "white?")

    # 4: alone
    strip, fit, spot, label, span = panel(y4, 4)
    strip([(-2, 9.0), (36, 3.5)], 1.0, fc=stripe, zorder=3)
    spot((17.0, 6.25), fresh, new=True)

    a.set_xlim(0, XP + PW + 0.6)
    a.set_ylim(0, H)
    a.set_aspect("equal")
    bare(a)
    save(fig, "spot_flow.png")


def fig_spot_start():
    """How the two lists fill up: the first four scan lines of one image."""
    field, stripe, lone, fresh = "#4f9d62", "#eef0ea", MID, CREAM
    S, GAP = 30.0, 4.0                                   # one drawing, the space between two
    c, r = np.array([40.0, 8.0]), 26.0                   # the white line is a piece of this circle
    rows = [4.0, 11.0, 17.0, 22.0]                       # the scan lines, from the bottom of the image
    P = np.array([(c[0] - np.sqrt(r ** 2 - (y - c[1]) ** 2), y) for y in rows])
    t = np.deg2rad(np.linspace(128, 200, 60))
    ring = np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]
    heads = ["scan line 1", "scan line 2", "scan line 3", "scan line 4"]
    says = ["box 4: a new candidate", "question 3: a pair", "question 2: a line, a circle", "question 1: yes"]
    fig, a = plt.subplots(figsize=((4 * S + 3 * GAP + 1.2) / 10, (S + 12.5) / 10))

    def band(Q, half, box, **kw):
        d = np.gradient(Q, axis=0)
        n_ = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
        a.add_patch(Polygon(np.r_[Q + half * n_, (Q - half * n_)[::-1]], closed=True, lw=0, **kw)).set_clip_path(box)

    for k in range(4):
        x0 = 0.6 + k * (S + GAP)
        o = np.array([x0, 0.6])
        box = Rectangle(o, S, S, fc=field, ec=INK, lw=1.2, zorder=1)
        a.add_patch(box)
        if k == 3:                                        # the allowed distance around the circle candidate
            band(ring + o, 2.6, box, fc=CREAM, alpha=0.5, zorder=2)
        band(ring + o, 0.9, box, fc=stripe, zorder=3)
        for i, y in enumerate(rows):                      # the scan lines: done, this one, not yet
            if i > k:
                kw = dict(color="white", lw=0.8, alpha=0.35, ls=(0, (2, 3)))
            else:
                kw = dict(color=SKY, lw=1.9 if i == k else 1.0)
            a.plot([x0, x0 + S], [y + 0.6, y + 0.6], zorder=4, **kw)
            a.text(x0 + S - 0.8, y + 1.7, str(i + 1), ha="right", va="center", fontsize=8,
                   color=tint(SKY, 0.6) if i <= k else "#cfe6d4", zorder=8)

        def dashed(Q, col):
            ln, = a.plot(Q[:, 0] + o[0], Q[:, 1] + o[1], color=col, lw=1.6, ls=(0, (4, 2.5)), zorder=5)
            ln.set_clip_path(box)

        if k in (1, 2):                                   # the line candidate, fitted to its spots
            m, b = np.polyfit(P[:k + 1, 1], P[:k + 1, 0], 1)
            yy = np.array([-2.0, S + 2.0])
            dashed(np.c_[m * yy + b, yy], NAVY)
        if k >= 2:                                        # the circle candidate
            dashed(ring, MID if k == 2 else INK)
        for i in range(k):
            col = lone if k == 1 else (NAVY if k == 2 else SKY)
            a.plot(*(P[i] + o), "o", color=col, ms=8.5, mec="white" if col in (NAVY, MID) else INK, mew=0.9,
                   zorder=7)
        a.plot(*(P[k] + o), "o", color=fresh if k == 0 else CREAM, ms=10, mec=INK, mew=1.5, zorder=7)

        a.text(x0, S + 9.4, heads[k], ha="left", va="center", fontsize=10.5, color=INK, fontweight="bold")
        a.text(x0, S + 4.6, says[k], ha="left", va="center", fontsize=9.2, color=INK, linespacing=1.3)
        if k < 3:
            arrow(a, (x0 + S + 0.7, 0.6 + S / 2), (x0 + S + GAP - 0.7, 0.6 + S / 2), lw=1.5, ms=12)

    a.set_xlim(0, 4 * S + 3 * GAP + 1.2)
    a.set_ylim(0, S + 12.5)
    a.set_aspect("equal")
    bare(a)
    save(fig, "spot_start.png")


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


def fig_line_ways():
    """Three ways to store one line that lies almost across in front of the robot."""
    phi, c = np.deg2rad(4), 2600.0
    n = np.array([np.cos(phi), np.sin(phi)])
    d = np.array([-n[1], n[0]])
    foot = c * n
    slope, cut = -n[0] / n[1], c / n[1]                   # y = slope * x + cut
    q = foot + 520 * n - 1150 * d                         # a spot behind the line
    pic = lambda v: np.array([-v[1], v[0]])               # noqa: E731
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.9))
    below = ["distance: more steps", f"a = −{-slope:.0f}, b = {cut / 1000:.0f} m", "distance: n · p − c"]

    def txt(a, v, s_, **kw):
        kw = {"ha": "center", "va": "center", "fontsize": 10.5, "color": "white", **kw}
        a.text(*pic(v), s_, zorder=12, **kw)

    for k, (a, title) in enumerate(zip(ax, ("two points", "y = ax + b", "n and c"))):
        ground_axes(a, (-2050, 2050), (-380, 3560))
        a.set_title(title, fontsize=11, fontweight="bold")
        top(a, np.array([foot - 4000 * d, foot + 4000 * d]), color="white", lw=5.5, solid_capstyle="butt", zorder=3)
        a.text(0.5, -0.035, below[k], transform=a.transAxes, ha="center", va="top", fontsize=10.5, color=INK,
               linespacing=1.35)
        if k != 1:                                        # a spot and its distance from the line
            top(a, np.array([q, q - 520 * n]), color=SKY, lw=3.0, solid_capstyle="butt", zorder=6)
            top(a, q, "o", color=CREAM, ms=10, mec=INK, mew=1.5, zorder=8)

    a = ax[0]
    for t, name in ((1300.0, "A"), (-350.0, "B")):
        top(a, foot + t * d, "o", color="white", ms=9, mec=INK, mew=1.3, zorder=7)
        txt(a, foot + t * d - 300 * n, name, fontsize=13, fontweight="bold")

    a = ax[1]
    top(a, np.array([[0, -4000], [0, 4000]]), color="white", lw=1.1, ls=(0, (4, 3)), zorder=4)
    arrow(a, tuple(pic(np.zeros(2))), tuple(pic(np.array([1250.0, 0]))), color="white", lw=1.6, ms=12, zorder=8)
    arrow(a, tuple(pic(np.zeros(2))), tuple(pic(np.array([0, 1250.0]))), color="white", lw=1.6, ms=12, zorder=8)
    txt(a, [1250, -170], "x")
    txt(a, [170, 1250], "y")
    arrow(a, tuple(pic(foot + 500 * d - 330 * n)), tuple(pic(foot + 1900 * d - 330 * n)), color=SKY, lw=2.0, ms=14,
          zorder=8)
    txt(a, foot + 550 * d - 900 * n, "b: 37 m to the left", color=SKY)

    a = ax[2]
    top(a, np.array([[0, 0], foot]), color="white", lw=1.2, ls=(0, (4, 3)), zorder=5)
    top(a, np.array([foot - 110 * n, foot - 110 * n + 110 * d, foot + 110 * d]), color="white", lw=1.0, zorder=6)
    arrow(a, tuple(pic(np.zeros(2))), tuple(pic(560 * n)), color=SKY, lw=3.0, ms=17, zorder=10)
    txt(a, 330 * n - 230 * d, "n", color=SKY, fontsize=13, fontweight="bold")
    arrow(a, tuple(pic(230 * d)), tuple(pic(foot + 230 * d - 60 * n)), color="white", lw=1.2, ms=10, style="<|-|>",
          zorder=6)
    txt(a, 1400 * n + 1000 * d, "c = 2600 mm")
    print("  line ways: a", round(slope, 2), "b", round(cut))
    fig.subplots_adjust(wspace=0.05)
    save(fig, "line_ways.png")


def fig_line_store():
    """The distance of a spot from a line that is stored as a normal n and a distance c."""
    phi, c = np.deg2rad(24), 2100.0
    n = np.array([np.cos(phi), np.sin(phi)])
    d = np.array([-n[1], n[0]])                           # along the line
    foot = c * n
    q = (c + 420.0) * n - 1050.0 * d                      # a spot beside the line
    on_axis = (q @ n) * n
    pic = lambda v: np.array([-v[1], v[0]])               # noqa: E731  forward is up, left is left
    fig, a = plt.subplots(figsize=(5.6, 5.4))

    def txt(v, s_, **kw):
        kw = {"ha": "center", "va": "center", "fontsize": 10.5, "color": "white", **kw}
        a.text(*pic(v), s_, zorder=12, **kw)

    def corner(at, u, v, size=110.0):                     # the mark of a right angle
        top(a, np.array([at + size * u, at + size * (u + v), at + size * v]), "-", color="white", lw=1.0, zorder=6)

    ground_axes(a, (-2050, 2050), (-380, 3560))
    top(a, np.array([foot - 4000 * d, foot + 4000 * d]), color="white", lw=5.5, solid_capstyle="butt", zorder=3)
    top(a, np.array([[0, 0], 3300 * n]), color="white", lw=1.2, ls=(0, (4, 3)), zorder=5)
    corner(foot, -n, d)
    arrow(a, tuple(pic(0 * n)), tuple(pic(560 * n)), color=SKY, lw=3.0, ms=17, zorder=10)
    txt(300 * n - 210 * d, "n", color=SKY, fontsize=13, fontweight="bold")

    top(a, np.array([q, on_axis]), color=SKY, lw=1.2, ls=(0, (4, 3)), zorder=5)
    corner(on_axis, -n, -d)
    top(a, np.array([q, q - 420 * n]), "-", color=SKY, lw=3.0, solid_capstyle="butt", zorder=6)
    top(a, q, "o", color=CREAM, ms=10, mec=INK, mew=1.5, zorder=8)
    txt(q + 230 * n - 120 * d, "p", color=SKY, fontsize=13, fontweight="bold")
    arrow(a, tuple(pic(210 * d)), tuple(pic(on_axis + 210 * d)), color=SKY, lw=1.2, ms=10, style="<|-|>", zorder=6)
    txt(1350 * n + 800 * d, "n · p = 2520", color=SKY)
    arrow(a, tuple(pic(-400 * d)), tuple(pic(foot - 400 * d - 60 * n)), color="white", lw=1.2, ms=10, style="<|-|>",
          zorder=6)
    txt(1050 * n - 830 * d, "c = 2100")
    txt(q - 150 * n - 760 * d, "n · p − c\n= 420 mm", color=SKY)
    top(a, foot - 1650 * d, "o", color="white", ms=7, mec=INK, mew=1.0, zorder=7)
    txt(foot - 1650 * d - 330 * n, "on the line:\nn · p = c", fontsize=9.5)
    save(fig, "line_store.png")


def fig_width_ruler():
    """The idea of M: it says how wide the cloud of spots is along any direction."""
    rng = np.random.default_rng(3)
    pic = lambda v: np.array([-v[1], v[0]])               # noqa: E731
    k, ang = 9, np.deg2rad(55)
    e = np.array([np.cos(ang), np.sin(ang)])              # along the cloud
    w = np.array([-e[1], e[0]])                           # across it
    t = np.linspace(-560, 560, k) + rng.normal(0, 35, k)
    t, sc = t - t.mean(), rng.normal(0, 70, k)
    sc -= sc.mean() + (sc @ t) / (t @ t) * t
    m = np.array([2300.0, 0.0])
    P = m + np.outer(t, e) + np.outer(sc, w)
    M = (P - m).T @ (P - m) / 1e6                         # in square metres
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.6))
    cases = [("along", e, ""), ("in between", (e + 0.9 * w) / np.linalg.norm(e + 0.9 * w), ""),
             ("across", w, "smallest: n")]
    for a, (title, u, note) in zip(ax, cases):
        a.set_facecolor(PAPER)
        a.set_xlim(-1150, 1150)
        a.set_ylim(1180, 3420)
        a.set_aspect("equal")
        bare(a)
        a.set_title(title, fontsize=10.5)
        v = np.array([-u[1], u[0]])                       # the ruler lies in direction u, shifted along v
        if v @ [1.0, 0.3] > 0:
            v = -v
        off = np.abs((P - m) @ v).max() + 330.0
        base = m + off * v
        along = (P - m) @ u
        top(a, np.array([base + (along.min() - 260) * u, base + (along.max() + 260) * u]), color=INK, lw=1.4,
            zorder=4)
        for q, s_ in zip(P, along):                       # each spot drops onto the ruler
            top(a, np.array([q, base + s_ * u]), color=GREY, lw=0.9, ls=(0, (3, 3)), zorder=3)
            top(a, np.array([base + s_ * u - 45 * v, base + s_ * u + 45 * v]), color=INK, lw=1.3, zorder=5)
        top(a, np.array([base + along.min() * u - 70 * v, base + along.max() * u - 70 * v]), color=MID, lw=4.5,
            solid_capstyle="butt", zorder=6)
        arrow(a, tuple(pic(m)), tuple(pic(m + 330 * u)), color=MID, lw=2.4, ms=14, zorder=9)
        top(a, np.array([m - 3000 * e, m + 3000 * e]), color=SKY, lw=7.0, alpha=0.75, solid_capstyle="butt",
            zorder=2)                                     # the line that the fit gives
        a.text(*pic(m + 1020 * e + 150 * w), "the line", ha="center", va="center", fontsize=10, color=INK,
               rotation=np.rad2deg(np.arctan2(pic(e)[1], pic(e)[0])) % 180 - 180, zorder=12)
        if u is w:                                        # n stands at a right angle to the line
            top(a, np.array([m + 90 * e, m + 90 * (e + u), m + 90 * u]), color=MID, lw=1.1, zorder=9)
        top(a, P, "o", color=CREAM, ms=7, mec=INK, mew=0.9, zorder=8)
        top(a, m, "P", color=INK, ms=10, mec=PAPER, mew=1.0, zorder=10)
        a.text(*pic(m + [150, -235]), "mean $\\bar p$", ha="center", va="center", fontsize=10, color=INK, zorder=12)
        val = float(u @ M @ u)
        a.text(0.5, 0.045, f"{val:.2f}" + (f"  ({note})" if note else ""), transform=a.transAxes, ha="center",
               va="center", fontsize=11, color=MID, fontweight="bold")
        print("  width along", title, round(val, 3), "u", u.round(3).tolist(), "M", M.round(3).tolist())
    fig.subplots_adjust(wspace=0.05)
    save(fig, "width_ruler.png")


def fig_ruler_steps():
    """The mark of a spot on the ruler, built from single steps in x and in y.

    Drawn in the look of 3Blue1Brown's "Dot products and duality": black ground, blue grid, the unit step in x
    green, the unit step in y red, the direction u yellow, and a number line with ticks.
    """
    BG, GRID, AXIS, WHITE = "#000000", "#29abca", "#d8dde6", "#ffffff"
    cx, cy, cu = "#83c167", "#fc6255", "#ffff00"          # green, red and yellow of the videos
    u = np.array([0.6, 0.8])                              # the direction of the ruler, length 1
    v = np.array([u[1], -u[0]])
    pic = lambda q: np.array([-q[1], q[0]])               # noqa: E731  x (forward) is up, y (left) is left
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.7))
    fig.patch.set_facecolor(BG)

    def vec(a, p0, p1, col, lw=3.0, ms=17, z=7):
        arrow(a, tuple(pic(np.asarray(p0, float))), tuple(pic(np.asarray(p1, float))), color=col, lw=lw, ms=ms, zorder=z)

    def base(a, lo, hi, far, ticks, fs=10):
        a.set_facecolor(BG)
        a.set_xlim(-hi, -lo)
        a.set_ylim(lo, hi)
        a.set_aspect("equal")
        bare(a)
        for g in np.arange(np.ceil(lo * 2) / 2, hi + 0.01, 0.5):      # the grid: steps of 1, faint lines at halves
            whole = abs(g - round(g)) < 1e-9
            kw = dict(color=GRID, lw=1.1 if whole else 0.5, alpha=0.75 if whole else 0.35, zorder=1)
            a.plot([-hi, -lo], [g, g], **kw)
            a.plot([-g, -g], [lo, hi], **kw)
        a.plot([-hi, -lo], [0, 0], color=AXIS, lw=1.4, zorder=2)
        a.plot([0, 0], [lo, hi], color=AXIS, lw=1.4, zorder=2)
        a.text(0.035 * (hi - lo), hi - 0.05 * (hi - lo), "x", ha="left", va="center", fontsize=fs + 1, color=AXIS,
               style="italic")
        a.text(-hi + 0.05 * (hi - lo), 0.025 * (hi - lo), "y", ha="center", va="bottom", fontsize=fs + 1, color=AXIS,
               style="italic")
        top(a, np.array([lo * 0.8 * u, far * u]), color=WHITE, lw=2.0, zorder=4)                 # the number line
        size = 0.024 * (hi - lo)
        for t in ticks:
            top(a, np.array([t * u - size * v, t * u + size * v]), color=WHITE, lw=1.6, zorder=5)
            a.text(*pic(t * u - 3.3 * size * v), f"{t:g}", ha="center", va="center", fontsize=fs, color=WHITE)

    def drop(a, q, col):                                  # a point drops straight onto the number line
        top(a, np.array([q, (q @ u) * u]), color=col, lw=1.3, ls=(0, (3, 3)), zorder=3)

    def bar(a, t0, t1, col, off):
        top(a, np.array([t0 * u + off * v, t1 * u + off * v]), color=col, lw=5.5, solid_capstyle="butt", zorder=6)

    # 1 and 2: where does one step land?
    for a, step, col, name, val in ((ax[0], np.array([1.0, 0]), cx, "x", u[0]), (ax[1], np.array([0, 1.0]), cy, "y", u[1])):
        base(a, -0.62, 1.5, 1.42, (0, 1))
        a.set_title(f"1 step in {name}: {val:g}", fontsize=11, color=WHITE)
        vec(a, (0, 0), u, cu)
        a.text(*pic(u + 0.14 * u - 0.13 * v), r"$\hat{u}$", ha="center", va="center", fontsize=15, color=cu)
        vec(a, (0, 0), step, col)
        drop(a, step, col)
        bar(a, 0, val, col, 0.055)
        a.text(*pic(val / 2 * u + 0.19 * v), f"{val:g}", ha="center", va="center", fontsize=13, color=col,
               fontweight="bold")
        foot = step * (u @ step)                          # the same length: u dropped onto the axis of the step
        top(a, np.array([u, foot]), color=cu, lw=1.3, ls=(0, (3, 3)), zorder=3)
        side = np.array([0.0, -1.0]) if name == "x" else np.array([-1.0, 0.0])
        top(a, np.array([0.07 * side, foot + 0.07 * side]), color=cu, lw=3.2, alpha=0.8, solid_capstyle="butt", zorder=5)
        a.text(*pic(foot / 2 + 0.22 * side), f"{val:g}", ha="center", va="center", fontsize=12, color=cu)
        top(a, np.zeros(2), "o", color=WHITE, ms=5, zorder=9)

    # 3: three steps in x and two in y
    a = ax[2]
    base(a, -0.75, 4.45, 4.35, (0, 1, 2, 3, 4), fs=9.5)
    a.set_title("3 in x, 2 in y: 3.4", fontsize=11, color=WHITE)
    walk = [np.array(q, float) for q in ((0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2))]
    for p0, p1 in zip(walk[:-1], walk[1:]):
        col = cx if p1[0] != p0[0] else cy
        vec(a, p0, p1, col, lw=2.6, ms=14)
        drop(a, p1, col)
        bar(a, p0 @ u + 0.03, p1 @ u - 0.03, col, 0.15)
    top(a, walk[-1], "o", color=cu, ms=9, mec=BG, mew=1.0, zorder=10)
    a.text(*pic(walk[-1] + [0.32, 0.25]), "spot", ha="center", va="center", fontsize=10.5, color=cu)
    top(a, np.zeros(2), "o", color=WHITE, ms=5, zorder=9)
    a.text(*pic([-0.42, 1.05]), "mean", ha="center", va="center", fontsize=10.5, color=WHITE)
    a.text(*pic(3.4 * u - 1.22 * v), "3.4", ha="center", va="center", fontsize=12, color=cu, fontweight="bold")
    top(a, np.array([3.4 * u - 0.98 * v, 3.4 * u + 0.27 * v]), color=cu, lw=1.8, zorder=8)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "ruler_steps.png", face=BG)


def fig_scatter_matrix():
    """What the three sums in the scatter matrix M say about a cloud of spots."""
    rng = np.random.default_rng(11)
    pic = lambda v: np.array([-v[1], v[0]])               # noqa: E731  x (forward) is up, y (left) is left
    cx, cy, cxy = NAVY, MID, INK                   # the colours of the three sums
    centre = np.array([2350.0, 0.0])
    fig, ax = plt.subplots(1, 3, figsize=(10.6, 4.9))

    def cloud(angle, k=8, sigma=110.0):
        u = np.array([np.cos(angle), np.sin(angle)])
        t = np.linspace(-640, 640, k) + rng.normal(0, 40, k)
        t, e = t - t.mean(), rng.normal(0, sigma, k)
        e -= e.mean() + (e @ t) / (t @ t) * t             # the scatter across does not lean to one side
        return centre + np.outer(t, u) + np.outer(e, [-u[1], u[0]])

    def matrix(a, e11, e12, e22):                         # M, written into the lower part of the panel
        yy, xx = (1010.0, 620.0), (-330.0, 520.0)
        for sgn, x0 in ((1, xx[0] - 400), (-1, xx[1] + 400)):
            a.plot([x0 + sgn * 70, x0, x0, x0 + sgn * 70], [yy[0] + 190, yy[0] + 190, yy[1] - 190, yy[1] - 190],
                   color=INK, lw=1.5, zorder=6)
        a.text(xx[0] - 480, sum(yy) / 2, "M =", ha="right", va="center", fontsize=11, color=INK)
        for (x, y), e, col in (((xx[0], yy[0]), e11, cx), ((xx[1], yy[0]), e12, cxy), ((xx[0], yy[1]), e12, cxy),
                               ((xx[1], yy[1]), e22, cy)):
            a.text(x, y, e, ha="center", va="center", fontsize=11, color=col,
                   fontweight="bold" if col != cxy else "normal")

    def frame(a, title):
        a.set_facecolor(PAPER)
        a.set_xlim(-1150, 1150)
        a.set_ylim(380, 3180)
        a.set_aspect("equal")
        bare(a)
        a.set_title(title, fontsize=10.5)
        o = np.array([2800.0, -1000.0])                   # the axes of the robot
        arrow(a, tuple(pic(o)), tuple(pic(o + [270, 0])), color=cx, lw=1.5, ms=10, zorder=9)
        arrow(a, tuple(pic(o)), tuple(pic(o + [0, 270])), color=cy, lw=1.5, ms=10, zorder=9)
        a.text(*pic(o + [130, -90]), "x", ha="center", va="center", fontsize=10, color=cx)
        a.text(*pic(o + [-90, 130]), "y", ha="center", va="center", fontsize=10, color=cy)

    def spots(a, P):
        top(a, P, "o", color=CREAM, ms=7, mec=INK, mew=0.9, zorder=8)
        top(a, P.mean(0), "P", color=INK, ms=10, mec=PAPER, mew=1.0, zorder=9)
        a.text(*pic(P.mean(0) + {0: [-60, -330], 90: [-190, -250], 45: [200, -230]}[angle]), "mean", ha="center",
               va="center", fontsize=9.5, color=INK, zorder=12)

    # three clouds and their M, in square metres
    for a, title, angle in zip(ax, ("long in x", "long in y", "slanted"), (0, 90, 45)):
        frame(a, title)
        P = cloud(np.deg2rad(angle))
        D = (P - P.mean(0)) / 1000.0
        M = D.T @ D
        spots(a, P)
        matrix(a, f"{M[0, 0]:.2f}", f"{round(M[0, 1], 2) + 0.0:.2f}".replace("-", "−"), f"{M[1, 1]:.2f}")
        print("  scatter matrix,", title, M.round(3).tolist())
    fig.subplots_adjust(wspace=0.05)
    save(fig, "scatter_matrix.png")


def fig_line_fit():
    """The same spots fitted with distances at a right angle and with y = ax + b."""
    bad = MID
    rng = np.random.default_rng(21)
    pic = lambda v: np.array([-v[1], v[0]])               # noqa: E731
    k, ang = 8, np.deg2rad(84)                            # a line that lies almost across in front of the robot
    e0 = np.array([np.cos(ang), np.sin(ang)])
    t = np.linspace(-680, 680, k) + rng.normal(0, 40, k)
    P = np.array([2000.0, 0.0]) + np.outer(t, e0) + np.outer(rng.normal(0, 170.0, k), [-e0[1], e0[0]])
    m = P.mean(0)
    w, V = np.linalg.eigh((P - m).T @ (P - m))
    e, n = V[:, 1], V[:, 0]                               # the long direction and n
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.5))
    for a, title in zip(ax, ("at a right angle", "y = ax + b")):
        a.set_facecolor(PAPER)
        a.set_xlim(-1100, 1100)
        a.set_ylim(1050, 2950)
        a.set_aspect("equal")
        bare(a)
        a.set_title(title, fontsize=10.5)
        top(a, P, "o", color=CREAM, ms=7.5, mec=INK, mew=0.9, zorder=8)
        o = np.array([1180.0, -820.0])                    # the axes of the robot
        for step, name in (([330, 0], "x"), ([0, 330], "y")):
            arrow(a, tuple(pic(o)), tuple(pic(o + step)), color=INK, lw=1.4, ms=11, zorder=9)
            a.text(*pic(o + 1.25 * np.array(step)), name, ha="center", va="center", fontsize=10, color=INK)
    a = ax[0]
    top(a, np.array([m - 1500 * e, m + 1500 * e]), color=NAVY, lw=1.8, ls=(0, (5, 3)), zorder=4)
    for q in P:
        top(a, np.array([q, q - ((q - m) @ n) * n]), color=NAVY, lw=2.0, zorder=6)
    a = ax[1]
    X, Y = P[:, 0], P[:, 1]
    sl = ((X - X.mean()) @ (Y - Y.mean())) / ((X - X.mean()) @ (X - X.mean()))
    b = Y.mean() - sl * X.mean()
    xs = np.array([500.0, 3500.0])
    top(a, np.c_[xs, sl * xs + b], color=bad, lw=1.8, ls=(0, (5, 3)), zorder=4)
    for q in P:
        top(a, np.array([q, [q[0], sl * q[0] + b]]), color=bad, lw=2.0, zorder=6)
    print("  usual fit: slope", round(float(sl), 2))
    fig.subplots_adjust(wspace=0.05)
    save(fig, "line_fit.png")


def fig_circle_fit():
    """The circle fit: the bisectors of the chords, the best centre for scattered spots, and the radius."""
    rng = np.random.default_rng(4)
    pic = lambda v: np.array([-v[1], v[0]])               # noqa: E731
    c0, r0 = np.array([2500.0, 0.0]), 780.0
    on = lambda deg: c0 + r0 * np.c_[np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))]   # noqa: E731
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.6))

    def fit(P):                                           # the closed formula of the page
        u = P - P.mean(0)
        M = u.T @ u
        m = 0.5 * np.linalg.solve(M, (u * (u ** 2).sum(1, keepdims=True)).sum(0))
        return P.mean(0) + m, np.sqrt(m @ m + np.trace(M) / len(P))

    def frame(a, title):
        a.set_facecolor(PAPER)
        a.set_xlim(-1150, 1150)
        a.set_ylim(1330, 3570)
        a.set_aspect("equal")
        bare(a)
        a.set_title(title, fontsize=10.5)

    def ring(a, c, r, **kw):
        a.add_patch(Circle(pic(c), r, fill=False, color=INK, lw=1.5, ls=(0, (5, 3)), zorder=4, **kw))

    def spots(a, P):
        top(a, P, "o", color=CREAM, ms=7.5, mec=INK, mew=0.9, zorder=8)

    def centre(a, c):
        top(a, c, "P", color=INK, ms=10, mec=PAPER, mew=1.0, zorder=10)

    def bisector(a, p, q, reach):                         # the chord from p to q and the line at a right angle to it
        mid, d = (p + q) / 2, (q - p) / np.linalg.norm(q - p)
        nrm = np.array([-d[1], d[0]])
        if nrm @ (c0 - mid) < 0:
            nrm = -nrm
        top(a, np.array([p, q]), color=GREY, lw=1.3, zorder=5)
        top(a, np.array([mid - 130 * nrm, mid + reach * nrm]), color=MID, lw=1.5, zorder=6)
        top(a, np.array([mid + 70 * d, mid + 70 * (d + nrm), mid + 70 * nrm]), color=MID, lw=1.0, zorder=6)

    # 1: exact points
    a = ax[0]
    frame(a, "exact points")
    P = on([118, 158, 202, 244])
    ring(a, c0, r0, alpha=0.55)
    for p_, q in zip(P[:-1], P[1:]):
        bisector(a, p_, q, 1.25 * r0)
    spots(a, P)
    centre(a, c0)
    a.text(*pic(c0 + [150, -330]), "centre", ha="center", va="center", fontsize=10, color=INK)
    a.text(*pic((P[0] + P[1]) / 2 + [-170, 120]), "chord", ha="center", va="center", fontsize=10, color=INK)

    # 2 and 3: scattered spots and the fit
    deg = np.linspace(105, 255, 9)
    P = on(deg) + (rng.normal(0, 42, len(deg))[:, None] * (on(deg) - c0) / r0)
    c, r = fit(P)
    a = ax[1]
    frame(a, "real spots")
    for i in range(0, len(P) - 2, 2):
        bisector(a, P[i], P[i + 2], 1.45 * r0)
    spots(a, P)
    centre(a, c)
    a.text(*pic(c + [330, 0]), "best centre", ha="center", va="center", fontsize=10, color=INK)
    a = ax[2]
    frame(a, "the radius")
    ring(a, c, r)
    for q in P:
        top(a, np.array([c, q]), color=GREY, lw=1.0, zorder=5)
    top(a, np.array([c, c + [r, 0]]), color=MID, lw=2.4, solid_capstyle="butt", zorder=6)
    spots(a, P)
    centre(a, c)
    a.text(*pic(c + [r / 2, -110]), "r", ha="center", va="center", fontsize=13, color=MID, fontweight="bold")
    print("  circle fit: centre", (c - c0).round(), "radius", round(float(r)), "true", r0)
    fig.subplots_adjust(wspace=0.05)
    save(fig, "circle_fit.png")


# ---------------------------------------------------------------- 9. the circle is checked in the image
def fig_circle_steps():
    """The circle fit step by step, for four spots with whole numbers (the example of the page)."""
    pic = lambda q: np.array([-q[1], q[0]])               # noqa: E731  x is up, y is to the left
    U = np.array([[-2.0, 3], [-2, -3], [2, 5], [2, -5]])  # the arrows from the mean to the spots
    sq = (U ** 2).sum(1)                                  # 13, 13, 29, 29
    b = (U * sq[:, None]).sum(0)                          # (64, 0)
    M = U.T @ U                                           # diag(16, 68)
    m = 0.5 * np.linalg.solve(M, b)                       # (2, 0)
    r = np.sqrt(m @ m + np.trace(M) / len(U))             # 5
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 6.9))

    def base(a, title):
        a.set_facecolor(PAPER)
        a.set_xlim(-7.4, 7.4)
        a.set_ylim(-4.3, 4.7)
        a.set_aspect("equal")
        bare(a)
        a.set_title(title, fontsize=11, loc="left")
        for g in range(-7, 8):
            a.plot([-g, -g], [-4.3, 4.7], color="#e9ebef", lw=0.7, zorder=1)
        for g in range(-4, 5):
            a.plot([-7.4, 7.4], [g, g], color="#e9ebef", lw=0.7, zorder=1)
        a.plot([-7.4, 7.4], [0, 0], color=GREY, lw=0.9, zorder=2)
        a.plot([0, 0], [-4.3, 4.7], color=GREY, lw=0.9, zorder=2)
        a.text(0.25, 4.35, "x", ha="left", va="center", fontsize=10, color=GREY)
        a.text(-7.0, 0.22, "y", ha="center", va="bottom", fontsize=10, color=GREY)

    def spots(a):
        top(a, U, "o", color=CREAM, ms=9, mec=INK, mew=1.0, zorder=9)

    def mean(a, label=True):
        top(a, np.zeros(2), "P", color=INK, ms=9, mec=PAPER, mew=1.0, zorder=10)
        if label:
            a.text(*pic([-0.75, 0.0]), "mean", ha="center", va="center", fontsize=10, color=INK,
                   bbox=dict(fc=PAPER, ec="none", pad=1.2), zorder=7)

    def arrows(a, scale=None, lw=2.0):
        for i, u in enumerate(U):
            k = 1.0 if scale is None else scale[i]
            arrow(a, (0, 0), tuple(pic(k * u * (1 - 0.06 / k))), color=NAVY if sq[i] > 20 else MID, lw=lw, ms=13, zorder=6)

    side = lambda u: np.array([0.62 * np.sign(u[0]), 0.95 * np.sign(u[1])])   # noqa: E731  next to a spot, outside

    # 1: the arrows
    a = ax[0, 0]
    base(a, "1  arrows from the mean")
    arrows(a)
    spots(a)
    mean(a)
    for u in U:
        a.text(*pic(u + side(u) * [1.0, 1.45]), f"({u[0]:g}, {u[1]:g})".replace("-", "−"), ha="center", va="center",
               fontsize=10, color=INK)

    # 2: their squared lengths
    a = ax[0, 1]
    base(a, "2  squared lengths")
    arrows(a)
    spots(a)
    mean(a, False)
    for i, u in enumerate(U):
        a.text(*pic(u + side(u) * [1.0, 1.0]), f"{sq[i]:g}", ha="center", va="center", fontsize=13, fontweight="bold",
               color=NAVY if sq[i] > 20 else MID)
    arrow(a, (-6.6, -2), (-6.6, 2), color=INK, lw=1.4, ms=11, zorder=6)
    a.text(-6.35, 0.0, "+16", ha="left", va="center", fontsize=11, color=INK, fontweight="bold",
           bbox=dict(fc=PAPER, ec="none", pad=1.5))

    # 3: every arrow times its squared length, and the sum
    a = ax[1, 0]
    base(a, "3  weighted sum")
    arrows(a, scale=sq / sq.max(), lw=2.0)
    for i, u in enumerate(U):
        k = sq[i] / sq.max()
        a.text(*pic(k * u + side(u) * [0.9, 0.95]), f"× {sq[i]:g}", ha="center", va="center", fontsize=10.5,
               color=NAVY if sq[i] > 20 else MID)
    arrow(a, (0, 0), tuple(pic(b / sq.max())), color=INK, lw=4.0, ms=20, zorder=8)
    a.text(*pic(b / sq.max() + [0.1, -0.5]), "sum (64, 0)", ha="left", va="center", fontsize=10.5, color=INK,
           fontweight="bold", bbox=dict(fc=PAPER, ec="none", pad=1.5))
    mean(a, False)

    # 4: the centre
    a = ax[1, 1]
    base(a, "4  centre")
    a.add_patch(Circle(pic(m), r, fill=False, color=INK, lw=1.4, ls=(0, (5, 3)), zorder=4))
    spots(a)
    arrow(a, (0, 0), tuple(pic(m * 0.9)), color=NAVY, lw=3.0, ms=16, zorder=8)
    top(a, m, "P", color=INK, ms=10, mec=PAPER, mew=1.0, zorder=10)
    mean(a)
    a.text(*pic(m + [0.5, 0.0]), "centre", ha="center", va="center", fontsize=10, color=INK,
           bbox=dict(fc=PAPER, ec="none", pad=1.5))
    a.text(*pic(m / 2 + [0.0, -0.5]), "m = (2, 0)", ha="left", va="center", fontsize=10.5, color=NAVY, fontweight="bold",
           bbox=dict(fc=PAPER, ec="none", pad=1.5))
    top(a, np.array([m, U[2]]), color=MID, lw=1.6, zorder=5)
    a.text(*pic((m + U[2]) / 2 + [0.45, 0.0]), "r = 5", ha="center", va="center", fontsize=10.5, color=MID,
           fontweight="bold", bbox=dict(fc=PAPER, ec="none", pad=1.5))
    fig.subplots_adjust(wspace=0.05, hspace=0.14)
    save(fig, "circle_steps.png")
    print("  circle steps: squared lengths", sq, "sum", b, "M", M.tolist(), "m", m, "r", r)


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
            a.plot(p[0], p[1], "o", color=CREAM if w else NAVY, ms=7, mec=INK if w else "white", mew=0.8)
        ratio = np.mean([w for _, _, w in pts])
        a.text(12, 462, f"{sum(w for _, _, w in pts)} of {len(pts)} points are white  ({ratio:.0%})",
               color="white", fontsize=10, va="bottom")
    fig.subplots_adjust(wspace=0.04)
    save(fig, "circle_check.png")


# Two frames of a robot camera (544 x 448) with the camera pose that was logged with them. figures/real_circle.jpg
# and figures/real_line.jpg are crops of these frames; the number after the pose is the first row of the crop.
# The pose is the camera in the robot frame (x forward, y left, z up, metres). The focal length is not in the log:
# 215 pixels is the value for which the centre circle of the first frame is round on the ground.
REAL_F, REAL_CX, REAL_CY = 215.0, 272.0, 224.0
REAL_POSE = {
    "circle": (np.array([[0.826934, -0.033486, 0.561301, 0.122996], [0.037916, 0.999274, 0.003756, -0.001573],
                         [-0.561019, 0.018176, 0.827603, 0.819888]]), 117),
    "line": (np.array([[0.79781, 0.067765, 0.599089, 0.125126], [-0.055726, 0.997698, -0.038642, -0.007356],
                       [-0.600329, -0.002556, 0.799749, 0.814303]]), 84),
}


def real_ground(key, uv):
    """Pixels of a crop -> points on the ground (metres, robot frame)."""
    T, row0 = REAL_POSE[key]
    uv = np.atleast_2d(np.asarray(uv, float))
    d = np.stack([np.full(len(uv), REAL_F), REAL_CX - uv[:, 0], REAL_CY - (uv[:, 1] + row0)], -1) @ T[:, :3].T
    return (T[:, 3] - (T[2, 3] / d[:, 2])[:, None] * d)[:, :2]


def real_image(key, P):
    """Points on the ground -> pixels of a crop."""
    T, row0 = REAL_POSE[key]
    P = np.atleast_2d(np.asarray(P, float))
    q = (np.c_[P, np.zeros(len(P))] - T[:, 3]) @ T[:, :3]
    return np.c_[REAL_CX - REAL_F * q[:, 1] / q[:, 0], REAL_CY - REAL_F * q[:, 2] / q[:, 0] - row0]


def real_white(img):
    mx, mn = img.max(-1), img.min(-1)
    return (mx > 0.78) & (mx - mn < 0.18)


CASE = lambda c="white", w=2.2: [pe.withStroke(linewidth=w, foreground=c)]   # noqa: E731


def photo_badge(a, xy, n, r=7.0):
    a.add_patch(Circle(xy, r, fc=INK, ec="white", lw=1.0, zorder=11))
    a.text(*xy, str(n), ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=12)


def fig_field_lines():
    """Step 9 on real camera images: the three kinds of lines that FieldLinesProvider removes.

    The marks are drawn for this figure, they are not the output of the release. The circle is fitted to the
    white pixels of the centre circle on the ground; the pieces 1 and 2 are chords of it.
    """
    from PIL import Image
    img = np.asarray(Image.open(HERE / "real_circle.jpg").convert("RGB")).astype(float) / 255
    ball = np.asarray(Image.open(HERE / "real_field.jpg").convert("RGB").crop((180, 170, 350, 300)))
    H_, W_ = img.shape[:2]
    ys, xs = np.nonzero(real_white(img))
    on_half = (ys >= 19) & (ys <= 31)                                   # the rows of the halfway line
    on_ball = (xs >= 170) & (xs <= 198) & (ys < 33)
    m = ~on_half & ~on_ball & (xs >= 30) & (xs <= 312) & (ys >= 3) & (ys <= 56)
    P = real_ground("circle", np.c_[xs[m], ys[m]])
    sol = np.linalg.lstsq(np.c_[2 * P, np.ones(len(P))], (P ** 2).sum(1), rcond=None)[0]
    c = sol[:2]
    R = np.sqrt(sol[2] + c @ c)
    k, d = np.polyfit(xs[on_half & ~on_ball], ys[on_half & ~on_ball], 1)
    on = lambda deg, r=R: c + r * np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])   # noqa: E731

    fig, ax = plt.subplots(1, 2, figsize=(11.0, 2.35), gridspec_kw={"width_ratios": [W_ / H_, 170 / 130]})
    a = ax[0]
    a.imshow(img, extent=(0, W_, H_, 0))
    a.plot([0, W_], [d, k * W_ + d], color=NAVY, lw=1.5, zorder=5)
    for d0, d1 in ((150, 184), (188, 222), (226, 260)):                  # 1: pieces of the circle
        q = real_image("circle", [on(d0), on(d1)])
        a.plot(q[:, 0], q[:, 1], color=CREAM, lw=1.7, solid_capstyle="round", zorder=6, path_effects=CASE(INK, 3.5))
    photo_badge(a, real_image("circle", [on(205, R * 0.62)])[0], 1, r=6.0)
    q = real_image("circle", [on(-52), on(-14)])                         # 2: passes the centre at one radius
    a.plot(q[:, 0], q[:, 1], color=CREAM, lw=1.7, solid_capstyle="round", zorder=6, path_effects=CASE(INK, 3.5))
    photo_badge(a, q[np.argmax(q[:, 0])] + [15, 1], 2, r=6.0)
    a.set_xlim(0, W_)
    a.set_ylim(H_, 0)
    bare(a)

    a = ax[1]
    a.imshow(ball)
    r_ball = 30.0
    a.plot([103, 108], [40, 74], color=CREAM, lw=2.6, solid_capstyle="round", zorder=6, path_effects=CASE(INK, 4.6))
    photo_badge(a, (126, 50), 3, r=7.5)
    x_bar = 28
    a.plot([x_bar, x_bar], [32, 32 + 2.5 * r_ball], color="white", lw=1.6, zorder=6, path_effects=CASE(INK, 3.2))
    for y in (32, 32 + 2.5 * r_ball):
        a.plot([x_bar - 5, x_bar + 5], [y, y], color="white", lw=1.6, zorder=6, path_effects=CASE(INK, 3.2))
    a.text(x_bar - 9, 32 + 1.25 * r_ball, "limit", rotation=90, ha="right", va="center", fontsize=9.5, color="white",
           path_effects=CASE(INK, 2.6))
    a.set_xlim(0, 170)
    a.set_ylim(130, 0)
    bare(a)
    fig.subplots_adjust(wspace=0.03)
    save(fig, "field_lines.png")
    print("  field lines: circle centre", c.round(2), "radius", round(float(R), 2), "m")


def fig_line_cov_point():
    """Step 9 on a real camera image: the point of a line at which its covariance is computed."""
    from PIL import Image
    img = np.asarray(Image.open(HERE / "real_line.jpg").convert("RGB")).astype(float) / 255
    H_, W_ = img.shape[:2]
    ys, xs = np.nonzero(real_white(img))
    m = (xs >= 225) & (ys >= 52) & (ys <= 70)                            # the line that runs across
    k, d = np.polyfit(xs[m], ys[m], 1)
    u0 = xs[m].min()
    first, last = real_ground("line", [[u0, k * u0 + d], [W_ - 1, k * (W_ - 1) + d]])
    dirn = (last - first) / np.linalg.norm(last - first)
    near = first + np.clip(-first @ dirn, 0, np.linalg.norm(last - first)) * dirn
    mid = (first + last) / 2
    used = 0.4 * mid + 0.6 * near                                        # centerWeighting = 0.4

    # the same image from above: every ground point takes the colour of its pixel
    x_max, y_lim, res = 4.0, (-3.4, 1.7), 0.01
    X, Y = np.meshgrid(np.arange(x_max, 0, -res), np.arange(y_lim[1], y_lim[0], -res), indexing="ij")
    uv = np.round(real_image("line", np.c_[X.ravel(), Y.ravel()])).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W_) & (uv[:, 1] >= 0) & (uv[:, 1] < H_)
    bird = np.ones((X.size, 3))
    bird[ok] = img[uv[ok, 1], uv[ok, 0]]
    bird = bird.reshape(X.shape + (3,))

    fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.9),
                           gridspec_kw={"width_ratios": [W_ / H_, (y_lim[1] - y_lim[0]) / (x_max + 0.25)]})
    pts = (("nearest", near, False), ("centre", mid, False), ("used", used, True))
    a = ax[0]
    a.imshow(img, extent=(0, W_, H_, 0))
    q = real_image("line", [first, last])
    a.plot(q[:, 0], q[:, 1], color=NAVY, lw=2.0, zorder=5, path_effects=CASE("white", 3.4))
    for name, g, strong in pts:
        u, v = real_image("line", [g])[0]
        a.plot(u, v, "o", color=SKY if strong else CREAM, ms=11 if strong else 7.5, mec=INK, mew=1.3, zorder=8)
        a.text(u, v + (-24 if strong else 21), name, ha="center", va="center", fontsize=10.5 if strong else 9.5,
               color="white", fontweight="bold" if strong else "normal", path_effects=CASE(INK, 2.8), zorder=9)
    a.set_xlim(0, W_)
    a.set_ylim(H_, 0)
    a.set_title("image", fontsize=10.5)
    bare(a)

    a = ax[1]
    pic = lambda g: np.array([-g[1], g[0]])                              # noqa: E731  forward is up, left is left
    a.imshow(bird, extent=(-y_lim[1], -y_lim[0], 0, x_max), zorder=1)
    a.plot(*np.array([pic(first), pic(last)]).T, color=NAVY, lw=2.0, zorder=5, path_effects=CASE("white", 3.4))
    a.plot(*np.array([[0, 0], pic(near)]).T, color=INK, lw=1.1, ls=(0, (3, 3)), zorder=4)
    a.add_patch(Circle((0, 0), 0.09, color=INK, zorder=9))               # the robot
    a.add_patch(Polygon([[0, 0.21], [-0.07, 0.06], [0.07, 0.06]], color=INK, zorder=9))
    label = {"nearest": r"nearest $\times$ 0.6", "centre": r"centre $\times$ 0.4", "used": "used"}
    for name, g, strong in pts:
        a.plot(*pic(g), "o", color=SKY if strong else CREAM, ms=11 if strong else 7.5, mec=INK, mew=1.3, zorder=8)
        dx, dy, ha = {"nearest": (-0.12, -0.3, "right"), "centre": (0.0, -0.33, "left"), "used": (0.0, 0.36, "center")}[name]
        a.text(pic(g)[0] + dx, pic(g)[1] + dy, label[name], ha=ha, va="center",
               fontsize=10.5 if strong else 9.5, color="white", fontweight="bold" if strong else "normal",
               path_effects=CASE(INK, 2.8), zorder=9)
    a.set_xlim(-y_lim[1], -y_lim[0])
    a.set_ylim(-0.25, x_max)
    a.set_aspect("equal")
    a.set_title("from above", fontsize=10.5)
    bare(a)
    fig.subplots_adjust(wspace=0.04)
    save(fig, "line_cov_point.png")
    print("  covariance point: nearest", near.round(2), "centre", mid.round(2), "used", used.round(2))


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
        a.add_patch(Rectangle((uv[0] - w / 2, uv[1] - h / 2), w, h, fill=False, ec=CREAM, lw=2))
        a.plot(*uv, "+", color=CREAM, ms=9, mew=2)
        a.text(uv[0] - w / 2 + 4, uv[1] - h / 2 - 3, str(i + 1), color=CREAM, fontsize=11, fontweight="bold",
               ha="left", va="bottom")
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
            s.set_color(NAVY)
            s.set_linewidth(2.5)
        b.set_title(f"{i + 1}:  {typ}   {dist / 1000:.1f} m   {w} × {h} px", fontsize=9)
    save(fig, "patches.png")


# ---------------------------------------------------------------- 11. measurement covariance
def fig_cov_angles():
    """The two entries of the covariance as two small angles. Angles drawn 3 times larger."""
    from matplotlib.patches import Arc
    cam = bh.Camera(tilt=0.40)
    k = 3.0
    s1, s2 = 0.02 * k, 0.06 * k
    x0, h, d = cam.t[0], cam.t[2], 3000.0
    al = np.arctan(h / d)
    along = h / np.tan(al - s1) - d
    across = d * np.tan(s2)
    fig, ax = plt.subplots(3, 1, figsize=(9.5, 11.1), sharex=True,
                           gridspec_kw={"height_ratios": [1.73, 1.52, 2.75]})
    # side view
    a = ax[0]
    a.add_patch(Rectangle((-700, -330), 5600, 330, color=GRASS))
    a.plot([x0 - 40, x0 - 40], [0, 560], color=INK, lw=5, solid_capstyle="round")
    a.plot([x0 - 40, x0 - 20], [560, h - 60], color=INK, lw=7, solid_capstyle="round")
    a.add_patch(Circle((x0 - 20, h), 100, color=INK))
    a.plot([x0, x0 + 4300], [h, h], color=GREY, lw=1, ls="--")
    a.text(x0 + 4300, h + 50, "horizon", color=GREY, ha="right", fontsize=9)
    a.plot([x0, x0 + d], [h, 0], color=MID, lw=2.2, zorder=4)
    a.plot([x0, x0 + d + along], [h, 0], color=NAVY, lw=2.2, zorder=4)
    a.add_patch(Arc((x0, h), 1500, 1500, theta1=-np.degrees(al), theta2=0, color=INK, lw=1.2))
    a.text(x0 + 830, h - 120, r"$\alpha$", fontsize=13, color=INK, ha="center", va="center")
    a.add_patch(Arc((x0, h), 3400, 3400, theta1=-np.degrees(al), theta2=-np.degrees(al - s1), color=NAVY, lw=2.4,
                    zorder=6))
    a.text(x0 + 1800, h - 470, r"$\sigma_1$", fontsize=13, color=NAVY, ha="left", va="center")
    a.plot(x0 + d, 0, "o", color=CREAM, ms=10, mec=INK, mew=1.0, zorder=7, clip_on=False)
    a.plot(x0 + d + along, 0, "o", color=NAVY, ms=10, mec="white", mew=1.4, zorder=7, clip_on=False)
    a.annotate("", (x0 - 330, 0), (x0 - 330, h), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
    a.text(x0 - 400, h / 2, "$h$", color=INK, ha="right", va="center", fontsize=13)
    a.annotate("", (x0, -110), (x0 + d, -110), arrowprops=dict(arrowstyle="<->", color="white", lw=1.2))
    a.text(x0 + d / 2, -140, "$d$", color="white", ha="center", va="top", fontsize=13)
    a.plot([x0 + d, x0 + d + along], [0, 0], color=NAVY, lw=6, solid_capstyle="butt", zorder=5)
    a.text(x0 + d + along + 130, 300, r"$\dfrac{h}{\tan(\alpha - \sigma_1)} - d$", color=INK, ha="left",
           va="center", fontsize=11)
    a.set_ylim(-330, 1400)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from the side: the camera looks a little too high", fontsize=10)
    # top view, forward to the right
    a = ax[1]
    a.set_facecolor(GRASS)
    a.add_patch(Circle((x0, 0), 120, color=NAVY, ec="white", lw=0.8, zorder=9))
    a.add_patch(Polygon([[x0 + 280, 0], [x0 + 80, -95], [x0 + 80, 95]], color=NAVY, ec="white", lw=0.8, zorder=9))
    a.plot([x0, x0 + d], [0, 0], color=CREAM, lw=2.2, zorder=4)
    a.plot([x0, x0 + d], [0, across], color=SKY, lw=2.2, zorder=4)
    a.add_patch(Arc((x0, 0), 2400, 2400, theta1=0, theta2=np.degrees(s2), color=SKY, lw=2.4, zorder=6))
    a.text(x0 + 1290, 110, r"$\sigma_2$", fontsize=13, color="white", ha="left", va="center")
    a.add_patch(Ellipse((x0 + d, 0), 2 * along, 2 * across, fc="white", ec="white", lw=1.4, alpha=0.22, zorder=3))
    a.add_patch(Ellipse((x0 + d, 0), 2 * along, 2 * across, fill=False, ec="white", lw=1.6, zorder=5))
    a.plot([x0 + d, x0 + d + along], [0, 0], color=NAVY, lw=6, solid_capstyle="butt", zorder=5)
    a.plot([x0 + d, x0 + d], [0, across], color=SKY, lw=6, solid_capstyle="butt", zorder=5)
    a.plot(x0 + d, 0, "o", color=CREAM, ms=10, mec=INK, mew=1.0, zorder=7)
    a.plot(x0 + d + along, 0, "o", color=NAVY, ms=10, mec="white", mew=1.4, zorder=7)
    a.plot(x0 + d, across, "o", color=SKY, ms=10, mec=INK, mew=1.0, zorder=7)
    a.text(x0 + d - 70, across / 2, r"$d\,\tan\sigma_2$", color="white", ha="right", va="center", fontsize=11)
    a.set_xlim(-700, 4900)
    a.set_ylim(-760, 760)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from above: the camera looks a little to the side", fontsize=10)
    # top view of a point that is not straight ahead: Q turns the ellipse
    a = ax[2]
    a.set_facecolor(GRASS)
    a.add_patch(Circle((x0, 0), 120, color=NAVY, ec="white", lw=0.8, zorder=9))
    a.add_patch(Polygon([[x0 + 280, 0], [x0 + 80, -95], [x0 + 80, 95]], color=NAVY, ec="white", lw=0.8, zorder=9))
    phi = np.deg2rad(24)
    u, n = np.array([np.cos(phi), np.sin(phi)]), np.array([-np.sin(phi), np.cos(phi)])
    o = np.array([x0, 0.0])
    P = o + d * u
    a.plot([x0, x0 + d], [0, 0], color="white", lw=1, ls="--", alpha=0.7, zorder=3)
    a.add_patch(Ellipse((x0 + d, 0), 2 * along, 2 * across, fill=False, ec="white", lw=1.3, ls="--", alpha=0.8,
                        zorder=4))
    a.plot([x0 + d, x0 + d + along], [0, 0], color=NAVY, lw=3, alpha=0.55, solid_capstyle="butt", zorder=4)
    a.plot([x0 + d, x0 + d], [0, across], color=SKY, lw=3, alpha=0.55, solid_capstyle="butt", zorder=4)
    a.plot([P[0], P[0]], [0, P[1]], color="white", lw=1.2, ls=":", zorder=4)
    a.add_patch(Arc(o, 1500, 1500, theta1=0, theta2=np.degrees(phi), color="white", lw=1.4, zorder=5))
    a.text(x0 + 820, 150, r"$\varphi$", color="white", fontsize=13, ha="left", va="center")
    a.text(x0 + 1500, -40, "$x$", color="white", fontsize=13, ha="center", va="top")
    a.text(P[0] - 40, 300, "$y$", color="white", fontsize=13, ha="right", va="center")
    a.text(x0 + 0.5 * d * u[0] - 40, 0.5 * d * u[1] + 60, "$d$", color="white", fontsize=13, ha="right", va="bottom")
    a.plot([x0, P[0]], [0, P[1]], color=CREAM, lw=2.2, zorder=4)
    a.add_patch(Ellipse(P, 2 * along, 2 * across, angle=np.degrees(phi), fc="white", ec="white", alpha=0.22, zorder=3))
    a.add_patch(Ellipse(P, 2 * along, 2 * across, angle=np.degrees(phi), fill=False, ec="white", lw=1.6, zorder=5))
    e1, e2 = P + along * u, P + across * n
    a.plot([P[0], e1[0]], [P[1], e1[1]], color=NAVY, lw=6, solid_capstyle="butt", zorder=5)
    a.plot([P[0], e2[0]], [P[1], e2[1]], color=SKY, lw=6, solid_capstyle="butt", zorder=5)
    a.plot(*P, "o", color=CREAM, ms=10, mec=INK, mew=1.0, zorder=7)
    a.plot(*e1, "o", color=NAVY, ms=10, mec="white", mew=1.4, zorder=7)
    a.plot(*e2, "o", color=SKY, ms=10, mec=INK, mew=1.0, zorder=7)
    rr = d + along + 190
    t0, t1 = np.deg2rad(2), phi - np.deg2rad(2)
    arrow(a, o + rr * np.array([np.cos(t0), np.sin(t0)]), o + rr * np.array([np.cos(t1), np.sin(t1)]), color="white",
          lw=2, ms=16, connectionstyle="arc3,rad=0.11", zorder=8)
    a.text(*(o + (rr + 190) * np.array([np.cos(phi / 2), np.sin(phi / 2)])), "$Q$", color="white", fontsize=14,
           ha="center", va="center")
    a.text(x0 + d, -across - 60, r"$\Sigma_{\mathrm{local}}$", color="white", fontsize=12, ha="center", va="top")
    a.text(*(P - (along + 120) * u + 330 * n), r"$\Sigma$", color="white", fontsize=13, ha="center", va="center")
    a.set_ylim(-800, 1950)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from above: a point that is not straight ahead", fontsize=10)
    fig.subplots_adjust(hspace=0.12)
    save(fig, "cov_angles.png")
    print(f"  cov_angles: alpha {np.degrees(al):.1f} deg, along {along:.0f} mm, across {across:.0f} mm (angles x{k:g})")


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
                a.add_patch(Ellipse((-p[1], p[0]), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]), angle=angle, fc=CREAM,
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
    ax[0].add_patch(Rectangle((uv[0] - area / 2, uv[1] - area / 2), area, area, fill=False, ec=SKY, lw=2))
    a = ax[1]
    m = 60
    a.imshow(sc.img * 0.7)
    low = [v for v in sc.vert if abs(v[0] - uv[0]) < m]
    for x, y0, regs in low:
        for r0, r1, c in regs:
            a.plot([x, x], [y0 + r0, y0 + r1], color=CLASS_COL[c], lw=3 if c != 1 else 1, solid_capstyle="butt")
    a.add_patch(Rectangle((uv[0] - ew / 2, uv[1] - eh / 2), ew, eh, fill=False, ec=CREAM, lw=2))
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
        s.set_color(SKY)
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
        a.add_patch(Rectangle((f_uv[0] - rw / 2, h_uv[1] + rw * 0.8), rw, rw * 0.55, fc=MID, ec="none"))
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
    a.add_patch(Rectangle(box_ball[:2], *box_ball[2:], fill=False, ec=CREAM, lw=2))
    a.add_patch(Rectangle(box_robot[:2], *box_robot[2:], fill=False, ec=SKY, lw=2))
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
    for s, col, lw in ((8, "white", 0.5), (16, SKY, 0.9), (32, NAVY, 1.4)):
        for g in np.arange(0, cam.W + 1, s):
            a.plot([g, g], [0, cam.H], color=col, lw=lw, alpha=0.8)
            a.plot([0, cam.W], [g, g], color=col, lw=lw, alpha=0.8)
    s = 16
    k, j = int(bc[0] // s), int(bc[1] // s)
    a.add_patch(Rectangle((k * s, j * s), s, s, fc=SKY, alpha=0.7, ec="none", zorder=4))
    a.add_patch(Rectangle((k * s, j * s), s, s, fill=False, ec=INK, lw=1.6, zorder=4))
    a.plot(k * s, j * s, "o", color=CREAM, ms=7, mec=INK, zorder=6)
    arrow(a, (k * s, j * s), tuple(bc), color=INK, lw=2, zorder=5)
    a.add_patch(Rectangle(box_ball[:2], *box_ball[2:], fill=False, ec=CREAM, lw=2.5))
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
    a.plot([-300, 3100], [rb, rb], color=MID, lw=1.2, ls="--")
    dirv = np.array([d, rb]) - c
    a.plot([c[0], c[0] + dirv[0] * 1.0], [c[1], c[1] + dirv[1] * 1.0], color=MID, lw=2)
    t = -c[1] / dirv[1]
    a.plot([c[0] + dirv[0], c[0] + dirv[0] * t], [rb, 0], color=GREY, lw=1.4, ls=":")
    a.plot(c[0] + dirv[0] * t, 0, "x", color=NAVY, ms=9, mew=2.2, zorder=6, clip_on=False)
    a.plot(d, rb, "o", color=CREAM, ms=6, mec=INK, zorder=7)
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
    a.plot([c[0], dr - 130], [c[1], 0], color=MID, lw=2)
    a.plot(dr - 130, 0, "o", color=CREAM, ms=7, mec=INK, zorder=6, clip_on=False)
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
    fig_camera_chain()
    fig_focal()
    fig_ray(A)
    fig_boundary(A)
    fig_boundary_real()
    fig_boundary_net(A)
    fig_boundary_classic(A)
    fig_boundary_label(B)
    fig_boundary_data(A)
    fig_boundary_uncert(A)
    fig_boundary_fit(B)
    fig_boundary_results()
    fig_grid_density()
    fig_full_rows(A)
    fig_two_directions()
    fig_scan_grid(A)
    fig_region_stages(A)
    fig_stage3_steps()
    fig_spot_tests()
    fig_green_around()
    fig_spots(A)
    fig_spot_flow()
    fig_spot_start()
    fig_line_ways()
    fig_line_store()
    fig_width_ruler()
    fig_ruler_steps()
    fig_scatter_matrix()
    fig_line_fit()
    fig_circle_fit()
    fig_circle_steps()
    fig_fitting(A)
    fig_circle_check(A, B)
    fig_field_lines()
    fig_line_cov_point()
    fig_patches(Scene((2750.0, -1750.0, np.deg2rad(-22)), tilt=0.52, seed=4))
    fig_cov_angles()
    fig_covariance()
    fig_penalty_mark()
    fig_detector()
