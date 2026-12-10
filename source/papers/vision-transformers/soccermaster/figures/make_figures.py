"""Figures for the SoccerMaster walkthrough. All of them are toy illustrations
made for these notes; none is copied from the paper. The broadcast frames are
drawn by projecting a standard pitch model and stick players through a pinhole
camera. The data, results and ablation plots use numbers from the paper.

Run from the repository root:

    uv run --with matplotlib --with numpy \
        source/papers/vision-transformers/soccermaster/figures/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, ConnectionPatch, FancyArrowPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY, RED = "#3b6fb6", "#e08a2c", "#3f9b6b", "#8a8f98", "#c0392b"
PURPLE = "#7d5ba6"
YELLOW = "#f2c230"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

W, H = 960, 540  # size of the toy broadcast frame, pixels
HALF_L, HALF_W = 52.5, 34.0  # pitch half length and half width, metres


def blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def arrow(ax, a, b, color="black", lw=1.4, rad=0.0, style="-|>", **kw):
    ax.add_patch(
        FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, lw=lw, color=color,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, **kw)
    )


# --------------------------------------------------------------------------
# A pinhole camera and a pitch model
# --------------------------------------------------------------------------
class Camera:
    """Pinhole camera. K is the intrinsic matrix, R and t the extrinsics."""

    def __init__(self, pos=(22.0, -64.0, 19.0), target=(37.0, 0.0, 0.0), f=1650.0):
        self.pos = np.array(pos, float)
        fwd = np.array(target, float) - self.pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        self.R = np.stack([right, down, fwd])
        self.t = -self.R @ self.pos
        self.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])

    def project(self, pts):
        """World points (n, 3) -> pixel points (n, 2). Points behind the
        camera become NaN."""
        pts = np.atleast_2d(np.asarray(pts, float))
        cam = pts @ self.R.T + self.t
        z = np.where(cam[:, 2] > 1.0, cam[:, 2], np.nan)
        uvw = cam @ self.K.T
        return uvw[:, :2] / z[:, None]


def seg(a, b, n=200):
    a, b = np.array(a, float), np.array(b, float)
    return a + np.linspace(0, 1, n)[:, None] * (b - a)


def arc(c, r, a0, a1, n=200):
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.zeros(n)], 1)


def pitch_lines():
    """Name -> (n, 3) polyline. Straight lines also appear in STRAIGHT."""
    L, Wd = HALF_L, HALF_W
    out = {
        "side line top": seg((-L, Wd, 0), (L, Wd, 0)),
        "side line bottom": seg((-L, -Wd, 0), (L, -Wd, 0)),
        "side line left": seg((-L, -Wd, 0), (-L, Wd, 0)),
        "side line right": seg((L, -Wd, 0), (L, Wd, 0)),
        "middle line": seg((0, -Wd, 0), (0, Wd, 0)),
        "circle central": arc((0, 0), 9.15, 0, 360),
    }
    for s, side in ((1, "right"), (-1, "left")):
        out[f"big rect. {side} main"] = seg((s * 36, -20.16, 0), (s * 36, 20.16, 0))
        out[f"big rect. {side} top"] = seg((s * L, 20.16, 0), (s * 36, 20.16, 0))
        out[f"big rect. {side} bottom"] = seg((s * L, -20.16, 0), (s * 36, -20.16, 0))
        out[f"small rect. {side} main"] = seg((s * 47, -9.16, 0), (s * 47, 9.16, 0))
        out[f"small rect. {side} top"] = seg((s * L, 9.16, 0), (s * 47, 9.16, 0))
        out[f"small rect. {side} bottom"] = seg((s * L, -9.16, 0), (s * 47, -9.16, 0))
        half = np.degrees(np.arccos(5.5 / 9.15))
        mid = 180 if s == 1 else 0
        out[f"circle {side}"] = arc((s * 41.5, 0), 9.15, mid - half, mid + half)
        out[f"goal {side} crossbar"] = seg((s * L, -3.66, 2.44), (s * L, 3.66, 2.44))
        out[f"goal {side} post left"] = seg((s * L, -3.66, 0), (s * L, -3.66, 2.44))
        out[f"goal {side} post right"] = seg((s * L, 3.66, 0), (s * L, 3.66, 2.44))
    return out


def pitch_keypoints():
    """Line intersections and a few marked points, as (n, 3)."""
    L, Wd = HALF_L, HALF_W
    pts = [(0, Wd), (0, -Wd), (0, 0), (0, 9.15), (0, -9.15)]
    for s in (1, -1):
        pts += [(s * L, Wd), (s * L, -Wd), (s * L, 20.16), (s * L, -20.16),
                (s * 36, 20.16), (s * 36, -20.16), (s * L, 9.16), (s * L, -9.16),
                (s * 47, 9.16), (s * 47, -9.16), (s * 41.5, 0),
                (s * 36, 7.31), (s * 36, -7.31), (s * L, 3.66), (s * L, -3.66)]
    out = [(x, y, 0.0) for x, y in pts]
    for s in (1, -1):
        out += [(s * L, 3.66, 2.44), (s * L, -3.66, 2.44)]
    return np.array(out)


LINES = pitch_lines()
KEYPOINTS = pitch_keypoints()

TEAM = {"red": "#d2453d", "blue": "#2f66c4", "gk": "#35b17a", "ref": "#1d1d1d"}
ROLE_COLOR = {"player": "white", "goalkeeper": ORANGE, "referee": YELLOW}

# x, y, kit, role, jersey number (None: not readable), velocity (m/s)
PLAYERS = [
    (39, -7, "red", "player", 9, (0.20, 0.10)),
    (33, 9, "red", "player", 10, (0.25, -0.10)),
    (30, -17, "red", "player", 7, (0.30, 0.05)),
    (23, 2, "red", "player", None, (0.25, 0.00)),
    (31, 23, "red", "player", 11, (0.30, -0.15)),
    (24, -9, "red", "player", 6, (0.20, 0.05)),
    (44, -2, "blue", "player", 4, (0.10, 0.05)),
    (42, 8, "blue", "player", 5, (0.10, -0.05)),
    (36, -14, "blue", "player", None, (0.15, 0.10)),
    (38, 17, "blue", "player", 3, (0.15, -0.10)),
    (29, -3, "blue", "player", None, (0.20, 0.00)),
    (27, 12, "blue", "player", 14, (0.20, -0.05)),
    (26, -21, "blue", "player", 8, (0.25, 0.05)),
    (51, 0.5, "gk", "goalkeeper", None, (0.00, 0.03)),
    (27, 4, "ref", "referee", None, (0.22, -0.02)),
]


def players_at(t=0.0):
    return [(x + vx * t, y + vy * t, kit, role, num) for x, y, kit, role, num, (vx, vy) in PLAYERS]


def player_box(cam, x, y):
    """Bounding box (left, top, width, height) of a 1.8 m player."""
    (uf, vf), (_, vt) = cam.project([(x, y, 0), (x, y, 1.85)])
    h = vf - vt
    w = 0.42 * h
    return uf - w / 2, vt, w, h


def draw_frame(ax, cam, players=None, lines=True, line_color="white", line_lw=1.3, dim=1.0):
    """Draw the toy broadcast frame into ax."""
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    blank(ax)
    ax.set_facecolor("#59606b")  # the stands
    ground = np.array([(-90, -50, 0), (90, -50, 0), (90, 41, 0), (-90, 41, 0)])
    ax.add_patch(Polygon(cam.project(ground), fc="#2f6b35", ec="none", alpha=dim))
    edges = np.linspace(-HALF_L, HALF_L, 21)
    for i in range(20):
        band = np.array([(edges[i], -HALF_W, 0), (edges[i + 1], -HALF_W, 0),
                         (edges[i + 1], HALF_W, 0), (edges[i], HALF_W, 0)])
        ax.add_patch(Polygon(cam.project(band), fc="#3f8a44" if i % 2 else "#48984c", ec="none", alpha=dim))
    board = np.array([(-90, 41, 0), (90, 41, 0), (90, 41, 1.1), (-90, 41, 1.1)])
    ax.add_patch(Polygon(cam.project(board), fc="#d9dde3", ec="none", alpha=dim))
    if lines:
        for pl in LINES.values():
            uv = cam.project(pl)
            ax.plot(uv[:, 0], uv[:, 1], color=line_color, lw=line_lw, solid_capstyle="round")
    for x, y, kit, role, num in players or []:
        l, top, w, h = player_box(cam, x, y)
        c = TEAM[kit]
        ax.add_patch(Rectangle((l + 0.22 * w, top + 0.55 * h), 0.56 * w, 0.45 * h, fc="#f1e6d8", ec="none", alpha=dim))
        ax.add_patch(Rectangle((l + 0.10 * w, top + 0.16 * h), 0.80 * w, 0.34 * h, fc=c, ec="none", alpha=dim))
        ax.add_patch(Rectangle((l + 0.18 * w, top + 0.50 * h), 0.64 * w, 0.14 * h, fc="#20242b", ec="none", alpha=dim))
        ax.add_patch(Circle((l + 0.5 * w, top + 0.08 * h), 0.085 * h, fc="#e6b99a", ec="none", alpha=dim))


def in_frame(uv, margin=0):
    return (uv[:, 0] >= margin) & (uv[:, 0] <= W - margin) & (uv[:, 1] >= margin) & (uv[:, 1] <= H - margin)


def draw_boxes(ax, cam, players, lw=1.2, labels=True, fs=7):
    for x, y, kit, role, num in players:
        l, top, w, h = player_box(cam, x, y)
        if not (0 < l + w / 2 < W):
            continue
        ax.add_patch(Rectangle((l - 2, top - 2), w + 4, h + 4, fc="none", ec=ROLE_COLOR[role], lw=lw))
        if labels and role == "player":
            ax.text(l + w / 2, top - 5, "null" if num is None else str(num), ha="center", va="bottom",
                    fontsize=fs, color="white", fontweight="bold")


# --------------------------------------------------------------------------
# Figure: what the model must output for one clip
# --------------------------------------------------------------------------
def fig_tasks():
    cam = Camera()
    players = players_at(0)
    fig = plt.figure(figsize=(11.5, 6.3))
    gs = fig.add_gridspec(2, 10, height_ratios=[3.0, 1.15], hspace=0.12, wspace=0.08)
    ax = fig.add_subplot(gs[0, :5])
    draw_frame(ax, cam, players)
    draw_boxes(ax, cam, players)
    for i, (role, c) in enumerate(ROLE_COLOR.items()):
        ax.add_patch(Rectangle((18 + 200 * i, 18), 22, 22, fc="none", ec=c, lw=1.6))
        ax.text(48 + 200 * i, 29, role, color="white", va="center", fontsize=8.5)
    ax.set_title("athlete detection and identification:\na box, a role and a jersey number per athlete", fontsize=10)

    ax = fig.add_subplot(gs[0, 5:])
    draw_frame(ax, cam, players, lines=False, dim=0.45)
    cmap = plt.get_cmap("tab20")
    for i, pl in enumerate(LINES.values()):
        uv = cam.project(pl)
        ax.plot(uv[:, 0], uv[:, 1], color=cmap(i % 20), lw=2.4, solid_capstyle="round")
    kp = cam.project(KEYPOINTS)
    kp = kp[in_frame(kp)]
    ax.scatter(kp[:, 0], kp[:, 1], s=34, c=YELLOW, edgecolors="black", linewidths=0.8, zorder=5)
    ax.set_title("pitch registration:\nkeypoints (dots) and lines (one colour per line type)", fontsize=10)

    times = [0, 7, 15, 22, 29]
    for j, t in enumerate(times):
        ax = fig.add_subplot(gs[1, 2 * j : 2 * j + 2])
        draw_frame(ax, Camera(target=(37 + 0.2 * t, 0, 0)), players_at(t), line_lw=0.7)
        ax.set_title(f"t = {t} s", fontsize=8.5, pad=2)
    fig.text(0.5, 0.06, 'one label for the whole clip:  event = "shot"        '
             'one sentence for the whole clip:  "He cuts inside and shoots from the edge of the box."',
             ha="center", fontsize=9.5)
    fig.savefig(OUT / "tasks.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: labels from the camera (SoccerFactory)
# --------------------------------------------------------------------------
def draw_topview(ax):
    ax.add_patch(Rectangle((-HALF_L - 4, -HALF_W - 4), 2 * HALF_L + 8, 2 * HALF_W + 8, fc="#3f8a44", ec="none"))
    for pl in LINES.values():
        if np.any(pl[:, 2] > 0):
            continue
        ax.plot(pl[:, 0], pl[:, 1], color="white", lw=1.1)
    ax.set_aspect("equal")
    blank(ax)


def fig_factory():
    cam = Camera()
    players = players_at(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.0, 1.12]})

    draw_topview(a)
    gx, gy = np.meshgrid(np.linspace(-56.5, 56.5, 500), np.linspace(-38, 38, 400))
    uv = cam.project(np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1))
    seen = in_frame(uv).reshape(gx.shape).astype(float)
    a.contourf(gx, gy, seen, levels=[0.5, 1.5], colors=[YELLOW], alpha=0.33)
    a.contour(gx, gy, seen, levels=[0.5], colors=[YELLOW], linewidths=1.4)
    a.plot(*cam.pos[:2], marker="s", ms=9, color="black")
    a.text(cam.pos[0] + 3, cam.pos[1], "camera", va="center", fontsize=9)
    for x, y, kit, role, num in players:
        a.plot(x, y, "o", ms=6, color=TEAM[kit], mec="white", mew=0.8)
    a.set_xlim(-58, 58)
    a.set_ylim(-70, 40)
    a.set_title("the standard pitch, seen from above\nyellow: the part of the ground in the frame", fontsize=10)

    draw_frame(b, cam, players, lines=False)
    for pl in LINES.values():
        uvl = cam.project(pl)
        b.plot(uvl[:, 0], uvl[:, 1], color="#1f4fd6", lw=2.0)
    draw_boxes(b, cam, players, labels=False)
    feet = cam.project([(x, y, 0) for x, y, *_ in players])
    b.scatter(feet[:, 0], feet[:, 1], s=16, c="white", edgecolors="black", linewidths=0.6, zorder=6)
    b.set_title("the broadcast frame\nblue: the pitch model projected with K, R, t", fontsize=10)

    fig.subplots_adjust(wspace=0.42)
    for (xa, xb, y, rad, txt, ty) in [
        (0.445, 0.535, 0.66, -0.3, "pitch model to\nline and keypoint\nlabels", 0.80),
        (0.535, 0.445, 0.36, -0.3, "foot of each box\nto a position on\nthe pitch", 0.19),
    ]:
        fig.patches.append(FancyArrowPatch((xa, y), (xb, y), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=16, lw=2.0, color="black",
                                           connectionstyle=f"arc3,rad={rad}"))
        fig.text(0.49, ty, txt, ha="center", va="center", fontsize=9)
    fig.savefig(OUT / "factory.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the pretraining data, to scale, and the two ways of sampling a clip
# --------------------------------------------------------------------------
def fig_data():
    sets = [("SoccerNet-GSR\n42.8K", 0.0428, BLUE), ("SoccerFactory\n2.7M", 2.7, BLUE),
            ("SoccerNet-v2\n1.6M", 1.6, ORANGE), ("MatchTime\n7.1K", 0.0071, ORANGE),
            ("SoccerReplay-1988\n3.1M", 3.1, ORANGE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = 0.0
    for label, n, c in sets:
        s = np.sqrt(n)
        a.add_patch(Rectangle((x, 0), s, s, fc=c, ec="black", lw=0.8, alpha=0.85))
        a.text(x + max(s, 0.55) / 2, -0.12, label, ha="center", va="top", fontsize=8.5)
        x += max(s, 0.55) + 0.42
    a.text(1.05, 2.05, "spatial labels\n2.75M frames", color=BLUE, ha="center", fontsize=9.5)
    a.text(4.6, 2.05, "semantic labels\n4.71M frames", color=ORANGE, ha="center", fontsize=9.5)
    a.set_xlim(-0.3, x)
    a.set_ylim(-0.75, 2.45)
    a.set_aspect("equal")
    blank(a)
    a.set_title("frames per dataset (area of the square)", fontsize=10)

    for yrow, fps, c, name in [(1.0, 25, BLUE, "spatial sample: 30 frames at 25 FPS = 1.2 s"),
                               (0.0, 1, ORANGE, "semantic sample: 30 frames at 1 FPS = 30 s")]:
        ts = np.arange(30) / fps
        b.plot([0, 30], [yrow, yrow], color=GREY, lw=1)
        b.vlines(ts, yrow - 0.16, yrow + 0.16, color=c, lw=1.6)
        b.text(0, yrow + 0.27, name, fontsize=9, color=c)
    b.set_ylim(-0.5, 1.6)
    b.set_xlim(-0.5, 30.5)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.set_xlabel("time in the video (s)")
    b.set_title("one tick = one frame given to the model", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "data.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: spatial attention, temporal attention, and what they cost
# --------------------------------------------------------------------------
def grid_row(ax, mode, T=4, g=6, q=(1, 2, 3)):
    """Draw T frames of g x g tokens. q = (frame, row, col) of the query."""
    for t in range(T):
        x0 = t * (g + 1.2)
        for r in range(g):
            for c in range(g):
                fc = "#e4e7eb"
                if mode == "spatial" and t == q[0]:
                    fc = ORANGE
                if mode == "temporal" and (r, c) == q[1:]:
                    fc = ORANGE
                if (t, r, c) == q:
                    fc = RED
                ax.add_patch(Rectangle((x0 + c, g - 1 - r), 0.92, 0.92, fc=fc, ec="none"))
        ax.text(x0 + g / 2, -0.9, f"frame {t + 1}", ha="center", fontsize=8.5)
    ax.set_xlim(-0.3, T * (g + 1.2))
    ax.set_ylim(-1.6, g + 0.3)
    ax.set_aspect("equal")
    blank(ax)


def fig_attention():
    T, N = 30, (512 // 16) ** 2
    joint, spa, tem = (T * N) ** 2, T * N * N, N * T * T
    print(f"attention pairs: joint {joint:,}  spatial {spa:,}  temporal {tem:,}  "
          f"ratio joint/(spatial+temporal) {joint / (spa + tem):.1f}")
    fig = plt.figure(figsize=(11.5, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], hspace=0.35, wspace=0.08)
    a = fig.add_subplot(gs[0, 0])
    grid_row(a, "spatial")
    a.set_title("spatial attention: the red token reads its own frame", fontsize=10)
    b = fig.add_subplot(gs[1, 0])
    grid_row(b, "temporal")
    b.set_title("temporal attention: the red token reads the same place in every frame", fontsize=10)

    c = fig.add_subplot(gs[:, 1])
    u = 5.6 / np.sqrt(joint)
    s_j, s_s, s_t = (np.sqrt(v) * u for v in (joint, spa, tem))
    c.add_patch(Rectangle((0, 0), s_j, s_j, fc="#e4e7eb", ec="black", lw=0.8))
    c.add_patch(Rectangle((0, 0), s_s, s_s, fc=BLUE, ec="black", lw=0.8))
    c.add_patch(Rectangle((s_s + 0.25, 0), s_t, s_t, fc=PURPLE, ec="black", lw=0.8))
    c.text(s_j / 2, s_j / 2 + 0.5, f"every token with every token\n{joint / 1e6:.0f}M pairs", ha="center", fontsize=9.5)
    c.annotate(f"spatial\n{spa / 1e6:.1f}M", (s_s / 2, s_s), (0.9, 2.25), ha="center", fontsize=9, color=BLUE,
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    c.annotate(f"temporal\n{tem / 1e6:.2f}M", (s_s + 0.25 + s_t / 2, s_t), (2.9, 1.3), ha="center", fontsize=9,
               color=PURPLE, arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.8))
    c.set_xlim(-0.3, s_j + 0.3)
    c.set_ylim(-0.3, s_j + 0.3)
    c.set_aspect("equal")
    blank(c)
    c.set_title("token pairs in one block, to scale\n(30 frames of 1024 tokens)", fontsize=10)
    fig.savefig(OUT / "attention.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the encoder, block by block, and where the two features come out
# --------------------------------------------------------------------------
def heat(points, sigma=14.0, step=4):
    yy, xx = np.mgrid[0:H:step, 0:W:step]
    out = np.zeros(xx.shape)
    for u, v in points:
        out = np.maximum(out, np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * sigma**2)))
    return out


def fig_encoder():
    cam = Camera()
    players = players_at(0)
    fig = plt.figure(figsize=(11.5, 5.4))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 115)
    ax.set_ylim(0, 54)
    blank(ax)

    bw, y0, bh = 2.5, 34, 9
    xs = 20 + np.arange(24) * (bw + 0.55)
    for i, x in enumerate(xs):
        if i < 16:
            ax.add_patch(Rectangle((x, y0), bw, bh, fc=BLUE, ec="black", lw=0.6))
        else:
            ax.add_patch(Rectangle((x, y0 + bh / 2), bw, bh / 2, fc=PURPLE, ec="black", lw=0.6))
            ax.add_patch(Rectangle((x, y0), bw, bh / 2, fc=BLUE, ec="black", lw=0.6))
    ax.text(xs[:16].mean() + bw / 2, y0 + bh + 1.2, "16 blocks, spatial attention only", ha="center", color=BLUE)
    ax.text(xs[16:].mean() + bw / 2, y0 + bh + 3.6, "8 blocks, temporal attention", ha="center", color=PURPLE)
    ax.text(xs[16:].mean() + bw / 2, y0 + bh + 1.2, "then spatial attention", ha="center", color=BLUE)
    arrow(ax, (15.5, y0 + bh / 2), (19.3, y0 + bh / 2))
    ax.text(8.5, y0 - 3.2, "30 frames\n512 x 512", ha="center", fontsize=9)

    # taps
    x_spa = xs[15] + bw + 0.28
    ax.plot([x_spa, x_spa], [y0 - 0.4, 27.5], color="black", lw=1.4)
    arrow(ax, (x_spa, 27.5), (46, 21.5), rad=0.0)
    arrow(ax, (x_spa, 27.5), (73, 21.5), rad=0.0)
    ax.text(x_spa - 1.2, 29.6, r"$\mathcal{F}_{spa}$: 32 x 32 vectors per frame", fontsize=9.5, ha="right")
    x_end = xs[-1] + bw
    arrow(ax, (x_end + 0.4, y0 + bh / 2), (x_end + 4.6, y0 + bh / 2))
    ax.add_patch(Rectangle((x_end + 5, y0 + 1.5), 6.5, bh - 3, fc=GREEN, ec="black", lw=0.6))
    ax.text(x_end + 8.25, y0 + bh / 2, "MAP", ha="center", va="center", color="white", fontsize=9)
    x_sem = x_end + 8.25
    arrow(ax, (x_sem, y0 + 1.3), (x_sem, 22.6))
    ax.text(x_sem - 1.0, 26.0, r"$\mathcal{F}_{sem}$: 1 vector per frame", fontsize=9.5, ha="right")

    def inset(x, y, w, title):
        a = fig.add_axes([x / 115, y / 54, w / 115, w * H / W / 54])
        a.set_title(title, fontsize=8.5, pad=2)
        return a

    for k in range(3):  # the input clip, as a pile of frames
        a = fig.add_axes([(2.2 + 1.1 * k) / 115, (37.6 - 1.4 * k) / 54, 11 / 115, 11 * H / W / 54])
        draw_frame(a, Camera(target=(37 + 1.5 * k, 0, 0)), players_at(4 * k), line_lw=0.5)
        for s in a.spines.values():
            s.set_visible(True)
            s.set_color("white")

    a = inset(34, 4.5, 24, "detection head: boxes, roles, numbers")
    draw_frame(a, cam, players, line_lw=0.6)
    draw_boxes(a, cam, players, lw=0.9, fs=5)
    a = inset(61, 4.5, 24, "keypoint and line heads: heatmaps")
    kp = cam.project(KEYPOINTS)
    a.imshow(heat(kp[in_frame(kp)]), cmap="magma", extent=(0, W, H, 0))
    blank(a)

    ax.text(46, 2.4, "after pretraining: + ID decoder, gives tracks", ha="center", fontsize=8, color="#5b6470")
    ax.text(73, 2.4, "after pretraining: + PnL solver, gives the camera", ha="center", fontsize=8, color="#5b6470")
    ax.text(114.5, 0.4, "after pretraining: + Q-Former + LLM, gives commentary", ha="right", va="center",
            fontsize=8, color="#5b6470")
    ax.text(x_sem, 20.2, "event head", ha="center", fontsize=8.5)
    probs = [0.06, 0.62, 0.10, 0.04, 0.12, 0.06]
    for i, p in enumerate(probs):
        ax.add_patch(Rectangle((x_sem - 5.4 + 1.8 * i, 12.5), 1.4, 9 * p, fc=ORANGE if i == 1 else GREY, ec="none"))
    ax.plot([x_sem - 5.8, x_sem + 5.6], [12.5, 12.5], color="black", lw=0.8)
    ax.text(x_sem, 9.4, "alignment head", ha="center", fontsize=8.5)
    ax.add_patch(Circle((x_sem - 3.2, 5.2), 1.1, fc=ORANGE, ec="black", lw=0.6))
    ax.add_patch(Circle((x_sem + 3.2, 5.2), 1.1, fc="white", ec="black", lw=0.6))
    ax.annotate("", (x_sem + 2.0, 5.2), (x_sem - 2.0, 5.2), arrowprops=dict(arrowstyle="<->", lw=1.0))
    ax.text(x_sem - 3.2, 2.2, "clip", ha="center", fontsize=8)
    ax.text(x_sem + 3.2, 2.2, "text", ha="center", fontsize=8)
    fig.savefig(OUT / "encoder.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: pitch registration as heatmaps
# --------------------------------------------------------------------------
def visible_endpoints(cam, a, b):
    uv = cam.project(seg(a, b, 600))
    uv = uv[in_frame(uv)]
    return (uv[0], uv[-1]) if len(uv) > 1 else None


def fig_heatmap():
    cam = Camera()
    players = players_at(0)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.75))
    draw_frame(axes[0], cam, players)
    axes[0].set_title("input frame", fontsize=10)

    kp = cam.project(KEYPOINTS)
    kp = kp[in_frame(kp)]
    axes[1].imshow(heat(kp), cmap="magma", extent=(0, W, H, 0))
    axes[1].set_title(f"keypoint heatmaps, {len(kp)} keypoints in view\n(one map per keypoint type, drawn together)",
                      fontsize=10)

    L = HALF_L
    chosen = [("big rect. right main", (36, -20.16, 0), (36, 20.16, 0), ORANGE),
              ("side line top", (-L, HALF_W, 0), (L, HALF_W, 0), "#58c4dd")]
    pts = []
    for name, a3, b3, c in chosen:
        e = visible_endpoints(cam, a3, b3)
        pts += [e[0], e[1]]
    axes[2].imshow(heat(pts), cmap="magma", extent=(0, W, H, 0))
    for (name, a3, b3, c), i in zip(chosen, (0, 2)):
        p, q = pts[i], pts[i + 1]
        axes[2].plot([p[0], q[0]], [p[1], q[1]], color=c, lw=1.4, ls="--")
        axes[2].text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 - 14, name, color=c, fontsize=8, ha="center")
    axes[2].set_title("line heatmaps for two line types\n(two end points each; the dashes join them)", fontsize=10)
    for a in axes[1:]:
        blank(a)
    fig.tight_layout()
    fig.savefig(OUT / "heatmap.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: clip-to-commentary similarity table
# --------------------------------------------------------------------------
def fig_alignment():
    rng = np.random.default_rng(3)
    n = 8
    noise = rng.normal(0, 1, (n, n))
    weak = 0.05 * np.eye(n) + 0.32 * noise
    strong = 1.0 * np.eye(n) + 0.32 * noise
    strong[2, 5] += 1.0  # two commentaries that say nearly the same thing
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    target = -np.ones((n, n)) + 2 * np.eye(n)
    axes[0].imshow(target, cmap="RdBu_r", vmin=-1.6, vmax=1.6)
    axes[0].set_title("the target of the loss\nred: this text belongs to this clip", fontsize=10)
    for ax, m, name in ((axes[1], weak, "weak alignment"), (axes[2], strong, "better alignment")):
        ax.imshow(m, cmap="RdBu_r", vmin=-1.6, vmax=1.6)
        best = m.argmax(1)
        hits = int((best == np.arange(n)).sum())
        for i, j in enumerate(best):
            ax.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fc="none",
                                   ec="black" if i == j else "#c59a00", lw=2.0))
        ax.set_title(f"{name}\ntop-1: {hits} of {n} rows", fontsize=10)
    for ax in axes:
        ax.set_xticks(range(n), [f"{i + 1}" for i in range(n)], fontsize=8)
        ax.set_yticks(range(n), [f"{i + 1}" for i in range(n)], fontsize=8)
        ax.set_xlabel("commentary")
        ax.set_ylabel("clip")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "alignment.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: Table 3 of the paper, three of its columns
# --------------------------------------------------------------------------
def fig_results():
    names = ["SigLIP 2", "DINOv3", "MatchVision", "SoccerMaster"]
    cols = [GREY, GREY, GREY, BLUE]
    panels = [("athlete detection, mAP", [32.0, 28.0, 17.0, 49.5], None),
              ("event classification, accuracy (%)", [49.8, 51.8, 65.3, 77.2], None),
              ("clip-to-commentary retrieval, top-1 (%)", [3.4, None, 4.0, 39.0], 100 / 48)]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for ax, (title, vals, chance) in zip(axes, panels):
        for i, (v, c) in enumerate(zip(vals, cols)):
            if v is None:
                ax.text(i, 3.2, "no text\nencoder", ha="center", va="bottom", fontsize=8, color=GREY)
                continue
            ax.bar(i, v, color=c, width=0.68)
            ax.text(i, v + 1.0, f"{v:g}", ha="center", fontsize=9)
        if chance:
            ax.axhline(chance, color=RED, lw=1.0, ls="--")
            ax.text(0.03, 0.93, f"dashed: chance, {chance:.1f}", color=RED, fontsize=8.5, transform=ax.transAxes)
        ax.set_xticks(range(4), names, fontsize=8.5)
        ax.set_ylim(0, max(v for v in vals if v) * 1.18)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "results.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the two ablations on the compact model (Tables 7 and 12)
# --------------------------------------------------------------------------
def fig_ablation():
    metrics = ["detection AP@50", "detection mAP", "jersey number acc.", "event acc.", "retrieval top-1"]
    multi = [82.0, 37.5, 76.5, 70.5, 36.8]
    panels = [("one task at a time  →  all tasks together", [88.3, 43.8, 78.5, 69.1, 32.6], "single-task"),
              ("without  →  with SoccerFactory data", [77.7, 30.2, 75.0, 71.6, 35.0], "without")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.1), sharey=True)
    for ax, (title, base, name) in zip(axes, panels):
        for i, (b, m) in enumerate(zip(base, multi)):
            y = len(metrics) - 1 - i
            c = GREEN if m >= b else RED
            ax.annotate("", (m, y), (b, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.0))
            ax.plot(b, y, "o", color=GREY, ms=6)
            ax.text(max(b, m) + 1.5, y, f"{m - b:+.1f}", va="center", color=c, fontsize=9)
        ax.set_yticks(range(len(metrics)), metrics[::-1])
        ax.set_xlim(25, 97)
        ax.set_ylim(-0.6, len(metrics) - 0.4)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", color="#e4e7eb", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_tasks()
    fig_factory()
    fig_data()
    fig_attention()
    fig_encoder()
    fig_heatmap()
    fig_alignment()
    fig_results()
    fig_ablation()
    print("wrote figures to", OUT)
