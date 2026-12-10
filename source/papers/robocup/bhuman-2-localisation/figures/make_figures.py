"""Figures for the B-Human self-localisation walkthrough.

All figures are my own drawings, computed with the toy port in ../../bhuman_toy.py.
Run from the repository root:
    uv run --with matplotlib --with numpy \
        source/papers/robocup/bhuman-2-localisation/figures/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle, Wedge

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
import bhuman_toy as bh  # noqa: E402

BLUE, ORANGE, GREEN = "#3b6fb6", "#e08a2c", "#3f9b6b"
GREY, RED, PURPLE = "#8a8f98", "#c0392b", "#7d5ba6"
INK, YELLOW = "#2b2f36", "#f2c94c"
GRASS = "#3f8f55"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "savefig.dpi": 170,
                     "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def arrow(ax, a, b, color=INK, lw=1.6, ms=12, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, shrinkA=0, shrinkB=0, **kw))


def field(ax, xlim=(-8000, 8000), ylim=(-5500, 5500), lw=1.3):
    bh.draw_field(ax, lw=lw, grass=GRASS)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def label(ax, xy, text, color="white", size=9, **kw):
    ax.text(*xy, text, color=color, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)


def noisy(lines, rng, rel=0.01, base=5.0):
    return [(a + rng.normal(0, rel * np.linalg.norm(a) + base, 2), b + rng.normal(0, rel * np.linalg.norm(b) + base, 2))
            for a, b in lines]


# ---------------------------------------------------------------- 1. what one line tells
def fig_line_tells():
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.75]})
    # robot-relative view
    a = ax[0]
    a.add_patch(Rectangle((-2600, -900), 5200, 4200, color=GRASS, zorder=0))
    d, slope = 1400.0, np.deg2rad(25)
    dirv = np.array([np.sin(slope), np.cos(slope)])            # line direction in the drawing (x right, y up)
    foot = d * np.array([-np.cos(slope), np.sin(slope)]) * -1   # nearest point of the line
    foot = np.array([-np.sin(slope + np.pi / 2), np.cos(slope + np.pi / 2)]) * -d
    P = np.array([foot - dirv * 1900, foot + dirv * 1500])
    a.plot(P[:, 0], P[:, 1], color="white", lw=5, solid_capstyle="round")
    bh.draw_robot(a, (0, 0, np.pi / 2), ORANGE, 300)
    a.plot([0, foot[0]], [0, foot[1]], color=YELLOW, lw=1.6, ls="--")
    label(a, foot / 2 + [60, 230], "distance", color=YELLOW)
    a.add_patch(Wedge((0, 0), 800, np.degrees(np.arctan2(foot[1], foot[0])), 90, color=YELLOW, alpha=0.35))
    label(a, (330, 980), "angle", color=YELLOW)
    arrow(a, (0, 300), (0, 1500), color=ORANGE, lw=1.2)
    a.set_xlim(-2600, 2600)
    a.set_ylim(-900, 3300)
    a.set_aspect("equal")
    a.set_xticks([])
    a.set_yticks([])
    a.set_title("what the robot sees", fontsize=10)
    for s in a.spines.values():
        s.set_visible(False)
    # field: every pose that fits
    a = ax[1]
    field(a)
    rel_ang = np.arctan2(foot[1], foot[0]) - np.pi / 2           # direction to the line, relative to the heading
    k = 0
    for p, q in bh.LINES:
        length = np.linalg.norm(q - p)
        if length < 3000:
            continue
        dv = (q - p) / length
        nrm = np.array([-dv[1], dv[0]])
        for t in np.arange(900, length - 600, 2300):
            for side in (1, -1):
                pos = p + dv * t + nrm * d * side
                if abs(pos[0]) > 7700 or abs(pos[1]) > 5200:
                    continue
                heading = np.arctan2(-nrm[1] * side, -nrm[0] * side) - rel_ang
                bh.draw_robot(a, (*pos, heading), ORANGE, 300, alpha=0.9 if k == 7 else 0.55, lw=0.5)
                k += 1
    a.set_title("every pose that fits this one line", fontsize=10)
    save(fig, "line_tells.png")


# ---------------------------------------------------------------- 2. one UKF sample and its sigma points
def fig_ukf():
    rng = np.random.default_rng(0)
    true = np.array([-5800.0, 1300.0, np.deg2rad(45)])
    s = bh.UKFPose(true + [230, -190, np.deg2rad(-4)], (500, 500, np.deg2rad(17)))
    cam = bh.Camera(pan=0.0, tilt=0.42)
    seen = bh.visible_lines(cam, true)
    used = []

    def pick():
        for l in sorted(seen, key=lambda l: np.linalg.norm(l[0] - l[1])):
            m = bh.register_line(s.mean, *l)
            if m is not None and (abs(m[0][1] - m[1][1]) < 1) not in used:
                used.append(abs(m[0][1] - m[1][1]) < 1)
                return l, m
        raise RuntimeError("no line found")
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.4))
    for a, ln in zip(ax, [None, 1, 2]):
        title = "before"
        if ln is not None:
            ln, m = pick()
            title = "after a line that runs along " + ("x: y and heading" if used[-1] else "y: x and heading")
            pose_before = s.mean.copy()
            s.line_update(ln[0], ln[1], m[0], m[1], bh.point_cov((ln[0] + ln[1]) / 2))
        field(a, (-7500, -2700), (300, 4900), lw=2.2)
        if ln is not None:
            P = bh.to_field(pose_before, np.array(ln))
            a.plot(P[:, 0], P[:, 1], color=YELLOW, lw=3.2, zorder=3, solid_capstyle="round")
            a.plot([m[0][0], m[1][0]], [m[0][1], m[1][1]], color=YELLOW, lw=7, alpha=0.35, zorder=2)
        pts, _ = s.sigma_points()
        bh.draw_cov(a, s.mean, s.cov, "white", lw=1.8, zorder=6, fc=(1, 1, 1, 0.18))
        for p in pts[1:]:
            bh.draw_robot(a, p, BLUE, 170, alpha=0.9, zorder=7, lw=0.4)
        bh.draw_robot(a, s.mean, ORANGE, 230, zorder=8)
        sd = np.degrees(np.sqrt(s.cov[2, 2]))
        a.add_patch(Wedge(s.mean[:2], 1150, np.degrees(s.mean[2]) - 2 * sd, np.degrees(s.mean[2]) + 2 * sd,
                          color=ORANGE, alpha=0.28, zorder=4))
        bh.draw_robot(a, true, "none", 230, zorder=9, edge=INK, lw=1.4)
        a.set_title(title, fontsize=10)
        a.text(-7400, 4780, "σx %.0f mm   σy %.0f mm   σθ %.1f°" % (np.sqrt(s.cov[0, 0]), np.sqrt(s.cov[1, 1]), sd),
               color="white", fontsize=8.5, va="top")
    save(fig, "ukf_update.png")


# ---------------------------------------------------------------- 3. matching percepts to the map
def fig_association():
    rng = np.random.default_rng(4)
    true = np.array([3300.0, -1700.0, np.deg2rad(20)])
    cam = bh.Camera(tilt=0.40)
    seen = noisy(bh.visible_lines(cam, true), rng)
    cands = [("a sample near the truth", true + [150, -120, np.deg2rad(4)]),
             ("a sample that is wrong", true + [-1500, 1150, np.deg2rad(-24)])]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.7))
    for a, (title, pose) in zip(ax, cands):
        field(a, (600, 7900), (-5300, 2300), lw=2.0)
        for p, q in bh.LINES:                                         # corridors of 400 mm around the model lines
            dv = (q - p) / np.linalg.norm(q - p)
            n = np.array([-dv[1], dv[0]]) * 400
            a.add_patch(Polygon([p + n, q + n, q - n, p - n], color="white", alpha=0.13, zorder=1, lw=0))
        n_ok = 0
        for s, e in seen:
            m = bh.register_line(pose, s, e)
            P = bh.to_field(pose, np.array([s, e]))
            a.plot(P[:, 0], P[:, 1], color=YELLOW if m is not None else RED, lw=3.4, zorder=4,
                   solid_capstyle="round", ls="-" if m is not None else (0, (2, 1.2)))
            n_ok += m is not None
        fov = bh.to_field(pose, cam.image_to_robot([[0, cam.H - 1], [0, 150], [cam.W, 150], [cam.W, cam.H - 1]]))
        a.add_patch(Polygon(fov, color="white", alpha=0.10, zorder=2, lw=0))
        bh.draw_robot(a, pose, ORANGE, 300, zorder=6)
        a.set_title(title, fontsize=10)
        a.text(700, 2150, "%d of %d lines find a partner" % (n_ok, len(seen)), color="white", fontsize=10, va="top",
               fontweight="bold")
    save(fig, "association.png")


# ---------------------------------------------------------------- 4. a return from a penalty
def simulate(seed=3, steps=520):
    rng = np.random.default_rng(seed)

    def tri():
        return rng.triangular(-5250, -5000, -4750)
    poses = [(tri(), 4975, -np.pi / 2) for _ in range(6)] + [(tri(), -4975, np.pi / 2) for _ in range(6)]
    loc = bh.SelfLocator(poses, (700, 200, np.deg2rad(17)), rng)
    true = np.array([-5000.0, 4975.0, -np.pi / 2])
    hist = []
    for t in range(steps):
        v = np.array([4.0, 0.0, 0.0])
        if t > 150 and true[2] < -0.3:
            v[2] = 0.004
        true[:2] += bh.rot2(true[2]) @ v[:2]
        true[2] += v[2]
        loc.motion(v * 1.08 + rng.normal(0, [0.4, 0.4, 0.0008]))
        cam = bh.Camera(pan=0.7 * np.sin(t / 25), tilt=0.42)
        lines = noisy(bh.visible_lines(cam, true), rng)
        loc.sense(lines)
        if t > 240:                                   # 4 s at 60 Hz: no resampling right after a penalty
            loc.resample()
        b = loc.best()
        hist.append(dict(t=t, true=true.copy(), means=np.array([s.mean for s in loc.s]),
                         covs=np.array([s.cov for s in loc.s]), val=np.array([s.validity for s in loc.s]), best=b))
    return hist


def fig_convergence(hist):
    picks = [0, 110, 238, 500]
    fig, ax = plt.subplots(1, 4, figsize=(11.5, 6.4))
    for a, k in zip(ax, picks):
        h = hist[k]
        field(a, (-7400, -2600), (-5500, 5500), lw=1.6)
        tr = np.array([x["true"][:2] for x in hist[: k + 1]])
        a.plot(tr[:, 0], tr[:, 1], color=INK, lw=1.2, ls=":", zorder=3)
        for i, (m, c, v) in enumerate(zip(h["means"], h["covs"], h["val"])):
            col = plt.cm.RdYlGn(v)
            bh.draw_cov(a, m, c, col, lw=1.0, zorder=4)
            bh.draw_robot(a, m, col, 240, zorder=5, lw=0.5, alpha=0.85)
        bh.draw_robot(a, h["true"], "none", 300, zorder=7, edge=INK, lw=1.5)
        a.set_title("%.1f s" % (k / 60), fontsize=10)
        lo, hi = h["val"].min(), h["val"].max()
        a.text(-7300, -5350, "validity %.2f to %.2f" % (lo, hi), color="white", fontsize=8.5, va="bottom")
    save(fig, "convergence.png")


def fig_validity(hist):
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    t = np.arange(len(hist)) / 60
    V = np.array([h["val"] for h in hist])
    for i in range(V.shape[1]):
        ax.plot(t, V[:, i], color=GREEN if hist[0]["means"][i, 1] > 0 else RED, lw=1.3, alpha=0.8)
    ax.axvline(240 / 60, color=GREY, lw=1, ls="--")
    ax.text(240 / 60 + 0.08, 0.06, "resampling starts", color=GREY, fontsize=9)
    ax.text(1.6, 0.86, "samples on the true side", color=GREEN, fontsize=9)
    ax.text(1.6, 0.20, "samples on the other side", color=RED, fontsize=9)
    ax.set_xlabel("time since the penalty ended (s)")
    ax.set_ylabel("validity")
    ax.set_ylim(0, 1.03)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "validity.png")


# ---------------------------------------------------------------- 5. one cycle of the filter
def fig_cycle():
    rng = np.random.default_rng(8)
    true = np.array([-5300.0, 1500.0, np.deg2rad(50)])
    start = [true + rng.normal(0, [260, 260, 0.12]) for _ in range(9)] + \
            [true + [1300, 700, 0.7], true + [-900, 900, -0.6], true + [900, -900, 0.5]]
    loc = bh.SelfLocator(start, (220, 220, np.deg2rad(7)), rng)
    for s, v in zip(loc.s, [0.8] * 9 + [0.45, 0.4, 0.42]):
        s.validity = v
    odo = np.array([420.0, 0.0, 0.10])
    xl, yl = (-7300, -2500), (-200, 4900)
    fig, ax = plt.subplots(1, 5, figsize=(14.5, 3.7))
    titles = ["1  last frame", "2  move with odometry", "3  match what is seen", "4  correct each sample",
              "5  weigh, copy, pick"]

    def draw(a, cols=None, sizes=None):
        field(a, xl, yl, lw=2.0)
        for i, s in enumerate(loc.s):
            c = BLUE if cols is None else cols[i]
            bh.draw_cov(a, s.mean, s.cov, c, lw=0.9, zorder=4)
            bh.draw_robot(a, s.mean, c, 200 if sizes is None else sizes[i], zorder=5, lw=0.4)

    draw(ax[0])
    before = [s.mean.copy() for s in loc.s]
    true[:2] += bh.rot2(true[2]) @ odo[:2]
    true[2] += odo[2]
    loc.motion(odo)
    draw(ax[1])
    for b, s in zip(before, loc.s):
        ax[1].plot([b[0], s.mean[0]], [b[1], s.mean[1]], color="white", lw=0.8, alpha=0.8, zorder=3)
    cam = bh.Camera(tilt=0.42)
    seen = noisy(bh.visible_lines(cam, true), rng)
    field(ax[2], xl, yl, lw=2.0)
    near = int(np.argmin([np.linalg.norm(x.mean[:2] - true[:2]) + 2000 * abs(x.mean[2] - true[2]) for x in loc.s]))
    for i in (near, 9):
        pose = loc.s[i].mean
        for s, e in seen:
            m = bh.register_line(pose, s, e)
            P = bh.to_field(pose, np.array([s, e]))
            ax[2].plot(P[:, 0], P[:, 1], color=YELLOW if m is not None else RED, lw=2.2, zorder=4,
                       ls="-" if m is not None else (0, (2, 1.2)))
        bh.draw_robot(ax[2], pose, BLUE, 220, zorder=6, lw=0.4)
    loc.sense(seen)
    draw(ax[3])
    w = loc.weights()
    cols = [plt.cm.RdYlGn(s.validity) for s in loc.s]
    b = loc.best()
    draw(ax[4], cols=cols, sizes=list(120 + 220 * (w - w.min()) / (np.ptp(w) + 1e-9)))
    bh.draw_robot(ax[4], loc.s[b].mean, ORANGE, 330, zorder=9, lw=1.2)
    for a, t in zip(ax, titles):
        a.set_title(t, fontsize=9.5)
        bh.draw_robot(a, true if a is not ax[0] else true - np.r_[bh.rot2(true[2] - odo[2]) @ odo[:2], odo[2]],
                      "none", 230, zorder=8, edge=INK, lw=1.3)
    for i in range(4):
        fig.patches.append(FancyArrowPatch((0.292 + 0.1585 * i, 0.5), (0.305 + 0.1585 * i, 0.5),
                                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14, color=INK))
    save(fig, "cycle.png")


# ---------------------------------------------------------------- 6. centre circle with halfway line
def fig_circle_pose():
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.75]})
    true = np.array([-2300.0, -1300.0, np.deg2rad(20)])
    a = ax[0]
    a.add_patch(Rectangle((-2500, -800), 5000, 5600, color=GRASS, zorder=0))
    to_draw = lambda p: np.asarray(p) @ bh.rot2(np.pi / 2).T       # robot x points up in this panel
    c = bh.to_robot(true, [0, 0])
    th = np.linspace(0, 2 * np.pi, 200)
    circ = to_draw(c + bh.R_CIRCLE * np.stack([np.cos(th), np.sin(th)], 1))
    a.plot(circ[:, 0], circ[:, 1], color="white", lw=3.5)
    hl = to_draw(bh.to_robot(true, [[0, 2300], [0, -2300]]))
    a.plot(hl[:, 0], hl[:, 1], color="white", lw=3.5)
    cd = to_draw(c)
    a.plot(*cd, "o", color=YELLOW, ms=7, zorder=5)
    dv = (hl[1] - hl[0]) / np.linalg.norm(hl[1] - hl[0])
    arrow(a, cd, cd + dv * 1250, color=YELLOW, lw=3.2, ms=20, zorder=6)
    arrow(a, cd, cd - dv * 1250, color=RED, lw=3.2, ms=20, zorder=6)
    bh.draw_robot(a, (0, 0, np.pi / 2), ORANGE, 300)
    a.set_xlim(-2500, 2500)
    a.set_ylim(-800, 4800)
    a.set_aspect("equal")
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title("seen: circle, centre, line", fontsize=10)
    a = ax[1]
    field(a)
    mirror = np.array([-true[0], -true[1], true[2] + np.pi])
    bh.draw_robot(a, true, YELLOW, 420)
    bh.draw_robot(a, mirror, RED, 420)
    label(a, true[:2] + [0, -750], "pose 1", color=YELLOW)
    label(a, mirror[:2] + [0, 750], "pose 2", color=RED)
    for p in (true, mirror):
        a.plot([p[0], 0], [p[1], 0], color="white", lw=1, ls="--", zorder=3)
    samp = true + [-900, 700, 0.3]
    bh.draw_robot(a, samp, BLUE, 330)
    label(a, samp[:2] + [-150, 620], "a sample", color="white")
    arrow(a, samp[:2] + [250, -200], true[:2] + [-300, 250], color="white", lw=1.3)
    a.set_title("two poses fit; each sample takes the nearer one", fontsize=10)
    save(fig, "circle_pose.png")


# ---------------------------------------------------------------- 7. is the mirrored pose closer?
def fig_mirror_map():
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for a, last in zip(ax, [np.array([-3000.0, 1500.0, 0.3]), np.array([-300.0, -2500.0, 1.2])]):
        field(a, lw=1.2)
        for x in np.arange(-6500, 6501, 1000):
            for y in np.arange(-4000, 4001, 1000):
                for rot in np.deg2rad([0, 90, 180, 270]):
                    m = bh.is_mirror_closer((x, y, rot), last)
                    dv = bh.rot2(rot) @ np.array([330, 0])
                    arrow(a, (x, y), (x + dv[0], y + dv[1]), color=RED if m else "white", lw=1.0, ms=6, zorder=4)
        bh.draw_robot(a, last, ORANGE, 420, zorder=8)
        a.set_title("last pose at (%.1f m, %.1f m)" % (last[0] / 1000, last[1] / 1000), fontsize=10)
    save(fig, "mirror_map.png")


# ---------------------------------------------------------------- 8. resampling
def fig_resampling():
    rng = np.random.default_rng(5)
    val = np.array([0.95, 0.93, 0.9, 0.92, 0.2, 0.88, 0.05, 0.9, 0.35, 0.94, 0.0, 0.9])
    w = 0.1 + 0.9 * val
    idx, _ = bh.resample(w, rng)
    avg = w.mean()
    first = None
    fig, ax = plt.subplots(figsize=(11.5, 2.9))
    left = 0.0
    for i, (wi, v) in enumerate(zip(w, val)):
        ax.add_patch(Rectangle((left, 0), wi, 0.55, fc=plt.cm.RdYlGn(v), ec="white", lw=1.5))
        ax.text(left + wi / 2, 0.275 if wi > 0.3 else -0.08, str(i + 1), ha="center", va="center", fontsize=9, color=INK)
        left += wi
    cum = np.cumsum(w)
    # recover the pointer positions from the result
    rng2 = np.random.default_rng(5)
    nxt = rng2.uniform() * avg
    for k in range(len(w)):
        x = nxt + k * avg
        arrow(ax, (x, 1.05), (x, 0.6), color=INK, lw=1.3, ms=10)
        ax.text(x, 1.12, str(idx[k] + 1), ha="center", fontsize=9, color=INK)
    ax.annotate("", (nxt + avg, 1.42), (nxt, 1.42), arrowprops=dict(arrowstyle="<->", color=GREY))
    ax.text(nxt + avg / 2, 1.5, "average weight", ha="center", fontsize=9, color=GREY)
    ax.text(-0.05, 0.275, "old samples,\nwidth = weight", ha="right", va="center", fontsize=9)
    ax.text(-0.05, 1.12, "new sample\nis a copy of", ha="right", va="center", fontsize=9)
    ax.set_xlim(-1.6, left + 0.1)
    ax.set_ylim(-0.2, 1.7)
    ax.axis("off")
    save(fig, "resampling.png")


# ---------------------------------------------------------------- 9. side information
def fig_side():
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    field(ax)
    known = -5000 + 700
    for walked, alpha in [(0, 0.55), (1500, 0.4), (3077, 0.25)]:
        xm = known + 300 + 1.3 * walked
        ax.add_patch(Rectangle((xm, -5500), 8000 - xm, 11000, color=INK, alpha=0.22, zorder=2, lw=0))
        ax.plot([xm, xm], [-5500, 5500], color=YELLOW, lw=1.8, zorder=3)
        label(ax, (xm + 80, -5000), "walked %.1f m" % (walked / 1000), color=YELLOW, ha="left", size=8.5)
    bh.draw_robot(ax, (-5000, 4975, -np.pi / 2), ORANGE, 400)
    label(ax, (-5000, 4975 - 900), "back from\na penalty", size=8.5)
    label(ax, (4300, 3500), "no sample may\nbe in the dark part", size=9)
    save(fig, "side_information.png")


# ---------------------------------------------------------------- 10. sensor resetting
def fig_resetting():
    rng = np.random.default_rng(2)
    true = np.array([-2600.0, 1400.0, np.deg2rad(-30)])
    wrong = np.array([-600.0, -2500.0, np.deg2rad(40)])
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    obs = [true + rng.normal(0, [330, 330, 0.12]) for _ in range(8)]
    for a in ax:
        field(a)
    a = ax[0]
    for o in obs:
        bh.draw_robot(a, o, YELLOW, 330, alpha=0.85, lw=0.4)
        bh.draw_robot(a, (-o[0], -o[1], o[2] + np.pi), RED, 330, alpha=0.55, lw=0.4)
    samples = [wrong + rng.normal(0, [300, 300, 0.1]) for _ in range(12)]
    for s in samples:
        bh.draw_robot(a, s, BLUE, 330, lw=0.4)
    label(a, true[:2] + [0, 1250], "8 poses from the\ncircle and its line", color=YELLOW, size=9)
    label(a, -true[:2] + [900, -1150], "their mirror twins", color=RED, size=9)
    label(a, wrong[:2] + [-300, -1150], "the 12 samples", size=9)
    a.set_title("the buffer disagrees with the samples", fontsize=10)
    a = ax[1]
    centre = np.mean(obs, 0)
    for s in samples[:-1]:
        bh.draw_robot(a, s, BLUE, 330, lw=0.4)
    bh.draw_robot(a, centre, YELLOW, 420)
    bh.draw_cov(a, centre, np.diag([500 ** 2, 500 ** 2]), YELLOW, n_std=1, lw=1.5, zorder=4)
    arrow(a, samples[-1][:2], centre[:2] + [330, -420], color="white", lw=1.4, connectionstyle="arc3,rad=-0.3")
    label(a, centre[:2] + [0, 1000], "the least valid sample\nis started again here", size=9)
    a.set_title("one sample is replaced", fontsize=10)
    save(fig, "resetting.png")


if __name__ == "__main__":
    fig_line_tells()
    fig_ukf()
    fig_association()
    hist = simulate()
    fig_convergence(hist)
    fig_validity(hist)
    fig_cycle()
    fig_circle_pose()
    fig_mirror_map()
    fig_resampling()
    fig_side()
    fig_resetting()
