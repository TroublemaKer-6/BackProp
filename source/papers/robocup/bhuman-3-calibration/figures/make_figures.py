"""Figures for the B-Human camera calibration walkthrough.

All figures are my own drawings, computed with the toy port in ../../bhuman_toy.py.
Run from the repository root:
    uv run --with matplotlib --with numpy \
        source/papers/robocup/bhuman-3-calibration/figures/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon, Rectangle, Wedge

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
import bhuman_toy as bh  # noqa: E402

BLUE, ORANGE, GREEN = "#3b6fb6", "#e08a2c", "#3f9b6b"
GREY, RED, INK, YELLOW = "#8a8f98", "#c0392b", "#2b2f36", "#f2c94c"
GRASS = "#3f8f55"
LINE_COL = {"I": "#ff9f43", "J": "#4fc3f7", "K": "#f06292", "L": "#fff176"}
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "savefig.dpi": 170,
                     "savefig.bbox": "tight"})

GOAL_AREA = {"I": [(bh.X_GOAL_LINE, -bh.Y_GOAL_AREA), (bh.X_GOAL_AREA, -bh.Y_GOAL_AREA)],
             "J": [(bh.X_GOAL_AREA, -bh.Y_GOAL_AREA), (bh.X_GOAL_AREA, bh.Y_GOAL_AREA)],
             "K": [(bh.X_GOAL_LINE, -bh.Y_GOAL_AREA), (bh.X_GOAL_LINE, bh.Y_GOAL_AREA)],
             "L": [(bh.X_GOAL_LINE, bh.Y_GOAL_AREA), (bh.X_GOAL_AREA, bh.Y_GOAL_AREA)]}
TRUE = np.deg2rad([2.0, -3.0, -1.5, 2.0])       # camera roll, camera tilt, body roll, body tilt
POS, TARGET = np.array([3300.0, -2600.0]), np.array([6500.0, 0.0])
PANS, TILTS = [0.0, -0.9, 0.9], [0.34, 0.26, 0.26]


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def arrow(ax, a, b, color=INK, lw=1.6, ms=12, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, shrinkA=0, shrinkB=0, **kw))


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scenario(noise=0.5, seed=1):
    """The three views of the toy calibration run: (camera, pose, clicked pixels)."""
    rng = np.random.default_rng(seed)
    out = []
    for pan, tilt in zip(PANS, TILTS):
        heading = np.arctan2(*(TARGET - POS)[::-1]) - pan
        pose = (*POS, heading)
        cam = bh.Camera(pan=pan, tilt=tilt)
        cam.set_calibration((TRUE[0], TRUE[1], 0), (TRUE[2], TRUE[3]))
        px = {k: cam.robot_to_image(bh.to_robot(pose, np.array(v))) + rng.normal(0, noise, (2, 2))
              for k, v in GOAL_AREA.items()}
        out.append((cam, pose, px))
    return out


def optimise(views, n=40):
    samples = [(c, px) for c, _, px in views]
    p, hist, errs, deltas = np.zeros(4), [np.zeros(4)], [], []
    errs.append(bh.calibration_residuals(p, samples).mean())
    for _ in range(n):
        p, d = bh.gauss_newton_step(p, samples)
        hist.append(p.copy())
        deltas.append(d)
        errs.append(bh.calibration_residuals(p, samples).mean())
    best = hist[int(np.argmin(errs))]
    return np.array(hist), np.array(errs), np.array(deltas), best


# ---------------------------------------------------------------- 1. why a small angle matters
def fig_tilt_error():
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.0), gridspec_kw={"width_ratios": [2.3, 1]})
    a = ax[0]
    h, err = 1060.0, np.deg2rad(2)
    a.add_patch(Rectangle((-600, -620), 8600, 620, color=GRASS))
    # robot
    a.plot([0, 0], [0, 560], color=INK, lw=5, solid_capstyle="round")
    a.plot([0, 40], [560, 980], color=INK, lw=7, solid_capstyle="round")
    a.add_patch(Circle((60, h), 105, color=INK))
    a.add_patch(Rectangle((120, h - 35), 80, 70, color=ORANGE, zorder=5))
    cam = np.array([160.0, h])
    for d, col in ((2000.0, BLUE), (5000.0, RED)):
        ang = np.arctan(h / d)
        d2 = h / np.tan(ang - err)
        a.plot([cam[0], cam[0] + d], [h, 0], color=col, lw=1.8)
        a.plot([cam[0], cam[0] + d2], [h, 0], color=col, lw=1.4, ls="--")
        a.plot(cam[0] + d, 0, "o", color="white", ms=8, mec=col, mew=2, zorder=6)
        a.plot(cam[0] + d2, 0, "x", color=col, ms=9, mew=2.2, zorder=6)
        a.annotate("", (cam[0] + d2, -210), (cam[0] + d, -210),
                   arrowprops=dict(arrowstyle="<->", color="white", lw=1.4))
        a.text(cam[0] + (d + d2) / 2, -430, f"{(d2 - d) / 10:.0f} cm", color="white", ha="center", va="center",
               fontsize=11)
    a.add_patch(Wedge(cam, 1500, -np.degrees(np.arctan(h / 5000)), -np.degrees(np.arctan(h / 5000) - err),
                      color=RED, alpha=0.35))
    a.text(1900, 820, "2°", color=RED, fontsize=10)
    a.set_xlim(-600, 8000)
    a.set_ylim(-620, 1450)
    a.set_aspect("equal")
    bare(a)
    a.set_title("side view: the same 2° error, near and far", fontsize=10)
    a = ax[1]
    d = np.linspace(500, 7000, 200)
    for e, col in ((1, BLUE), (2, ORANGE), (3, RED)):
        y = h / np.tan(np.arctan(h / d) - np.deg2rad(e)) - d
        a.plot(d / 1000, y / 1000, color=col, lw=2.2)
        a.text(7.08, min(y[-1] / 1000, 3.4), f"{e}°", color=col, va="center", fontsize=10)
    a.set_ylim(0, 3.5)
    a.set_xlim(0.5, 7.6)
    a.set_xlabel("true distance of the point (m)")
    a.set_ylabel("error on the ground (m)")
    a.grid(alpha=0.25)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    save(fig, "tilt_error.png")


# ---------------------------------------------------------------- 2. where the four corrections act
def _stick(ax, body, cam, color, lw, alpha=1.0, zorder=3, side=True):
    """A stick robot. Side view: x forward. Front view: x is the robot's left."""
    hip = np.array([0.0, 560.0])
    R = bh.rot2(-body)
    neck = hip + R @ np.array([0.0, 440.0])
    head = neck + R @ np.array([30.0 if side else 0.0, 110.0])
    if side:
        ax.plot([0, 0], [0, hip[1]], color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder)
    else:
        for s in (-1, 1):
            ax.plot([s * 110, s * 90], [0, hip[1]], color=color, lw=lw, alpha=alpha, solid_capstyle="round",
                    zorder=zorder)
        sh = neck + R @ np.array([0.0, -40.0])
        ax.plot([sh[0] - R[0, 0] * 190, sh[0] + R[0, 0] * 190], [sh[1] - R[1, 0] * 190, sh[1] + R[1, 0] * 190],
                color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder)
    ax.plot([hip[0], neck[0]], [hip[1], neck[1]], color=color, lw=lw * 1.4, alpha=alpha, solid_capstyle="round",
            zorder=zorder)
    ax.add_patch(Circle(head, 105, color=color, alpha=alpha, zorder=zorder))
    Rc = bh.rot2(-(body + cam))
    if side:
        c = head + R @ np.array([110.0, 0.0])
        box = np.array([[-45, -38], [45, -38], [45, 38], [-45, 38]]) @ Rc.T + c
    else:
        c = head
        box = np.array([[-48, -34], [48, -34], [48, 34], [-48, 34]]) @ Rc.T + c
    return hip, c, box, Rc


def fig_chain():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
    ex, exc = np.deg2rad(11), np.deg2rad(12)
    PALE = "#c9ccd2"
    # side view: the tilts move the point where the viewing ray meets the ground
    a = ax[0]
    a.add_patch(Rectangle((-500, -120), 3300, 120, color=GRASS))
    _, c0, box0, _ = _stick(a, 0, 0, PALE, 5, zorder=1)
    a.add_patch(Polygon(box0, color=PALE, zorder=2))
    hip, c, _, _ = _stick(a, ex, 0, INK, 5)
    box = np.array([[-48, -36], [48, -36], [48, 36], [-48, 36]]) @ bh.rot2(-(ex + exc)).T + c
    a.add_patch(Polygon(box, color=ORANGE, zorder=6))
    look = 0.2
    hits = []
    for ang, col, cc in ((0, PALE, c0), (ex, INK, c), (ex + exc, ORANGE, c)):
        d = np.array([np.cos(-ang - look), np.sin(-ang - look)])
        t = cc[1] / -d[1]
        a.plot([cc[0], cc[0] + d[0] * t], [cc[1], 0], color=col, lw=1.6, zorder=4)
        a.plot(cc[0] + d[0] * t, 0, "o", color=col, ms=8, mec="white", mew=1.2, zorder=8, clip_on=False)
    a.add_patch(Wedge(c, 620, -np.degrees(ex + look), -np.degrees(look), color=BLUE, alpha=0.45, zorder=3))
    a.add_patch(Wedge(c, 620, -np.degrees(ex + exc + look), -np.degrees(ex + look), color=ORANGE, alpha=0.5,
                      zorder=3))
    a.add_patch(Wedge(hip, 330, 90 - np.degrees(ex), 90, color=BLUE, alpha=0.6, zorder=7))
    a.plot(*hip, "o", color=BLUE, ms=9, zorder=8)
    a.text(-260, 760, "body", color=BLUE, fontsize=11, ha="center")
    a.text(330, 1290, "camera", color=ORANGE, fontsize=11, ha="center")
    a.set_xlim(-500, 2800)
    a.set_ylim(-120, 1400)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from the side: the two tilts", fontsize=10)
    # front view: the rolls turn the horizon of the image
    a = ax[1]
    a.add_patch(Rectangle((-1100, -120), 2200, 120, color=GRASS))
    _stick(a, 0, 0, PALE, 5, side=False, zorder=1)
    hip, c, _, _ = _stick(a, ex, 0, INK, 5, side=False)
    for ang, col, L in ((0, PALE, 520), (ex, INK, 470), (ex + exc, ORANGE, 420)):
        d = np.array([np.cos(-ang), np.sin(-ang)]) * L
        a.plot([c[0] - d[0], c[0] + d[0]], [c[1] - d[1], c[1] + d[1]], color=col, lw=2, zorder=5 if ang else 2)
    box = np.array([[-62, -44], [62, -44], [62, 44], [-62, 44]]) @ bh.rot2(-(ex + exc)).T + c
    a.add_patch(Polygon(box, color=ORANGE, zorder=6))
    a.add_patch(Wedge(c, 400, -np.degrees(ex), 0, color=BLUE, alpha=0.45, zorder=3))
    a.add_patch(Wedge(c, 400, -np.degrees(ex + exc), -np.degrees(ex), color=ORANGE, alpha=0.5, zorder=3))
    a.add_patch(Wedge(hip, 330, 90 - np.degrees(ex), 90, color=BLUE, alpha=0.6, zorder=7))
    a.plot(*hip, "o", color=BLUE, ms=9, zorder=8)
    a.set_xlim(-1100, 1100)
    a.set_ylim(-120, 1400)
    a.set_aspect("equal")
    bare(a)
    a.set_title("from the front: the two rolls", fontsize=10)
    save(fig, "chain.png")


# ---------------------------------------------------------------- 3. the four lines
def _goal_crop(ax, lw=2.2):
    bh.draw_field(ax, lw=lw, grass=GRASS)
    ax.set_xlim(2300, 7700)
    ax.set_ylim(-3500, 3000)


def fig_clicks(views):
    cam, pose, px = views[0]
    img = bh.render(cam, pose, seed=3)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.33, 1]})
    a = ax[0]
    a.imshow(img)
    off = {"I": (0, 30), "J": (0, 26), "K": (0, -22), "L": (-34, 0)}
    for k, p in px.items():
        a.plot(p[:, 0], p[:, 1], color=LINE_COL[k], lw=2.4, alpha=0.9)
        a.plot(p[:, 0], p[:, 1], "o", color=LINE_COL[k], ms=9, mec=INK, mew=1.2)
        m = p.mean(0) + off[k]
        a.text(*m, k, color=INK, fontsize=12, fontweight="bold", ha="center", va="center",
               bbox=dict(boxstyle="round,pad=0.22", fc=LINE_COL[k], ec="none"))
    a.set_xlim(0, cam.W)
    a.set_ylim(cam.H, 0)
    bare(a)
    a.set_title("the camera image, with the eight clicks", fontsize=10)
    a = ax[1]
    _goal_crop(a)
    off = {"I": (0, 330), "J": (-330, 0), "K": (330, 0), "L": (0, -330)}
    for k, v in GOAL_AREA.items():
        v = np.array(v)
        a.plot(v[:, 0], v[:, 1], color=LINE_COL[k], lw=5, solid_capstyle="round", zorder=3)
        m = v.mean(0) + off[k]
        a.text(*m, k, color=INK, fontsize=12, fontweight="bold", ha="center", va="center",
               bbox=dict(boxstyle="round,pad=0.22", fc=LINE_COL[k], ec="none"), zorder=4)
    bh.draw_robot(a, pose, ORANGE, 330)
    a.annotate("", (bh.X_GOAL_AREA + 40, 2350), (bh.X_GOAL_LINE - 40, 2350),
               arrowprops=dict(arrowstyle="<->", color="white", lw=1.3))
    a.text(6500, 2620, "950 mm", color="white", ha="center", fontsize=9)
    a.annotate("", (5500, -1930), (5500, 1930), arrowprops=dict(arrowstyle="<->", color="white", lw=1.3))
    a.text(5330, 0, "3950 mm", color="white", ha="center", va="center", fontsize=9, rotation=90)
    a.set_title("the same four lines on the field", fontsize=10)
    save(fig, "clicks.png")


# ---------------------------------------------------------------- 4. the three head poses
def fig_views(views):
    fig, ax = plt.subplots(2, 3, figsize=(11.5, 5.6), gridspec_kw={"height_ratios": [1.25, 1]})
    names = ["head straight", "head 52° to the right", "head 52° to the left"]
    for i, (cam, pose, px) in enumerate(views):
        a = ax[0, i]
        a.imshow(bh.render(cam, pose, ss=2, seed=4 + i))
        for k, p in px.items():
            a.plot(p[:, 0], p[:, 1], color=LINE_COL[k], lw=2)
            a.plot(p[:, 0], p[:, 1], "o", color=LINE_COL[k], ms=6, mec=INK, mew=0.9)
        a.set_xlim(0, cam.W)
        a.set_ylim(cam.H, 0)
        bare(a)
        a.set_title(f"{i + 1}. {names[i]}", fontsize=10)
        a = ax[1, i]
        _goal_crop(a, lw=1.6)
        a.set_xlim(1600, 7700)
        look = pose[2] + PANS[i]
        half = np.deg2rad(79.2 / 2)
        a.add_patch(Wedge(POS, 4300, np.degrees(look - half), np.degrees(look + half), color=YELLOW, alpha=0.28,
                          zorder=2))
        bh.draw_robot(a, pose, ORANGE, 420)
        arrow(a, POS, POS + 1500 * np.array([np.cos(pose[2]), np.sin(pose[2])]), color=ORANGE, lw=2.2, zorder=6)
        arrow(a, POS, POS + 1500 * np.array([np.cos(look), np.sin(look)]), color=YELLOW, lw=2.2, zorder=7)
    save(fig, "three_views.png")


# ---------------------------------------------------------------- 5. the residuals as a picture
def fig_residuals(views, best):
    fig, ax = plt.subplots(2, 3, figsize=(11.5, 8.6))
    for row, (params, col, name) in enumerate(((np.zeros(4), RED, "before: all corrections are zero"),
                                               (best, YELLOW, "after the optimisation"))):
        for i, (cam, pose, px) in enumerate(views):
            a = ax[row, i]
            bh.draw_field(a, lw=4.5, grass=GRASS, color="#ffffff")
            c = bh.Camera(pan=PANS[i], tilt=TILTS[i])
            c.set_calibration((params[0], params[1], 0), (params[2], params[3]))
            for k, p in px.items():
                g = bh.to_field(pose, c.image_to_robot(p))
                a.plot(g[:, 0], g[:, 1], color=col, lw=2.2, zorder=4)
                a.plot(g[:, 0], g[:, 1], "o", color=col, ms=5, zorder=5, mec=INK, mew=0.7)
            a.set_xlim(3700, 8000)
            a.set_ylim(-2900, 2900)
            if i == 0:
                a.text(3520, 0, name, color=INK, fontsize=10, va="center", ha="right", rotation=90)
            a.set_title(f"view {i + 1}", fontsize=10) if row == 0 else None
    cam.set_calibration((TRUE[0], TRUE[1], 0), (TRUE[2], TRUE[3]))
    save(fig, "residuals.png")


# ---------------------------------------------------------------- 6. convergence
def fig_convergence(hist, errs, deltas):
    n = 16
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.7), gridspec_kw={"width_ratios": [1.3, 1]})
    a = ax[0]
    names = ["camera roll", "camera tilt", "body roll", "body tilt"]
    cols = [ORANGE, RED, BLUE, GREEN]
    for j in range(4):
        a.axhline(np.rad2deg(TRUE[j]), color=cols[j], lw=1, ls="--", alpha=0.7)
        a.plot(np.rad2deg(hist[:n + 1, j]), "-o", color=cols[j], lw=2, ms=4)
        a.text(n + 0.3, np.rad2deg(hist[n, j]) + (0.14, 0, 0, -0.14)[j], names[j], color=cols[j], va="center", fontsize=9)
    a.set_xlim(0, n + 4.2)
    a.set_xticks(range(0, n + 1, 2))
    a.set_xlabel("Gauss-Newton step (one per camera frame)")
    a.set_ylabel("correction (degrees)")
    a.grid(alpha=0.25)
    a = ax[1]
    a.semilogy(errs[:n + 1], "-o", color=INK, lw=2, ms=4)
    a.set_xlabel("Gauss-Newton step")
    a.set_ylabel("mean residual", color=INK)
    a.set_xticks(range(0, n + 1, 2))
    a.grid(alpha=0.25, which="both")
    b = a.twinx()
    b.semilogy(range(1, n + 1), deltas[:n], "-s", color=GREY, lw=1.5, ms=3)
    b.axhline(5e-5, color=GREY, ls=":", lw=1.2)
    b.set_ylabel("size of the step  Σ|s|", color=GREY)
    for x in ax:
        x.spines["top"].set_visible(False)
    ax[0].spines["right"].set_visible(False)
    save(fig, "convergence.png")


if __name__ == "__main__":
    views = scenario()
    hist, errs, deltas, best = optimise(views)
    print("true      ", np.rad2deg(TRUE).round(2))
    print("found     ", np.rad2deg(best).round(2), "at step", int(np.argmin(errs)))
    print("errors    ", errs[[0, 1, 2, 3, 5, 10, 20, 40]].round(4))
    print("deltas    ", deltas[[0, 1, 2, 3, 5, 10, 20, 39]].round(6))
    r0 = bh.calibration_residuals(np.zeros(4), [(c, px) for c, _, px in views])
    print("residuals at zero", r0.round(2))
    for c, _, _ in views:
        c.set_calibration((TRUE[0], TRUE[1], 0), (TRUE[2], TRUE[3]))
    fig_tilt_error()
    fig_chain()
    fig_clicks(views)
    fig_views(views)
    fig_residuals(views, best)
    fig_convergence(hist, errs, deltas)
