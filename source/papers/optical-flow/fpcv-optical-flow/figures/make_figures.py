"""Figures for the optical flow walkthrough. All are toy drawings, not lecture slides.

Run from the repository root:
    uv run --with matplotlib --with numpy --with scipy \
        source/papers/optical-flow/fpcv-optical-flow/figures/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from lk_minimal import coarse_to_fine, derivatives, halve, lucas_kanade, warp  # noqa: E402

BLUE, ORANGE, GREEN = "#3b6fb6", "#e08a2c", "#3f9b6b"
GREY, RED, PURPLE = "#8a8f98", "#c0392b", "#7d5ba6"
INK = "#2b2f36"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "savefig.dpi": 170,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def arrow(ax, a, b, color=INK, lw=1.6, ms=12, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, shrinkA=0, shrinkB=0, **kw))


def blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- toy data
def texture(shape, seed, scales=(1.5, 4, 10)):
    rng = np.random.default_rng(seed)
    t = sum(gaussian_filter(rng.standard_normal(shape), s) * s for s in scales)
    return (t - t.min()) / (t.max() - t.min())


def shift(I, dx, dy, order=3):
    yy, xx = np.mgrid[: I.shape[0], : I.shape[1]].astype(float)
    return map_coordinates(I, [yy - dy, xx - dx], order=order, mode="reflect")


def scene(d_far, d_near, N=256):
    """Camera moves sideways: a far textured wall and a near 'tree'. Returns frames and true u."""
    far = 0.35 + 0.6 * texture((N, N), 1)
    near = 0.08 + 0.75 * texture((N, N), 2, scales=(1.5, 3, 6))
    yy, xx = np.mgrid[:N, :N]
    mask = ((xx - 90) ** 2 + (yy - 95) ** 2 < 58 ** 2) | ((abs(xx - 90) < 16) & (yy > 95))
    mask = gaussian_filter(mask.astype(float), 1.0)
    frames = []
    for t in (0, 1):
        m = shift(mask, d_near * t, 0, order=1)
        frames.append((1 - m) * shift(far, d_far * t, 0) + m * shift(near, d_near * t, 0))
    u_true = np.where(mask > 0.5, d_near, d_far)
    return frames[0], frames[1], u_true, mask > 0.5


def house(dx, dy, N=200, noise=0.002):
    """Flat sky, a roof edge, a textured ground. The whole picture moves by (dx, dy)."""
    yy, xx = np.mgrid[:N, :N].astype(float)
    img = np.full((N, N), 0.82)
    roof = (yy > 150 - 0.75 * xx) & (yy > 0.75 * xx - 10) & (yy < 110)
    img[roof] = 0.30
    img[(yy >= 110) & (abs(xx - 107) < 62) & (yy < 140)] = 0.55
    ground = 0.1 + 0.8 * texture((N, N), 5, scales=(1.2, 2.5, 5))
    img[yy >= 140] = ground[yy >= 140]
    img = gaussian_filter(img, 1.5)
    rng = np.random.default_rng(9)
    I1 = img + noise * rng.standard_normal(img.shape)
    I2 = shift(img, dx, dy) + noise * rng.standard_normal(img.shape)
    return I1, I2


# ---------------------------------------------------------------- figures
def fig_motion_field():
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    blank(ax)
    ax.set_xlim(-1.2, 12.6)
    ax.set_ylim(-2.2, 3.7)
    ax.set_aspect("equal")
    f = 2.0
    ax.plot([-0.6, 12.2], [0, 0], color=GREY, lw=0.8, ls=(0, (4, 3)))
    ax.text(12.3, 0, "z", va="center", color=GREY)
    ax.plot(0, 0, "o", color=INK, ms=7)
    ax.text(0, -0.35, "pinhole", ha="center", va="top", fontsize=9)
    ax.plot([f, f], [-1.6, 3.1], color=INK, lw=2.2)
    ax.text(f, 3.2, "image plane", ha="center", va="bottom", fontsize=9)
    ax.annotate("", (f, -1.9), (0, -1.9), arrowprops=dict(arrowstyle="<->", color=GREY))
    ax.text(f / 2, -2.0, "f", ha="center", va="top", color=GREY)

    for Z, col, name in ((5.0, ORANGE, "near point"), (10.0, PURPLE, "far point")):
        y0, vy = 1.3 * Z / 5.0 * 0 + 1.2, 1.5
        p0, p1 = np.array([Z, y0]), np.array([Z, y0 + vy])
        for p in (p0, p1):
            ax.plot([0, p[0]], [0, p[1]], color=col, lw=0.9, alpha=0.55)
        ax.plot(*p0, "o", color=col, ms=7)
        arrow(ax, p0, p1, color=col, lw=2.2)
        ax.text(Z + 0.2, y0 + vy / 2, r"$\mathbf{v}_o$", color=col, va="center", fontsize=12)
        ax.text(Z, y0 - 0.25, name, ha="center", va="top", fontsize=9, color=col)
        i0, i1 = p0 * f / Z, p1 * f / Z
        off = -0.13 if Z == 5.0 else 0.13
        arrow(ax, (f + off, i0[1]), (f + off, i1[1]), color=col, lw=2.6, ms=10)
    ax.text(f - 0.35, 0.9, r"$\mathbf{v}_i$", ha="right", va="center", fontsize=12)
    arrow(ax, (0, 0), (5.0, 1.2), color=INK, lw=1.0, ms=9)
    ax.text(3.3, 0.45, r"$\mathbf{r}_o$", fontsize=12)
    save(fig, "motion_field.png")


def fig_flow_toy():
    I1, I2, u_true, mask = scene(3.0, 9.0)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    for ax, im, t in zip(axes, (I1, I2, I1), ("frame at t", r"frame at t + $\delta$t", "optical flow")):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1, alpha=0.45 if t == "optical flow" else 1)
        blank(ax)
        ax.set_title(t, fontsize=10)
    g = np.arange(16, 256, 24)
    X, Y = np.meshgrid(g, g)
    U = u_true[Y, X]
    near = mask[Y, X]
    for sel, col in ((near, ORANGE), (~near, BLUE)):
        axes[2].quiver(X[sel], Y[sel], U[sel], 0 * U[sel], color=col, angles="xy",
                       scale_units="xy", scale=0.5, width=0.009)
    save(fig, "flow_toy.png")


def sphere_img(light, n=220):
    y, x = np.mgrid[-1.15:1.15:n * 1j, -1.15:1.15:n * 1j]
    r2 = x * x + y * y
    z = np.sqrt(np.clip(1 - r2, 0, None))
    l = np.array(light, float)
    l /= np.linalg.norm(l)
    shade = np.clip(x * l[0] - y * l[1] + z * l[2], 0, None)
    return np.where(r2 <= 1, 0.12 + 0.88 * shade, np.nan)


def fig_not_equal():
    fig = plt.figure(figsize=(10.4, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8], wspace=0.12)
    cmap = plt.cm.gray.copy()
    cmap.set_bad("white")

    def pair(sub, lights, title):
        inner = sub.subgridspec(1, 2, wspace=0.02)
        out = []
        for k, lt in enumerate(lights):
            ax = fig.add_subplot(inner[k])
            ax.imshow(sphere_img(lt), cmap=cmap, vmin=0, vmax=1, extent=(-1.15, 1.15, -1.15, 1.15))
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.75, 1.85)
            blank(ax)
            ax.text(0, -1.45, "t" if k == 0 else r"t + $\delta$t", ha="center", fontsize=9.5)
            lx, ly = 1.35 * lt[0] / np.hypot(lt[0], lt[1]) * 0.95, 1.5
            ax.plot(lt[0] * 1.6, 1.55, "o", color="#f2c230", ms=11, mec=INK, mew=0.6)
            out.append(ax)
        out[0].set_title(title, fontsize=10, loc="left")
        return out

    a = pair(gs[0], [(-0.6, 0.8, 0.7)] * 2, "sphere turns, light is fixed")
    for ax in a:
        for yy in (-0.45, 0.0, 0.45):
            w = np.sqrt(1 - yy * yy) * 0.5
            arrow(ax, (-w * 0.6, yy), (w * 0.9, yy), color=ORANGE, lw=1.8, ms=9)
    b = pair(gs[1], [(-0.75, 0.8, 0.7), (0.55, 0.8, 0.7)], "sphere is fixed, light moves")
    arrow(b[1], (-0.75, 0.5), (0.35, 0.5), color=BLUE, lw=1.8, ms=9)
    arrow(b[1], (-0.7, 0.05), (0.3, 0.05), color=BLUE, lw=1.8, ms=9)
    arrow(b[0], (-0.9, 1.55), (-0.2, 1.55), color=INK, lw=1.0, ms=8)

    ax = fig.add_subplot(gs[2])
    blank(ax)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.75, 1.85)
    ax.set_title("barber pole turns", fontsize=10, loc="left")
    clip = Rectangle((-0.55, -1.2), 1.1, 2.6, fc="white", ec="none")
    ax.add_patch(clip)
    for k in range(-4, 9):
        y0 = -1.2 + 0.5 * k
        p = Polygon([(-0.55, y0), (0.55, y0 + 0.8), (0.55, y0 + 1.05), (-0.55, y0 + 0.25)], fc=RED, ec="none")
        p.set_clip_path(clip)
        ax.add_patch(p)
    for y0 in (1.4, -2.4):
        ax.add_patch(Rectangle((-0.7, y0), 1.4, 1.2, fc="white", ec="none", zorder=3))
    ax.add_patch(Rectangle((-0.55, -1.2), 1.1, 2.6, fc="none", ec=INK, lw=1.2, zorder=4))
    arrow(ax, (-0.3, -1.5), (0.4, -1.5), color=ORANGE, lw=2.2, ms=11, zorder=5)
    arrow(ax, (0.85, -0.5), (0.85, 0.6), color=BLUE, lw=2.2, ms=11)
    fig.legend(handles=[plt.Line2D([], [], color=ORANGE, lw=2.5, label="motion field (true motion)"),
                        plt.Line2D([], [], color=BLUE, lw=2.5, label="optical flow (what the image shows)")],
               loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.04))
    save(fig, "not_equal.png")


def fig_brightness_1d():
    def I(x):
        return 0.15 + 0.7 * np.exp(-((x - 4.2) ** 2) / 3.0) + 0.25 * np.exp(-((x - 8.0) ** 2) / 1.2)

    x = np.linspace(0, 11, 600)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, u, title in zip(axes, (0.5, 2.6), ("small motion", "large motion")):
        x0, h = 2.9, 1e-4
        slope = (I(x0 + h) - I(x0 - h)) / (2 * h)
        It = I(x0 - u) - I(x0)
        ax.plot(x, I(x), color=GREY, lw=2, label="I(x, t)")
        ax.plot(x, I(x - u), color=BLUE, lw=2, label=r"I(x, t + $\delta$t)")
        ax.plot([x0 - 0.2, x0 + u + 0.6], [I(x0) - 0.2 * slope, I(x0) + (u + 0.6) * slope], color=ORANGE,
                lw=1.3, ls="--", label="tangent, slope $I_x$")
        ax.plot([x0, x0 + u], [I(x0), I(x0)], color=GREEN, lw=2.4)
        ax.text(x0 + u / 2, I(x0) + 0.025, "u", color=GREEN, ha="center", fontsize=12)
        ax.plot([x0, x0], [I(x0), I(x0) + It], color=RED, lw=2.4)
        ax.text(x0 - 0.22, I(x0) + It / 2, "$I_t$", color=RED, ha="right", va="center", fontsize=12)
        ax.plot([x0, x0], [I(x0), I(x0) + It], "o", color=INK, ms=4)
        ax.set_title(f"{title}: true u = {u}, estimate $-I_t/I_x$ = {-It / slope:.2f}", fontsize=10)
        ax.set_xlabel("x (pixels)")
        ax.set_xlim(0, 11)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("brightness I")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "brightness_1d.png")


def fig_cube():
    fig = plt.figure(figsize=(9.6, 3.4))
    filled = np.ones((2, 2, 2), bool)
    for k, (name, axis) in enumerate((("$I_x$", 0), ("$I_y$", 2), ("$I_t$", 1))):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        col = np.empty((2, 2, 2), object)
        idx = [slice(None)] * 3
        idx[axis] = 0
        col[tuple(idx)] = BLUE
        idx[axis] = 1
        col[tuple(idx)] = ORANGE
        ax.voxels(filled, facecolors=col, edgecolor="white", linewidth=1.5, alpha=0.93)
        ax.set_xlabel("x", labelpad=-12)
        ax.set_ylabel("t", labelpad=-12)
        ax.set_zlabel("y", labelpad=-12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.view_init(elev=20, azim=-58)
        ax.set_box_aspect((1, 1, 1))
        ax.set_title(name, fontsize=13, y=0.96)
    fig.text(0.5, 0.03, "mean of the four orange pixels  minus  mean of the four blue pixels",
             ha="center", fontsize=9.5)
    fig.subplots_adjust(wspace=-0.05, left=0, right=1, top=0.98, bottom=0.06)
    save(fig, "cube.png")


def fig_constraint_line():
    Ix, Iy, It = 0.020, 0.060, -0.030          # one pixel; true flow is (0.6, 0.3)
    true = np.array([0.6, 0.3])
    g = np.array([Ix, Iy])
    un = -It * g / (g @ g)
    d = np.array([-Iy, Ix]) / np.linalg.norm(g)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.set_aspect("equal")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    p0, p1 = un - 1.3 * d, un + 0.75 * d
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=INK, lw=2)
    ax.text(0.86, 0.27, "$I_x u + I_y v + I_t = 0$", fontsize=10, ha="left")
    arrow(ax, (0, 0), un, color=GREEN, lw=2.4)
    arrow(ax, un, true, color=PURPLE, lw=2.4)
    arrow(ax, (0, 0), true, color=ORANGE, lw=2.0)
    ax.plot(*true, "*", color=ORANGE, ms=15, mec=INK, mew=0.5, zorder=5)
    ax.text(un[0] / 2 - 0.06, un[1] / 2 + 0.02, r"$\mathbf{u}_n$", color=GREEN, fontsize=13, ha="right")
    m = (un + true) / 2
    ax.text(m[0] + 0.03, m[1] + 0.06, r"$\mathbf{u}_p$", color=PURPLE, fontsize=13)
    ax.text(true[0] - 0.02, true[1] - 0.2, r"true $\mathbf{u}$", color=ORANGE, fontsize=11)
    c = un * 0.86
    s = 0.07
    n_ = un / np.linalg.norm(un)
    sq = np.array([un - s * n_, un - s * n_ + s * d, un + s * d])
    ax.plot(sq[:, 0], sq[:, 1], color=INK, lw=0.8)
    ax.set_xlim(-0.75, 1.45)
    ax.set_ylim(-0.7, 1.25)
    ax.set_xlabel("u (pixels per frame)")
    ax.set_ylabel("v (pixels per frame)")
    save(fig, "constraint_line.png")


def fig_aperture():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    shape = np.array([[1.2, 4.6], [3.3, 4.6], [5.4, 0.9], [3.3, 0.9]])
    move = np.array([0.75, -0.42])
    for k, ax in enumerate(axes):
        blank(ax)
        ax.set_xlim(0, 7)
        ax.set_ylim(0, 5.6)
        ax.set_aspect("equal")
        ax.add_patch(Polygon(shape, fc="#c9d6ea", ec=BLUE, lw=2))
        ax.add_patch(Polygon(shape + move, fc="none", ec=BLUE, lw=1.6, ls="--"))
        c = np.array([4.45, 2.75])
        if k == 0:
            arrow(ax, c - np.array([1.4, 0]) , c - np.array([1.4, 0]) + move * 1.6, color=ORANGE, lw=2.6, ms=14)
            ax.set_title("whole object: true motion", fontsize=10)
        else:
            r = 0.95
            th = np.linspace(0, 2 * np.pi, 80)
            outer = [(-1, -1), (8, -1), (8, 7), (-1, 7), (-1, -1)]
            hole = [(c[0] + r * np.cos(t), c[1] + r * np.sin(t)) for t in th[::-1]]
            path = MPath(outer + hole, [MPath.MOVETO] + [MPath.LINETO] * 4 + [MPath.MOVETO] + [MPath.LINETO] * 79)
            ax.add_patch(PathPatch(path, fc="#70757d", ec="none", zorder=3))
            ax.add_patch(Circle(c, r, fc="none", ec=INK, lw=1.5, zorder=4))
            e = (shape[2] - shape[1]) / np.linalg.norm(shape[2] - shape[1])
            nrm = np.array([-e[1], e[0]])
            nrm = nrm if nrm @ move > 0 else -nrm
            step = (move @ nrm) * nrm
            for s in (-0.45, 0.0, 0.45):
                base = shape[1] + e * ((c - shape[1]) @ e + s)
                arrow(ax, base, base + step, color=GREEN, lw=2.2, ms=10, zorder=5)
            ax.set_title("through a small window: only the normal flow", fontsize=10)
    save(fig, "aperture.png")


def fig_windows():
    true = (0.6, 0.3)
    I1, I2 = house(*true)
    Ix, Iy, It = derivatives(I1, I2)
    n = 15
    spots = (("sky", (45, 22), BLUE), ("roof edge", (80, 90), ORANGE), ("ground", (140, 170), GREEN))
    fig = plt.figure(figsize=(11.2, 5.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.45, 1, 1, 1], wspace=0.38, hspace=0.42)
    ax0 = fig.add_subplot(gs[:, 0])
    ax0.imshow(I1, cmap="gray", vmin=0, vmax=1)
    blank(ax0)
    for name, (cx, cy), col in spots:
        ax0.add_patch(Rectangle((cx - n / 2, cy - n / 2), n, n, fc="none", ec=col, lw=2.4))
    lim = 0.16
    for k, (name, (cx, cy), col) in enumerate(spots):
        sl = (slice(cy - n // 2, cy + n // 2 + 1), slice(cx - n // 2, cx + n // 2 + 1))
        gx, gy, gt = Ix[sl].ravel(), Iy[sl].ravel(), It[sl].ravel()
        M = np.array([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]])
        lam, vec = np.linalg.eigh(M)
        ax = fig.add_subplot(gs[0, k + 1])
        ax.axhline(0, color=GREY, lw=0.6)
        ax.axvline(0, color=GREY, lw=0.6)
        ax.scatter(gx, gy, s=7, color=col, alpha=0.7, lw=0)
        ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
        ax.add_patch(Ellipse((0, 0), 4 * np.sqrt(lam[1] / n ** 2), 4 * np.sqrt(max(lam[0], 0) / n ** 2), angle=ang,
                             fc="none", ec=INK, lw=1.4))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(lim, -lim)
        ax.set_aspect("equal")
        ax.set_xticks([-0.1, 0, 0.1])
        ax.set_yticks([-0.1, 0, 0.1])
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("$I_x$", labelpad=1)
        ax.set_ylabel("$I_y$", labelpad=-2)
        ax.set_title(f"{name}\n$\\lambda_1$ = {lam[1]:.2g}, $\\lambda_2$ = {lam[0]:.2g}", fontsize=9.5, color=col)

        ax = fig.add_subplot(gs[1, k + 1])
        ax.axhline(0, color=GREY, lw=0.6)
        ax.axvline(0, color=GREY, lw=0.6)
        t = np.array([-9.0, 9.0])
        for j in range(0, n * n, 3):
            g2 = gx[j] ** 2 + gy[j] ** 2
            if g2 < 1e-12:
                continue
            base = -gt[j] * np.array([gx[j], gy[j]]) / g2
            d = np.array([-gy[j], gx[j]]) / np.sqrt(g2)
            ax.plot(base[0] + t * d[0], base[1] + t * d[1], color=col, lw=0.6, alpha=0.45)
        ax.plot(*true, "*", color="white", ms=15, mec=INK, mew=1.2, zorder=5)
        if lam[0] > 1e-4 * n * n:
            sol = np.linalg.solve(M, -np.array([gx @ gt, gy @ gt]))
            ax.plot(*sol, "o", color=RED, ms=5, zorder=6)
        ax.set_xlim(-1.5, 2.5)
        ax.set_ylim(2.3, -1.7)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("u", labelpad=1)
        ax.set_ylabel("v", labelpad=-2)
        print(f"  window {name}: lam1={lam[1]:.4f} lam2={lam[0]:.5f}",
              "sol", np.linalg.solve(M, -np.array([gx @ gt, gy @ gt])).round(2))
    save(fig, "windows.png")


def fig_pyramid():
    I1, I2, _, _ = scene(1.0, 8.0)
    fig, ax = plt.subplots(figsize=(10.4, 3.9))
    blank(ax)
    x = 0
    a, b = I1, I2
    for lev in range(4):
        s = a.shape[0]
        for im, lab in ((a, "t"), (b, r"t + $\delta$t")):
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, extent=(x, x + s, 0, s), interpolation="nearest")
            ax.add_patch(Rectangle((x, 0), s, s, fc="none", ec=INK, lw=0.8))
            if lev == 0:
                ax.text(x + s / 2, s + 6, lab, ha="center", fontsize=9)
            x += s + 6
        mid = x - s - 6
        ax.text(mid - 3, -12, f"{s} x {s}", ha="center", va="top", fontsize=9)
        ax.text(mid - 3, -36, ("tree moves " if lev == 0 else "") + f"{8 // 2 ** lev} px", ha="center", va="top", fontsize=9.5, color=ORANGE)
        x += 30
        if lev < 3:
            arrow(ax, (x - 28, 14), (x - 8, 14), color=GREY, lw=1.2, ms=9)
        a, b = halve(a), halve(b)
    ax.set_xlim(-4, x - 14)
    ax.set_ylim(-58, 276)
    ax.set_aspect("equal")
    save(fig, "pyramid.png")


def fig_coarse_to_fine():
    from lk_minimal import double

    I1, I2, _, _ = scene(1.0, 8.0)
    pyr = [(halve(I1), halve(I2))]
    for _ in range(2):
        pyr.append((halve(pyr[-1][0]), halve(pyr[-1][1])))
    pyr = pyr[::-1]                                              # 32, 64, 128
    fig, ax = plt.subplots(figsize=(10.4, 8.0))
    blank(ax)
    S, F, xlk, xw = 14.0, 9.0, 36.5, 76.0
    ys = [58.0, 30.0, 2.0]

    def thumb(im, x, y, size=S, cmap="gray", vmin=0, vmax=1, ec=INK):
        ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, extent=(x, x + size, y, y + size),
                  interpolation="nearest", aspect="auto", zorder=2)
        ax.add_patch(Rectangle((x, y), size, size, fc="none", ec=ec, lw=1.1, zorder=3))

    def node(x, y, text, col):
        ax.add_patch(Circle((x, y), 3.1, fc=col, ec="none", zorder=4))
        ax.text(x, y, text, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=5)

    u = v = None
    for r, ((A, B), y) in enumerate(zip(pyr, ys)):
        yc, yf = y + S / 2, y - 6.0
        if u is None:
            u, v, Bw = np.zeros_like(A), np.zeros_like(A), B
        else:
            u, v = double(u, A.shape), double(v, A.shape)
            Bw = warp(B, u, v)
        du, dv, _ = lucas_kanade(A, Bw, 9)
        u, v = u + du, v + dv
        thumb(A, 2, y)
        thumb(B, 85, y)
        ax.text(0.7, yc, f"{A.shape[0]} x {A.shape[0]}", rotation=90, ha="center", va="center", fontsize=8.5, color=GREY)
        if r == 0:
            ax.text(2 + S / 2, y + S + 1, "t", ha="center", fontsize=9.5)
            ax.text(85 + S / 2, y + S + 1, r"t + $\delta$t", ha="center", fontsize=9.5)
            arrow(ax, (85, yc), (xlk + 3.1, yc), lw=1.3)
        else:
            node(xw, yc, "warp", PURPLE)
            arrow(ax, (85, yc), (xw + 3.1, yc), lw=1.3)
            thumb(Bw, 55, y, ec=PURPLE)
            arrow(ax, (xw - 3.1, yc), (55 + S, yc), lw=1.3)
            arrow(ax, (55, yc), (xlk + 3.1, yc), lw=1.3)
        arrow(ax, (2 + S, yc), (xlk - 3.1, yc), lw=1.3)
        node(xlk, yc, "LK", BLUE)
        fx = 44.0
        if r == 0:
            ax.plot([xlk, xlk], [yc - 3.1, yf], color=ORANGE, lw=1.6)
            arrow(ax, (xlk, yf), (fx, yf), color=ORANGE, lw=1.6)
        else:
            arrow(ax, (xlk, yc - 3.1), (xlk, yf + 3.1), color=ORANGE, lw=1.6)
            node(xlk, yf, "+", ORANGE)
            arrow(ax, (xlk + 3.1, yf), (fx, yf), color=ORANGE, lw=1.6)
        thumb(u, fx, yf - F / 2, size=F, cmap="YlOrRd", vmin=0, vmax=2 ** r, ec=ORANGE)
        if r < 2:
            yn = ys[r + 1] + S / 2
            ax.plot([fx + F, xw, xw], [yf, yf, yn + 4.4], color=ORANGE, lw=1.6, zorder=1)
            arrow(ax, (xw, yn + 4.6), (xw, yn + 3.1), color=ORANGE, lw=1.6)
            ax.text(xw + 1.2, yf + 0.9, "x 2", fontsize=9.5, color=ORANGE)
            yb, yp = yf - F / 2 - 1.6, ys[r + 1] - 6.0
            ax.plot([fx + F / 2, fx + F / 2, 25, 25], [yf - F / 2, yb, yb, yp], color=ORANGE, lw=1.6, zorder=1)
            arrow(ax, (25, yp), (xlk - 3.1, yp), color=ORANGE, lw=1.6)
        ax.text(fx + F + 1.2, yf - 3.0, "flow so far" if r < 2 else "final flow", fontsize=9, color=ORANGE, va="center")
    ax.set_xlim(0, 100)
    ax.set_ylim(-9.5, 76)
    save(fig, "coarse_to_fine.png")


def fig_large_motion():
    I1, I2, u_true, mask = scene(1.0, 8.0)
    u1 = lucas_kanade(I1, I2, 9)[0]
    u4 = coarse_to_fine(I1, I2, 4, 9)[0]
    inner = np.zeros_like(mask)
    inner[20:-20, 20:-20] = True
    stats = {}
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 1, 1], wspace=0.08))
    axes[0].imshow(I1, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("frame at t", fontsize=10)
    for ax, uu, name in zip(axes[1:], (u_true, u1, u4), ("true u", "one level", "pyramid, 4 levels")):
        im = ax.imshow(uu, cmap="YlOrRd", vmin=0, vmax=9)
        ax.set_title(name, fontsize=10)
        stats[name] = (np.abs(uu - u_true)[mask & inner].mean(), np.abs(uu - u_true)[~mask & inner].mean(),
                       uu[mask & inner].mean(), np.median(np.abs(uu - u_true)[~mask & inner]))
    for ax in axes:
        blank(ax)
    cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015)
    cb.set_label("u (pixels)", fontsize=9)
    for k, val in stats.items():
        print(f"  {k}: mean |u err| tree {val[0]:.2f}, wall {val[1]:.2f}; mean u tree {val[2]:.2f}, median |u err| wall {val[3]:.2f}")
    save(fig, "large_motion.png")


def fig_template():
    true = (5, 3)
    I1, I2 = house(*true, noise=0.0)
    n, R = 15, 12
    spots = (("ground", (140, 170), GREEN), ("roof edge", (80, 90), ORANGE))
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), gridspec_kw=dict(wspace=0.42))
    axes[0].imshow(I1, cmap="gray", vmin=0, vmax=1)
    blank(axes[0])
    axes[0].set_title("frame at t, two templates", fontsize=10)
    for ax, (name, (cx, cy), col) in zip(axes[1:], spots):
        axes[0].add_patch(Rectangle((cx - n / 2, cy - n / 2), n, n, fc="none", ec=col, lw=2.4))
        T = I1[cy - 7: cy + 8, cx - 7: cx + 8]
        ssd = np.zeros((2 * R + 1, 2 * R + 1))
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                ssd[dy + R, dx + R] = ((I2[cy + dy - 7: cy + dy + 8, cx + dx - 7: cx + dx + 8] - T) ** 2).sum()
        im = ax.imshow(ssd, cmap="viridis_r", extent=(-R - 0.5, R + 0.5, R + 0.5, -R - 0.5))
        near = (ssd < ssd.min() + 0.02 * (ssd.max() - ssd.min())).sum()
        ax.plot(*true, "*", color="white", ms=14, mec=INK, mew=1.0)
        ax.set_title(f"{name}: {near} near-best positions", fontsize=10, color=col)
        ax.set_xlabel("shift in x (pixels)")
        ax.set_ylabel("shift in y (pixels)", labelpad=-4) if name == "ground" else None
        ax.spines[:].set_visible(True)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("sum of squared differences", fontsize=8) if name != "ground" else None
        cb.ax.tick_params(labelsize=7)
        print(f"  template {name}: near-best {near}")
    save(fig, "template.png")


if __name__ == "__main__":
    only = sys.argv[1:]
    if only:
        for name in only:
            globals()["fig_" + name]()
        sys.exit()
    fig_motion_field()
    fig_flow_toy()
    fig_not_equal()
    fig_brightness_1d()
    fig_cube()
    fig_constraint_line()
    fig_aperture()
    fig_windows()
    fig_pyramid()
    fig_coarse_to_fine()
    fig_large_motion()
    fig_template()
