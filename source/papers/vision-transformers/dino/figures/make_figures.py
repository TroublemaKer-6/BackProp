"""Figures for the DINO walkthrough. All of them are toy illustrations made
for these notes; none is copied from the paper. The results plot uses numbers
from the paper's Tables 1 and 2.

Run from the repository root:

    uv run --with matplotlib --with numpy \
        source/papers/vision-transformers/dino/figures/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY, RED = "#3b6fb6", "#e08a2c", "#3f9b6b", "#8a8f98", "#c0392b"
PURPLE = "#7d5ba6"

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
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------
def toy_image(n=192):
    """An n x n RGB scene: sky, sun, hill, house. Values in [0, 1]."""
    f = n / 48
    y, x = np.mgrid[0:n, 0:n] / f
    img = np.zeros((n, n, 3))
    t = y / 47
    img[..., 0] = 0.45 + 0.35 * t
    img[..., 1] = 0.68 + 0.20 * t
    img[..., 2] = 0.95
    img[(x - 38) ** 2 + (y - 9) ** 2 < 30] = (1.0, 0.85, 0.25)
    img[y > 34 + 5 * np.sin(x / 9.0)] = (0.36, 0.62, 0.34)
    img[(x >= 10) & (x < 24) & (y >= 24) & (y < 38)] = (0.86, 0.47, 0.34)
    img[(y >= 15) & (y < 24) & (np.abs(x - 16.5) <= (y - 14))] = (0.45, 0.25, 0.22)
    img[(x >= 15) & (x < 19) & (y >= 30) & (y < 38)] = (0.30, 0.20, 0.18)
    return np.clip(img, 0, 1)


def softmax(a, tau=1.0):
    a = a / tau
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def arrow(ax, a, b, color="black", lw=1.4, rad=0.0, style="-|>", **kw):
    ax.add_patch(
        FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, lw=lw, color=color,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, **kw)
    )


def blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# crops as (x0, y0, side) in fractions of the image; two global, six local
GLOBAL = [(0.02, 0.05, 0.78), (0.24, 0.20, 0.74)]
LOCAL = [(0.10, 0.45, 0.26), (0.68, 0.06, 0.24), (0.30, 0.28, 0.22), (0.55, 0.62, 0.30),
         (0.02, 0.70, 0.25), (0.42, 0.02, 0.28)]


def crop(img, box):
    n = img.shape[0]
    x0, y0, s = box
    return img[int(y0 * n) : int((y0 + s) * n), int(x0 * n) : int((x0 + s) * n)]


# --------------------------------------------------------------------------
# Figure: multi-crop, and which pairs enter the loss
# --------------------------------------------------------------------------
def fig_multicrop():
    img = toy_image()
    n = img.shape[0]
    fig = plt.figure(figsize=(11.5, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.0], wspace=0.22)

    ax = fig.add_subplot(gs[0])
    ax.imshow(img)
    for b, c in [(g, BLUE) for g in GLOBAL] + [(l, ORANGE) for l in LOCAL]:
        ax.add_patch(Rectangle((b[0] * n, b[1] * n), b[2] * n, b[2] * n, fc="none", ec=c,
                               lw=2.2 if c == BLUE else 1.6))
    ax.set_title("one image, many crops", fontsize=10)
    blank(ax)

    bx = fig.add_subplot(gs[1])
    bx.set_xlim(0, 13.4)
    bx.set_ylim(0, 9.6)
    bx.set_aspect("equal")
    blank(bx)
    for k, g in enumerate(GLOBAL):
        x0 = 0.6 + k * 4.6
        bx.imshow(crop(img, g), extent=(x0, x0 + 4.2, 4.3, 8.5))
        bx.add_patch(Rectangle((x0, 4.3), 4.2, 4.2, fc="none", ec=BLUE, lw=2.2))
    for k, l in enumerate(LOCAL):
        x0 = 0.6 + k * 2.05
        bx.imshow(crop(img, l), extent=(x0, x0 + 1.8, 1.4, 3.2))
        bx.add_patch(Rectangle((x0, 1.4), 1.8, 1.8, fc="none", ec=ORANGE, lw=1.6))
    bx.text(5.0, 8.75, "2 global views, 224 x 224", color=BLUE, fontsize=9, ha="center")
    bx.text(6.6, 0.5, "local views, 96 x 96", color=ORANGE, fontsize=9, ha="center")

    cx = fig.add_subplot(gs[2])
    m = np.ones((2, 8))
    m[0, 0] = m[1, 1] = 0
    cx.imshow(m, cmap=matplotlib.colors.ListedColormap(["#eef1f6", GREEN]), vmin=0, vmax=1)
    for i in range(3):
        cx.plot([-0.5, 7.5], [i - 0.5, i - 0.5], color="white", lw=2)
    for j in range(9):
        cx.plot([j - 0.5, j - 0.5], [-0.5, 1.5], color="white", lw=2)
    cx.set_xticks(range(8))
    cx.set_xticklabels(["g1", "g2"] + [f"l{i}" for i in range(1, 7)], fontsize=8)
    cx.set_yticks([0, 1])
    cx.set_yticklabels(["g1", "g2"], fontsize=8)
    cx.set_xlabel("student sees")
    cx.set_ylabel("teacher sees")
    for lab, c in zip(cx.get_xticklabels(), [BLUE] * 2 + [ORANGE] * 6):
        lab.set_color(c)
    for lab in cx.get_yticklabels():
        lab.set_color(BLUE)
    for s in cx.spines.values():
        s.set_visible(False)
    cx.tick_params(length=0)
    cx.set_title("14 pairs in the loss (green)", fontsize=10)
    fig.savefig(OUT / "multicrop.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: student and teacher, drawn with their output distributions
# --------------------------------------------------------------------------
def fig_student_teacher():
    img = toy_image()
    K = 14
    logits = RNG.normal(0, 0.35, K)
    logits[4] += 0.9
    logits[9] += 0.45
    pt = softmax(logits, 0.25)
    ps = softmax(logits + RNG.normal(0, 0.5, K), 0.6)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.set_aspect("equal")
    blank(ax)

    def bars(x0, y0, p, colour):
        w = 1.25
        for i, v in enumerate(p):
            ax.add_patch(Rectangle((x0 + i * w, y0), w * 0.85, v * 22, fc=colour, ec="none"))
        ax.plot([x0 - 0.3, x0 + K * w], [y0, y0], color=GREY, lw=0.8)

    def tower(x0, y0, colour, name):
        ax.add_patch(FancyBboxPatch((x0, y0), 17, 9, boxstyle="round,pad=0.3", fc="white",
                                    ec=colour, lw=1.8))
        ax.text(x0 + 8.5, y0 + 4.5, name, ha="center", va="center", color=colour, fontsize=10)

    # teacher row (top), student row (bottom)
    for y0, box, colour, name, p, ec in [
        (29, GLOBAL[0], PURPLE, "teacher", pt, BLUE),
        (5, LOCAL[3], GREEN, "student", ps, ORANGE),
    ]:
        side = 10 if ec == BLUE else 6
        ax.imshow(crop(img, box), extent=(4, 4 + side, y0 + 4.5 - side / 2, y0 + 4.5 + side / 2))
        ax.add_patch(Rectangle((4, y0 + 4.5 - side / 2), side, side, fc="none", ec=ec, lw=2))
        arrow(ax, (4 + side + 1, y0 + 4.5), (23, y0 + 4.5), color=GREY)
        tower(24, y0, colour, name)
        arrow(ax, (42, y0 + 4.5), (51, y0 + 4.5), color=GREY)
        bars(53, y0 + 0.5, p, colour)
    ax.text(9, 41.5, "global view", ha="center", color=BLUE, fontsize=9)
    ax.text(7, 0.8, "another view\nof the same image", ha="center", va="top", color=ORANGE, fontsize=9)
    ax.text(46.5, 35.3, "centre,\nsharpen", ha="center", va="bottom", fontsize=8, color=PURPLE)
    ax.text(46.5, 11.3, "softmax", ha="center", va="bottom", fontsize=8, color=GREEN)
    ax.text(61.5, 41.5, r"$P_t$: $K$ numbers that sum to 1", ha="center", fontsize=9, color=PURPLE)
    ax.text(61.5, 1.2, r"$P_s$", ha="center", fontsize=9, color=GREEN)

    # EMA arrow: student weights flow slowly into the teacher
    arrow(ax, (32.5, 15), (32.5, 28), color=GREY, lw=1.6)
    ax.text(33.8, 21.5, "slow copy of the\nweights (EMA)", fontsize=8.5, va="center", color=GREY)
    # loss: pull the student distribution towards the teacher's
    arrow(ax, (78, 12), (78, 30), color=RED, lw=1.8, style="<|-")
    ax.text(80, 21, "loss: make $P_s$\nlook like $P_t$", fontsize=9.5, va="center", color=RED)
    ax.text(80, 33.5, "no gradient\ninto the teacher", fontsize=8.5, va="center", color=GREY)
    ax.text(80, 8.5, "gradient updates\nthe student only", fontsize=8.5, va="center", color=GREY)
    fig.savefig(OUT / "student_teacher.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: what centering and sharpening do to a batch of teacher outputs
# --------------------------------------------------------------------------
def teacher_batch():
    """Six images, K = 8. Every image has a large value on dimension 3 (a
    shared bias) and a smaller value on a dimension of its own."""
    K, B = 8, 6
    t = RNG.normal(0, 0.03, (B, K))
    t[:, 3] += 0.5
    for i, d in enumerate([0, 5, 1, 6, 2, 7]):
        t[i, d] += 0.15
    return t


def fig_center_sharpen():
    t = teacher_batch()
    c = t.mean(0)
    cases = [
        ("neither\n" + r"$\tau_t = 0.1$", softmax(t, 0.1)),
        ("centering only\n" + r"$\tau_t = 0.1$", softmax(t - c, 0.1)),
        ("sharpening only\n" + r"$\tau_t = 0.04$", softmax(t, 0.04)),
        ("both (DINO)\n" + r"$\tau_t = 0.04$", softmax(t - c, 0.04)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.4), gridspec_kw={"height_ratios": [2.2, 1]})
    for k, (title, p) in enumerate(cases):
        ax = axes[0, k]
        ax.imshow(p, cmap="Purples", vmin=0, vmax=1, aspect="auto")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if k == 0:
            ax.set_ylabel("6 images")
        for s in ax.spines.values():
            s.set_visible(False)
        bx = axes[1, k]
        bx.bar(range(p.shape[1]), p.mean(0), color=PURPLE)
        bx.set_ylim(0, 1)
        bx.set_xticks([])
        bx.set_yticks([0, 1] if k == 0 else [])
        if k == 0:
            bx.set_ylabel("batch mean")
        bx.set_xlabel("8 output dimensions")
        ent = -(p * np.log(p + 1e-12)).sum(1).mean()
        bx.text(0.98, 0.9, f"entropy per image {ent:.2f}", transform=bx.transAxes, ha="right", va="top",
                fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(OUT / "center_sharpen.png")
    plt.close(fig)
    return [(-(p * np.log(p + 1e-12)).sum(1).mean()) for _, p in cases]


# --------------------------------------------------------------------------
# Figure: temperature
# --------------------------------------------------------------------------
def fig_temperature():
    z = np.array([0.30, 0.10, 0.25, -0.20, 0.05, -0.10])
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.6), sharey=True)
    for ax, tau in zip(axes, [1.0, 0.1, 0.07, 0.04]):
        p = softmax(z, tau)
        ax.bar(range(len(z)), p, color=GREEN if tau == 0.1 else PURPLE if tau < 0.1 else GREY)
        ax.set_title(rf"$\tau = {tau}$", fontsize=10)
        ax.set_xticks([])
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("probability")
    fig.tight_layout()
    fig.savefig(OUT / "temperature.png")
    plt.close(fig)
    return softmax(z, 0.1), softmax(z, 0.04)


# --------------------------------------------------------------------------
# Figure: the teacher as a moving average of the student
# --------------------------------------------------------------------------
def fig_ema():
    rng = np.random.default_rng(3)
    steps, lam = 400, 0.97
    w = np.array([-3.0, 2.2])
    target = np.zeros(2)
    student, teacher = [w.copy()], [w.copy()]
    t = w.copy()
    for _ in range(steps):
        grad = (w - target) * np.array([1.0, 0.25]) + rng.normal(0, 2.2, 2)
        w = w - 0.03 * grad
        t = lam * t + (1 - lam) * w
        student.append(w.copy())
        teacher.append(t.copy())
    student, teacher = np.array(student), np.array(teacher)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    gx, gy = np.meshgrid(np.linspace(-3.6, 1.2, 80), np.linspace(-1.2, 2.8, 80))
    ax.contour(gx, gy, 0.5 * gx**2 + 0.125 * gy**2, levels=8, colors=GREY, linewidths=0.5, alpha=0.6)
    ax.plot(student[:, 0], student[:, 1], color=GREEN, lw=0.8, alpha=0.8, label="student (gradient steps)")
    ax.plot(teacher[:, 0], teacher[:, 1], color=PURPLE, lw=2.2, label="teacher (moving average)")
    ax.scatter(*student[0], color="black", zorder=3, s=25)
    ax.scatter(0, 0, marker="*", s=140, color="black", zorder=3)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("two weights of a toy model", fontsize=10)
    blank(ax)

    k = np.linspace(0, 1, 200)
    lam_k = 1 - (1 - 0.996) * (np.cos(np.pi * k) + 1) / 2
    bx.plot(k * 100, lam_k, color=PURPLE, lw=2)
    bx.set_xlabel("training progress (%)")
    bx.set_ylabel(r"$\lambda$")
    bx.set_yticks([0.996, 0.998, 1.0])
    bx.set_title(r"DINO's schedule for $\lambda$", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "ema.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: k-NN evaluation on frozen features
# --------------------------------------------------------------------------
def fig_knn():
    rng = np.random.default_rng(5)
    centres = np.array([[-1.6, 0.9], [1.5, 1.2], [0.1, -1.5]])
    cols = [BLUE, ORANGE, GREEN]
    pts = np.vstack([c + rng.normal(0, 0.55, (45, 2)) for c in centres])
    lab = np.repeat(np.arange(3), 45)
    q = np.array([0.35, 0.25])
    d = np.linalg.norm(pts - q, axis=1)
    near = np.argsort(d)[:20]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    for k in range(3):
        ax.scatter(*pts[lab == k].T, s=18, color=cols[k], alpha=0.35)
    for i in near:
        ax.plot([q[0], pts[i, 0]], [q[1], pts[i, 1]], color=cols[lab[i]], lw=0.8)
        ax.scatter(*pts[i], s=26, color=cols[lab[i]])
    ax.scatter(*q, marker="*", s=220, color="black", zorder=4)
    ax.set_aspect("equal")
    ax.set_title("frozen features of labelled images, and one new image", fontsize=10)
    blank(ax)
    counts = np.bincount(lab[near], minlength=3)
    bx.bar(range(3), counts, color=cols)
    bx.set_xticks(range(3))
    bx.set_xticklabels(["class A", "class B", "class C"])
    bx.set_ylabel("votes among the 20 nearest")
    bx.set_title("the majority class is the prediction", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "knn.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: Tables 1 and 2, accuracy against speed
# --------------------------------------------------------------------------
def fig_results():
    # (name, images per second, linear top-1, k-NN top-1)
    rows = [("ViT-S/16", 1007, 77.0, 74.5), ("ViT-S/8", 180, 79.7, 78.3),
            ("ViT-B/16", 312, 78.2, 76.1), ("ViT-B/8", 63, 80.1, 77.4)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for name, ims, lin, knn in rows:
        ax.plot([ims, ims], [knn, lin], color=GREY, lw=1.2)
        ax.scatter(ims, lin, s=80, color=PURPLE, zorder=3)
        ax.scatter(ims, knn, s=80, color=GREEN, zorder=3)
        ax.annotate(name, (ims, lin), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax.scatter([], [], color=PURPLE, label="linear classifier")
    ax.scatter([], [], color=GREEN, label="k-NN")
    ax.set_xscale("log")
    ax.set_xlim(40, 1600)
    ax.set_ylim(73.5, 81.5)
    ax.set_xlabel("inference speed, images per second (log scale)")
    ax.set_ylabel("ImageNet top-1 accuracy (%)")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "results.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: sizes of the vectors from the [class] token to the K outputs
# --------------------------------------------------------------------------
def fig_head_shapes():
    # each vector is a square whose AREA is its number of dimensions
    stages = [("[class] token\nof ViT-S", 384, GREEN), ("MLP layer 1", 2048, GREY),
              ("MLP layer 2", 2048, GREY), ("bottleneck,\nl2-normalised", 256, RED),
              ("K output\ndimensions", 65536, PURPLE)]
    u = 0.02
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = 0.0
    centres = []
    for name, n, c in stages:
        side = np.sqrt(n) * u
        ax.add_patch(Rectangle((x, -side / 2), side, side, fc=c, ec="black", lw=0.8, alpha=0.85))
        ax.text(x + side / 2, -max(side / 2, 0.5) - 0.25, f"{name}\n{n:,}", ha="center",
                va="top", fontsize=9)
        centres.append((x, x + side))
        x += side + 1.3
    for (a0, a1), (b0, b1) in zip(centres[:-1], centres[1:]):
        arrow(ax, (a1 + 0.15, 0), (b0 - 0.15, 0), color=GREY)
    ax.set_xlim(-0.3, x - 1.0)
    ax.set_ylim(-3.4, 2.8)
    ax.set_aspect("equal")
    blank(ax)
    fig.savefig(OUT / "head_shapes.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_multicrop()
    fig_student_teacher()
    print("entropies (neither, centre, sharpen, both):", np.round(fig_center_sharpen(), 3))
    a, b = fig_temperature()
    print("temperature example, tau 0.1:", a.round(3), "tau 0.04:", b.round(3))
    fig_ema()
    fig_knn()
    fig_results()
    fig_head_shapes()
    print("wrote figures to", OUT)
