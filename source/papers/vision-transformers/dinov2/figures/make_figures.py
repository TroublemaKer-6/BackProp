"""Figures for the DINOv2 walkthrough. All of them are toy illustrations made
for these notes; none is copied from the paper. The funnel, ablation, results
and model-family plots use numbers from the paper.

Run from the repository root:

    uv run --with matplotlib --with numpy \
        source/papers/vision-transformers/dinov2/figures/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY, RED = "#3b6fb6", "#e08a2c", "#3f9b6b", "#8a8f98", "#c0392b"
PURPLE = "#7d5ba6"
PALETTE = [BLUE, ORANGE, GREEN, RED, PURPLE]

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


# --------------------------------------------------------------------------
# Figure: from 1.2 billion crawled images to LVD-142M
# --------------------------------------------------------------------------
def fig_funnel():
    rows = [("crawled, after filtering", 1200, GREY), ("after removing near-duplicates", 1100, GREY),
            ("after removing copies of test images", 744, GREY), ("LVD-142M: retrieved for training", 142, PURPLE)]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    for i, (name, n, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, n, color=c, height=0.62, alpha=0.9 if c == PURPLE else 0.55)
        ax.text(n + 15, y, f"{n / 1000:.1f}B" if n >= 1000 else f"{n}M", va="center", fontsize=10)
        ax.text(-15, y, name, va="center", ha="right", fontsize=9)
    ax.set_xlim(0, 1320)
    ax.set_yticks([])
    ax.set_xticks([0, 250, 500, 750, 1000, 1250])
    ax.set_xlabel("millions of images")
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "funnel.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: retrieval-based curation in a toy embedding space
# --------------------------------------------------------------------------
def fig_curation():
    rng = np.random.default_rng(2)
    centres = np.array([[-2.2, 1.4], [2.1, 1.6], [0.2, -2.0], [-2.4, -1.6], [2.6, -1.2]])
    share = np.array([0.70, 0.14, 0.08, 0.05, 0.03])  # the web is unbalanced
    n = 3000
    lab = rng.choice(5, size=n, p=share)
    pts = centres[lab] + rng.normal(0, 0.55, (n, 2))
    seeds = np.vstack([c + rng.normal(0, 0.4, (10, 2)) for c in centres])  # balanced, curated
    k = 30
    picked = set()
    for s in seeds:
        picked.update(np.argsort(np.linalg.norm(pts - s, axis=1))[:k].tolist())
    picked = np.array(sorted(picked))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    ax = axes[0]
    ax.scatter(*pts.T, s=4, color=GREY, alpha=0.45)
    ax.scatter(*seeds.T, s=26, marker="*", color="black", zorder=3)
    ax.set_title("uncurated pool (grey) and\ncurated seed images (stars)", fontsize=10)
    ax = axes[1]
    ax.scatter(*pts.T, s=4, color=GREY, alpha=0.12)
    ax.scatter(*pts[picked].T, s=6, c=[PALETTE[i] for i in lab[picked]])
    ax.scatter(*seeds.T, s=26, marker="*", color="black", zorder=3)
    ax.set_title("keep the nearest neighbours\nof every seed", fontsize=10)
    for a in axes[:2]:
        a.set_aspect("equal")
        a.set_xlim(-4.3, 4.6)
        a.set_ylim(-3.9, 3.5)
        blank(a)
    ax = axes[2]
    before = np.bincount(lab, minlength=5) / n
    after = np.bincount(lab[picked], minlength=5) / len(picked)
    w = 0.38
    ax.bar(np.arange(5) - w / 2, before, w, color=GREY, label="pool")
    ax.bar(np.arange(5) + w / 2, after, w, color=PALETTE, label="kept")
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{i + 1}" for i in range(5)])
    ax.set_xlabel("concept")
    ax.set_ylabel("share of images")
    ax.set_title("the kept set is balanced", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "curation.png")
    plt.close(fig)
    return before.round(2), after.round(2), len(picked)


# --------------------------------------------------------------------------
# Figure: the image-level loss and the patch-level loss
# --------------------------------------------------------------------------
def fig_two_losses():
    img = toy_image(192)
    g = 8  # 8 x 8 patches in this drawing
    rng = np.random.default_rng(1)
    mask = rng.random((g, g)) < 0.35
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 40)
    ax.set_aspect("equal")
    blank(ax)

    def grid(x0, y0, side, image, masked=None, colour="black"):
        ax.imshow(image, extent=(x0, x0 + side, y0, y0 + side), zorder=1)
        c = side / g
        if masked is not None:
            for r in range(g):
                for q in range(g):
                    if masked[r, q]:
                        ax.add_patch(Rectangle((x0 + q * c, y0 + side - (r + 1) * c), c, c,
                                               fc="#3a3f47", ec="none", zorder=2))
        for k in range(g + 1):
            ax.plot([x0 + k * c] * 2, [y0, y0 + side], color="white", lw=0.5, zorder=3)
            ax.plot([x0, x0 + side], [y0 + k * c] * 2, color="white", lw=0.5, zorder=3)
        ax.add_patch(Rectangle((x0, y0), side, side, fc="none", ec=colour, lw=1.6, zorder=4))

    def cls(x, y, colour):
        ax.add_patch(plt.Circle((x, y), 1.3, fc=colour, ec="black", lw=0.8, zorder=5))

    # teacher in the middle: sees the whole global crop
    grid(38, 4, 24, img, colour=PURPLE)
    cls(50, 32, PURPLE)
    ax.text(50, 36.3, "teacher: full view", ha="center", color=PURPLE)
    # student, left: another (smaller) crop -> image-level loss on class tokens
    grid(6, 10, 13, img[100:190, 10:100], colour=GREEN)
    cls(12.5, 27, GREEN)
    ax.text(12.5, 31, "student: another crop", ha="center", color=GREEN)
    arrow(ax, (14.2, 27.5), (48.4, 32), color=BLUE, lw=1.8, rad=-0.12)
    ax.text(27, 35.2, "image-level loss\n(class tokens)", ha="center", color=BLUE, fontsize=9)
    # student, right: the same crop with masked patches -> patch-level loss
    grid(72, 4, 24, img, masked=mask, colour=GREEN)
    ax.text(84, 36.3, "student: same view, patches hidden", ha="center", color=GREEN)
    c = 24 / g
    shown = 0
    for r in range(g):
        for q in range(g):
            if mask[r, q] and shown < 5 and (r + q) % 3 == 0:
                y = 4 + 24 - (r + 0.5) * c
                arrow(ax, (72 + (q + 0.5) * c, y), (38 + (q + 0.5) * c, y), color=RED, lw=1.0,
                      rad=0.18, zorder=6)
                shown += 1
    ax.text(67, -1.8, "patch-level loss: at every hidden position, predict the teacher's output",
            ha="center", color=RED, fontsize=9)
    fig.savefig(OUT / "two_losses.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: Sinkhorn-Knopp on a batch of teacher scores
# --------------------------------------------------------------------------
def sinkhorn(scores, tau=0.05, iters=3):
    """Rows = images, columns = prototypes. Returns rows that sum to 1 and
    columns that carry (almost) equal total mass."""
    q = np.exp(scores / tau).T  # [K, B]
    q /= q.sum()
    K, B = q.shape
    for _ in range(iters):
        q /= q.sum(1, keepdims=True)  # every prototype gets the same total
        q /= K
        q /= q.sum(0, keepdims=True)  # every image sums to 1
        q /= B
    return (q * B).T


def fig_sinkhorn():
    rng = np.random.default_rng(4)
    B, K = 12, 8
    s = rng.normal(0, 0.06, (B, K))
    s[:, 2] += 0.12  # one prototype is liked by everybody
    for i in range(B):
        s[i, rng.integers(0, K)] += 0.1
    soft = np.exp(s / 0.05)
    soft /= soft.sum(1, keepdims=True)
    sk = sinkhorn(s)
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 4.6), gridspec_kw={"height_ratios": [1, 2.6]})
    for k, (p, title) in enumerate([(soft, "softmax only"), (sk, "after 3 Sinkhorn-Knopp iterations")]):
        top, ax = axes[0, k], axes[1, k]
        top.bar(range(K), p.sum(0), color=PURPLE)
        top.set_ylim(0, 6)
        top.set_xticks([])
        top.set_title(title, fontsize=10)
        if k == 0:
            top.set_ylabel("images per\nprototype")
        ax.imshow(p, cmap="Purples", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{K} prototypes")
        if k == 0:
            ax.set_ylabel(f"{B} images")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "sinkhorn.png")
    plt.close(fig)
    return soft.sum(0).round(2), sk.sum(0).round(2)


# --------------------------------------------------------------------------
# Figure: the KoLeo regulariser spreads features apart
# --------------------------------------------------------------------------
def koleo(theta):
    x = np.stack([np.cos(theta), np.sin(theta)], 1)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return -np.log(d.min(1)).mean(), d.min(1)


def fig_koleo():
    rng = np.random.default_rng(0)
    n = 24
    theta = np.concatenate([rng.normal(0.6, 0.18, 10), rng.normal(2.6, 0.15, 9), rng.normal(4.4, 0.5, 5)])
    start = theta.copy()
    hist = []
    for _ in range(1500):
        base, _ = koleo(theta)
        hist.append(base)
        grad = np.zeros(n)
        for i in range(n):  # finite differences: n is small
            t2 = theta.copy()
            t2[i] += 1e-5
            grad[i] = (koleo(t2)[0] - base) / 1e-5
        theta = theta - 0.01 * grad
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, th, title in [(axes[0], start, "before"), (axes[1], theta, "after minimising KoLeo")]:
        ax.add_patch(plt.Circle((0, 0), 1, fc="none", ec=GREY, lw=0.8))
        ax.scatter(np.cos(th), np.sin(th), s=40, color=PURPLE, zorder=3)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        blank(ax)
    d0, d1 = koleo(start)[1], koleo(theta)[1]
    axes[2].hist([d0, d1], bins=np.linspace(0, 0.4, 11), color=[GREY, PURPLE], label=["before", "after"])
    axes[2].set_xlabel("distance to the nearest other feature")
    axes[2].set_ylabel("features")
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "koleo.png")
    plt.close(fig)
    return hist[0], hist[-1], d0.min(), d1.min()


# --------------------------------------------------------------------------
# Figure: sequence packing and its attention mask
# --------------------------------------------------------------------------
def fig_packing():
    lengths = [257, 257] + [50] * 8  # 2 global (16x16+1) and 8 local (7x7+1) crops, patch 14
    total = sum(lengths)
    m = np.zeros((total, total))
    kind = np.zeros((total, total))
    pos = 0
    for L in lengths:
        m[pos : pos + L, pos : pos + L] = 1
        kind[pos : pos + L, pos : pos + L] = 1 if L > 100 else 2
        pos += L
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.imshow(kind, cmap=matplotlib.colors.ListedColormap(["#eef1f6", BLUE, ORANGE]), vmin=0, vmax=2,
              interpolation="nearest")
    ax.set_xticks([0, 257, 514, total])
    ax.set_yticks([0, 257, 514, total])
    ax.set_xlabel("token in the packed sequence")
    ax.set_ylabel("token")
    ax.text(128, 128, "global\ncrop 1", ha="center", va="center", color="white", fontsize=9)
    ax.text(385, 385, "global\ncrop 2", ha="center", va="center", color="white", fontsize=9)
    ax.text(600, 800, "8 local crops", color=ORANGE, fontsize=9, ha="right")
    ax.set_title("attention is allowed only inside a block", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "packing.png")
    plt.close(fig)
    return total


# --------------------------------------------------------------------------
# Figure: Table 1, one change at a time from iBOT to DINOv2
# --------------------------------------------------------------------------
def fig_ablation():
    rows = [("iBOT", 72.9, 82.3), ("reproduction", 74.5, 83.2), ("LayerScale,\nstoch. depth", 75.4, 82.0),
            ("128k\nprototypes", 76.6, 81.9), ("KoLeo", 78.9, 82.5), ("SwiGLU", 78.7, 83.1),
            ("patch 14", 78.9, 83.5), ("teacher\nmom. 0.994", 79.4, 83.6), ("warmup\ntweaks", 80.5, 83.8),
            ("batch 3k", 81.7, 84.7), ("Sinkhorn-\nKnopp", 81.7, 84.7), ("untied\nheads", 82.0, 84.5)]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.plot(x, [r[2] for r in rows], "-o", color=PURPLE, label="linear")
    ax.plot(x, [r[1] for r in rows], "-o", color=GREEN, label="k-NN")
    ax.set_xticks(x)
    ax.set_xticklabels(["+ " + r[0] if i else r[0] for i, r in enumerate(rows)], fontsize=7.5)
    ax.set_ylabel("ImageNet top-1 (%)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: patch grids at 224 and at 518 pixels
# --------------------------------------------------------------------------
def fig_resolution():
    img = toy_image(518)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.4))
    for ax, g, res in [(axes[0], 16, 224), (axes[1], 37, 518)]:
        ax.imshow(img, extent=(0, 1, 0, 1))
        for k in range(g + 1):
            ax.plot([k / g] * 2, [0, 1], color="white", lw=0.45)
            ax.plot([0, 1], [k / g] * 2, color="white", lw=0.45)
        ax.set_title(f"{res} x {res} pixels: {g} x {g} = {g * g} patches", fontsize=10)
        blank(ax)
    fig.tight_layout()
    fig.savefig(OUT / "resolution.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: Table 4, frozen features on ImageNet
# --------------------------------------------------------------------------
def fig_results():
    rows = [("MAE ViT-H/14", 76.6, 49.4, GREY), ("DINO ViT-S/8", 79.2, 78.6, GREY),
            ("iBOT ViT-L/16", 82.3, 72.9, GREY), ("OpenCLIP ViT-G/14", 86.2, 83.2, ORANGE),
            ("EVA-CLIP ViT-g/14", 86.4, 83.5, ORANGE), ("DINOv2 ViT-g/14", 86.5, 83.5, PURPLE)]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(rows))[::-1]
    for yy, (name, lin, knn, c) in zip(y, rows):
        ax.plot([knn, lin], [yy, yy], color=c, lw=2, alpha=0.5)
        ax.scatter(lin, yy, s=70, color=c, zorder=3)
        ax.scatter(knn, yy, s=70, fc="white", ec=c, lw=2, zorder=3)
        ax.text(lin + 0.7, yy, f"{lin}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel("ImageNet top-1 (%), frozen features.  filled: linear   open: k-NN")
    ax.set_xlim(46, 91)
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "results.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the distilled family, parameters to scale
# --------------------------------------------------------------------------
def fig_family():
    rows = [("ViT-g/14", 1100, 86.5, PURPLE), ("ViT-L/14", 300, 86.3, BLUE), ("ViT-B/14", 86, 84.5, BLUE),
            ("ViT-S/14", 21, 81.1, BLUE)]
    u = 0.12
    fig, ax = plt.subplots(figsize=(9, 3.9))
    x = 0.0
    for name, n, acc, c in rows:
        side = np.sqrt(n) * u
        ax.add_patch(Rectangle((x, 0), side, side, fc=c, ec="black", lw=0.8, alpha=0.85))
        ax.text(x + side / 2, -0.25, f"{name}\n{n:,}M parameters\n{acc}% linear", ha="center", va="top",
                fontsize=9)
        x += side + 1.6
    ax.text(0.1, 4.25, "trained from scratch", color=PURPLE, fontsize=9)
    ax.text(5.6, 2.45, "distilled from ViT-g", color=BLUE, fontsize=9)
    ax.set_xlim(-0.3, x - 0.6)
    ax.set_ylim(-1.7, 4.7)
    ax.set_aspect("equal")
    blank(ax)
    fig.savefig(OUT / "family.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the whole model and where each loss is computed
# --------------------------------------------------------------------------
def fig_architecture(v3=False):
    from matplotlib.patches import FancyBboxPatch

    rng = np.random.default_rng(5)
    img = toy_image(96)
    g = 3
    patch_col = img.reshape(g, 32, g, 32, 3).mean((1, 3)).reshape(-1, 3)
    masked = [1, 5, 6]
    n_reg = 4 if v3 else 0
    rows = [("teacher", PURPLE, 30.0), ("student", GREEN, 9.0)]
    if v3:
        rows = [("Gram teacher", ORANGE, 51.0)] + rows
    height = 63 if v3 else 42
    fig = plt.figure(figsize=(11.5, 11.5 * height / 115))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 115)
    ax.set_ylim(-3, height - 3)
    blank(ax)
    ch = 1.15

    def rbox(x, y, w, h, fc, ec="black", lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=lw))

    def strip(x, yc, hide, tint=None):
        """A column of tokens: class, registers, patches. Returns the y of
        the class cell and of the middle of the patch cells."""
        cells = [("cls", None)] + [("reg", None)] * n_reg + [("p", k) for k in range(g * g)]
        y0 = yc + len(cells) * ch / 2
        ys = []
        for i, (kind, k) in enumerate(cells):
            y = y0 - (i + 1) * ch
            if kind == "cls":
                fc, hatch = "white", None
            elif kind == "reg":
                fc, hatch = "#e4e7eb", "////"
            else:
                fc, hatch = patch_col[k], None
                if tint is not None:
                    fc = 0.5 * fc + 0.5 * np.array(matplotlib.colors.to_rgb(tint))
                if hide and k in masked:
                    fc = "#363b45"
            ax.add_patch(Rectangle((x, y), 2.0, ch - 0.18, fc=fc, ec="black", lw=0.4, hatch=hatch))
            if kind == "cls":
                ax.text(x + 1.0, y + ch / 2 - 0.1, "*", ha="center", va="center", fontsize=8)
            ys.append(y + ch / 2)
        return ys[0], float(np.mean(ys[1 + n_reg:])), ys

    def bars(x, y, color, seed, w=8.0, h=4.2, k=9):
        v = np.random.default_rng(seed).dirichlet(np.ones(k) * 0.35)
        for i, p in enumerate(v):
            ax.add_patch(Rectangle((x + i * w / k, y), w / k * 0.8, h * p / v.max(), fc=color, ec="none"))
        ax.plot([x - 0.3, x + w], [y, y], color="black", lw=0.6)

    def gram(x, y, side, seed):
        f = np.random.default_rng(seed).normal(0, 1, (9, 5)) + np.repeat(np.random.default_rng(1).normal(0, 2, (3, 5)), 3, 0)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        ax.imshow(f @ f.T, cmap="magma", extent=(x, x + side, y, y + side), zorder=2, vmin=-1, vmax=1)

    model = "ViT-7B/16\n40 blocks, width 4096\nRoPE" if v3 else "ViT-g/14\n40 blocks, width 1536"
    pos = {}
    for name, col, yc in rows:
        is_student, is_gram = name == "student", name == "Gram teacher"
        side = 11.0 if is_gram else 8.5
        ax.imshow(img, extent=(1.5, 1.5 + side, yc - side / 2, yc + side / 2), zorder=1)
        ax.add_patch(Rectangle((1.5, yc - side / 2), side, side, fc="none", ec=col, lw=2.0, zorder=3))
        if is_student:
            for k in masked:
                r, c = divmod(k, g)
                ax.add_patch(Rectangle((1.5 + c * side / g, yc + side / 2 - (r + 1) * side / g), side / g, side / g,
                                       fc="#363b45", ec="none", zorder=2))
        ax.text(1.5, yc + side / 2 + 0.8, name, color=col, fontsize=10.5, fontweight="bold", va="bottom")
        arrow(ax, (1.5 + side + 0.6, yc), (15.2, yc))
        strip(16, yc, is_student)
        arrow(ax, (18.6, yc), (21.4, yc))
        rbox(22, yc - 6.5, 21, 13, "#f4f5f7", ec=col, lw=1.8)
        ax.text(32.5, yc, model, ha="center", va="center", fontsize=9, color=col)
        arrow(ax, (43.6, yc), (46.4, yc))
        y_cls, y_patch, ys = strip(47, yc, False, tint=col)
        pos[name] = (yc, y_cls, y_patch)
        if is_gram:
            arrow(ax, (49.6, y_patch), (89.2, y_patch))
            ax.text(69, y_patch + 0.8, "patch tokens, map made 2 times smaller", ha="center", fontsize=8.5)
            gram(90, y_patch - 4, 8, 3)
            ax.text(94, y_patch + 4.7, "table of patch\nsimilarities", ha="center", fontsize=8.5)
            continue
        ya, yb = yc + 3.4, yc - 4.6
        arrow(ax, (49.6, y_cls), (52.4, ya + 1.2), lw=1.0)
        rbox(53, ya, 9.5, 2.6, "#e8eaee", lw=0.5)
        ax.text(57.75, ya + 1.3, "DINO head", ha="center", va="center", fontsize=8)
        arrow(ax, (49.6, y_patch), (52.4, yb + 1.2), lw=1.0)
        rbox(53, yb, 9.5, 2.6, "#e8eaee", lw=0.5)
        ax.text(57.75, yb + 1.3, "iBOT head", ha="center", va="center", fontsize=8)
        arrow(ax, (63.0, ya + 1.3), (77.0, ya + 1.3), lw=1.0)
        arrow(ax, (63.0, yb + 1.3), (65.2, yb + 1.3), lw=1.0)
        bars(78, ya - 0.6, col, 11 if is_student else 12)
        bars(66, yb - 0.6, col, 21 if is_student else 22)
        if not is_student:
            ax.text(70, ya + 2.0, "Sinkhorn-Knopp", ha="center", fontsize=7.5, color=col)
            ax.text(78, ya + 4.6, "class token:\nscores over prototypes", fontsize=8, color="#5b6470")
            ax.text(75.2, yb + 1.6, "each hidden\npatch: scores\nover prototypes", fontsize=8, color="#5b6470", va="center")
    # losses between teacher and student
    (yt, _, _), (ys_, _, yps) = pos["teacher"], pos["student"]
    for x, y1, y2, name in ((87.0, yt + 2.2, ys_ + 8.2, r"$\mathcal{L}_{DINO}$"),
                            (70.0, yt - 5.8, ys_ + 0.4, r"$\mathcal{L}_{iBOT}$")):
        ax.annotate("", (x, y2), (x, y1), arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=1.8))
        ax.text(x + 0.8, (y1 + y2) / 2 + 1.8, name, color=RED, fontsize=11, va="center")
    ax.annotate("", (32.5, yt - 6.9), (32.5, ys_ + 6.9), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    ax.text(33.3, (yt + ys_) / 2, "moving average\nof the weights", color="#5b6470", fontsize=8.5, va="center")
    ax.text(47, ys_ - 9.6, ("+ KoLeo" if not v3 else "+ distributed KoLeo") + " on the student's class tokens",
            fontsize=8.5, color=RED, va="top")
    if v3:
        yg = pos["Gram teacher"][0]
        ax.annotate("", (32.5, yg - 6.9), (32.5, yt + 6.9), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
        ax.text(33.3, (yg + yt) / 2, "copy, every\n10k iterations", color="#5b6470", fontsize=8.5, va="center")
        ax.text(1.5, yg - 6.6, "same crop, 2x resolution", fontsize=8, color="#5b6470", va="top")
        ax.plot([49.6, 51.0, 51.0, 89.2], [yps - 3.5, yps - 3.5, ys_ - 8.0, ys_ - 8.0], color="black", lw=1.0)
        arrow(ax, (89.0, ys_ - 8.0), (89.6, ys_ - 8.0), lw=1.0)
        ax.text(70, ys_ - 7.4, "patch tokens", ha="center", fontsize=8.5)
        gram(90, ys_ - 12, 8, 4)
        ax.annotate("", (94, ys_ - 3.6), (94, pos["Gram teacher"][2] - 4.4),
                    arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=1.8))
        ax.text(94.8, yt, r"$\mathcal{L}_{Gram}$", color=RED, fontsize=11, va="center")
    fig.savefig(OUT / "architecture.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_funnel()
    print("curation shares before/after, kept:", *fig_curation())
    fig_two_losses()
    print("sinkhorn column sums before/after:", *fig_sinkhorn())
    print("koleo loss start/end, min distance start/end:", np.round(fig_koleo(), 3))
    print("packed sequence length:", fig_packing())
    fig_ablation()
    fig_resolution()
    fig_results()
    fig_family()
    print("wrote figures to", OUT)
    fig_architecture()
