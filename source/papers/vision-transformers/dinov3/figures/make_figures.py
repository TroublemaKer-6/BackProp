"""Figures for the DINOv3 walkthrough. All of them are toy illustrations made
for these notes; none is copied from the paper. The scale, results and model-family
plots use numbers from the paper.

Run from the repository root:

    uv run --with matplotlib --with numpy \
        source/papers/vision-transformers/dinov3/figures/make_figures.py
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


def sq(ax, x, y, n, u, c, label, above=None):
    s = np.sqrt(n) * u
    ax.add_patch(Rectangle((x, y), s, s, fc=c, ec="black", lw=0.8, alpha=0.85))
    ax.text(x + s / 2, y - 0.2, label, ha="center", va="top", fontsize=9)
    return s


# --------------------------------------------------------------------------
# Figure: DINOv2 against DINOv3, three quantities to scale
# --------------------------------------------------------------------------
def fig_scale():
    panels = [("model parameters", 1.1, 6.7, "1.1B", "6.7B"),
              ("training images", 0.142, 1.689, "142M", "1,689M"),
              ("image pool before curation", 1.2, 17, "1.2B", "about 17B")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, (title, a, b, la, lb) in zip(axes, panels):
        u = 3.0 / np.sqrt(b)
        s1 = sq(ax, 0, 0, a, u, BLUE, f"DINOv2\n{la}")
        sq(ax, s1 + 0.9, 0, b, u, PURPLE, f"DINOv3\n{lb}")
        ax.set_xlim(-0.6, s1 + 4.3)
        ax.set_ylim(-1.2, 3.3)
        ax.set_aspect("equal")
        ax.set_title(f"{title}  (x{b / a:.0f})", fontsize=10)
        blank(ax)
    fig.tight_layout()
    fig.savefig(OUT / "scale.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Toy patch features on the toy image
# --------------------------------------------------------------------------
G = 14  # patches per side in the toy


def toy_features(d=8, seed=0):
    """One feature per patch: a prototype for the region the patch shows,
    plus a little noise. Rows have length 1."""
    rng = np.random.default_rng(seed)
    img = toy_image(G * 8)
    cols = np.array([(0.62, 0.78, 0.95), (1.0, 0.85, 0.25), (0.36, 0.62, 0.34), (0.86, 0.47, 0.34),
                     (0.45, 0.25, 0.22)])  # sky, sun, hill, wall, roof (door goes to roof)
    protos = rng.normal(0, 1, (len(cols), d))
    feats, region = [], []
    for r in range(G):
        for q in range(G):
            p = img[r * 8 : r * 8 + 8, q * 8 : q * 8 + 8].reshape(-1, 3)
            votes = np.bincount(np.argmin(((p[:, None] - cols[None]) ** 2).sum(-1), 1), minlength=len(cols))
            w = votes / votes.sum()
            feats.append(w @ protos + rng.normal(0, 0.15, d))
            region.append(votes.argmax())
    x = np.array(feats)
    return x / np.linalg.norm(x, axis=1, keepdims=True), np.array(region), img


def norm_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def gram_experiment():
    rng = np.random.default_rng(1)
    clean, region, img = toy_features()
    d = clean.shape[1]
    # degraded: every patch gets the same "global" direction, plus noise
    g = rng.normal(0, 1, d)
    g /= np.linalg.norm(g)
    # also rotate the whole space, so the degraded features are in another basis
    rot, _ = np.linalg.qr(rng.normal(0, 1, (d, d)))
    degraded = norm_rows((clean + 1.1 * g + rng.normal(0, 0.22, clean.shape)) @ rot)
    target = clean @ clean.T
    x = degraded.copy()
    losses = []
    for _ in range(600):
        diff = x @ x.T - target
        losses.append((diff**2).sum())
        x = norm_rows(x - 0.002 * 4 * diff @ x)
    return clean, degraded, x, region, img, losses


def fig_gram():
    clean, degraded, refined, region, img, losses = gram_experiment()
    ref = 9 * G + 4  # a patch on the wall of the house
    order = np.argsort(region, kind="stable")
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.8))
    axes[0, 0].imshow(img)
    c = img.shape[0] / G
    axes[0, 0].add_patch(Rectangle(((ref % G) * c, (ref // G) * c), c, c, fc="none", ec=RED, lw=2))
    axes[0, 0].set_title("toy image, reference patch in red", fontsize=9)
    axes[1, 0].plot(losses, color=PURPLE)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel("gradient steps on the Gram loss")
    axes[1, 0].set_ylabel(r"$\mathcal{L}_{Gram}$")
    blank(axes[0, 0])
    for k, (x, title) in enumerate([(clean, "early teacher (Gram teacher)"), (degraded, "late in training"),
                                    (refined, "after Gram anchoring")], start=1):
        sim = (x @ x[ref]).reshape(G, G)
        axes[0, k].imshow(sim, cmap="magma", vmin=-0.2, vmax=1)
        axes[0, k].add_patch(Rectangle((ref % G - 0.5, ref // G - 0.5), 1, 1, fc="none", ec="white", lw=1.5))
        axes[0, k].set_title(title, fontsize=9)
        blank(axes[0, k])
        gm = (x @ x.T)[order][:, order]
        axes[1, k].imshow(gm, cmap="magma", vmin=-0.2, vmax=1)
        blank(axes[1, k])
    axes[0, 1].set_ylabel("similarity to the\nreference patch", fontsize=9)
    axes[1, 1].set_ylabel("Gram matrix,\npatches sorted by region", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "gram.png")
    plt.close(fig)
    off = lambda x: np.abs(x @ x.T - clean @ clean.T).mean()
    return losses[0], losses[-1], off(degraded), off(refined), np.abs(refined - clean).mean()


# --------------------------------------------------------------------------
# Figure: the Gram matrix does not change when all features rotate together
# --------------------------------------------------------------------------
def fig_rotation():
    ang = np.deg2rad([15, 40, 110, 200])
    x = np.stack([np.cos(ang), np.sin(ang)], 1)
    th = np.deg2rad(75)
    r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    y = x @ r.T
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, v, title in [(axes[0], x, "four patch features"), (axes[2], y, "all rotated by 75 degrees")]:
        ax.add_patch(plt.Circle((0, 0), 1, fc="none", ec=GREY, lw=0.8))
        for i, p in enumerate(v):
            arrow(ax, (0, 0), tuple(p), color=PALETTE[i], lw=2)
            ax.text(*(p * 1.2), f"{i + 1}", color=PALETTE[i], ha="center", va="center", fontsize=9)
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.4, 1.4)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        blank(ax)
    for ax, v in [(axes[1], x), (axes[3], y)]:
        gm = v @ v.T
        ax.imshow(gm, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{gm[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(range(1, 5))
        ax.set_yticklabels(range(1, 5))
        ax.tick_params(length=0)
        ax.set_title("its Gram matrix", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "rotation.png")
    plt.close(fig)
    return np.abs(x @ x.T - y @ y.T).max()


# --------------------------------------------------------------------------
# Figure: rotary position embedding and box jittering
# --------------------------------------------------------------------------
def fig_rope():
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.2), gridspec_kw={"width_ratios": [1.25, 1, 1, 1]})
    ax = axes[0]
    ax.add_patch(plt.Circle((0, 0), 1, fc="none", ec=GREY, lw=0.8))
    base, step = np.deg2rad(10), np.deg2rad(32)
    for k in range(5):
        a = base + k * step
        arrow(ax, (0, 0), (np.cos(a), np.sin(a)), color=plt.cm.viridis(k / 4.5), lw=2)
        ax.text(1.22 * np.cos(a), 1.22 * np.sin(a), f"x={k}", ha="center", va="center", fontsize=8)
    ax.set_xlim(-1.5, 1.6)
    ax.set_ylim(-0.5, 1.5)
    ax.set_aspect("equal")
    ax.set_title("one pair of dimensions,\nrotated by the patch position", fontsize=9.5)
    blank(ax)
    n = 6
    for ax, s in zip(axes[1:], [0.5, 1.0, 2.0]):
        c = (np.arange(n) + 0.5) / n * 2 - 1
        gx, gy = np.meshgrid(c * s, c * s)
        ax.add_patch(Rectangle((-s, -s), 2 * s, 2 * s, fc="#eef1f6", ec=PURPLE, lw=1.4))
        ax.scatter(gx, gy, s=14, color=PURPLE)
        ax.add_patch(Rectangle((-1, -1), 2, 2, fc="none", ec=GREY, lw=0.8, ls="--"))
        ax.set_xlim(-2.15, 2.15)
        ax.set_ylim(-2.15, 2.15)
        ax.set_aspect("equal")
        ax.set_title(f"box scaled to [-{s:g}, {s:g}]", fontsize=9.5)
        blank(ax)
    fig.tight_layout()
    fig.savefig(OUT / "rope.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the training stages, and a sketch of the problem
# --------------------------------------------------------------------------
def fig_timeline():
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.5, 4.6), gridspec_kw={"height_ratios": [1.5, 1]})
    t = np.linspace(0, 1, 300)
    ax.plot(t, 1 - np.exp(-4.5 * t), color=BLUE, lw=2, label="image classification (global)")
    dense = (1 - np.exp(-22 * t)) * (1 - 0.42 * np.clip(t - 0.2, 0, None) / 0.8)
    ax.plot(t, dense, color=RED, lw=2, label="segmentation (dense)")
    ax.axvline(0.2, color=GREY, lw=0.8, ls="--")
    ax.set_xticks([0, 0.2, 1.0])
    ax.set_xticklabels(["0", "200k", "1M iterations"])
    ax.set_yticks([])
    ax.set_ylabel("quality")
    ax.set_xlim(0, 1.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("sketch of the trend the paper describes (not measured data)", fontsize=9.5)
    stages = [(0, 1.0, BLUE, "pretraining\nDINO + iBOT + KoLeo"), (1.0, 0.33, PURPLE, "Gram anchoring\n(length not found)"),
              (1.33, 0.1, GREEN, "high res.\n10k its")]
    for x0, w, c, name in stages:
        bx.add_patch(Rectangle((x0, 0), w, 1, fc=c, ec="white", alpha=0.85))
        bx.text(x0 + w / 2, 0.5, name, ha="center", va="center", color="white", fontsize=8)
    bx.text(1.46, 0.5, "then: distillation,\ntext alignment", va="center", fontsize=8, color=GREY)
    bx.set_xlim(0, 1.6)
    bx.set_ylim(0, 1)
    blank(bx)
    fig.tight_layout()
    fig.savefig(OUT / "timeline.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the high-resolution Gram teacher
# --------------------------------------------------------------------------
def fig_highres_teacher():
    img = toy_image(256)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    for ax, g, title in [(axes[0], 8, "student input\n8 x 8 patch features"),
                         (axes[1], 16, "Gram teacher input, 2x resolution\n16 x 16 patch features"),
                         (axes[2], 8, "teacher features downsampled 2x\n8 x 8, matched to the student")]:
        if ax is axes[2]:
            small = img.reshape(16, 16, 16, 16, 3).mean((1, 3))  # stand-in for the 16 x 16 feature map
            ax.imshow(small.reshape(8, 2, 8, 2, 3).mean((1, 3)), extent=(0, 1, 0, 1), interpolation="nearest")
        else:
            ax.imshow(img, extent=(0, 1, 0, 1))
        for k in range(g + 1):
            ax.plot([k / g] * 2, [0, 1], color="white", lw=0.6)
            ax.plot([0, 1], [k / g] * 2, color="white", lw=0.6)
        ax.set_title(title, fontsize=9.5)
        blank(ax)
    fig.tight_layout()
    fig.savefig(OUT / "highres_teacher.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: DINOv2 ViT-g/14 against DINOv3 ViT-7B/16, frozen features
# --------------------------------------------------------------------------
def fig_results():
    tasks = [("ImageNet-1k\nlinear, %", 87.3, 88.4, True), ("ADE20k\nmIoU", 49.5, 55.9, True),
             ("Cityscapes\nmIoU", 75.6, 81.1, True), ("VOC\nmIoU", 83.1, 86.6, True),
             ("NYUv2 depth\nRMSE", 0.372, 0.309, False), ("KITTI depth\nRMSE", 2.624, 2.346, False),
             ("DAVIS-L\ntracking", 76.6, 83.3, True), ("Met\nretrieval", 44.6, 55.4, True)]
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    y = np.arange(len(tasks))[::-1]
    for yy, (name, a, b, up) in zip(y, tasks):
        gain = (b - a) / a * 100 if up else (a - b) / a * 100
        ax.barh(yy, gain, color=PURPLE if up else GREEN, height=0.62)
        ax.text(gain + 0.4, yy, f"{a:g} to {b:g}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([t[0].replace("\n", ", ") for t in tasks], fontsize=9)
    ax.set_xlim(0, 31)
    ax.set_xlabel("relative improvement of DINOv3 over DINOv2 (%).  green: error reduced")
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "results.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the DINOv3 family, parameters to scale
# --------------------------------------------------------------------------
def fig_family():
    vits = [("ViT-7B", 6716), ("ViT-H+", 840), ("ViT-L", 300), ("ViT-B", 86), ("ViT-S+", 29), ("ViT-S", 21)]
    conv = [("ConvNeXt-L", 198), ("ConvNeXt-B", 89), ("ConvNeXt-S", 50), ("ConvNeXt-T", 29)]
    u = 0.05
    fig, ax = plt.subplots(figsize=(12, 4.4))
    x = 0.0
    for name, n in vits:
        s = np.sqrt(n) * u
        ax.add_patch(Rectangle((x, 0), s, s, fc=PURPLE if n > 6000 else BLUE, ec="black", lw=0.8, alpha=0.85))
        ax.text(x + s / 2, -0.15, f"{name}\n{n:,}M", ha="center", va="top", fontsize=8.5)
        x += max(s, 0.75) + 0.35
    x += 0.3
    x0 = x
    for name, n in conv:
        s = np.sqrt(n) * u
        ax.add_patch(Rectangle((x, 0), s, s, fc=ORANGE, ec="black", lw=0.8, alpha=0.85))
        ax.text(x + s / 2, -0.15, f"{name}\n{n}M", ha="center", va="top", fontsize=8.5)
        x += max(s, 1.45) + 0.35
    ax.text(0.05, 4.3, "teacher, trained from scratch", color=PURPLE, fontsize=9)
    ax.text(4.5, 1.75, "distilled ViTs", color=BLUE, fontsize=9)
    ax.text(x0, 1.0, "distilled ConvNeXts", color=ORANGE, fontsize=9)
    ax.set_xlim(-0.2, x)
    ax.set_ylim(-0.9, 4.7)
    ax.set_aspect("equal")
    blank(ax)
    fig.savefig(OUT / "family.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the whole model and where each loss is computed
# --------------------------------------------------------------------------
def fig_architecture(v3=True):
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
            if not v3:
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
    fig_scale()
    print("gram: loss start/end, mean |Gram error| degraded/refined, mean |feature - clean| after:",
          np.round(fig_gram(), 4))
    print("rotation: max Gram difference", fig_rotation())
    fig_rope()
    fig_timeline()
    fig_highres_teacher()
    fig_results()
    fig_family()
    print("wrote figures to", OUT)
    fig_architecture()
