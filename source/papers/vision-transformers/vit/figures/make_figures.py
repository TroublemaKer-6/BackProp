"""Figures for the ViT walkthrough. All of them are toy illustrations made
for these notes; none is copied from the paper. The results scatter plots
numbers from the paper's Table 2.

Run from the repository root:

    uv run --with matplotlib --with numpy \
        source/papers/vision-transformers/vit/figures/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Rectangle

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

P = 16  # patch side of the toy image
G = 3  # patches per side
D = 12  # toy embedding size
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------
def toy_image():
    """A 48x48 RGB scene: sky, sun, hill, house. Values in [0, 1]."""
    n = P * G
    y, x = np.mgrid[0:n, 0:n]
    img = np.zeros((n, n, 3))
    t = y / (n - 1)
    img[..., 0] = 0.45 + 0.35 * t
    img[..., 1] = 0.68 + 0.20 * t
    img[..., 2] = 0.95
    sun = (x - 38) ** 2 + (y - 9) ** 2 < 30
    img[sun] = (1.0, 0.85, 0.25)
    hill = y > 34 + 5 * np.sin(x / 9.0)
    img[hill] = (0.36, 0.62, 0.34)
    wall = (x >= 10) & (x < 24) & (y >= 24) & (y < 38)
    img[wall] = (0.86, 0.47, 0.34)
    roof = (y >= 15) & (y < 24) & (np.abs(x - 16.5) <= (y - 14) * 1.0)
    img[roof] = (0.45, 0.25, 0.22)
    door = (x >= 15) & (x < 19) & (y >= 30) & (y < 38)
    img[door] = (0.30, 0.20, 0.18)
    return img


def patches_of(img):
    """Split into G*G patches in reading order, shape [G*G, P, P, 3]."""
    return np.stack(
        [
            img[r * P : (r + 1) * P, c * P : (c + 1) * P]
            for r in range(G)
            for c in range(G)
        ]
    )


def toy_tokens():
    """Patch embeddings, position embeddings and z0 for the toy image.

    E and the position table are random, as they would be before training.
    """
    rng = np.random.default_rng(1)
    x = patches_of(toy_image()).reshape(G * G, -1)  # [9, 768]
    E = rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], D))
    patch_emb = (x - x.mean()) @ E * 4
    cls = rng.normal(0, 0.5, (1, D))
    tokens = np.vstack([cls, patch_emb])  # [10, D]
    pos = rng.normal(0, 0.5, (G * G + 1, D))
    return tokens, pos, tokens + pos


def softmax(a):
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def arrow(ax, a, b, color="black", lw=1.4, style="-|>", rad=0.0, **kw):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle=style,
            mutation_scale=11,
            lw=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
            **kw,
        )
    )


def blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def grid_lines(ax, n, step, color="white", lw=1.5):
    for k in range(0, n + 1, step):
        ax.plot([k - 0.5, k - 0.5], [-0.5, n - 0.5], color=color, lw=lw)
        ax.plot([-0.5, n - 0.5], [k - 0.5, k - 0.5], color=color, lw=lw)


# --------------------------------------------------------------------------
# Figure: the whole model in one picture
# --------------------------------------------------------------------------
def fig_overview():
    img = toy_image()
    pats = patches_of(img)
    _, _, z0 = toy_tokens()
    zL = np.tanh(RNG.normal(0, 1, z0.shape))
    fig, ax = plt.subplots(figsize=(11.5, 3.9))
    ax.set_xlim(0, 122)
    ax.set_ylim(-5, 34)
    ax.set_aspect("equal")
    blank(ax)

    # image with patch grid
    ax.imshow(img, extent=(0, 18, 6, 24), interpolation="nearest", zorder=1)
    for k in range(G + 1):
        ax.plot([6 * k, 6 * k], [6, 24], color="white", lw=1.5, zorder=2)
        ax.plot([0, 18], [6 + 6 * k, 6 + 6 * k], color="white", lw=1.5, zorder=2)
    ax.text(9, 26, "image", ha="center")
    ax.text(9, 2.5, r"$H \times W \times C$", ha="center", color=GREY)

    # sequence of patches, class slot on top
    h = 2.6
    top = 29
    ys = [top - (i + 1) * (h + 0.4) for i in range(10)]
    ax.add_patch(Rectangle((25, ys[0]), h, h, fc="white", ec=PURPLE, lw=1.6))
    ax.text(25 + h / 2, ys[0] + h / 2, "*", ha="center", va="center", color=PURPLE)
    for i in range(9):
        ax.imshow(
            pats[i], extent=(25, 25 + h, ys[i + 1], ys[i + 1] + h),
            interpolation="nearest", zorder=1,
        )
        ax.text(23.8, ys[i + 1] + h / 2, str(i + 1), ha="right", va="center",
                fontsize=7, color=GREY)
    ax.text(26.3, 31, "sequence", ha="center")
    ax.text(26.3, -4.6, "[class] +\n" + r"$N$ patches", ha="center", color=GREY, fontsize=9)
    arrow(ax, (18.8, 15), (22.3, 15), color=GREY)

    # z0 matrix: one row per token
    def matrix(x0, z, highlight_only=False):
        w = 14
        for i in range(10):
            alpha = 1.0 if (not highlight_only or i == 0) else 0.25
            ax.imshow(
                z[i : i + 1], extent=(x0, x0 + w, ys[i], ys[i] + h), cmap="RdBu_r",
                vmin=-1.6, vmax=1.6, aspect="auto", alpha=alpha, zorder=1,
            )
        ax.add_patch(Rectangle((x0, ys[0]), w, h, fc="none", ec=PURPLE, lw=1.6, zorder=3))
        return w

    w = matrix(36, z0)
    ax.text(43, 31, "embed", ha="center")
    ax.text(43, -3.5, r"$(N{+}1) \times D$", ha="center", color=GREY)
    arrow(ax, (29.4, 15), (35.2, 15), color=GREY)

    # encoder slab
    ax.add_patch(
        FancyBboxPatch((58, ys[-1]), 14, ys[0] + h - ys[-1], boxstyle="round,pad=0.3",
                       fc="#eef1f6", ec=GREY, lw=1.2)
    )
    for i in range(10):
        yc = ys[i] + h / 2
        ax.plot([58, 72], [yc, yc], color=GREY, lw=0.6, alpha=0.6)
    for a, b in [(0, 3), (0, 7), (2, 5), (4, 9), (1, 8), (0, 5), (3, 6)]:
        ya, yb = ys[a] + h / 2, ys[b] + h / 2
        ax.add_patch(Arc((65, (ya + yb) / 2), 7 + 0.5 * abs(a - b), abs(ya - yb),
                         theta1=-90, theta2=90, color=BLUE, lw=1.0, alpha=0.8))
    ax.text(65, 31, r"encoder $\times L$", ha="center")
    ax.text(65, -3.5, "all pairs attend", ha="center", color=GREY)
    arrow(ax, (51, 15), (56.8, 15), color=GREY)

    # output matrix with only the class row kept
    matrix(80, zL, highlight_only=True)
    ax.text(87, 31, "output", ha="center")
    ax.text(87, -3.5, "keep row 0", ha="center", color=GREY)
    arrow(ax, (73.2, 15), (79.2, 15), color=GREY)

    # head: class probabilities
    probs = np.array([0.08, 0.05, 0.80, 0.07])
    names = ["bird", "ball", "house", "car"]
    for i, (p, n) in enumerate(zip(probs, names)):
        yb = 21 - i * 4.2
        ax.add_patch(Rectangle((108, yb), 13 * p, 2.6, fc=ORANGE if p > 0.5 else "#f1d4b0",
                               ec="none"))
        ax.text(107.3, yb + 1.3, n, ha="right", va="center", fontsize=9)
    ax.text(110, 31, "MLP head", ha="center")
    ax.text(110, -3.5, r"$K$ class scores", ha="center", color=GREY)
    arrow(ax, (94.3, ys[0] + h / 2), (100.5, 21), color=PURPLE, rad=-0.25)

    fig.savefig(OUT / "overview.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: attention connects every pair
# --------------------------------------------------------------------------
def fig_all_pairs():
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4),
                             gridspec_kw={"height_ratios": [1, 1.5], "width_ratios": [5, 12]})
    for col, n in enumerate([5, 12]):
        ax = axes[0, col]
        xs = np.arange(n)
        for i in range(n):
            for j in range(i + 1, n):
                ax.add_patch(Arc(((i + j) / 2, 0), j - i, 0.55 * (j - i), theta1=180,
                                 theta2=360, color=BLUE, lw=0.9, alpha=0.7))
        ax.scatter(xs, np.zeros(n), s=90, fc="white", ec="black", zorder=3)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(-0.3 * n, 0.5)
        ax.set_aspect("equal")
        blank(ax)
        ax.set_title(f"{n} tokens, {n * (n - 1) // 2} pairs", fontsize=10)

        ax = axes[1, col]
        a = softmax(RNG.normal(0, 1.2, (n, n)))
        ax.imshow(a, cmap="Blues", vmin=0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("attends to")
        if col == 0:
            ax.set_ylabel("token")
        ax.set_title(rf"score matrix: {n} $\times$ {n} = {n * n} numbers", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "all_pairs.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: pixels as tokens cost too much
# --------------------------------------------------------------------------
def fig_pixel_cost():
    n_pix, n_patch = 250 * 250, 197
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4),
                                 gridspec_kw={"width_ratios": [1, 1.15]})
    ax.add_patch(Rectangle((0, 0), n_pix, n_pix, fc="#dbe6f5", ec=BLUE, lw=1.5))
    ax.add_patch(Rectangle((0, n_pix - n_patch), n_patch, n_patch, fc=RED, ec=RED))
    ax.annotate(
        "patches as tokens:\n197 x 197, drawn to scale",
        xy=(n_patch, n_pix - n_patch), xytext=(0.16 * n_pix, 0.72 * n_pix),
        arrowprops=dict(arrowstyle="-|>", color=RED), color=RED, fontsize=9,
    )
    ax.text(n_pix / 2, n_pix * 0.38, "pixels as tokens:\n62,500 x 62,500",
            ha="center", color=BLUE, fontsize=11)
    ax.set_xlim(-n_pix * 0.02, n_pix * 1.02)
    ax.set_ylim(-n_pix * 0.02, n_pix * 1.02)
    ax.set_aspect("equal")
    blank(ax)
    ax.set_title("one attention score matrix", fontsize=10)

    items = [
        ("250 x 250 image,\npixels", 62500, BLUE),
        ("224 x 224 image,\npixels", 224 * 224, BLUE),
        ("224 image,\n14 x 14 patches", 257, RED),
        ("224 image,\n16 x 16 patches", 197, RED),
        ("224 image,\n32 x 32 patches", 50, RED),
    ]
    ys = np.arange(len(items))[::-1]
    vals = [n * n for _, n, _ in items]
    bx.barh(ys, vals, color=[c for _, _, c in items], height=0.6)
    bx.set_xscale("log")
    bx.set_yticks(ys)
    bx.set_yticklabels([s for s, _, _ in items], fontsize=9)
    for y, (_, n, _), v in zip(ys, items, vals):
        bx.text(v * 1.4, y, f"{n:,} tokens\n{v:,.0f} scores", va="center", fontsize=8)
    bx.set_xlim(1e2, 1e13)
    bx.set_xlabel("attention scores per head, per layer (log scale)")
    fig.tight_layout()
    fig.savefig(OUT / "pixel_cost.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: local attention over pixels, or global attention over patches
# --------------------------------------------------------------------------
def fig_local_vs_patches():
    img = toy_image()
    n = img.shape[0]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 4.6))

    qy, qx, r = 27, 20, 3
    dim = img * 0.35 + 0.65 * 0.9
    dim[qy - r : qy + r + 1, qx - r : qx + r + 1] = img[qy - r : qy + r + 1, qx - r : qx + r + 1]
    ax.imshow(dim, interpolation="nearest")
    grid_lines(ax, n, 1, color="white", lw=0.25)
    ax.add_patch(Rectangle((qx - r - 0.5, qy - r - 0.5), 2 * r + 1, 2 * r + 1,
                           fc="none", ec=RED, lw=1.8))
    ax.add_patch(Rectangle((qx - 0.5, qy - 0.5), 1, 1, fc=RED, ec=RED))
    ax.set_title("local attention over pixels\none pixel sees a small window", fontsize=10)
    blank(ax)

    bx.imshow(img, interpolation="nearest")
    grid_lines(bx, n, P, color="white", lw=2)
    centres = [(c * P + P / 2 - 0.5, r_ * P + P / 2 - 0.5) for r_ in range(G) for c in range(G)]
    q = centres[4]
    for i, c in enumerate(centres):
        if i != 4:
            bx.plot([q[0], c[0]], [q[1], c[1]], color=RED, lw=1.6, zorder=3)
        bx.scatter(*c, s=70, fc="white", ec=RED, lw=1.5, zorder=4)
    bx.scatter(*q, s=90, fc=RED, ec=RED, zorder=5)
    bx.set_title("global attention over patches\none patch sees the whole image", fontsize=10)
    blank(bx)
    fig.tight_layout()
    fig.savefig(OUT / "local_vs_patches.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: image -> patches -> flat vectors -> embeddings
# --------------------------------------------------------------------------
def fig_patchify():
    img = toy_image()
    pats = patches_of(img)
    tokens, _, _ = toy_tokens()
    fig = plt.figure(figsize=(10.5, 5.6))
    gs = fig.add_gridspec(3, 12, height_ratios=[1, 2.6, 1.3], width_ratios=[3.4, 1.9] + [1] * 9 + [0.1],
                          hspace=0.25, wspace=0.35)

    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(img, interpolation="nearest")
    grid_lines(ax, P * G, P, lw=2)
    for i in range(9):
        r, c = divmod(i, G)
        ax.text(c * P + 1.5, r * P + 3.5, str(i + 1), color="white", fontsize=11,
                fontweight="bold")
    # reading-order path
    for r in range(G):
        y = r * P + P / 2 - 0.5
        arrow(ax, (6, y), (P * G - 6, y), color="white", lw=1.2)
    blank(ax)
    ax.set_title("48 x 48 x 3 image\n3 x 3 patches of 16 x 16", fontsize=10)

    labels = ["patch\n16 x 16 x 3", "unroll\n256 pixels x 3\n= 768 numbers", r"$\times\,\mathbf{E}$" + "\n12 numbers"]
    for row, lab in enumerate(labels):
        lx = fig.add_subplot(gs[row, 1])
        blank(lx)
        lx.text(0.5, 0.5, lab, ha="center", va="center", fontsize=9)

    for i in range(9):
        a = fig.add_subplot(gs[0, i + 2])
        a.imshow(pats[i], interpolation="nearest")
        a.set_title(str(i + 1), fontsize=9)
        blank(a)
        b = fig.add_subplot(gs[1, i + 2])
        # the patch read row by row: 256 pixels, each with 3 colour values
        flat = pats[i].reshape(-1, 3)  # [256, 3]
        b.imshow(flat[:, None, :], aspect="auto", interpolation="nearest")
        blank(b)
        c = fig.add_subplot(gs[2, i + 2])
        c.imshow(tokens[i + 1][:, None], cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
        blank(c)
    fig.savefig(OUT / "patchify.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: class token and position embeddings
# --------------------------------------------------------------------------
def fig_tokens():
    tokens, pos, z0 = toy_tokens()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    titles = ["[class] token and patch embeddings", "position embeddings", r"encoder input $\mathbf{z}_0$"]
    for ax, m, t in zip(axes, [tokens, pos, z0], titles):
        ax.imshow(m.T, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
        ax.set_xticks(range(10))
        ax.set_xticklabels(["*"] + [str(i) for i in range(1, 10)])
        ax.set_yticks([])
        ax.set_title(t, fontsize=10)
        ax.add_patch(Rectangle((-0.5, -0.5), 1, D, fc="none", ec=PURPLE, lw=2))
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel(f"D = {D} numbers")
    axes[0].set_xlabel("token")
    axes[1].set_xlabel("position (row of the lookup table)")
    axes[2].set_xlabel("token")
    fig.tight_layout(w_pad=3.5)
    for sym, left, right in [("+", axes[0], axes[1]), ("=", axes[1], axes[2])]:
        xm = (left.get_position().x1 + right.get_position().x0) / 2
        fig.text(xm, 0.55, sym, fontsize=20, ha="center", va="center")
    fig.savefig(OUT / "tokens.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: one attention step with 2-D vectors
# --------------------------------------------------------------------------
def attention_numbers():
    """The worked example in the notes: one query, three tokens, d = 2."""
    q = np.array([2.0, 1.0])
    keys = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    vals = np.array([[1.0, 2.0], [3.0, 0.0], [0.0, -2.0]])
    scores = keys @ q / np.sqrt(2)
    w = softmax(scores)
    return q, keys, vals, scores, w, w @ vals


def fig_attention():
    q, keys, vals, scores, w, out = attention_numbers()
    cols = [BLUE, GREEN, ORANGE]
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(10.5, 3.6),
                                     gridspec_kw={"width_ratios": [1.1, 0.8, 1.2]})
    for k, c, i in zip(keys, cols, range(3)):
        arrow(ax, (0, 0), tuple(k), color=c, lw=2)
        ax.text(k[0] * 1.18, k[1] * 1.18 + 0.05, rf"$k_{i + 1}$", color=c, ha="center")
    arrow(ax, (0, 0), tuple(q), color="black", lw=2)
    ax.text(q[0] + 0.05, q[1] + 0.1, r"$q$")
    ax.set_xlim(-1.5, 2.5)
    ax.set_ylim(-0.8, 1.6)
    ax.set_aspect("equal")
    ax.axhline(0, color=GREY, lw=0.5)
    ax.axvline(0, color=GREY, lw=0.5)
    ax.set_title("1. compare query with keys", fontsize=10)
    blank(ax)

    bx.bar(range(3), w, color=cols)
    for i, (s, p) in enumerate(zip(scores, w)):
        bx.text(i, p + 0.02, f"{p:.2f}", ha="center")
    bx.set_xticks(range(3))
    bx.set_xticklabels([rf"$q\cdot k_{i + 1}$" + f"\n= {s * np.sqrt(2):.0f}" for i, s in enumerate(scores)])
    bx.set_ylim(0, 0.8)
    bx.set_yticks([])
    bx.spines["left"].set_visible(False)
    bx.set_title("2. softmax gives weights", fontsize=10)

    for v, c, p, i in zip(vals, cols, w, range(3)):
        cx.plot([out[0], v[0]], [out[1], v[1]], color=c, lw=1 + 8 * p, alpha=0.6,
                solid_capstyle="round")
        cx.scatter(*v, s=80, color=c, zorder=3)
        cx.text(v[0] + 0.15, v[1] + 0.12, rf"$v_{i + 1}$", color=c)
    cx.fill(vals[:, 0], vals[:, 1], color=GREY, alpha=0.08)
    cx.scatter(*out, s=130, marker="*", color="black", zorder=4)
    cx.text(out[0] + 0.15, out[1] + 0.15, f"output\n({out[0]:.2f}, {out[1]:.2f})", fontsize=9)
    cx.set_xlim(-0.6, 3.8)
    cx.set_ylim(-2.5, 2.7)
    cx.set_aspect("equal")
    cx.set_title("3. weighted average of values", fontsize=10)
    blank(cx)
    fig.tight_layout()
    fig.savefig(OUT / "attention_step.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: one encoder block as a residual stream
# --------------------------------------------------------------------------
def fig_encoder_block():
    _, _, z0 = toy_tokens()
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal")
    blank(ax)

    ys = 8  # stream height
    ax.add_patch(Rectangle((6, ys - 1), 88, 2, fc="#d9dde3", ec="none", zorder=0))
    arrow(ax, (94, ys), (98, ys), color=GREY, lw=2)

    def thumb(x, z, label):
        ax.imshow(z.T, extent=(x - 4, x + 4, ys - 4.5, ys + 4.5), cmap="RdBu_r",
                  vmin=-1.6, vmax=1.6, aspect="auto", zorder=2)
        ax.add_patch(Rectangle((x - 4, ys - 4.5), 8, 9, fc="none", ec="black", lw=0.8, zorder=3))
        ax.text(x, ys - 7, label, ha="center", fontsize=10)

    z1 = z0 + 0.6 * RNG.normal(0, 1, z0.shape)
    z2 = z1 + 0.6 * RNG.normal(0, 1, z0.shape)
    thumb(8, z0, r"$\mathbf{z}_{\ell-1}$")
    thumb(51, z1, r"$\mathbf{z}'_{\ell}$")
    thumb(92, z2, r"$\mathbf{z}_{\ell}$")

    def branch(x0, x1, colour, name, mixing):
        ax.plot([x0, x0, x0 + 4], [ys + 1, 26, 26], color=colour, lw=1.6)
        # layer norm
        ax.add_patch(FancyBboxPatch((x0 + 4, 23.5), 5, 5, boxstyle="round,pad=0.2",
                                    fc="#fdf3cf", ec=GREY))
        ax.text(x0 + 6.5, 26, "LN", ha="center", va="center", fontsize=9)
        ax.plot([x0 + 9.2, x0 + 12], [26, 26], color=colour, lw=1.6)
        # main box with a pictogram of what it does to the tokens
        bw = x1 - x0 - 16
        ax.add_patch(FancyBboxPatch((x0 + 12, 18), bw, 16, boxstyle="round,pad=0.2",
                                    fc="white", ec=colour, lw=1.6))
        ax.text(x0 + 12 + bw / 2, 36, name, ha="center", color=colour, fontsize=10)
        txs = np.linspace(x0 + 14.5, x0 + 9.5 + bw, 6)
        for tx in txs:
            ax.add_patch(Rectangle((tx - 0.8, 20), 1.6, 3.2, fc="#d9dde3", ec=GREY, lw=0.6))
            ax.add_patch(Rectangle((tx - 0.8, 28.5), 1.6, 3.2, fc=colour, ec=colour, alpha=0.75))
        if mixing:
            for a in txs:
                for b in txs:
                    ax.plot([a, b], [23.2, 28.5], color=colour, lw=0.5, alpha=0.6)
        else:
            for a in txs:
                arrow(ax, (a, 23.2), (a, 28.5), color=colour, lw=1.0)
        ax.plot([x0 + 12 + bw + 0.2, x1, x1], [26, 26, ys + 2.6], color=colour, lw=1.6)
        arrow(ax, (x1, ys + 4), (x1, ys + 1.9), color=colour, lw=1.6)
        ax.add_patch(plt.Circle((x1, ys), 1.8, fc="white", ec="black", zorder=4))
        ax.text(x1, ys, "+", ha="center", va="center", fontsize=12, zorder=5)

    branch(16, 43, BLUE, "multi-head self-attention", True)
    branch(58, 84, GREEN, "MLP", False)
    ax.text(29.5, 15.3, "mixes tokens with each other", ha="center", fontsize=8, color=BLUE)
    ax.text(71, 15.3, "changes each token alone", ha="center", fontsize=8, color=GREEN)
    fig.savefig(OUT / "encoder_block.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: how far one position can see
# --------------------------------------------------------------------------
def fig_receptive_field():
    n, c = 14, 6
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.1))
    specs = [("CNN, after layer 1", 1), ("CNN, after layer 2", 2), ("CNN, after layer 3", 3),
             ("ViT, after layer 1", None)]
    for ax, (title, r) in zip(axes, specs):
        m = np.zeros((n, n))
        if r is None:
            m[:] = 1
        else:
            m[c - r : c + r + 1, c - r : c + r + 1] = 1
        colour = RED if r is None else BLUE
        ax.imshow(m, cmap=matplotlib.colors.ListedColormap(["#eef1f6", colour]), vmin=0, vmax=1,
                  alpha=0.85)
        grid_lines(ax, n, 1, color="white", lw=0.8)
        ax.add_patch(Rectangle((c - 0.5, c - 0.5), 1, 1, fc="black"))
        side = n if r is None else 2 * r + 1
        ax.set_title(f"{title}\n{side} x {side} cells", fontsize=10)
        blank(ax)
    fig.tight_layout()
    fig.savefig(OUT / "receptive_field.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: position embeddings stretched to a finer grid
# --------------------------------------------------------------------------
def bilinear(a, m):
    """Resize a square 2-D array to m x m with bilinear interpolation."""
    n = a.shape[0]
    src, dst = np.linspace(0, 1, n), np.linspace(0, 1, m)
    rows = np.stack([np.interp(dst, src, r) for r in a])  # [n, m]
    return np.stack([np.interp(dst, src, col) for col in rows.T]).T  # [m, m]


def fig_pos_interp():
    n, m = 14, 24
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    chan = np.sin(2.2 * np.pi * x) * np.cos(1.3 * np.pi * y) + 0.15 * RNG.normal(size=(n, n))
    big = bilinear(chan, m)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8, 4.1))
    for a, z, k, res in [(ax, chan, n, 224), (bx, big, m, 384)]:
        a.imshow(z, cmap="RdBu_r", vmin=-1.3, vmax=1.3, extent=(0, 1, 1, 0))
        for t in np.linspace(0, 1, k + 1):
            a.plot([t, t], [0, 1], color="white", lw=0.5)
            a.plot([0, 1], [t, t], color="white", lw=0.5)
        a.set_title(f"{res} x {res} image: {k} x {k} = {k * k} positions", fontsize=10)
        blank(a)
    fig.tight_layout()
    fig.savefig(OUT / "pos_interp.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: Table 2, accuracy against pre-training compute
# --------------------------------------------------------------------------
def fig_results():
    # (label, TPUv3-core-days, ImageNet top-1, colour, text offset)
    rows = [
        ("ViT-L/16, ImageNet-21k", 230, 85.30, RED, (8, -4)),
        ("ViT-L/16, JFT-300M", 680, 87.76, RED, (8, -4)),
        ("ViT-H/14, JFT-300M", 2500, 88.55, RED, (-8, 7)),
        ("BiT-L (ResNet152x4), JFT-300M", 9900, 87.54, BLUE, (-8, -13)),
        ("Noisy Student (EfficientNet-L2)", 12300, 88.4, BLUE, (-8, -13)),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for label, x, y, c, off in rows:
        ax.scatter(x, y, s=90, color=c, zorder=3)
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", fontsize=9,
                    ha="left" if off[0] > 0 else "right", color=c)
    ax.set_xscale("log")
    ax.set_xlim(120, 20000)
    ax.set_ylim(84.8, 89.2)
    ax.set_xlabel("pre-training compute, TPUv3-core-days (log scale)")
    ax.set_ylabel("ImageNet top-1 accuracy (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "results_compute.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the shape of the data at every stage of ViT-Base/16, to scale
# --------------------------------------------------------------------------
def fig_shapes():
    u = 4.2 / 768  # drawing units per number: all shapes share this scale
    mw, mh = 768 * u, 196 * u  # a 196 x 768 matrix
    RAW, EMB = "#cfe0f5", "#f3cfc6"
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    ax.set_xlim(-0.6, 17.6)
    ax.set_ylim(-0.5, 9.6)
    ax.set_aspect("equal")
    blank(ax)

    def dims(x, y, w, h, rows, cols):
        ax.text(x + w / 2, y + h + 0.12, cols, ha="center", va="bottom", fontsize=8, color=GREY)
        ax.text(x - 0.12, y + h / 2, rows, ha="right", va="center", fontsize=8, color=GREY,
                rotation=90)

    def matrix(x, y, colour, cls=False, bands=True):
        ax.add_patch(Rectangle((x, y), mw, mh, fc=colour, ec="black", lw=0.9))
        if bands:  # one band per row of patches in the image: 14 bands of 14 tokens
            for b in range(1, 14):
                ax.plot([x, x + mw], [y + mh * b / 14] * 2, color="white", lw=0.6)
        if cls:  # the extra row, drawn thicker than 1/197 so it can be seen
            ax.add_patch(Rectangle((x, y + mh), mw, 0.09, fc=PURPLE, ec="black", lw=0.6))

    def caption(x, y, w, title, params=None):
        ax.text(x + w / 2, y - 0.22, title, ha="center", va="top", fontsize=10)
        if params:
            ax.text(x + w / 2, y - 0.62, params, ha="center", va="top", fontsize=8, color=GREY)

    def step(x0, x1, y, label):
        arrow(ax, (x0, y), (x1, y), color=GREY)
        ax.text((x0 + x1) / 2, y + 0.14, label, ha="center", va="bottom", fontsize=9)

    xs = [0.6, 6.2, 12.4]
    # ---- row A: image, unrolled patches, projected patches
    ya = 7.2
    side = 224 * u
    ix, iy = xs[0] + (mw - side) / 2, ya - 0.1
    for k, c in enumerate([BLUE, GREEN, RED]):
        o = (2 - k) * 0.12
        ax.add_patch(Rectangle((ix + o, iy + o), side, side, fc=c, ec="black", lw=0.8, alpha=0.9))
    for g in range(1, 14):
        ax.plot([ix + side * g / 14] * 2, [iy, iy + side], color="white", lw=0.4)
        ax.plot([ix, ix + side], [iy + side * g / 14] * 2, color="white", lw=0.4)
    dims(ix, iy, side, side + 0.24, "224", "224, 3 channels")
    caption(xs[0], iy, mw, "image")
    matrix(xs[1], ya, RAW)
    dims(xs[1], ya, mw, mh, "196 patches", "768 pixel values")
    caption(xs[1], ya, mw, "196 x 768")
    step(ix + side + 0.45, xs[1] - 0.45, ya + mh / 2, "cut, unroll")
    matrix(xs[2], ya, EMB)
    dims(xs[2], ya, mw, mh, "196 tokens", "768 numbers")
    caption(xs[2], ya, mw, "196 x 768", "E: 590,592 parameters")
    step(xs[1] + mw + 0.25, xs[2] - 0.45, ya + mh / 2, r"$\times\,\mathbf{E}$")

    # ---- row B: class token, position embeddings, 12 layers
    yb = 3.9
    matrix(xs[0], yb, EMB, cls=True)
    dims(xs[0], yb, mw, mh + 0.09, "197", "768")
    caption(xs[0], yb, mw, "197 x 768", "[class] token: 768 parameters")
    ax.annotate("", xy=(xs[0] + mw / 2, yb + mh + 0.6), xytext=(xs[2] + mw / 2, ya - 1.05),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4,
                                connectionstyle="angle,angleA=0,angleB=90,rad=8"))
    ax.text(xs[1] + mw / 2, 5.75, "put the [class] token in front: one more row", ha="center",
            va="bottom", fontsize=9)
    matrix(xs[1], yb, EMB, cls=True)
    caption(xs[1], yb, mw, "197 x 768", "position table: 151,296 parameters")
    step(xs[0] + mw + 0.25, xs[1] - 0.25, yb + mh / 2, r"$+\,\mathbf{E}_{pos}$")
    n_layers, off = 12, 0.075
    for k in range(n_layers - 1, -1, -1):
        last = k == 0
        ax.add_patch(Rectangle((xs[2] + k * off, yb + k * off), mw, mh,
                               fc=EMB if last else "#f8e4df", ec="black", lw=0.9 if last else 0.5))
    ax.add_patch(Rectangle((xs[2], yb + mh), mw, 0.09, fc=PURPLE, ec="black", lw=0.6))
    caption(xs[2], yb, mw + n_layers * off, "197 x 768 after each of 12 layers",
            "85,054,464 parameters")
    step(xs[1] + mw + 0.25, xs[2] - 0.25, yb + mh / 2, "encoder")

    # ---- row C: class row, class scores
    yc = 0.9
    ax.add_patch(Rectangle((xs[1], yc), mw, 0.14, fc=PURPLE, ec="black", lw=0.6))
    caption(xs[1], yc, mw, "768", "final LN: 1,536 parameters")
    ax.annotate("", xy=(xs[1] + mw + 0.25, yc + 0.07), xytext=(xs[2] + mw / 2, yb - 1.05),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4,
                                connectionstyle="angle,angleA=90,angleB=0,rad=8"))
    ax.text(xs[2] + mw / 2 + 0.15, 1.75, "keep row 0, LN", ha="left", va="center", fontsize=9)
    hw = 1000 * u
    ax.add_patch(Rectangle((xs[0] - 0.4, yc), hw, 0.14, fc=ORANGE, ec="black", lw=0.6))
    caption(xs[0] - 0.4, yc, hw, "1000 class scores", "head: 769,000 parameters")
    step(xs[1] - 0.25, xs[0] - 0.4 + hw + 0.25, yc + 0.07, "head")

    fig.savefig(OUT / "shapes.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: where the parameters of ViT-Base/16 are
# --------------------------------------------------------------------------
def fig_parameters():
    att, mlp = 2_362_368, 4_722_432 + 3_072  # the two layer norms go with the MLP bar
    small = [("patch projection", 590_592, RED), ("position table", 151_296, PURPLE),
             ("class token + final LN", 2_304, GREY)]
    head = 769_000
    fig, ax = plt.subplots(figsize=(11, 2.5))
    x = 0.0
    for name, n, c in small[:2]:
        ax.barh(0, n, left=x, color=c, height=0.6)
        x += n
    x += small[2][1]
    x_layers = x
    for k in range(12):
        ax.barh(0, att, left=x, color=BLUE, height=0.6, ec="white", lw=0.8)
        ax.barh(0, mlp, left=x + att, color=GREEN, height=0.6, ec="white", lw=0.8)
        ax.text(x + (att + mlp) / 2, 0.42, str(k + 1), ha="center", fontsize=8, color=GREY)
        x += att + mlp
    ax.barh(0, head, left=x, color=ORANGE, height=0.6)
    total = x + head
    ax.text((x_layers + x) / 2, 0.68, "encoder layer", ha="center", fontsize=9, color=GREY)
    ax.annotate("patch projection 0.59M\nposition table 0.15M", xy=(370_000, -0.3),
                xytext=(0, -1.15), fontsize=8, va="top",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.annotate("head 0.77M", xy=(x + head / 2, -0.3), xytext=(total, -1.15), fontsize=8,
                va="top", ha="right", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.text(x_layers + 2 * (att + mlp) + att / 2, -0.4, "attention\n2.36M", ha="center", va="top", fontsize=8,
            color=BLUE)
    ax.text(x_layers + 2 * (att + mlp) + att + mlp / 2, -0.4, "MLP\n4.72M", ha="center", va="top", fontsize=8,
            color=GREEN)
    ax.set_xlim(-total * 0.005, total * 1.005)
    ax.set_ylim(-1.9, 1.0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(0, 90e6, 10e6))
    ax.set_xticklabels([f"{int(v / 1e6)}M" for v in np.arange(0, 90e6, 10e6)])
    ax.set_xlabel(f"parameters, {int(total):,} in total")
    assert int(total) == 86_567_656
    fig.tight_layout()
    fig.savefig(OUT / "parameters.png")
    plt.close(fig)


if __name__ == "__main__":
    q, keys, vals, scores, w, out = attention_numbers()
    print("attention example: scores", scores.round(3), "weights", w.round(3), "output", out.round(3))
    fig_overview()
    fig_all_pairs()
    fig_pixel_cost()
    fig_local_vs_patches()
    fig_patchify()
    fig_tokens()
    fig_attention()
    fig_encoder_block()
    fig_receptive_field()
    fig_pos_interp()
    fig_results()
    fig_shapes()
    fig_parameters()
    print("wrote figures to", OUT)
