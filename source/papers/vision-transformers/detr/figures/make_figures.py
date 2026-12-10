"""Figures for the DETR walkthrough. All of them are toy illustrations made for
these notes; none is copied from the paper. The matching, GIoU, positional
encoding and slot figures are computed, not drawn by hand. The results plot
uses numbers from the paper.

Run from the repository root:

    uv run --with matplotlib --with numpy --with scipy --with torch \
        source/papers/vision-transformers/detr/figures/make_figures.py

Add --fast to skip the slot figure, which trains a small network (about 20 s).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY, RED = "#3b6fb6", "#e08a2c", "#3f9b6b", "#8a8f98", "#c0392b"
PURPLE = "#7d5ba6"
PALETTE = [BLUE, ORANGE, GREEN, RED, PURPLE, "#17becf"]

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

IMG_W, IMG_H = 1.0, 0.75


def blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# --------------------------------------------------------------------------
# A toy image with three objects. Boxes are (x0, y0, x1, y1), y down.
# --------------------------------------------------------------------------
GT = np.array([[0.10, 0.36, 0.34, 0.60],   # ball
               [0.42, 0.14, 0.72, 0.40],   # crate
               [0.64, 0.36, 0.92, 0.66]])  # tent
NAMES = ["ball", "crate", "tent"]
OBJ_COL = [RED, BLUE, GREEN]


def scene(ax, dim=1.0, frame=True):
    ax.set_xlim(0, IMG_W)
    ax.set_ylim(IMG_H, 0)
    ax.set_aspect("equal")
    blank(ax)
    ax.add_patch(Rectangle((0, 0), IMG_W, IMG_H, fc="#eef2f6", ec="none"))
    ax.add_patch(Rectangle((0, 0.56), IMG_W, 0.19, fc="#dfe7d6", ec="none"))
    a = 0.55 * dim
    ax.add_patch(Circle((0.22, 0.48), 0.12, fc=RED, ec="none", alpha=a))
    ax.add_patch(Rectangle((0.42, 0.14), 0.30, 0.26, fc=BLUE, ec="none", alpha=a))
    ax.add_patch(Polygon([(0.64, 0.66), (0.92, 0.66), (0.78, 0.36)], fc=GREEN, ec="none", alpha=a))
    if frame:
        ax.add_patch(Rectangle((0, 0), IMG_W, IMG_H, fc="none", ec="#5b6470", lw=0.8))


def box(ax, b, color, lw=1.6, ls="-", alpha=1.0, **kw):
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fc="none", ec=color, lw=lw, ls=ls,
                           alpha=alpha, **kw))


def area(b):
    return np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)


def iou_giou(a, b):
    """IoU and generalised IoU of two boxes (x0, y0, x1, y1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    inter = area(np.array([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]))
    union = area(a) + area(b) - inter
    hull = area(np.array([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]))
    iou = inter / union
    return iou, iou - (hull - union) / hull


def cxcywh(b):
    b = np.asarray(b, float)
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])


def l1(a, b):
    """L1 distance in the paper's box format: centre, width, height, all
    relative to the image size."""
    s = np.array([IMG_W, IMG_H, IMG_W, IMG_H])
    return np.abs(cxcywh(a) / s - cxcywh(b) / s).sum()


# --------------------------------------------------------------------------
# Figure: the indirect route (anchors, duplicates, NMS) against a set
# --------------------------------------------------------------------------
def nms(boxes, scores, thr=0.5):
    keep = []
    for i in np.argsort(-scores):
        if all(iou_giou(boxes[i], boxes[k])[0] < thr for k in keep):
            keep.append(i)
    return keep


def fig_problem():
    rng = np.random.default_rng(0)
    anchors = []
    for cx in np.linspace(0.08, 0.92, 9):
        for cy in np.linspace(0.08, 0.67, 6):
            for s in (0.16, 0.26, 0.36):
                anchors.append([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2])
    anchors = np.array(anchors)
    ious = np.array([[iou_giou(a, g)[0] for g in GT] for a in anchors])
    owner, best = ious.argmax(1), ious.max(1)
    pos = np.where(best > 0.4)[0]
    raw = np.array([GT[owner[i]] + rng.normal(0, 0.012, 4) for i in pos])
    scores = best[pos] + rng.normal(0, 0.03, len(pos))
    keep = nms(raw, scores)
    print(f"problem figure: {len(anchors)} anchors, {len(pos)} positive, {len(keep)} after NMS")

    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.7))
    scene(axes[0])
    for a in anchors:
        box(axes[0], a, GREY, lw=0.35, alpha=0.5)
    axes[0].set_title(f"1. start from {len(anchors)} fixed boxes", fontsize=10)
    scene(axes[1])
    for b, i in zip(raw, pos):
        box(axes[1], b, OBJ_COL[owner[i]], lw=1.0)
    axes[1].set_title(f"2. the network outputs {len(pos)} boxes", fontsize=10)
    scene(axes[2])
    for k in keep:
        box(axes[2], raw[k], OBJ_COL[owner[pos[k]]], lw=1.8)
    axes[2].set_title(f"3. a rule deletes all but {len(keep)}", fontsize=10)
    scene(axes[3])
    for g, c in zip(GT, OBJ_COL):
        box(axes[3], g + rng.normal(0, 0.006, 4), c, lw=1.8)
    for k in range(3):
        axes[3].text(0.06 + 0.07 * k, 0.085, "∅", fontsize=11, ha="center", va="center", color="#5b6470",
                     bbox=dict(fc="white", ec="#5b6470", lw=0.6, boxstyle="round,pad=0.18"))
    axes[3].set_title("DETR: 6 slots, 3 boxes, 3 empty", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "problem.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: bipartite matching on the toy image
# --------------------------------------------------------------------------
PRED = np.array([[0.12, 0.33, 0.35, 0.62],   # 1: on the ball
                 [0.66, 0.40, 0.95, 0.70],   # 2: on the tent
                 [0.05, 0.40, 0.30, 0.57],   # 3: on the ball again
                 [0.40, 0.11, 0.70, 0.43],   # 4: on the crate
                 [0.50, 0.20, 0.90, 0.62],   # 5: over crate and tent
                 [0.30, 0.60, 0.44, 0.72]])  # 6: on nothing
# class probabilities per prediction: ball, crate, tent, no object
PROB = np.array([[0.80, 0.03, 0.02, 0.15],
                 [0.02, 0.10, 0.63, 0.25],
                 [0.55, 0.05, 0.05, 0.35],
                 [0.03, 0.72, 0.05, 0.20],
                 [0.02, 0.30, 0.28, 0.40],
                 [0.05, 0.03, 0.02, 0.90]])


def match_cost():
    cost = np.zeros((len(GT), len(PRED)))
    for i, g in enumerate(GT):
        for j, p in enumerate(PRED):
            cost[i, j] = -PROB[j, i] + 5 * l1(g, p) + 2 * (1 - iou_giou(g, p)[1])
    return cost


def fig_matching():
    cost = match_cost()
    rows, cols = linear_sum_assignment(cost)
    print("matching:", {NAMES[r]: int(c) + 1 for r, c in zip(rows, cols)}, "total cost", cost[rows, cols].sum().round(2))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), gridspec_kw={"width_ratios": [1, 1.15, 1]})

    ax = axes[0]
    scene(ax)
    for j, p in enumerate(PRED):
        box(ax, p, "black", lw=1.1, ls="--")
        ax.text(p[0] + 0.012, p[1] + 0.012, str(j + 1), fontsize=9, va="top", fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_title("6 predictions (dashed) on 3 objects", fontsize=10)

    ax = axes[1]
    ax.imshow(cost, cmap="Greys", vmin=0, vmax=cost.max() * 1.25)
    for i in range(cost.shape[0]):
        for j in range(cost.shape[1]):
            ax.text(j, i, f"{cost[i, j]:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if cost[i, j] > 0.62 * cost.max() * 1.25 else "black")
    for r, c in zip(rows, cols):
        ax.add_patch(Rectangle((c - 0.46, r - 0.46), 0.92, 0.92, fc="none", ec=OBJ_COL[r], lw=2.6))
    ax.set_xticks(range(6), [str(j + 1) for j in range(6)])
    ax.set_yticks(range(3), NAMES)
    ax.set_xlabel("prediction")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("cost of each pair; coloured: the cheapest\nassignment with one prediction per object", fontsize=10)

    ax = axes[2]
    scene(ax)
    matched = dict(zip(cols, rows))
    for j, p in enumerate(PRED):
        if j in matched:
            box(ax, p, OBJ_COL[matched[j]], lw=1.8, ls="--")
            box(ax, GT[matched[j]], OBJ_COL[matched[j]], lw=1.8)
        else:
            box(ax, p, GREY, lw=1.0, ls=":")
            ax.text((p[0] + p[2]) / 2, (p[1] + p[3]) / 2, "∅", ha="center", va="center", fontsize=12, color="#444")
    ax.set_title("targets: matched slots get a box,\nslots 3, 5, 6 get \"no object\"", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "matching.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: predictions and labels as the two sides of a bipartite graph
# --------------------------------------------------------------------------
def mini(ax, x, y, w, b, color, ls="-"):
    """A small copy of the toy image at (x, y), width w, with one box b.
    b = None draws an empty card."""
    h = w * IMG_H
    ax.add_patch(Rectangle((x, y), w, h, fc="#eef2f6" if b is not None else "white", ec="#5b6470", lw=0.7))
    if b is None:
        ax.text(x + w / 2, y + h / 2, "∅", ha="center", va="center", fontsize=13, color="#5b6470")
        return

    def m(u, v):
        return x + u * w, y + h - v * w

    ax.add_patch(Circle(m(0.22, 0.48), 0.12 * w, fc=RED, ec="none", alpha=0.45))
    ax.add_patch(Rectangle(m(0.42, 0.40), 0.30 * w, 0.26 * w, fc=BLUE, ec="none", alpha=0.45))
    ax.add_patch(Polygon([m(0.64, 0.66), m(0.92, 0.66), m(0.78, 0.36)], fc=GREEN, ec="none", alpha=0.45))
    x0, y1 = m(b[0], b[3])
    ax.add_patch(Rectangle((x0, y1), (b[2] - b[0]) * w, (b[3] - b[1]) * w, fc="none", ec=color, lw=1.6, ls=ls))


def fig_bipartite():
    cost = match_cost()
    n = len(PRED)
    full = np.zeros((n, n))  # rows: labels padded with "no object"; that padding costs 0
    full[: len(GT)] = cost
    rows, cols = linear_sum_assignment(full)
    best = dict(zip(rows, cols))
    bad = {0: 2, 1: 4, 2: 1, 3: 0, 4: 3, 5: 5}
    n_assign = int(np.prod(np.arange(n, n - len(GT), -1)))
    print(f"bipartite: {n_assign} ways to give 3 objects their own prediction out of 6; "
          f"bad {sum(full[i, j] for i, j in bad.items()):.1f}, best {sum(full[i, j] for i, j in best.items()):.1f}; "
          f"100 slots, 7 objects: {np.prod(np.arange(100.0, 93, -1)):.1e}")
    cls = NAMES + ["∅"]
    w, gap = 0.9, 1.0
    xl, xr = 0.0, 3.6
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.6))
    panels = [("every prediction could be the partner\nof every label", None),
              ("one assignment", bad), ("the cheapest assignment", best)]
    for ax, (title, sigma) in zip(axes, panels):
        ys = [(n - 1 - k) * gap for k in range(n)]
        for k in range(n):
            top = PROB[k].argmax()
            mini(ax, xl, ys[k], w, PRED[k], "black", ls="--")
            ax.text(xl - 0.12, ys[k] + w * IMG_H / 2, f"{k + 1}", ha="right", va="center", fontsize=10,
                    fontweight="bold")
            ax.text(xl + w / 2, ys[k] - 0.05, f"{cls[top]} {PROB[k, top]:.2f}", ha="center", va="top", fontsize=7.5)
            if k < len(GT):
                mini(ax, xr, ys[k], w, GT[k], OBJ_COL[k])
                ax.text(xr + w / 2, ys[k] - 0.05, NAMES[k], ha="center", va="top", fontsize=7.5, color=OBJ_COL[k])
            else:
                mini(ax, xr, ys[k], w, None, GREY)
        mid = w * IMG_H / 2
        if sigma is None:
            for i in range(n):
                for j in range(n):
                    ax.plot([xl + w + 0.08, xr - 0.08], [ys[j] + mid, ys[i] + mid], color=GREY, lw=0.6, alpha=0.7)
            sub = "which pairs should the loss compare?"
        else:
            total = 0.0
            for i, j in sigma.items():
                real = i < len(GT)
                c = OBJ_COL[i] if real else GREY
                ax.plot([xl + w + 0.08, xr - 0.08], [ys[j] + mid, ys[i] + mid], color=c, lw=2.4 if real else 1.0,
                        ls="-" if real else ":")
                if real:
                    total += full[i, j]
                    t = 0.9
                    ax.text(xl + w + 0.08 + t * (xr - xl - w - 0.16), ys[j] + mid + t * (ys[i] - ys[j]),
                            f"{full[i, j]:.1f}", fontsize=9, color=c, ha="center", va="center",
                            bbox=dict(fc="white", ec="none", pad=0.8))
            sub = f"total cost {total:.1f}"
        ax.text((xl + xr + w) / 2, -0.62, sub, ha="center", fontsize=10)
        ax.text(xl + w / 2, n * gap - 0.2, "N = 6\npredictions", ha="center", va="bottom", fontsize=9)
        ax.text(xr + w / 2, n * gap - 0.2, "3 labels, filled\nup to N = 6", ha="center", va="bottom", fontsize=9)
        ax.set_xlim(-0.5, xr + w + 0.15)
        ax.set_ylim(-0.8, n * gap + 0.75)
        ax.set_aspect("equal")
        blank(ax)
        ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "bipartite.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: why the box loss has two parts
# --------------------------------------------------------------------------
def fig_boxloss():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    cases = [("large box", np.array([0.15, 0.10, 0.75, 0.60])), ("small box", np.array([0.40, 0.30, 0.52, 0.40]))]
    for ax, (name, g) in zip(axes, cases):
        w, h = g[2] - g[0], g[3] - g[1]
        p = g + np.array([0.2 * w, 0.2 * h, 0.2 * w, 0.2 * h])  # shifted by 20% of its size
        ax.set_xlim(0, 1)
        ax.set_ylim(0.75, 0)
        ax.set_aspect("equal")
        blank(ax)
        ax.add_patch(Rectangle((0, 0), 1, 0.75, fc="#eef2f6", ec="#5b6470", lw=0.8))
        box(ax, g, "black", lw=1.8)
        box(ax, p, RED, lw=1.8, ls="--")
        i, gi = iou_giou(g, p)
        ax.set_title(f"{name}, prediction off by 20% of its size\nL1 = {l1(g, p):.3f}     GIoU loss = {1 - gi:.2f}",
                     fontsize=10)
        print(f"box loss {name}: L1 {l1(g, p):.4f}  IoU {i:.3f}  GIoU {gi:.3f}")

    ax = axes[2]
    g = np.array([0.0, 0.0, 1.0, 1.0])
    off = np.linspace(0, 3, 300)
    vals = np.array([iou_giou(g, g + np.array([o, 0, o, 0])) for o in off])
    ax.plot(off, 1 - vals[:, 0], color=GREY, lw=2, label="1 - IoU")
    ax.plot(off, 1 - vals[:, 1], color=RED, lw=2, label="GIoU loss")
    ax.axvline(1.0, color="black", lw=0.8, ls=":")
    ax.text(1.04, 0.12, "boxes stop\noverlapping", fontsize=8.5)
    ax.set_xlabel("shift of the prediction, in box widths")
    ax.set_ylabel("loss")
    ax.set_ylim(0, 2)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("moving a box away from its target", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "boxloss.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: sizes, drawn to scale
# --------------------------------------------------------------------------
def fig_shapes():
    H0, W0 = 800, 1200
    H, W = 25, 38
    fig = plt.figure(figsize=(11.5, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.55, 1.3], wspace=0.25)

    ax = fig.add_subplot(gs[0])
    ax.add_patch(Rectangle((0, 0), W0, H0, fc="#eef2f6", ec="black", lw=1.0))
    for x in np.arange(0, W0 + 1, 32):
        ax.plot([x, x], [0, H0], color=BLUE, lw=0.3)
    for y in np.arange(0, H0 + 1, 32):
        ax.plot([0, W0], [y, y], color=BLUE, lw=0.3)
    ax.add_patch(Rectangle((32 * 12, 32 * 9), 32, 32, fc=ORANGE, ec="none"))
    ax.set_xlim(-10, W0 + 26)
    ax.set_ylim(H0 + 10, -10)
    ax.set_aspect("equal")
    blank(ax)
    ax.set_title(f"image {H0} x {W0}; one cell = one token\n{H} x {W} = {H * W} tokens, each from 32 x 32 pixels",
                 fontsize=10)

    ax = fig.add_subplot(gs[1])
    for x, c, n, name in ((0, GREY, 2048, "backbone\noutput"), (1.3, BLUE, 256, "after the\n1 x 1 conv")):
        ax.add_patch(Rectangle((x, 0), 0.8, n, fc=c, ec="black", lw=0.6))
        ax.text(x + 0.4, n + 40, str(n), ha="center", fontsize=9)
        ax.text(x + 0.4, -90, name, ha="center", va="top", fontsize=8.5)
    ax.set_xlim(-0.3, 2.4)
    ax.set_ylim(-560, 2250)
    blank(ax)
    ax.set_title("numbers per token\n(height to scale)", fontsize=10)

    ax = fig.add_subplot(gs[2])
    rows = [(2.0, H * W, BLUE, f"encoder: {H * W} image tokens"),
            (1.0, 100, ORANGE, "decoder: 100 object queries"),
            (0.0, 100, GREEN, "output: 100 x (92 class scores + 4 box numbers)")]
    for y, n, c, name in rows:
        ax.add_patch(Rectangle((0, y), n, 0.34, fc=c, ec="black", lw=0.6))
        ax.text(0, y + 0.44, name, fontsize=9, va="bottom")
    ax.set_xlim(-10, H * W + 10)
    ax.set_ylim(-0.3, 3.0)
    blank(ax)
    ax.set_title("sequence lengths (to scale)", fontsize=10)
    fig.savefig(OUT / "shapes.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the fixed sine positional encoding on a 25 x 38 grid
# --------------------------------------------------------------------------
def sine_encoding(H=25, W=38, d=256, temperature=10000.0):
    """d/2 channels from the row and d/2 from the column. Frequencies as in
    the first transformer; positions scaled to (0, 2 pi]."""
    half = d // 2
    y = (np.arange(H) + 1) / H * 2 * np.pi
    x = (np.arange(W) + 1) / W * 2 * np.pi
    freq = temperature ** (2 * (np.arange(half) // 2) / half)
    py = y[:, None] / freq
    px = x[:, None] / freq
    py = np.where(np.arange(half) % 2 == 0, np.sin(py), np.cos(py))
    px = np.where(np.arange(half) % 2 == 0, np.sin(px), np.cos(px))
    pos = np.zeros((H, W, d))
    pos[..., :half] = py[:, None, :]
    pos[..., half:] = px[None, :, :]
    return pos


def fig_posenc():
    pos = sine_encoding()
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.2))
    for ax, (ch, name) in zip(axes, ((0, "row, slow wave"), (16, "row, slower wave"), (128, "column, slow wave"),
                                    (144, "column, slower wave"))):
        ax.imshow(pos[..., ch], cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(f"channel {ch}\n{name}", fontsize=9)
        blank(ax)
    r, c = 9, 12
    sim = pos @ pos[r, c] / (np.linalg.norm(pos, axis=-1) * np.linalg.norm(pos[r, c]))
    axes[4].imshow(sim, cmap="magma")
    axes[4].plot(c, r, "s", ms=5, mfc="none", mec="white", mew=1.2)
    axes[4].set_title("similarity of the marked cell's\nencoding with every cell's", fontsize=9)
    blank(axes[4])
    fig.tight_layout()
    fig.savefig(OUT / "posenc.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: flattening the feature map into a sequence
# --------------------------------------------------------------------------
def arrow(ax, a, b, color="black", lw=1.4, rad=0.0, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, **kw))


def fig_flatten():
    rng = np.random.default_rng(4)
    d, H, W = 8, 4, 6
    yy, xx = np.mgrid[0:H, 0:W]
    vals = np.array([np.sin(xx * rng.uniform(0.4, 1.6) + rng.uniform(0, 6)) *
                     np.cos(yy * rng.uniform(0.4, 1.6) + rng.uniform(0, 6)) for _ in range(d)])
    cmap = plt.get_cmap("RdBu_r")
    r0, c0 = 1, 2
    j0 = r0 * W + c0
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.0, 2.15]})

    off = 0.42
    for k in range(d - 1, -1, -1):
        ox, oy = k * off, k * off
        for r in range(H):
            for c in range(W):
                a.add_patch(Rectangle((ox + c, oy + H - 1 - r), 1, 1, fc=cmap(0.5 + 0.5 * vals[k, r, c]),
                                      ec="white", lw=0.6))
        a.add_patch(Rectangle((ox, oy), W, H, fc="none", ec="black", lw=0.8))
    for r in range(H):
        for c in range(W):
            a.text(c + 0.5, H - 0.5 - r, str(r * W + c + 1), ha="center", va="center", fontsize=8)
    a.add_patch(Rectangle((c0, H - 1 - r0), 1, 1, fc="none", ec="black", lw=2.4))
    a.plot([c0 + 1, c0 + 1 + (d - 1) * off], [H - r0, H - r0 + (d - 1) * off], color="black", lw=1.0, ls=":")
    a.text(-0.35, H / 2, "H", ha="right", va="center", fontsize=12)
    a.text(W / 2, -0.35, "W", ha="center", va="top", fontsize=12)
    a.text(W + (d - 1) * off / 2 + 0.45, (d - 1) * off / 2 - 0.25, "d sheets", ha="left", va="top", fontsize=11)
    a.set_xlim(-1.0, W + d * off + 1.6)
    a.set_ylim(-1.1, H + d * off + 0.2)
    a.set_aspect("equal")
    blank(a)
    a.set_title("feature map: d sheets of H x W cells", fontsize=10)

    seq = vals.reshape(d, H * W)
    b.imshow(seq, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    b.set_xticks(range(H * W), [str(i + 1) for i in range(H * W)], fontsize=8)
    b.set_yticks([])
    b.tick_params(length=0, top=True, labeltop=True, bottom=False, labelbottom=False)
    for sp in b.spines.values():
        sp.set_visible(False)
    b.set_xticks(np.arange(H * W + 1) - 0.5, minor=True)
    b.set_yticks(np.arange(d + 1) - 0.5, minor=True)
    b.grid(which="minor", color="white", lw=0.6)
    b.tick_params(which="minor", length=0)
    b.add_patch(Rectangle((j0 - 0.5, -0.5), 1, d, fc="none", ec="black", lw=2.4, clip_on=False))
    b.set_ylabel("d numbers", fontsize=11)
    b.set_xlabel("H x W columns: one column = one cell = one token", fontsize=10.5)
    b.set_title("the same numbers as a sequence", fontsize=10, pad=22)
    fig.tight_layout()
    fig.savefig(OUT / "flatten.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: the whole model (the paper's Fig. 2, redrawn)
# --------------------------------------------------------------------------
def rbox(ax, x, y, w, h, fc, ec="black", lw=0.8, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=lw, **kw))


def mosaic(gh=6, gw=8):
    """The toy image averaged over a coarse grid: a stand-in for a feature map."""
    n = 240
    yy, xx = np.mgrid[0:int(n * IMG_H), 0:n] / n
    img = np.ones(yy.shape + (3,)) * np.array([0.93, 0.95, 0.96])
    img[yy > 0.56] = (0.87, 0.91, 0.84)
    img[(xx - 0.22) ** 2 + (yy - 0.48) ** 2 < 0.12**2] = (0.86, 0.55, 0.50)
    img[(xx > 0.42) & (xx < 0.72) & (yy > 0.14) & (yy < 0.40)] = (0.56, 0.68, 0.84)
    img[(yy < 0.66) & (yy > 0.36) & (np.abs(xx - 0.78) < (yy - 0.36) * 0.14 / 0.30)] = (0.55, 0.76, 0.64)
    hh, ww = img.shape[0] // gh, img.shape[1] // gw
    return img[: hh * gh, : ww * gw].reshape(gh, hh, gw, ww, 3).mean((1, 3))


def fig_architecture():
    fig = plt.figure(figsize=(11.5, 4.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 115)
    ax.set_ylim(0, 45)
    blank(ax)
    ym = 27.0
    top = 41.5

    def inset(x, y, w):
        return fig.add_axes([x / 115, y / 45, w / 115, w * IMG_H / 45])

    a = inset(1.5, ym - 5.25, 14)
    scene(a)
    ax.text(8.5, top, "image", ha="center", fontsize=10)
    arrow(ax, (16.2, ym), (18.8, ym))
    ax.add_patch(Polygon([(19.5, ym - 7), (19.5, ym + 7), (28.5, ym + 3.2), (28.5, ym - 3.2)], fc="#c9ced6", ec="black", lw=0.8))
    ax.text(24, ym, "CNN", ha="center", va="center", fontsize=10)
    ax.text(24, top, "backbone", ha="center", fontsize=10)
    arrow(ax, (29.2, ym), (31.8, ym))
    m = mosaic()
    a = inset(32.5, ym - 3.75, 10)
    a.imshow(m)
    a.set_xticks(np.arange(9) - 0.5, minor=True)
    a.set_yticks(np.arange(7) - 0.5, minor=True)
    a.grid(which="minor", color="white", lw=0.5)
    a.tick_params(which="both", length=0)
    blank(a)
    ax.text(37.5, top, "feature map", ha="center", fontsize=10)
    ax.text(37.5, ym - 6.3, "C x H x W\nC = 2048", ha="center", va="top", fontsize=8.5, color="#5b6470")
    arrow(ax, (43.2, ym), (46.3, ym))
    ax.text(46.0, ym + 5.6, "1 x 1 conv:\nC to d = 256", ha="right", va="bottom", fontsize=8, color="#5b6470")
    ax.plot([44.7, 44.7], [ym + 0.5, ym + 5.2], color="#5b6470", lw=0.6)

    def strip(x, cols, y0=ym - 9, ch=1.5):
        for i, c in enumerate(cols):
            ax.add_patch(Rectangle((x, y0 + (len(cols) - 1 - i) * ch), 1.9, ch - 0.2, fc=c, ec="black", lw=0.4))

    cols = [m[r, c] for r in (1, 2, 3, 4) for c in (1, 3, 6)]
    strip(47, cols)
    ax.text(48, top, "tokens", ha="center", fontsize=10)
    ax.text(47.2, ym - 10.4, "H x W tokens,\nd numbers each", ha="right", va="top", fontsize=8.5, color="#5b6470")
    # positional encoding joins before the encoder
    ax.add_patch(Circle((52.5, ym), 1.1, fc="white", ec="black", lw=0.8))
    ax.text(52.5, ym, "+", ha="center", va="center", fontsize=10)
    arrow(ax, (49.3, ym), (51.3, ym))
    pe = sine_encoding(6, 8, 16)[..., 9]
    a = inset(49.5, 6.0, 6)
    a.imshow(pe, cmap="RdBu_r")
    blank(a)
    ax.text(52.5, 4.3, "positional\nencoding", ha="center", va="top", fontsize=8.5)
    arrow(ax, (52.5, 10.9), (52.5, ym - 1.3))
    arrow(ax, (53.7, ym), (56.2, ym))

    def stack(x, color, name, sub):
        rbox(ax, x, ym - 9.5, 13, 19, "#f4f5f7")
        for i in range(6):
            rbox(ax, x + 1.2, ym - 8.5 + i * 2.95, 10.6, 2.3, color, lw=0.5)
        ax.text(x + 6.5, top, f"{name}\n{sub}", ha="center", va="center", fontsize=10)

    stack(57, BLUE, "encoder", "6 layers")
    arrow(ax, (70.6, ym), (73.2, ym))
    strip(74, [0.55 * np.array(c) + 0.45 * np.array([0.23, 0.44, 0.71]) for c in cols])
    ax.text(75, top, "memory", ha="center", fontsize=10)
    arrow(ax, (76.4, ym), (79.2, ym))
    stack(80, ORANGE, "decoder", "6 layers")
    # object queries enter from below, predictions leave to the right
    qcol = [RED, GREY, BLUE, GREY, GREEN, GREY]
    for i, c in enumerate(qcol):
        ax.add_patch(Rectangle((81.2 + i * 1.85, 8.0), 1.5, 2.4, fc="white", ec="black", lw=0.8, hatch="////"))
    ax.text(86.5, 6.3, "object queries\n(100 learned vectors)", ha="center", va="top", fontsize=8.5)
    arrow(ax, (86.5, 10.9), (86.5, ym - 9.9))
    names = ["ball", "∅", "crate", "∅", "tent", "∅"]
    for i, (c, nme) in enumerate(zip(qcol, names)):
        y = ym + 7.2 - i * 2.95
        arrow(ax, (93.6, y), (96.2, y), lw=0.9)
        rbox(ax, 96.6, y - 1.0, 5.2, 2.0, "#e8eaee", lw=0.5)
        ax.text(99.2, y, "FFN", ha="center", va="center", fontsize=7.5)
        arrow(ax, (102.2, y), (104.4, y), lw=0.9)
        if nme == "∅":
            ax.text(107.6, y, "no object", ha="left", va="center", fontsize=8.5, color="#5b6470")
        else:
            ax.add_patch(Rectangle((105.0, y - 0.85), 1.9, 1.7, fc="none", ec=c, lw=1.8))
            ax.text(107.6, y, nme, ha="left", va="center", fontsize=8.5, color=c)
    ax.text(99.2, top, "heads", ha="center", fontsize=10)
    ax.text(109.3, top, "set of predictions", ha="center", fontsize=10)
    fig.savefig(OUT / "architecture.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: one encoder layer and one decoder layer, as pictures
# (the paper's Fig. 10 holds the same content as a block diagram)
# --------------------------------------------------------------------------
def fig_layers():
    m = mosaic()
    gh, gw = m.shape[:2]
    obj_rgb = np.array([(0.86, 0.55, 0.50), (0.56, 0.68, 0.84), (0.55, 0.76, 0.64)])
    dist = np.linalg.norm(m[:, :, None, :] - obj_rgb[None, None], axis=-1)
    owner = np.where(dist.min(-1) < 0.17, dist.argmin(-1), -1)  # which object a cell shows, or -1

    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ax.set_xlim(0, 115)
    ax.set_ylim(0, 60)
    ax.set_aspect("equal")
    blank(ax)

    def grid(x, y, cell, dim=1.0):
        ax.imshow(m * dim + (1 - dim), extent=(x, x + gw * cell, y, y + gh * cell), zorder=1)
        for r in range(gh + 1):
            ax.plot([x, x + gw * cell], [y + r * cell] * 2, color="white", lw=0.6, zorder=2)
        for c in range(gw + 1):
            ax.plot([x + c * cell] * 2, [y, y + gh * cell], color="white", lw=0.6, zorder=2)
        ax.add_patch(Rectangle((x, y), gw * cell, gh * cell, fc="none", ec="#5b6470", lw=0.8, zorder=3))
        return lambda r, c: (x + (c + 0.5) * cell, y + (gh - 0.5 - r) * cell)

    def chip(x, y, color=None, w=2.2, h=3.0):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="white" if color is None else color, ec="black",
                               lw=0.8, hatch="////" if color is None else None, zorder=4))

    def up(x, y0, y1, **kw):
        arrow(ax, (x, y0), (x, y1), **kw)

    # ------------------------------------------------------------- encoder
    ax.text(24, 57.5, "one encoder layer", ha="center", fontsize=11, fontweight="bold")
    grid(8, 3, 1.6)
    ax.text(22.6, 8, "+", fontsize=13, ha="center", va="center")
    pe = sine_encoding(gh, gw, 16)[..., 9]
    ax.imshow(pe, cmap="RdBu_r", extent=(25, 25 + gw * 1.2, 4.4, 4.4 + gh * 1.2), zorder=1)
    ax.text(14.4, 1.4, "tokens", ha="center", fontsize=9)
    ax.text(29.8, 2.8, "position", ha="center", fontsize=9)
    up(24, 13.5, 17.5)
    centre = grid(8, 18.5, 4.0, dim=0.8)
    q = (1, 4)  # a token on the crate
    for r in range(gh):
        for c in range(gw):
            if (r, c) == q:
                continue
            same = owner[r, c] == owner[q]
            ax.plot(*zip(centre(*q), centre(r, c)), color=BLUE if same else "#5b6470", lw=2.2 if same else 0.5,
                    alpha=0.95 if same else 0.45, zorder=3)
    ax.add_patch(Circle(centre(*q), 1.0, fc=RED, ec="white", lw=1.0, zorder=5))
    ax.text(41.5, 30.5, "self-\nattention", fontsize=9.5, va="center")
    up(24, 43.3, 47.0)
    for k in range(8):
        x = 11.5 + k * 3.6
        ax.add_patch(Rectangle((x - 1.0, 48.0), 2.0, 2.0, fc=m[2, k], ec="black", lw=0.5))
        up(x, 50.2, 52.3, lw=0.8)
        ax.add_patch(Rectangle((x - 1.0, 52.6), 2.0, 2.0, fc=0.6 * m[2, k] + 0.4 * np.array([0.23, 0.44, 0.71]),
                               ec="black", lw=0.5))
    ax.text(41.5, 51.3, "feed-\nforward", fontsize=9.5, va="center")

    # ------------------------------------------------------------- decoder
    ax.text(84, 57.5, "one decoder layer", ha="center", fontsize=11, fontweight="bold")
    xs = 62 + np.arange(6) * 3.4
    cols = [RED, None, BLUE, None, GREEN, None]
    for x in xs:
        chip(x, 5)
    ax.text(xs.mean(), 1.4, "object queries", ha="center", fontsize=9)
    up(xs.mean(), 7.2, 10.6)
    for a_ in range(6):
        chip(xs[a_], 13)
        for b_ in range(a_ + 1, 6):
            mid, hgt = (xs[a_] + xs[b_]) / 2, 0.9 + 0.9 * (b_ - a_)
            t = np.linspace(0, 1, 30)
            ax.plot(xs[a_] + t * (xs[b_] - xs[a_]), 14.6 + 4 * hgt * t * (1 - t), color=ORANGE, lw=1.0, alpha=0.8)
    ax.text(84.5, 15.5, "self-attention\nbetween slots", fontsize=9.5, va="center")
    up(xs.mean(), 20.8, 24.2)
    centre = grid(88, 24.5, 3.0, dim=0.55)
    ys = 27.0 + np.arange(6)[::-1] * 3.2
    for y, c in zip(ys, cols):
        chip(63.5, y, GREY if c is None else c, w=3.0, h=2.2)
    for k, (y, c) in enumerate(zip(ys, cols)):
        if c is None:
            continue
        o = [RED, BLUE, GREEN].index(c)
        for r in range(gh):
            for cc in range(gw):
                if owner[r, cc] == o:
                    cx, cy = centre(r, cc)
                    ax.plot([65.2, cx], [y, cy], color=c, lw=1.1, alpha=0.75, zorder=3)
                    ax.add_patch(Rectangle((cx - 1.5, cy - 1.5), 3.0, 3.0, fc=c, ec="white", lw=0.6, alpha=0.8, zorder=2))
    ax.text(100, 44.0, "memory (encoder output)", ha="center", fontsize=9)
    ax.text(63.5, 46.6, "slots", ha="center", fontsize=9)
    ax.text(73.5, 22.4, "attention to the image", ha="left", fontsize=9.5)
    up(63.5, 48.6, 51.2)
    for k, c in enumerate(cols):
        x = 62 + k * 3.4
        chip(x, 53.3, GREY if c is None else c, w=2.4, h=2.4)
    ax.text(84.5, 53.3, "feed-forward", fontsize=9.5, va="center")
    fig.savefig(OUT / "layers.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: a toy set predictor trained with the Hungarian loss
# --------------------------------------------------------------------------
def toy_batch(rng, n, grid=16, max_k=3, sigma=0.07):
    """n pictures of 0..max_k blobs. Returns pictures and lists of centres."""
    ax = (np.arange(grid) + 0.5) / grid
    xx, yy = np.meshgrid(ax, ax)
    imgs = np.zeros((n, grid, grid), np.float32)
    pts = []
    for i in range(n):
        k = rng.integers(0, max_k + 1)
        p = rng.uniform(0.1, 0.9, (k, 2)).astype(np.float32)
        for x, y in p:
            imgs[i] += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
        pts.append(p)
    return imgs, pts


def train_slots(n_slots=6, steps=5000, seed=0):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Flatten(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                        nn.Linear(256, n_slots * 3))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for step in range(steps):
        imgs, pts = toy_batch(rng, 64)
        out = net(torch.from_numpy(imgs)).view(-1, n_slots, 3)
        xy, logit = out[..., :2].sigmoid(), out[..., 2]
        target = torch.zeros_like(logit)
        loss_xy, n_obj = 0.0, 0
        for b, p in enumerate(pts):
            if len(p) == 0:
                continue
            p = torch.from_numpy(p)
            cost = -logit[b].sigmoid()[None, :] + 5 * (p[:, None, :] - xy[b][None, :, :]).abs().sum(-1)
            r, c = linear_sum_assignment(cost.detach().numpy())
            target[b, c] = 1.0
            loss_xy = loss_xy + (p[r] - xy[b, c]).abs().sum()
            n_obj += len(p)
        weight = torch.where(target > 0, 1.0, 0.3)
        loss = nn.functional.binary_cross_entropy_with_logits(logit, target, weight=weight) \
            + 5 * loss_xy / max(n_obj, 1) / 64 * 8
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def fig_slots():
    import torch

    n_slots = 6
    net = train_slots(n_slots)
    rng = np.random.default_rng(123)
    imgs, pts = toy_batch(rng, 3000)
    with torch.no_grad():
        out = net(torch.from_numpy(imgs)).view(-1, n_slots, 3)
    xy, prob = out[..., :2].sigmoid().numpy(), out[..., 2].sigmoid().numpy()
    on = prob > 0.5
    count_ok = np.mean([on[i].sum() == len(pts[i]) for i in range(len(pts))])
    errs = []
    for i, p in enumerate(pts):
        if len(p) and on[i].sum() == len(p):
            q = xy[i][on[i]]
            cost = np.abs(p[:, None] - q[None]).sum(-1)
            r, c = linear_sum_assignment(cost)
            errs += list(cost[r, c] / 2)
    print(f"toy slots: right count on {count_ok:.1%} of pictures, mean error {np.mean(errs):.3f} of the side")

    fig = plt.figure(figsize=(11.5, 4.3))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 0.12, 1.25, 1.25], hspace=0.18, wspace=0.08)
    def apart(p):
        return all(np.abs(p[i] - p[j]).max() > 0.25 for i in range(len(p)) for j in range(i))

    shown = [i for i in range(len(pts)) if on[i].sum() == len(pts[i]) and apart(pts[i])]
    picks = [next(i for i in shown if len(pts[i]) == k) for k in (1, 2, 3)] + \
            [next(i for i in shown[40:] if len(pts[i]) == k) for k in (3, 2, 0)]
    for n, i in enumerate(picks):
        ax = fig.add_subplot(gs[n // 3, n % 3])
        ax.imshow(imgs[i], cmap="Greys", extent=(0, 1, 1, 0), vmin=0, vmax=1.3)
        for s in range(n_slots):
            if on[i, s]:
                ax.plot(*xy[i, s], "o", ms=9, mfc="none", mec=PALETTE[s], mew=2.2)
                ax.text(xy[i, s, 0] + 0.06, xy[i, s, 1] - 0.05, str(s + 1), color=PALETTE[s], fontsize=10,
                        fontweight="bold")
        blank(ax)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GREY)
        if n == 1:
            ax.set_title("six pictures; a ring is a slot that says \"object\"", fontsize=10)
    ax = fig.add_subplot(gs[:, 4:])
    for s in range(n_slots):
        m = on[:, s]
        ax.scatter(xy[m, s, 0], xy[m, s, 1], s=3, color=PALETTE[s], alpha=0.45, linewidths=0)
        ax.scatter([], [], s=30, color=PALETTE[s], label=f"slot {s + 1}: used in {m.mean():.0%}")
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    blank(ax)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(GREY)
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("where each slot puts its point, over 3000 pictures", fontsize=10)
    fig.savefig(OUT / "slots.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure: Table 1 by object size, and Table 2 (encoder layers)
# --------------------------------------------------------------------------
def fig_results():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.3), gridspec_kw={"width_ratios": [1.2, 1.0]})
    groups = ["AP (all)", "small", "medium", "large"]
    frcnn = [42.0, 26.6, 45.4, 53.4]
    detr = [42.0, 20.5, 45.8, 61.1]
    x = np.arange(4)
    a.bar(x - 0.19, frcnn, 0.36, color=GREY, label="Faster R-CNN-FPN+")
    a.bar(x + 0.19, detr, 0.36, color=BLUE, label="DETR")
    for xi, f, d in zip(x, frcnn, detr):
        a.text(xi - 0.19, f + 0.8, f"{f:g}", ha="center", fontsize=8.5)
        a.text(xi + 0.19, d + 0.8, f"{d:g}", ha="center", fontsize=8.5)
    a.set_xticks(x, groups)
    a.set_ylim(0, 70)
    a.legend(frameon=False, loc="upper left")
    a.set_title("COCO AP by object size, ResNet-50 backbone", fontsize=10)

    layers = [0, 3, 6, 12]
    for vals, c, name in (([36.7, 40.1, 40.6, 41.6], "black", "AP"), ([54.2, 58.6, 60.2, 61.9], BLUE, "large"),
                          ([39.6, 43.8, 44.3, 44.9], GREEN, "medium"), ([16.8, 18.5, 19.9, 19.8], ORANGE, "small")):
        b.plot(layers, vals, "o-", color=c, lw=1.8)
        b.text(12.4, vals[-1], name, color=c, va="center", fontsize=9)
    b.set_xticks(layers)
    b.set_xlim(-0.6, 14.5)
    b.set_ylim(0, 70)
    b.set_xlabel("encoder layers")
    b.set_title("AP against the number of encoder layers", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "results.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_problem()
    fig_matching()
    fig_bipartite()
    fig_boxloss()
    fig_shapes()
    fig_posenc()
    fig_flatten()
    fig_architecture()
    fig_layers()
    fig_results()
    if "--fast" not in __import__("sys").argv:
        fig_slots()
    print("wrote figures to", OUT)
