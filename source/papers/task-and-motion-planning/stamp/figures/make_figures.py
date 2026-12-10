"""Figures for the STAMP walkthrough. All of them are toy illustrations
made for these notes; none is copied from the paper.

Run from the repository root:

    uv run --with matplotlib --with numpy \
        source/papers/task-and-motion-planning/stamp/figures/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY, RED = "#3b6fb6", "#e08a2c", "#3f9b6b", "#8a8f98", "#c0392b"
CLASS_COLOURS = np.array([BLUE, ORANGE, GREEN])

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


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------
def rbf(feats, bandwidth=None):
    """RBF kernel matrix k[j, i] and its gradient with respect to feats[j].

    k(f_j, f_i) = exp(-|f_j - f_i|^2 / h). With no bandwidth given, h comes
    from the median heuristic, h = median^2 / log(n + 1).
    """
    diff = feats[:, None, :] - feats[None, :, :]  # [j, i, d] = f_j - f_i
    sq = (diff**2).sum(-1)
    if bandwidth is None:
        bandwidth = np.median(sq) / np.log(len(feats) + 1) + 1e-8
    k = np.exp(-sq / bandwidth)
    grad_j = -2.0 / bandwidth * diff * k[:, :, None]  # d k[j, i] / d f_j
    return k, grad_j


def softmax(a):
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# --------------------------------------------------------------------------
# Figure 1: two particles, the two terms of the SVGD update
# --------------------------------------------------------------------------
def two_particle_numbers():
    """The worked example in the notes: target N(0, 1), particles at 1 and 2,
    kernel k = exp(-(a - b)^2 / 2)."""
    theta = np.array([1.0, 2.0])
    score = -theta  # d/dtheta log N(theta; 0, 1)
    k = np.exp(-((theta[:, None] - theta[None, :]) ** 2) / 2)
    grad_k = -(theta[:, None] - theta[None, :]) * k  # d k[j, i] / d theta_j
    drive = (score[:, None] * k).mean(0)
    repel = grad_k.mean(0)
    return theta, drive, repel


def fig_two_particles():
    theta, drive, repel = two_particle_numbers()
    print("two-particle example: drive", drive, "repel", repel, "total", drive + repel)

    xs = np.linspace(-3, 3.4, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.fill_between(xs, np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), color=BLUE, alpha=0.15)
    ax.plot(xs, np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), color=BLUE, lw=1.5)
    ax.text(-2.9, 0.33, "target density $p(\\theta)$", color=BLUE)

    rows = [(-0.10, drive, GREY, "term (A): pull to high density"),
            (-0.19, repel, RED, "term (B): repulsion"),
            (-0.28, drive + repel, "black", "sum = direction of the update")]
    for y, vec, colour, label in rows:
        for t, v in zip(theta, vec):
            if abs(v) > 1e-9:
                ax.add_patch(FancyArrowPatch((t, y), (t + v, y), arrowstyle="-|>",
                                             mutation_scale=10, color=colour, lw=1.6))
            ax.plot([t], [y], "o", color=colour, ms=4)
        ax.text(-3.0, y, label, color=colour, va="center", ha="left", fontsize=9)
    for t, name in zip(theta, ["$\\theta_1$", "$\\theta_2$"]):
        ax.plot([t, t], [-0.31, np.exp(-t**2 / 2) / np.sqrt(2 * np.pi)], color=GREY, lw=0.6, ls=":")
        ax.text(t, 0.02 + np.exp(-t**2 / 2) / np.sqrt(2 * np.pi), name, ha="center")
    ax.set_ylim(-0.34, 0.45)
    ax.set_xlim(-3.1, 3.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("$\\theta$")
    fig.savefig(OUT / "svgd_two_particles.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 2: SVGD on a mixture, with and without the repulsion term
# --------------------------------------------------------------------------
MU = np.array([[-2.0, -1.2], [2.0, -1.2], [0.0, 2.0]])
SIGMA = 0.7


def mixture_logp_grad(x):
    d = x[:, None, :] - MU[None, :, :]
    logw = -(d**2).sum(-1) / (2 * SIGMA**2)
    r = softmax(logw)  # responsibility of each component
    return -(r[:, :, None] * d).sum(1) / SIGMA**2


def mixture_density(xx, yy):
    pts = np.stack([xx.ravel(), yy.ravel()], -1)
    d = pts[:, None, :] - MU[None, :, :]
    return np.exp(-(d**2).sum(-1) / (2 * SIGMA**2)).sum(-1).reshape(xx.shape)


def run_svgd(x, steps, eps, repulsion=True, history=False):
    x = x.copy()
    path = [x.copy()]
    for _ in range(steps):
        k, gk = rbf(x)
        phi = k.T @ mixture_logp_grad(x)
        if repulsion:
            phi = phi + gk.sum(0)
        x += eps * phi / len(x)
        path.append(x.copy())
    return (x, np.array(path)) if history else x


def fig_mixture():
    rng = np.random.default_rng(0)
    init = rng.uniform(-3.5, 3.5, size=(150, 2))
    attract_only = run_svgd(init, 1500, 0.05, repulsion=False)
    full = run_svgd(init, 1500, 0.05, repulsion=True)

    g = np.linspace(-4, 4, 200)
    xx, yy = np.meshgrid(g, g)
    dens = mixture_density(xx, yy)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), sharex=True, sharey=True)
    titles = ["random start", "term (A) only: particles pile up", "terms (A) + (B): full SVGD"]
    for ax, pts, title in zip(axes, [init, attract_only, full], titles):
        ax.contourf(xx, yy, dens, levels=8, cmap="Blues", alpha=0.55)
        ax.scatter(pts[:, 0], pts[:, 1], s=9, color="black", alpha=0.75, lw=0)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "svgd_mixture.png")
    plt.close(fig)
    for name, pts in [("attract only", attract_only), ("full", full)]:
        nearest = np.linalg.norm(pts[:, None] - MU[None], axis=-1)
        print(f"mixture, {name}: mean distance to nearest centre "
              f"{nearest.min(1).mean():.3f}, particles per mode {np.bincount(nearest.argmin(1), minlength=3)}")


# --------------------------------------------------------------------------
# Figure 3: argmax and its softmax relaxation for m = 2
# --------------------------------------------------------------------------
def fig_relaxation():
    u = 3.0
    g = np.linspace(-u, u, 300)
    a1, a2 = np.meshgrid(g, g)
    hard = (a1 > a2).astype(float)
    soft = 1 / (1 + np.exp(-(a1 - a2)))

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.3))
    ax = axes[0]
    ax.imshow(hard, origin="lower", extent=[-u, u, -u, u], cmap="RdBu", vmin=-0.4, vmax=1.4)
    ax.plot([-u, u], [-u, u], color="black", lw=1)
    ax.text(1.3, -1.6, "$a_1 > a_2$\n$z = e_1$\narea 1/2", ha="center", va="center")
    ax.text(-1.5, 1.4, "$a_2 > a_1$\n$z = e_2$\narea 1/2", ha="center", va="center")
    ax.set_title("$\\Gamma$ = max: hard split", fontsize=10)

    ax = axes[1]
    im = ax.imshow(soft, origin="lower", extent=[-u, u, -u, u], cmap="RdBu", vmin=-0.4, vmax=1.4)
    ax.plot([-u, u], [-u, u], color="black", lw=1, ls=":")
    ax.set_title("$\\tilde\\Gamma$ = softmax: first component", fontsize=10)
    for ax in axes[:2]:
        ax.set_xlabel("$a_1$")
        ax.set_ylabel("$a_2$")
        ax.set_xticks([-u, 0, u])
        ax.set_xticklabels(["$-u$", "0", "$u$"])
        ax.set_yticks([-u, 0, u])
        ax.set_yticklabels(["$-u$", "0", "$u$"])

    ax = axes[2]
    d = np.linspace(-6, 6, 400)
    ax.plot(d, (d > 0).astype(float), color="black", lw=1.4, label="max (no useful gradient)")
    ax.plot(d, 1 / (1 + np.exp(-d)), color=ORANGE, lw=1.8, label="softmax (smooth)")
    ax.set_xlabel("$a_1 - a_2$")
    ax.set_ylabel("first component of $z$ or $\\tilde z$")
    ax.set_title("slice across the boundary", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "relaxation.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 4: a toy hybrid problem solved the STAMP way
# --------------------------------------------------------------------------
# Discrete choice z in {e1, e2, e3} ("which target"), continuous x in R^2
# ("where to go"). Cost C(z, x) = sum_i z_i L_i(x), L_i = |x - mu_i|^2 / (2 s^2).
# Relaxed particle: theta = [a (3 logits), x (2 numbers)], z~ = softmax(a).
def toy_terms(a, x):
    p = softmax(a)
    d = x[:, None, :] - MU[None, :, :]
    L = (d**2).sum(-1) / (2 * SIGMA**2)  # [n, 3]
    cost_relaxed = (p * L).sum(-1)
    grad_a = -p * (L - cost_relaxed[:, None])  # d(-cost)/da through softmax
    grad_x = -(p[:, :, None] * d).sum(1) / SIGMA**2
    cost_hard = L[np.arange(len(a)), a.argmax(1)]
    return p, cost_relaxed, cost_hard, np.concatenate([grad_a, grad_x], 1)


def toy_kernel(a, x):
    """RBF over the features [softmax(a), x], as the paper does for the
    pushing problem; the gradient goes back to a through the softmax."""
    p = softmax(a)
    feats = np.concatenate([2.0 * p, x], 1)
    k, gk_feat = rbf(feats)
    gp, gx = gk_feat[:, :, :3] * 2.0, gk_feat[:, :, 3:]
    # softmax Jacobian-transpose product: J^T v = p * (v - p.v)
    ga = p[:, None, :] * (gp - (p[:, None, :] * gp).sum(-1, keepdims=True))
    return k, np.concatenate([ga, gx], -1)


def run_toy(seed=1, n=240, svgd_steps=600, sgd_steps=300, eps_svgd=0.1, eps_sgd=0.02):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1, 1, size=(n, 3))
    x = rng.uniform(-3.5, 3.5, size=(n, 2))
    snaps, costs = [(a.copy(), x.copy())], []
    for step in range(svgd_steps + sgd_steps):
        p, c_relaxed, c_hard, grad = toy_terms(a, x)
        costs.append(c_hard.mean())
        if step < svgd_steps:
            # weights from the discrete-SVGD update: relaxed density over true density
            w = np.exp(np.clip(c_hard - c_relaxed, -30, 30))
            k, gk = toy_kernel(a, x)
            phi = ((w[:, None, None] * (grad[:, None, :] * k[:, :, None] + gk)).sum(0)) / w.sum()
            eps = eps_svgd
        else:
            phi, eps = grad, eps_sgd
        a += eps * phi[:, :3]
        x += eps * phi[:, 3:]
        if step == svgd_steps - 1:
            snaps.append((a.copy(), x.copy()))
    snaps.append((a.copy(), x.copy()))
    costs.append(toy_terms(a, x)[2].mean())
    return snaps, np.array(costs), svgd_steps


def fig_toy():
    snaps, costs, svgd_steps = run_toy()
    g = np.linspace(-4, 4, 200)
    xx, yy = np.meshgrid(g, g)
    dens = mixture_density(xx, yy)
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.3), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    titles = ["random start", "after the SVGD phase", "after the SGD phase"]
    for ax, (a, x), title in zip(axes, snaps, titles):
        ax.contourf(xx, yy, dens, levels=8, cmap="Greys", alpha=0.35)
        ax.scatter(x[:, 0], x[:, 1], s=10, c=CLASS_COLOURS[a.argmax(1)], alpha=0.85, lw=0)
        ax.scatter(MU[:, 0], MU[:, 1], marker="x", c=CLASS_COLOURS, s=60, lw=2)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax = axes[3]
    ax.plot(costs, color="black", lw=1.4)
    ax.axvline(svgd_steps, color=RED, lw=1, ls="--")
    ax.text(svgd_steps + 12, costs.max() * 0.5, "switch\nto SGD", color=RED, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("mean cost of decoded plans")
    ax.set_title("cost over the run", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "toy_hybrid.png")
    plt.close(fig)

    for name, (a, x) in zip(["start", "after SVGD", "after SGD"], snaps):
        z = a.argmax(1)
        nearest = np.linalg.norm(x[:, None] - MU[None], axis=-1).argmin(1)
        print(f"toy, {name}: class counts {np.bincount(z, minlength=3)}, "
              f"class matches nearest centre {np.mean(z == nearest):.3f}, "
              f"mean hard cost {toy_terms(a, x)[2].mean():.4f}")


# --------------------------------------------------------------------------
# Picture figures: the ideas drawn rather than described
# --------------------------------------------------------------------------
def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_search_vs_stamp():
    """Left: a search tree explored one branch at a time. Right: real SVGD
    particle paths on a cost landscape with three valleys."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.3))

    # --- search tree
    root = (0.5, 0.92)
    mids = [(0.17, 0.56), (0.5, 0.56), (0.83, 0.56)]
    leaves = [[(mx + dx, 0.2) for dx in (-0.1, 0.0, 0.1)] for mx, _ in mids]
    # visiting order: every leaf under branch 1 fails, then branch 2 leaf 1 fails, leaf 2 works
    status = {(0, 0): "x", (0, 1): "x", (0, 2): "x", (1, 0): "x", (1, 1): "ok"}
    for i, m in enumerate(mids):
        seen = any(key[0] == i for key in status)
        ax.plot([root[0], m[0]], [root[1], m[1]], color="#444" if seen else "#cfd3da", lw=1.6, zorder=1)
        for j, leaf in enumerate(leaves[i]):
            st = status.get((i, j))
            colour = {"x": RED, "ok": GREEN, None: "#cfd3da"}[st]
            ax.plot([m[0], leaf[0]], [m[1], leaf[1]], color=colour, lw=2.4 if st == "ok" else 1.6, zorder=1)
            ax.scatter(*leaf, s=330, color="white", edgecolor=colour, lw=1.8, zorder=2)
            if st:
                ax.text(leaf[0], leaf[1], "✓" if st == "ok" else "×", color=colour, ha="center",
                        va="center", fontsize=15, weight="bold", zorder=3)
        ax.scatter(*m, s=260, color="white", edgecolor="#444" if seen else "#cfd3da", lw=1.6, zorder=2)
    ax.plot([root[0], mids[1][0]], [root[1], mids[1][1]], color=GREEN, lw=2.4, zorder=1)
    ax.scatter(*root, s=260, color="#444", zorder=2)
    order = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    for n, (i, j) in enumerate(order, 1):
        ax.text(leaves[i][j][0], 0.07, f"try {n}", ha="center", fontsize=8, color=GREY)
    ax.text(-0.04, 0.74, "first\naction", fontsize=8, color=GREY, ha="left", va="center")
    ax.text(-0.04, 0.38, "second\naction", fontsize=8, color=GREY, ha="left", va="center")
    ax.text(0.5, -0.06, "× = the motion planner could not make it work", fontsize=8.5, color=RED, ha="center")
    ax.set_xlim(-0.06, 1.0)
    ax.set_ylim(-0.1, 1.0)
    ax.set_title("Search: one branch at a time, back up after each failure", fontsize=10)
    bare(ax)

    # --- particles on a landscape
    rng = np.random.default_rng(3)
    init = rng.uniform(-3.6, 3.6, size=(70, 2))
    final, path = run_svgd(init, 700, 0.05, history=True)
    g = np.linspace(-4, 4, 200)
    xx, yy = np.meshgrid(g, g)
    bx.contourf(xx, yy, mixture_density(xx, yy), levels=10, cmap="Greys", alpha=0.45)
    basin = np.linalg.norm(final[:, None] - MU[None], axis=-1).argmin(1)
    for i in range(len(init)):
        bx.plot(path[:, i, 0], path[:, i, 1], color=CLASS_COLOURS[basin[i]], lw=0.7, alpha=0.5)
    bx.scatter(init[:, 0], init[:, 1], s=8, color="white", edgecolor="#555", lw=0.6, zorder=3)
    bx.scatter(final[:, 0], final[:, 1], s=16, c=CLASS_COLOURS[basin], zorder=4, lw=0)
    for m, name in zip(MU, ["plan A", "plan B", "plan C"]):
        bx.text(m[0], m[1] - 1.75, name, ha="center", fontsize=9, weight="bold")
    bx.set_xlim(-4, 4)
    bx.set_ylim(-4, 4)
    bx.set_aspect("equal")
    bx.set_title("STAMP: every candidate slides downhill at once", fontsize=10)
    bare(bx)
    fig.tight_layout()
    fig.savefig(OUT / "search_vs_stamp.png")
    plt.close(fig)


def fig_cost_to_probability():
    th = np.linspace(-4, 4, 500)
    cost = 0.5 * (th**2 - 4) ** 2 / 4 + 0.35 * th + 0.4
    prob = np.exp(-cost)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.2, 4.2), sharex=True)
    ax.plot(th, cost, color="black", lw=1.6)
    ax.set_ylim(-0.3, 6)
    ax.set_ylabel("cost $C(\\theta)$")
    ax.text(0, 5.1, "valleys are good plans", fontsize=9, color=GREY, ha="center")
    bx.fill_between(th, prob, color=BLUE, alpha=0.2)
    bx.plot(th, prob, color=BLUE, lw=1.6)
    bx.set_ylabel("$\\exp(-C)$")
    bx.set_xlabel("plan $\\theta$")
    bx.text(0.6, prob.max() * 0.85, "valleys become peaks", fontsize=9, color=BLUE, ha="center")
    # samples from the density, drawn as a rug
    rng = np.random.default_rng(0)
    samples = rng.choice(th, size=90, p=prob / prob.sum())
    bx.scatter(samples, np.full_like(samples, -0.06 * prob.max()), marker="|", color=BLUE, s=60, lw=1)
    minima = [th[:250][cost[:250].argmin()], th[250:][cost[250:].argmin()]]
    for m in minima:
        for a in (ax, bx):
            a.axvline(m, color=GREY, lw=0.8, ls=":")
    ax.set_yticks([])
    bx.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "cost_to_probability.png")
    plt.close(fig)


def draw_block(ax, weights, colour, title):
    """A square block seen from above with a push arrow on each side.
    weights are in the order north, east, south, west."""
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fc="#f4d6d2", ec=RED, lw=1.5))
    sides = {"N": ((0, 2.3), (0, 1.08)), "E": ((2.3, 0), (1.08, 0)),
             "S": ((0, -2.3), (0, -1.08)), "W": ((-2.3, 0), (-1.08, 0))}
    for w, (name, (tail, head)) in zip(weights, sides.items()):
        if w > 0.005:
            ax.add_patch(FancyArrowPatch(tail, head, arrowstyle="-|>", mutation_scale=10 + 26 * w,
                                         lw=1.0 + 9 * w, color=colour, alpha=0.25 + 0.75 * w))
        ax.text(tail[0] * 1.2, tail[1] * 1.2, f"{name}\n{w:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(-3.1, 3.1)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    bare(ax)


def fig_soft_action():
    a = np.array([2.0, 0.5, -1.0, 0.0])
    soft = softmax(a)
    hard = (a == a.max()).astype(float)
    names = ["N", "E", "S", "W"]
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.3), gridspec_kw={"width_ratios": [0.8, 0.8, 1.2, 1.2]})
    ax = axes[0]
    ax.bar(names, a, color=GREY)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("what the optimiser moves:\nfour free numbers $a_k$", fontsize=10)
    ax = axes[1]
    ax.bar(names, soft, color=ORANGE)
    ax.set_ylim(0, 1.05)
    ax.set_title("softmax: shares that sum to 1", fontsize=10)
    draw_block(axes[2], soft, ORANGE, "during planning:\nevery side is pushed a little")
    draw_block(axes[3], hard, "black", "at the end:\nkeep the largest, push north")
    fig.tight_layout()
    fig.savefig(OUT / "soft_action.png")
    plt.close(fig)


def fig_billiards():
    """Geometry only: straight lines and mirror bounces from the cue ball to
    the target ball. No physics is simulated."""
    W, H = 2.0, 1.0
    cue, target = np.array([0.45, 0.42]), np.array([1.35, 0.55])
    shots = [("0000", "no wall", None, BLUE), ("1000", "top wall", "top", ORANGE),
             ("0100", "bottom wall", "bottom", GREEN), ("0010", "left wall", "left", "#8e5bb5")]
    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    ax.add_patch(plt.Rectangle((0, 0), W, H, fc="#e3efe6", ec="#3d5a45", lw=5))
    for py in (0, H):
        ax.add_patch(plt.Circle((W, py), 0.07, color="#222", zorder=3))
    for code, name, wall, colour in shots:
        if wall is None:
            pts = [cue, target]
        else:
            mirror = {"top": np.array([target[0], 2 * H - target[1]]),
                      "bottom": np.array([target[0], -target[1]]),
                      "left": np.array([-target[0], target[1]])}[wall]
            t = {"top": (H - cue[1]) / (mirror[1] - cue[1]),
                 "bottom": (0 - cue[1]) / (mirror[1] - cue[1]),
                 "left": (0 - cue[0]) / (mirror[0] - cue[0])}[wall]
            pts = [cue, cue + t * (mirror - cue), target]
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=colour, lw=2, label=f"$z$ = {code}   {name}")
        d = pts[1] - pts[0]
        mid = pts[0] + 0.55 * d
        ax.add_patch(FancyArrowPatch(mid - 0.01 * d, mid + 0.01 * d, arrowstyle="-|>", mutation_scale=14, color=colour))
    ax.add_patch(plt.Circle(cue, 0.045, fc="white", ec="#333", zorder=4))
    ax.add_patch(plt.Circle(target, 0.045, fc=RED, ec="#333", zorder=4))
    ax.text(cue[0], cue[1] - 0.11, "cue", ha="center", fontsize=8)
    ax.text(target[0] + 0.08, target[1] + 0.07, "target", fontsize=8)
    ax.text(W + 0.02, H + 0.1, "pocket", fontsize=8, ha="center")
    ax.text(W + 0.02, -0.14, "pocket", fontsize=8, ha="center")
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.03, 0.5),
              title="digits: top, bottom, left, right", title_fontsize=8)
    ax.set_xlim(-0.1, W + 0.15)
    ax.set_ylim(-0.2, H + 0.2)
    ax.set_aspect("equal")
    bare(ax)
    fig.savefig(OUT / "billiards_plans.png")
    plt.close(fig)


def fig_detour():
    start, goal = np.array([0, 0]), np.array([4, 3])
    cands = [(np.array([2, 1]), GREEN), (np.array([1, 4]), RED)]
    mh = lambda p, q: np.abs(p - q).sum()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.add_patch(plt.Rectangle(start, *(goal - start), fc=GREEN, alpha=0.12, ec="none"))
    ax.text(2.0, 2.6, "no penalty for a\nwaypoint in here", color=GREEN, fontsize=8.5, ha="center")
    for g, colour in cands:
        pen = mh(start, g) + mh(g, goal) - mh(start, goal)
        route = np.array([start, [g[0], start[1]], g, [goal[0], g[1]], goal])
        ax.plot(route[:, 0], route[:, 1], color=colour, lw=2)
        ax.scatter(*g, s=70, color=colour, zorder=3)
        ax.text(g[0] + 0.15, g[1] + 0.18, f"extra distance {pen}", color=colour, fontsize=9)
        print("detour penalty", g, pen)
    ax.scatter(*start, s=90, color="black", zorder=3)
    ax.scatter(*goal, s=140, marker="*", color="black", zorder=3)
    ax.text(-0.1, -0.35, "block now", fontsize=9)
    ax.text(4.12, 2.75, "final goal", fontsize=9)
    ax.set_xticks(range(-1, 7))
    ax.set_yticks(range(-1, 6))
    ax.grid(color="#dddddd", lw=0.6)
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylim(-0.7, 4.8)
    ax.set_aspect("equal")
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(OUT / "detour_loss.png")
    plt.close(fig)


def simulate_dmp(goal, weights=None, x0=0.0, K=100.0, D=20.0, alpha=4.0, tau=1.0, dt=0.002, t_end=1.6):
    """Integrate the motion-primitive equations from the walkthrough."""
    centres = np.exp(-alpha * np.linspace(0, 1, 8))
    widths = 1.0 / (np.diff(centres, append=centres[-1] * 0.5) ** 2)
    x, v, s, xs, ss = x0, 0.0, 1.0, [], []
    for _ in range(int(t_end / dt)):
        psi = np.exp(-widths * (s - centres) ** 2)
        f = 0.0 if weights is None else (weights * psi).sum() * s / psi.sum()
        dv = (K * (goal - x) - D * v - K * (goal - x0) * s + K * f) / tau
        v += dv * dt
        x += v / tau * dt
        s += -alpha * s / tau * dt
        xs.append(x)
        ss.append(s)
    return np.arange(len(xs)) * dt, np.array(xs), np.array(ss)


def fig_dmp():
    weights = np.array([0.0, 0.9, 1.4, 0.6, -0.9, -1.2, -0.4, 0.0])  # made up, stands in for a learned shape
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw={"width_ratios": [1.7, 1]})
    for goal, colour in zip([0.5, 1.0, 1.5], [BLUE, ORANGE, GREEN]):
        t, x, s = simulate_dmp(goal, weights)
        ax.plot(t, x, color=colour, lw=2)
        ax.plot([0, 1.6], [goal, goal], color=colour, lw=0.8, ls=":")
        ax.text(1.66, goal, f"goal $g$ = {goal}", color=colour, va="center", fontsize=8.5)
        print(f"dmp goal {goal}: final position {x[-1]:.3f}")
    t, x, _ = simulate_dmp(1.0, None)
    ax.plot(t, x, color=GREY, lw=1.2, ls="--")
    ax.text(1.0, 0.72, "dashed: spring only,\nno learned force", color=GREY, fontsize=8, va="center")
    ax.set_xlim(0, 2.25)
    ax.set_xlabel("time")
    ax.set_ylabel("position $x$")
    ax.set_title("same learned shape, three different goals", fontsize=10)
    bx.plot(t, s, color="black", lw=1.6)
    bx.fill_between(t, s, color=GREY, alpha=0.2)
    bx.set_xlabel("time")
    bx.set_title("phase $s$: how much of the\nlearned force is still active", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "dmp.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Numerical checks quoted in the notes
# --------------------------------------------------------------------------
def checks():
    a = np.array([2.0, 0.5, -1.0, 0.0])
    print("softmax([2, 0.5, -1, 0]) =", np.round(softmax(a), 3))
    rng = np.random.default_rng(0)
    for m in (2, 3, 4):
        s = rng.uniform(-5, 5, size=(400_000, m))
        print(f"m={m}: share of uniform samples whose largest entry is each index",
              np.round(np.bincount(s.argmax(1), minlength=m) / len(s), 3))


if __name__ == "__main__":
    checks()
    fig_two_particles()
    fig_mixture()
    fig_relaxation()
    fig_toy()
    fig_search_vs_stamp()
    fig_cost_to_probability()
    fig_soft_action()
    fig_billiards()
    fig_detour()
    fig_dmp()
    print("wrote figures to", OUT)
