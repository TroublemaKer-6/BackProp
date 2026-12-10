"""Minimal Lucas-Kanade optical flow with a resolution pyramid.

Written for the walkthrough page. It follows the steps of the lectures,
not a reference implementation. Needs numpy and scipy.
"""

# The lines above are not shown on the page.
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter


def derivatives(I1, I2):
    """I_x, I_y, I_t from the 2 x 2 x 2 cube of pixels (Step 3)."""
    Ix, Iy, It = (np.zeros_like(I1) for _ in range(3))
    S = I1 + I2                      # sum over the two frames
    D = I2 - I1                      # difference between the two frames
    Ix[:-1, :-1] = (S[:-1, 1:] + S[1:, 1:] - S[:-1, :-1] - S[1:, :-1]) / 4
    Iy[:-1, :-1] = (S[1:, :-1] + S[1:, 1:] - S[:-1, :-1] - S[:-1, 1:]) / 4
    It[:-1, :-1] = (D[:-1, :-1] + D[:-1, 1:] + D[1:, :-1] + D[1:, 1:]) / 4
    return Ix, Iy, It


def lucas_kanade(I1, I2, n=15, eps=1e-4):
    """Flow (u, v) at each pixel from its n x n window (Steps 5 and 6)."""
    Ix, Iy, It = derivatives(I1, I2)

    def window_sum(a):
        return uniform_filter(a, n) * n * n

    # The four different numbers of A^T A and the two numbers of A^T B.
    a, b, c = window_sum(Ix * Ix), window_sum(Ix * Iy), window_sum(Iy * Iy)
    p, q = -window_sum(Ix * It), -window_sum(Iy * It)

    # Smaller eigenvalue of [[a, b], [b, c]]. If it is small, do not trust
    # the window. The threshold eps is my choice, per pixel of the window.
    lam2 = (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b * b)
    ok = lam2 > eps * n * n

    det = np.where(ok, a * c - b * b, 1.0)
    u = np.where(ok, (c * p - b * q) / det, 0.0)     # (A^T A)^-1 A^T B
    v = np.where(ok, (a * q - b * p) / det, 0.0)
    return u, v, ok


def halve(I):
    """Next pyramid level: each pixel is the mean of four pixels (Step 7)."""
    h, w = I.shape[0] // 2 * 2, I.shape[1] // 2 * 2
    return I[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def warp(I, u, v):
    """Sample I at (x + u, y + v). This moves the content back by the flow."""
    yy, xx = np.mgrid[: I.shape[0], : I.shape[1]].astype(float)
    return map_coordinates(I, [yy + v, xx + u], order=1, mode="nearest")


def double(f, shape):
    """Flow at the next finer level: copy to 2 x 2 pixels, lengths times 2."""
    f = 2 * np.kron(f, np.ones((2, 2)))
    pad = [(0, shape[0] - f.shape[0]), (0, shape[1] - f.shape[1])]
    return np.pad(f, pad, mode="edge")


def coarse_to_fine(I1, I2, levels=4, n=15):
    """Lucas-Kanade from the coarsest pyramid level to the finest (Step 7)."""
    pyramid = [(I1, I2)]
    for _ in range(levels - 1):
        pyramid.append((halve(pyramid[-1][0]), halve(pyramid[-1][1])))

    u = v = np.zeros_like(pyramid[-1][0])
    for A, B in reversed(pyramid):               # coarsest level first
        if u.shape != A.shape:
            u, v = double(u, A.shape), double(v, A.shape)
        B_back = warp(B, u, v)                   # remove the flow found so far
        du, dv, _ = lucas_kanade(A, B_back, n)   # the flow that is left is small
        u, v = u + du, v + dv
    return u, v


if __name__ == "__main__":
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(0)
    I1 = sum(gaussian_filter(rng.standard_normal((128, 128)), s) * s for s in (1.5, 4, 10))
    yy, xx = np.mgrid[:128, :128].astype(float)
    for d in (0.5, 6.0):                         # true motion in x, in pixels
        I2 = map_coordinates(I1, [yy, xx - d], order=3, mode="reflect")
        u1 = lucas_kanade(I1, I2)[0][20:-20, 20:-20].mean()
        u4 = coarse_to_fine(I1, I2)[0][20:-20, 20:-20].mean()
        print(f"true u = {d}: one level {u1:.2f}, pyramid {u4:.2f}")
