"""Small geometry toolkit: robust transform fitting and helpers."""
from __future__ import annotations

import math
import numpy as np


def apply(H, pts):
    p = np.atleast_2d(np.asarray(pts, float))
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H).T
    return q[:, :2] / q[:, 2:3]


def similarity(s, psi, t):
    c, n = math.cos(psi), math.sin(psi)
    return np.array([[s * c, -s * n, t[0]], [s * n, s * c, t[1]], [0, 0, 1.0]])


def decompose_similarity(H):
    s = math.hypot(H[0, 0], H[1, 0])
    psi = math.atan2(H[1, 0], H[0, 0])
    return s, psi, H[:2, 2].copy()


def fit_similarity(src, dst, w=None, scale=None):
    """Weighted Umeyama: dst ~ s R src + t (no reflection). With `scale`, s is held fixed (rigid fit)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    W = w.sum()
    mu_s = (w[:, None] * src).sum(0) / W
    mu_d = (w[:, None] * dst).sum(0) / W
    xs, xd = src - mu_s, dst - mu_d
    C = (w[:, None, None] * (xd[:, :, None] * xs[:, None, :])).sum(0) / W
    U, S, Vt = np.linalg.svd(C)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    Rm = U @ D @ Vt
    var_s = (w * (xs ** 2).sum(1)).sum() / W
    s = np.trace(np.diag(S) @ D) / max(var_s, 1e-12) if scale is None else float(scale)
    t = mu_d - s * Rm @ mu_s
    H = np.eye(3)
    H[:2, :2] = s * Rm
    H[:2, 2] = t
    return H


def fit_affine(src, dst, w=None):
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    A = np.c_[src, np.ones(len(src))] * np.sqrt(w)[:, None]
    B = dst * np.sqrt(w)[:, None]
    X, *_ = np.linalg.lstsq(A, B, rcond=None)
    H = np.eye(3)
    H[:2, :] = X.T
    return H


def _normalise(p):
    m = p.mean(0)
    d = np.sqrt(((p - m) ** 2).sum(1)).mean()
    s = math.sqrt(2) / max(d, 1e-9)
    T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    return T, apply(T, p)


def fit_homography(src, dst, w=None):
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    Ts, s = _normalise(src)
    Td, d = _normalise(dst)
    n = len(s)
    A = np.zeros((2 * n, 9))
    x, y = s[:, 0], s[:, 1]
    u, v = d[:, 0], d[:, 1]
    A[0::2] = np.c_[-x, -y, -np.ones(n), np.zeros((n, 3)), u * x, u * y, u]
    A[1::2] = np.c_[np.zeros((n, 3)), -x, -y, -np.ones(n), v * x, v * y, v]
    sw = np.repeat(np.sqrt(w), 2)
    M = A * sw[:, None]
    _, _, Vt = np.linalg.svd(M.T @ M)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def angdiff_pi(a, b):
    """Smallest difference between undirected angles (mod pi), in radians, result in [0, pi/2]."""
    d = np.mod(np.asarray(a) - np.asarray(b), math.pi)
    return np.minimum(d, math.pi - d)


def wrap_pi(a):
    return np.mod(a, math.pi)
