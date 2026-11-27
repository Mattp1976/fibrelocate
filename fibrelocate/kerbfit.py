"""Fine placement of a drawing against surveyed kerb lines.

The street map places a sheet to a few metres. Where a city publishes its kerb (curb) lines, the kerbs drawn on the
sheet can be laid over the surveyed ones, which fixes the sheet far more tightly.

    P = kerb_points_from_render(ir.image_vec, ir.frame_w)     # the sheet's black linework, in W
    H2, stats = fit(P, H, Q)                                   # H: W -> world (metres); Q: kerb points (world)
    stats["accepted"], stats["median_m"], stats["split_half_m"]

How it works, and why:
  * Only line-like points are used, each with its direction; a drawn point may only pair with a kerb point that
    runs the same way. Text, symbols and crossing lines drop out.
  * The rough position comes from laying the whole drawing over the whole kerb map at every shift at once (a
    correlation), not from a local search: every kerb of a wide road must find its partner together, so the fit
    cannot settle one kerb-spacing off. The runner-up position is reported (`runner_up`): how nearly a second
    place fitted as well.
  * The fine fit measures distance ACROSS the kerb only (point to line). A straight kerb says nothing about
    position along itself, and pretending it does is what made half-sheet checks disagree.
  * Split-half check: each half of the sheet (left, right, top, bottom) is fitted on its own from scratch. Where a
    half has kerbs running one way only, its position along them is not fixed, and only the across-kerb part is
    compared. `split_half_m` is the largest disagreement in the directions the half does fix.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from .geom import apply

NBINS = 6            # direction classes (30 degrees each)


# ------------------------------------------------------------------------------------------------ drawing points
def kerb_points_from_render(image_vec, frame_w=None, cell=3, min_len_px=120):
    """Thin black linework of a sheet render (photo removed), as points in W = (u, -v).

    Kerbs and pavement edges are drawn as thin black lines; utilities, the route and right-of-way are coloured, text
    is short, arrows and table rules are thick or boxed. Keeps dark, colourless, thin strokes that belong to a long
    connected line; drops everything near the plan frame."""
    iv = image_vec.astype(np.int16)
    dark = (iv.max(2) < 110) & (iv.max(2) - iv.min(2) < 40)
    m = dark.astype(np.uint8)
    thick = cv2.dilate(cv2.erode(m, np.ones((5, 5), np.uint8)), np.ones((9, 9), np.uint8))
    m[thick > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    span = np.hypot(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    fill = st[:, cv2.CC_STAT_AREA] / np.maximum(st[:, cv2.CC_STAT_WIDTH] * st[:, cv2.CC_STAT_HEIGHT], 1)
    keep = (span >= min_len_px) & (fill < 0.2)
    keep[0] = False
    m = keep[lab]
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.zeros((0, 2))
    # one point per small cell, at the mean of the stroke pixels in it (the middle of the line)
    key = (ys // cell).astype(np.int64) * 100000 + xs // cell
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    px = np.bincount(inv, xs) / cnt
    py = np.bincount(inv, ys) / cnt
    P = np.c_[px, -py]
    if frame_w is not None:
        f = np.asarray(frame_w, float)
        x0, y0, x1, y1 = f[:, 0].min(), f[:, 1].min(), f[:, 0].max(), f[:, 1].max()
        e = 10
        inside = (P[:, 0] > x0 + e) & (P[:, 0] < x1 - e) & (P[:, 1] > y0 + e) & (P[:, 1] < y1 - e)
        P = P[inside]
    return P


# ------------------------------------------------------------------------------------------------ geometry helpers
def directions(X, radius, k=12):
    """Local line direction at each point: (unit tangent t, linearity 0..1). Linearity near 1 = on a clean line."""
    if len(X) < 3:
        return np.zeros((len(X), 2)), np.zeros(len(X))
    k = min(k, len(X))
    d, j = cKDTree(X).query(X, k=k, distance_upper_bound=radius)
    ok = np.isfinite(d)
    j = np.where(ok, j, 0)
    N = X[j]                                              # (n, k, 2)
    w = ok.astype(float)
    cnt = np.maximum(w.sum(1), 1)
    mu = (N * w[:, :, None]).sum(1) / cnt[:, None]
    D = (N - mu[:, None, :]) * w[:, :, None]
    cxx = (D[:, :, 0] ** 2).sum(1) / cnt
    cyy = (D[:, :, 1] ** 2).sum(1) / cnt
    cxy = (D[:, :, 0] * D[:, :, 1]).sum(1) / cnt
    ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    tr = cxx + cyy
    disc = np.sqrt(np.maximum((cxx - cyy) ** 2 + 4 * cxy ** 2, 0))
    lin = np.where((tr > 1e-12) & (cnt >= 4), disc / np.maximum(tr, 1e-12), 0.0)
    return np.c_[np.cos(ang), np.sin(ang)], lin


def _thin(X, cell):
    if len(X) == 0:
        return np.zeros(0, int)
    key = np.floor(X[:, 0] / cell).astype(np.int64) * 10000019 + np.floor(X[:, 1] / cell).astype(np.int64)
    _, i = np.unique(key, return_index=True)
    return np.sort(i)


def _bin(t):
    a = np.mod(np.arctan2(t[:, 1], t[:, 0]), math.pi)
    return np.minimum((a / math.pi * NBINS).astype(int), NBINS - 1), a


class _Ref:
    """Reference kerb points with direction, one KD-tree per direction class (each point also filed in the two
    neighbouring half-classes, so a pair may differ in direction by up to about 15-30 degrees)."""

    def __init__(self, Q, dir_radius=1.0):
        Q = np.asarray(Q, float)
        Q = Q[_thin(Q, 0.1)]
        t, lin = directions(Q, dir_radius)
        ok = lin > 0.8
        self.Q, self.t = Q[ok], t[ok]
        self.n = np.c_[-self.t[:, 1], self.t[:, 0]]
        self.ang = np.mod(np.arctan2(self.t[:, 1], self.t[:, 0]), math.pi)
        self.tree = cKDTree(self.Q) if len(self.Q) else None

    def match(self, X, tX, gate, max_ang=math.radians(15), k=6):
        """For each X: nearest kerb point within `gate` that runs the same way. Returns (index or -1, across-kerb
        signed distance, plain distance)."""
        n = len(X)
        idx = np.full(n, -1)
        if self.tree is None or n == 0:
            return idx, np.zeros(n), np.full(n, np.inf)
        d, j = self.tree.query(X, k=k, distance_upper_bound=gate)
        ok = np.isfinite(d)
        jj = np.where(ok, j, 0)
        ax = np.mod(np.arctan2(tX[:, 1], tX[:, 0]), math.pi)
        da = np.abs(self.ang[jj] - ax[:, None])
        da = np.minimum(da, math.pi - da)
        ok &= da < max_ang
        first = np.argmax(ok, 1)
        has = ok.any(1)
        r = np.arange(n)
        idx[has] = jj[r, first][has]
        dist = np.where(has, d[r, first], np.inf)
        nn = self.n[np.maximum(idx, 0)]
        across = np.einsum("ij,ij->i", self.Q[np.maximum(idx, 0)] - X, nn)
        return idx, np.where(has, across, 0.0), dist


def _raster(X, bins, x0, y0, shape, res):
    out = np.zeros((NBINS,) + shape, np.float32)
    c = np.floor((X[:, 0] - x0) / res).astype(int)
    r = np.floor((X[:, 1] - y0) / res).astype(int)
    ok = (c >= 0) & (c < shape[1]) & (r >= 0) & (r < shape[0])
    out[bins[ok], r[ok], c[ok]] = 1.0
    return out


def coarse_shifts(X, tX, ref, reach=8.0, res=0.2, blur_m=0.3, top=4, min_sep=0.8):
    """Score every shift within +-reach at once: how much drawn line lands on kerb line running the same way.
    Returns [(score, dx, dy), ...] best first: the best place and the next-best places at least min_sep away."""
    if len(X) < 20 or ref.tree is None:
        return []
    bx, _ = _bin(tX)
    bq, _ = _bin(ref.t)
    x0, y0 = X.min(0) - reach - 1
    x1, y1 = X.max(0) + reach + 1
    shape = (int(math.ceil((y1 - y0) / res)), int(math.ceil((x1 - x0) / res)))
    D = _raster(X, bx, x0, y0, shape, res)
    Rr = _raster(ref.Q, bq, x0, y0, shape, res)
    k = int(round(reach / res))
    total = np.zeros((2 * k + 1, 2 * k + 1), np.float64)
    cy, cx = shape[0] - 1, shape[1] - 1
    for b in range(NBINS):
        if D[b].sum() < 1:
            continue
        # a kerb drawn at 14 degrees may be filed one class over from its partner at 16: let neighbours count
        Rb = Rr[b] + 0.5 * (Rr[(b - 1) % NBINS] + Rr[(b + 1) % NBINS])
        Rb = cv2.GaussianBlur(Rb, (0, 0), blur_m / res)
        c = fftconvolve(Rb, D[b][::-1, ::-1], mode="full")          # c[cy+dy, cx+dx] = sum D(p) R(p + d)
        total += c[cy - k:cy + k + 1, cx - k:cx + k + 1]
    total /= max(float(D.sum()), 1.0)
    out = []
    work = total.copy()
    for _ in range(top):
        i = np.unravel_index(int(np.argmax(work)), work.shape)
        s = float(work[i])
        if s <= 0:
            break
        out.append((s, (i[1] - k) * res, (i[0] - k) * res))
        cv2.circle(work, (int(i[1]), int(i[0])), int(round(min_sep / res)), -1.0, -1)
    return out


def _solve(X, tX, ref, model, gates, c0=None):
    """Point-to-line least squares. model: 'shift' (2 unknowns), 'rigid' (3: shift and turn) or 'similarity' (4).
    Returns (3x3 update, info)."""
    T = np.eye(3)
    c0 = X.mean(0) if c0 is None else c0
    info = dict(n=0)
    for gate in gates:
        for _ in range(4):
            Y = apply(T, X)
            idx, across, dist = ref.match(Y, tX, gate)
            m = idx >= 0
            if m.sum() < 30:
                return T, dict(n=int(m.sum()), failed=True)
            n = ref.n[idx[m]]
            r = across[m]
            w = 1.0 / np.maximum(1.0, np.abs(r) / (0.5 * gate))        # Huber
            if model == "shift":
                J = n
            else:
                p = Y[m] - c0
                # small similarity about c0: y = p + t + a*p + b*perp(p)   (rigid: a = 0)
                J = np.c_[n, np.einsum("ij,ij->i", n, p), np.einsum("ij,ij->i", n, np.c_[-p[:, 1], p[:, 0]])]
                if model == "rigid":
                    J = J[:, [0, 1, 3]]
            A = J * w[:, None]
            Nmat = A.T @ J
            try:
                sol = np.linalg.solve(Nmat + 1e-9 * np.eye(J.shape[1]), A.T @ r)
            except np.linalg.LinAlgError:
                return T, dict(n=int(m.sum()), failed=True)
            if model == "shift":
                U = np.array([[1, 0, sol[0]], [0, 1, sol[1]], [0, 0, 1.0]])
            else:
                a, b = (0.0, sol[2]) if model == "rigid" else (sol[2], sol[3])
                if model == "rigid":
                    L = np.array([[math.cos(b), -math.sin(b)], [math.sin(b), math.cos(b)]])
                else:
                    L = np.array([[1 + a, -b], [b, 1 + a]])
                U = np.eye(3)
                U[:2, :2] = L
                U[:2, 2] = c0 + sol[:2] - L @ c0
            T = U @ T
            if np.abs(sol[:2]).max() < 0.003:
                break
        info = dict(n=int(m.sum()), N=(n.T @ n))
    return T, info


def _measure(X, tX, ref, gate=0.6):
    """How the drawn points sit on the kerbs after a fit."""
    idx, across, dist = ref.match(X, tX, gate)
    m = idx >= 0
    if m.sum() < 30:
        return dict(on_kerb=int(m.sum()), frac_on_kerb=float(m.mean()) if len(m) else 0.0, median_m=None, rms_m=None,
                    frac_tight=0.0, kerb_covered=0.0, N=np.zeros((2, 2)))
    a = np.abs(across[m])
    # the other way round: how much of the kerb map under the drawing has a drawn line on it
    lo, hi = X.min(0), X.max(0)
    inq = (ref.Q[:, 0] > lo[0]) & (ref.Q[:, 0] < hi[0]) & (ref.Q[:, 1] > lo[1]) & (ref.Q[:, 1] < hi[1])
    cov = 0.0
    if inq.sum() > 30:
        d, _ = cKDTree(X).query(ref.Q[inq], distance_upper_bound=0.3)
        cov = float(np.isfinite(d).mean())
    n = ref.n[idx[m]]
    return dict(on_kerb=int(m.sum()), frac_on_kerb=float(m.mean()), median_m=float(np.median(a)),
                rms_m=float(np.sqrt((a ** 2).mean())), p90_m=float(np.percentile(a, 90)),
                frac_tight=float((a < 0.3).sum() / len(m)), kerb_covered=cov, N=n.T @ n)


def _rot_about(c, deg):
    r = math.radians(deg)
    L = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    T = np.eye(3)
    T[:2, :2] = L
    T[:2, 2] = c - L @ c
    return T


def _place(X, tX, ref, reach, rots=(0.0,), model="shift", top=3, pick_sep=0.6):
    """Fit from scratch: try every shift within reach (and each small turn in `rots`, degrees), refine the best few
    places and keep the one where drawn lines and kerbs cover each other best.
    Returns (T, measure, runner_up_ratio, all refined candidates)."""
    c = X.mean(0)
    cands = []
    for rot in rots:
        R0 = _rot_about(c, rot)
        Xr = apply(R0, X) if rot else X
        for s, dx, dy in coarse_shifts(Xr, tX, ref, reach=reach, top=2 if len(rots) > 1 else top):
            cands.append((s, rot, dx, dy))
    cands.sort(key=lambda z: -z[0])
    picked = []
    for z in cands:                                        # best few that are not the same place twice
        if all(math.hypot(z[2] - p[2], z[3] - p[3]) > pick_sep for p in picked):
            picked.append(z)
        if len(picked) >= top:
            break
    done = []
    for s, rot, dx, dy in picked:
        T0 = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]) @ _rot_about(c, rot)
        T, info = _solve(apply(T0, X), tX, ref, model, (0.8, 0.5, 0.35))
        if info.get("failed"):
            continue
        T = T @ T0
        ms = _measure(apply(T, X), tX, ref)
        # quality of a place: share of drawn line tight on a kerb, and share of kerb with a drawn line on it
        ms["quality"] = ms["frac_tight"] * (0.5 + 0.5 * ms["kerb_covered"])
        ms["at"] = apply(T, [c])[0] - c
        done.append((T, ms))
    if not done:
        return None, None, None, []
    done.sort(key=lambda z: -z[1]["quality"])
    best = done[0]
    others = [z for z in done[1:] if np.hypot(*(z[1]["at"] - best[1]["at"])) > 0.5]
    ratio = (others[0][1]["quality"] / best[1]["quality"]) if others and best[1]["quality"] > 0 else 0.0
    best[1]["rival_at"] = others[0][1]["at"] if others else None
    return best[0], best[1], float(ratio), done


def _fixed_dirs(N, floor=150.0, ratio=0.04):
    """Directions (unit vectors, world) in which a set of matched kerb normals pins the position.
    N = sum of n n^T. A direction counts as fixed when enough kerb runs across it."""
    w, v = np.linalg.eigh(N)
    out = []
    for i in (1, 0):
        if w[i] >= floor and w[i] >= ratio * w[1]:
            out.append(v[:, i])
    return out


# ------------------------------------------------------------------------------------------------------- the fit
def fit(P_w, H, Q, scale=None, reach=15.0, max_turn=2.0, max_median=0.30, max_split=0.5, min_covered=0.2,
        max_rival=0.8, trust_m=4.0,
        allow_similarity=True, ref=None):
    """Fit drawn kerb linework to surveyed kerbs.

    P_w : (n, 2) drawing points in W (ideally the black linework only; see kerb_points_from_render)
    H   : 3x3, W -> world (metres), from the street-map fit
    Q   : (m, 2) surveyed kerb line points in world, sampled every 0.1-0.2 m
    scale : metres per W unit when the sheet states its scale (e.g. ir.unit_m * ir.scale_hint). The pose is reset to
          it before fitting and it is then held. Without it the scale of H is kept, and freed only when kerbs both
          ways clearly ask for it.
    Returns (H_refined, stats). H_refined is returned even when stats['accepted'] is False, so it can be drawn.

    The fit is a shift and a small turn (up to about max_turn degrees) found from scratch within `reach` metres of H.

    stats: accepted (bool), reasons (why not), model ('rigid' or 'similarity'), moved_m, rot_deg, scale_reset,
           on_kerb (drawn points on a kerb), frac_on_kerb, median_m / rms_m / p90_m (across-kerb distance of those
           points from the surveyed kerb), kerb_covered (share of the kerb map under the sheet with a drawn line on
           it), runner_up (0..1: the next-best place's quality as a share of the best; 0 = no rival),
           halves (per-half detail), split_half_m (largest disagreement of a half, fitted alone, with the whole
           fit, counted only in the directions that half fixes), split_half_raw_m (same, both directions
           regardless), fixed_directions (1 = kerbs run one way only, 2 = position fixed both ways).
    accepted needs: median_m <= max_median, split_half_m <= max_split, kerbs both ways, kerb_covered >= min_covered,
           and no rival place scoring over max_rival of the best - unless the chosen place is within trust_m of the
           street-map pose and the rival at least twice as far (stats['rival'] says so when this was used).
    Limits: the fit only looks within `reach` of H. If H is further off than that, or the kerb pattern repeats (a
           grid of equal blocks), a wrong place can pass every check here; see bench/kerb_selftest.py.
    """
    P_w = np.asarray(P_w, float)
    H = np.asarray(H, float)
    stats = dict(accepted=False, reasons=[])
    ref = ref if ref is not None else _Ref(Q)
    if len(P_w) < 200 or ref.tree is None or len(ref.Q) < 200:
        stats["reasons"].append("too little kerb linework or kerb data")
        return H, stats
    if scale:
        s_h = math.hypot(H[0, 0], H[1, 0])
        stats["scale_reset"] = round(scale / s_h, 5)
        if abs(scale / s_h - 1) > 2e-4:                    # the street fit let the scale drift: put it back
            c0 = apply(H, [P_w.mean(0)])[0]
            Z = np.eye(3)
            Z[:2, :2] *= scale / s_h
            Z[:2, 2] = c0 - (scale / s_h) * c0
            H = Z @ H
        allow_similarity = False
    X0 = apply(H, P_w)
    keep = _thin(X0, 0.15)
    t0, lin = directions(X0[keep], 1.0)
    ok = lin > 0.85
    keep = keep[ok]
    X, tX = X0[keep], t0[ok]
    Pk = P_w[keep]
    stats["drawn_points"] = int(len(X))
    if len(X) < 200:
        stats["reasons"].append("too little line-like drawing linework")
        return H, stats

    T, ms, ratio, cands = _place(X, tX, ref, reach, rots=np.arange(-max_turn, max_turn + 1e-9, 0.25), model="rigid",
                                 top=5, pick_sep=1.5)
    if T is None:
        stats["reasons"].append("drawn lines do not land on kerbs anywhere near the street-map position")
        return H, stats
    stats["runner_up"] = round(ratio, 3)
    stats["candidates"] = [dict(shift=(round(float(c[1]["at"][0]), 2), round(float(c[1]["at"][1]), 2)),
                                quality=round(c[1]["quality"], 3)) for c in cands]
    model = "rigid"
    stats["rot_deg"] = round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 3)
    fixed = _fixed_dirs(ms["N"])
    # A small turn and scale change on top, only where kerbs run both ways and are spread over the sheet.
    if allow_similarity and len(fixed) == 2:
        Xs = apply(T, X)
        S, info = _solve(Xs, tX, ref, "similarity", (0.5, 0.35))
        if not info.get("failed"):
            sc = math.hypot(S[0, 0], S[1, 0])
            rot = math.degrees(math.atan2(S[1, 0], S[0, 0]))
            ms2 = _measure(apply(S, Xs), tX, ref)
            stats["scale_if_freed"] = round(sc, 5)
            # the drawing's scale is normally known exactly; free it only when that clearly tightens the fit
            if abs(sc - 1) < 0.01 and abs(rot) < 0.5 and ms2["median_m"] is not None and \
                    ms2["median_m"] < 0.85 * ms["median_m"] and ms2["on_kerb"] >= ms["on_kerb"]:
                T, ms, model = S @ T, ms2, "similarity"
                stats["scale_change"] = round(sc, 5)
                stats["rot_deg"] = round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 3)
    Hk = T @ H
    Xk = apply(T, X)
    c = X.mean(0)
    stats.update(model=model, moved_m=round(float(np.hypot(*(apply(T, [c])[0] - c))), 2), on_kerb=ms["on_kerb"],
                 frac_on_kerb=round(ms["frac_on_kerb"], 3), median_m=round(ms["median_m"], 3), rms_m=round(ms["rms_m"], 3),
                 p90_m=round(ms["p90_m"], 3), kerb_covered=round(ms["kerb_covered"], 3), fixed_directions=len(fixed))

    # ---- split-half: each half fitted on its own, from scratch (same search as the whole sheet, +-3 m)
    halves = []
    # split where half of the kerb evidence lies either side, so no "half" is the whole sheet in disguise
    on = ref.match(Xk, tX, 0.6)[0] >= 0
    med = np.median(Pk[on], 0) if on.sum() > 50 else np.median(Pk, 0)
    for name, sel in (("left", Pk[:, 0] < med[0]), ("right", Pk[:, 0] >= med[0]),
                      ("top", Pk[:, 1] >= med[1]), ("bottom", Pk[:, 1] < med[1])):
        if sel.sum() < 100:
            halves.append(dict(half=name, usable=False, why="too few points"))
            continue
        Th, mh, rh, _ = _place(Xk[sel], tX[sel], ref, 3.0)
        if Th is None or mh["on_kerb"] < 100:
            halves.append(dict(half=name, usable=False, why="too few points on kerbs"))
            continue
        d = Th[:2, 2]
        fd = _fixed_dirs(mh["N"])
        comp = [abs(float(v @ d)) for v in fd]
        halves.append(dict(half=name, usable=True, raw_m=round(float(np.hypot(*d)), 2),
                           fixed_m=round(float(np.linalg.norm(comp)) if comp else 0.0, 2), fixed_directions=len(fd),
                           on_kerb=mh["on_kerb"], runner_up=round(rh, 3), shift=(round(float(d[0]), 2), round(float(d[1]), 2))))
    stats["halves"] = halves
    use = [h for h in halves if h.get("usable")]
    stats["split_half_m"] = max((h["fixed_m"] for h in use), default=None)
    stats["split_half_raw_m"] = max((h["raw_m"] for h in use), default=None)
    stats["halves_fixing_both_directions"] = sum(1 for h in use if h["fixed_directions"] == 2)

    # ---- accept?
    why = stats["reasons"]
    if ms["on_kerb"] < 300:
        why.append("few drawn points on kerbs")
    if ms["median_m"] > max_median:
        why.append(f"drawn kerbs sit {ms['median_m']:.2f} m from surveyed ones")
    if ms["kerb_covered"] < min_covered:
        why.append(f"only {ms['kerb_covered']:.0%} of the kerb map under the sheet has a drawn line on it")
    if len(fixed) < 2:
        why.append("kerbs run one way only: position along the road is not fixed")
    if len(use) < 2:
        why.append("too few halves to cross-check")
    elif stats["split_half_m"] > max_split:
        why.append(f"halves disagree by {stats['split_half_m']:.2f} m")
    if ratio > max_rival:
        # A rival place (a road with several parallel kerbs, or blocks that repeat). The street map decides only
        # when it clearly can: the chosen place within trust_m of it and the rival at least twice as far.
        ra = ms.get("rival_at")
        d_best = float(np.hypot(*ms["at"]))
        d_riv = float(np.hypot(*ra)) if ra is not None else 0.0
        stats["rival"] = dict(quality_share=round(ratio, 2), metres_from_street_fit=round(d_riv, 1),
                              chosen_metres_from_street_fit=round(d_best, 1))
        if not (d_best <= trust_m and d_riv >= 2 * d_best):
            why.append(f"a second position {np.hypot(*(ra - ms['at'])):.1f} m away fits almost as well")
    stats["accepted"] = not why
    return Hk, stats


def line_shift(P_w, H, Q, reach=6.0):
    """How far (east, north, metres) a set of drawn lines, placed by H, would have to move to lie on reference
    lines Q. Used for cross-checks, e.g. drawn right-of-way lines against parcel boundaries.
    Returns dict(shift, shift_m, median_m (after the move), median_before_m, on_line, frac_on_line,
    fixed_directions, runner_up) or None when the lines cannot be laid on Q."""
    ref = _Ref(Q)
    if ref.tree is None or len(P_w) < 100:
        return None
    X0 = apply(np.asarray(H, float), np.asarray(P_w, float))
    keep = _thin(X0, 0.15)
    t0, lin = directions(X0[keep], 1.0)
    X, tX = X0[keep][lin > 0.85], t0[lin > 0.85]
    if len(X) < 100:
        return None
    T, ms, ratio, _ = _place(X, tX, ref, reach)
    if T is None or ms["median_m"] is None:
        return None
    before = ref.match(X, tX, 1.5)
    mb = before[0] >= 0
    d = T[:2, 2]
    return dict(shift=(round(float(d[0]), 2), round(float(d[1]), 2)), shift_m=round(float(np.hypot(*d)), 2),
                median_m=round(ms["median_m"], 3), on_line=ms["on_kerb"], frac_on_line=round(ms["frac_on_kerb"], 3),
                median_before_m=round(float(np.median(np.abs(before[1][mb]))), 3) if mb.sum() > 50 else None,
                fixed_directions=len(_fixed_dirs(ms["N"])), runner_up=round(ratio, 3))


def on_kerb(P_w, H, Q, gate=0.6):
    """The drawn points that lie on a kerb once placed by H: (points in W, world positions, unit normals)."""
    ref = _Ref(Q)
    X0 = apply(np.asarray(H, float), np.asarray(P_w, float))
    keep = _thin(X0, 0.15)
    t0, lin = directions(X0[keep], 1.0)
    keep, t0 = keep[lin > 0.85], t0[lin > 0.85]
    idx = ref.match(X0[keep], t0, gate)[0]
    m = idx >= 0
    return np.asarray(P_w)[keep][m], X0[keep][m], np.c_[-t0[m, 1], t0[m, 0]]
