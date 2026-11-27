"""Measure where a set of kerb lines sits against aerial imagery.

Given kerb points with their across-kerb direction, the image is sampled on a short line across each point and
the brightness steps along it are found (pavement edge, kerb, grass edge). Then every shift (east, north) of the
whole set is scored by how much brightness step lands exactly under the lines; the best shift is how far the lines
are from where the picture says the kerbs are.

Why this cannot be fooled by which part of the kerb the lines follow (face, back, gutter edge): that kind of
offset points away from the road, so it has opposite directions on opposite sides of a road and on a median. A
shift of the whole set is one direction for all. The two are solved together (`side_m` is the first, `shift` the
second), with the road side of each kerb point read from the picture (road surface is greyer than grass).
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

STEP = 0.0381          # sampling across the kerb, metres (half an imagery pixel)
HALF = 6.2             # half-length of each across-kerb sample line, metres


def profiles(img, x0, y1, res, X, n):
    """Sample the image across each kerb point. Returns (edge strength E, outward sign o) per point.
    E[i, k] is the brightness step at across-kerb offset xs[k] along n[i]. o[i] = +1 if n[i] points away from the
    road, -1 if towards it, 0 if the picture does not say."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sat = (img.max(2).astype(np.float32) - img.min(2).astype(np.float32))
    xs = np.arange(-HALF, HALF + 1e-9, STEP)
    t = np.c_[n[:, 1], -n[:, 0]]
    G = np.zeros((len(X), len(xs)), np.float32)
    S = np.zeros_like(G)
    along = (-0.6, -0.3, 0.0, 0.3, 0.6)
    for a in along:                                         # average a little along the kerb: less noise, same edge
        wx = X[:, None, 0] + a * t[:, None, 0] + xs[None, :] * n[:, None, 0]
        wy = X[:, None, 1] + a * t[:, None, 1] + xs[None, :] * n[:, None, 1]
        mx = ((wx - x0) / res - 0.5).astype(np.float32)
        my = ((y1 - wy) / res - 0.5).astype(np.float32)
        G += cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        S += cv2.remap(sat, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    G /= len(along)
    S /= len(along)
    E = np.abs(gaussian_filter1d(G, 0.10 / STEP, axis=1, order=1))
    E = np.minimum(E / max(float(np.percentile(E, 95)), 1e-6), 1.5)
    # road side: greyer (less colour) between 1 and 3 m from the line
    k0, k1 = int(round((HALF + 1.0) / STEP)), int(round((HALF + 3.0) / STEP))
    j0, j1 = int(round((HALF - 3.0) / STEP)), int(round((HALF - 1.0) / STEP))
    plus, minus = S[:, k0:k1].mean(1), S[:, j0:j1].mean(1)
    diff = plus - minus
    o = np.where(np.abs(diff) > 4.0, np.sign(diff), 0.0)     # more colour on the + side: + side is grass = outward
    return E, o, xs


def _score(E, n, o, tx, ty, s):
    """Sum of edge strength under the lines for shifts (tx, ty grids) and a road-side offset s."""
    off = n[:, 0, None, None] * tx[None, None, :] + n[:, 1, None, None] * ty[None, :, None] + (o * s)[:, None, None]
    k = np.rint((off + HALF) / STEP).astype(np.int32)
    np.clip(k, 0, E.shape[1] - 1, out=k)
    return np.take_along_axis(E, k.reshape(len(E), -1), 1).reshape(k.shape)


def measure(img, x0, y1, res, X, n, reach=4.0, max_pts=2500, block=20.0, boots=200, seed=0):
    """Where do kerb points X (world, with unit across-kerb normals n) sit against the picture?

    Returns dict:
      shift (east, north): move the lines by this to put them on the picture's kerb edges; shift_m its length
      sd (east, north), sd_m: spread of that answer when 20 m stretches of kerb are re-drawn at random (bootstrap)
      side_m: how far the picture's strongest edge lies towards the road (-) or away (+) from the lines
      peak_z: height of the best shift above the typical score, in spreads (how clear the answer is)
      second: best score elsewhere (over 0.75 m away) as a share of the best
      shift_no_side: the same without the road-side term (should agree when both sides of roads are present)
    """
    rng = np.random.default_rng(seed)
    ok = (X[:, 0] > x0 + HALF + reach) & (X[:, 0] < x0 + img.shape[1] * res - HALF - reach) & \
         (X[:, 1] < y1 - HALF - reach) & (X[:, 1] > y1 - img.shape[0] * res + HALF + reach)
    X, n = X[ok], n[ok]
    if len(X) > max_pts:
        i = rng.choice(len(X), max_pts, replace=False)
        X, n = X[i], n[i]
    if len(X) < 200:
        return None
    E, o, xs = profiles(img, x0, y1, res, X, n)
    use = o != 0
    out = dict(points=int(len(X)), side_known=round(float(use.mean()), 2))
    # coarse: all shifts within reach at 0.1 m, road-side offsets -1..1 m
    g = np.arange(-reach, reach + 1e-9, 0.1)
    best = None
    for s in np.arange(-1.0, 1.0 + 1e-9, 0.1):
        sc = np.zeros((len(g), len(g)))
        for a in range(0, len(E), 400):
            sc += _score(E[a:a + 400], n[a:a + 400], o[a:a + 400], g, g, s).sum(0)
        if abs(s) < 1e-9:
            sc0 = sc.copy()
        i = np.unravel_index(int(np.argmax(sc)), sc.shape)
        if best is None or sc[i] > best[0]:
            best = (float(sc[i]), float(g[i[1]]), float(g[i[0]]), float(s), sc)
    _, bx, by, bs, sc = best
    med = float(np.median(sc))
    spread = float(1.4826 * np.median(np.abs(sc - med))) or 1.0
    out["peak_z"] = round((best[0] - med) / spread, 1)
    yy, xx = np.mgrid[0:len(g), 0:len(g)]
    far = np.hypot(g[xx] - bx, g[yy] - by) > 0.75
    out["second"] = round(float((sc[far].max() - med) / max(best[0] - med, 1e-9)), 2)
    i0 = np.unravel_index(int(np.argmax(sc0)), sc0.shape)
    out["shift_no_side"] = (round(float(g[i0[1]]), 2), round(float(g[i0[0]]), 2))
    # fine: 0.02 m around the best, per 20 m block of kerb (for the bootstrap)
    fx = np.arange(bx - 0.6, bx + 0.6 + 1e-9, 0.02)
    fy = np.arange(by - 0.6, by + 0.6 + 1e-9, 0.02)
    key = np.floor(X[:, 0] / block).astype(np.int64) * 100003 + np.floor(X[:, 1] / block).astype(np.int64)
    blocks = np.unique(key)
    maps = np.zeros((len(blocks), len(fy), len(fx)))
    best_s = None
    for s in np.arange(bs - 0.1, bs + 0.1 + 1e-9, 0.025):
        mm = np.zeros_like(maps)
        for bi, b in enumerate(blocks):
            m = key == b
            mm[bi] = _score(E[m], n[m], o[m], fx, fy, s).sum(0)
        tot = mm.sum(0)
        if best_s is None or tot.max() > best_s[0]:
            best_s = (float(tot.max()), float(s), mm)
    _, s_fine, maps = best_s
    tot = gauss2(maps.sum(0))
    i = np.unravel_index(int(np.argmax(tot)), tot.shape)
    out["shift"] = (round(float(fx[i[1]]), 3), round(float(fy[i[0]]), 3))
    out["shift_m"] = round(float(np.hypot(fx[i[1]], fy[i[0]])), 3)
    out["side_m"] = round(s_fine, 3)
    res_b = []
    for _ in range(boots):
        w = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
        tb = gauss2(np.tensordot(w, maps, 1))
        j = np.unravel_index(int(np.argmax(tb)), tb.shape)
        res_b.append((fx[j[1]], fy[j[0]]))
    res_b = np.array(res_b)
    sd = res_b.std(0)
    out["sd"] = (round(float(sd[0]), 3), round(float(sd[1]), 3))
    out["sd_m"] = round(float(np.hypot(*sd)), 3)
    out["blocks"] = int(len(blocks))
    out["at_edge_of_window"] = bool((np.abs(res_b - res_b.mean(0)).max() > 0.55))
    return out


def gauss2(a, sigma=1.5):
    return cv2.GaussianBlur(a, (0, 0), sigma)
