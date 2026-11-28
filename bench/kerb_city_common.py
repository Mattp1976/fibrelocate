"""Shared helpers for the kerb-fit city tests (bench/kerb_city_denver.py, bench/kerb_city_charlotte.py).
Everything slow is cached under /tmp/kerbcity (KERBCITY to change)."""
import math
import os
import pickle
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from fibrelocate.geom import apply  # noqa: E402

WORK = os.environ.get("KERBCITY", "/tmp/kerbcity")
os.makedirs(WORK, exist_ok=True)


def render(pdf, pg, dpi=200):
    """Plain render of a PDF page (1-based), RGB, as fibrelocate.readers.read_pdf makes it."""
    import pymupdf
    pm = pymupdf.open(pdf)[pg - 1].get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n)[:, :, :3].copy()


def rescaled(H, P_w, factor):
    """H with its scale multiplied by `factor` about the centre of the drawing points."""
    c = apply(H, [np.asarray(P_w, float).mean(0)])[0]
    Z = np.eye(3)
    Z[:2, :2] *= factor
    Z[:2, 2] = c - factor * c
    return Z @ H


def scale_of(H):
    return math.hypot(H[0, 0], H[1, 0])


def cached_kerbs(name, bounds, epsg, source, step=0.1):
    from fibrelocate import sources
    f = f"{WORK}/{name}.npy"
    if os.path.exists(f):
        return np.load(f)
    Q = sources.fetch_kerbs(bounds, epsg, step, source=source)
    np.save(f, Q)
    return Q


def cached_imagery(name, bounds, epsg, res, source):
    """(RGB, x0, y1, res), fetched once. Large boxes are fetched in tiles of at most 3500 px."""
    from fibrelocate import sources
    f = f"{WORK}/{name}"
    if os.path.exists(f + ".png") and os.path.exists(f + ".pkl"):
        m = pickle.load(open(f + ".pkl", "rb"))
        return cv2.cvtColor(cv2.imread(f + ".png"), cv2.COLOR_BGR2RGB), m["x0"], m["y1"], m["res"]
    x0, y0, x1, y1 = bounds
    w, h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    img = np.zeros((h, w, 3), np.uint8)
    T = 3000
    for r in range(0, h, T):
        for c in range(0, w, T):
            hh, ww = min(T, h - r), min(T, w - c)
            b = (x0 + c * res, y1 - (r + hh) * res, x0 + (c + ww) * res, y1 - r * res)
            part = sources.fetch_imagery(b, epsg, res, source=source)[0]
            img[r:r + hh, c:c + ww] = part[:hh, :ww]
    cv2.imwrite(f + ".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pickle.dump(dict(x0=x0, y1=y1, res=res, b=bounds), open(f + ".pkl", "wb"))
    return img, x0, y1, res


def sheet_overlay(path, img, H, Q, pad=500, P=None, shrink=0.5):
    """The sheet with the published kerb lines (red) drawn on it through pose H, and the sheet's own kerb points
    (green) if given. For looking at, not measuring."""
    vis = (cv2.cvtColor(img, cv2.COLOR_RGB2BGR) * 0.6 + 100).astype(np.uint8)
    vis = cv2.copyMakeBorder(vis, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    if P is not None:
        for p in P:
            cv2.circle(vis, (int(p[0]) + pad, int(-p[1]) + pad), 2, (0, 150, 0), -1)
    q = apply(np.linalg.inv(H), Q)
    x, y = (q[:, 0] + pad).astype(int), (-q[:, 1] + pad).astype(int)
    ok = (x > 1) & (x < vis.shape[1] - 2) & (y > 1) & (y < vis.shape[0] - 2)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            vis[y[ok] + dy, x[ok] + dx] = (0, 0, 255)
    cv2.imwrite(path, cv2.resize(vis, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])


def imagery_overlay(path, img, x0, y1, res, layers, crop=None):
    """Imagery with world points drawn on it. layers: [(points, BGR, radius)]. crop: (x0, y0, x1, y1) world."""
    im = cv2.cvtColor(img, cv2.COLOR_RGB2BGR).copy()
    for pts, col, r in layers:
        if pts is None or len(pts) == 0:
            continue
        c = np.round((pts[:, 0] - x0) / res).astype(int)
        rr = np.round((y1 - pts[:, 1]) / res).astype(int)
        ok = (c >= r) & (c < im.shape[1] - r) & (rr >= r) & (rr < im.shape[0] - r)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                im[rr[ok] + dy, c[ok] + dx] = col
    if crop is not None:
        a, b = int(max((crop[0] - x0) / res, 0)), int(max((y1 - crop[3]) / res, 0))
        c, d = int((crop[2] - x0) / res), int((y1 - crop[1]) / res)
        im = im[b:d, a:c]
    cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, 88])
