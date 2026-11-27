"""Fine registration against aerial imagery.

Street centrelines place a drawing to a few metres. Many construction sheets are drawn over an aerial photo; that
photo can be matched to public orthoimagery pixel for pixel, which fixes the sheet far more tightly than the
street map can.

    H2, info = refine(ir, H, crs)      # H: W -> world (metres, projected CRS `crs`)

Imagery: USGS NAIP Plus (The National Map), public domain, 0.3-1 m pixels depending on the area.
"""
from __future__ import annotations

import io
import math
import urllib.parse
import urllib.request

import cv2
import numpy as np

from .geom import apply

NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage"
# State and county imagery is far sharper where it exists. Wisconsin: WROC leaf-off, 3 to 12 inch pixels (WI DNR).
SOURCES = {
    "WI": "https://dnrmaps.wi.gov/arcgis_image/rest/services/DW_Imagery/EN_Image_Basemap_Latest_Leaf_Off/ImageServer/exportImage",
}


def fetch_ortho(bounds, epsg, res, url=NAIP, timeout=90):
    """RGB orthoimage for bounds (x0, y0, x1, y1) in EPSG:`epsg`, `res` metres per pixel. Returns (img, x0, y1, res)."""
    x0, y0, x1, y1 = bounds
    w, h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    if w > 4000 or h > 4000:
        raise ValueError("area too large for one request")
    q = urllib.parse.urlencode(dict(bbox=f"{x0},{y0},{x1},{y1}", bboxSR=epsg, imageSR=epsg, size=f"{w},{h}",
                                    format="png", interpolation="RSP_BilinearInterpolation", f="image"))
    req = urllib.request.Request(url + "?" + q, headers={"User-Agent": "FibreLocate"})
    data = urllib.request.urlopen(req, timeout=timeout).read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("imagery service returned no image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), x0, y1, res


def photo_mask(img, img_vec):
    """Pixels of the sheet that are photo: where the picture-free render is blank paper and the full render is not."""
    blank = img_vec.min(2) > 235
    photo = (img.max(2).astype(int) - img.min(2).astype(int) > 6) | (img.max(2) < 225)
    m = (blank & photo).astype(np.uint8)
    m = cv2.erode(m, np.ones((5, 5), np.uint8))            # keep clear of linework edges
    return m


def _prep(gray):
    g = cv2.GaussianBlur(gray, (0, 0), 1.2)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def refine(img, img_vec, A_px2w, H, epsg, res=0.3, margin=25.0, log=None, url=NAIP):
    """img / img_vec: full-resolution sheet renders (with and without pictures); A_px2w: sheet pixel -> W.
    Returns (H refined or None, info dict)."""
    log = log if log is not None else []
    mask = photo_mask(img, img_vec)
    if mask.mean() < 0.08:
        return None, dict(reason="no aerial photo on the sheet")
    Hpx = H @ A_px2w                                       # sheet pixel -> world
    ys, xs = np.nonzero(mask[::8, ::8])
    P = apply(Hpx, np.c_[xs * 8, ys * 8])
    x0, y0 = P.min(0) - margin
    x1, y1 = P.max(0) + margin
    ortho, ox, oy, res = fetch_ortho((x0, y0, x1, y1), epsg, res, url=url)
    oh, ow = ortho.shape[:2]
    # world -> ortho pixel
    W2O = np.array([[1 / res, 0, -ox / res], [0, -1 / res, oy / res], [0, 0, 1.0]])
    M = W2O @ Hpx                                          # sheet pixel -> ortho pixel
    warped = cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_AREA)
    wmask = cv2.warpPerspective(mask * 255, M, (ow, oh), flags=cv2.INTER_NEAREST)
    wmask = cv2.erode(wmask, np.ones((3, 3), np.uint8))
    g1 = _prep(cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY))
    g2 = _prep(cv2.cvtColor(ortho, cv2.COLOR_RGB2GRAY))
    # The sheet's photo is faded, a different year and season, and crossed by linework, so point features rarely
    # match. Small patches of it, compared with the imagery by normalised correlation of their edges, do: each
    # patch that finds a clear best place gives one tie point.
    e1 = cv2.Laplacian(cv2.GaussianBlur(g1, (0, 0), 1.0), cv2.CV_32F, ksize=3)
    e2 = cv2.Laplacian(cv2.GaussianBlur(g2, (0, 0), 1.0), cv2.CV_32F, ksize=3)
    g1f, g2f = g1.astype(np.float32), g2.astype(np.float32)
    src, dst, good = [], [], []
    for tile_m, reach_m in ((66.0, 9.0), (120.0, 15.0)):   # second pass: open ground needs bigger patches
      if len(good) >= 8:
        break
      tile = int(round(tile_m / res))
      reach = int(round(reach_m / res))
      for y in range(0, oh - tile, tile // 3):
          for x in range(0, ow - tile, tile // 3):
              tm = wmask[y:y + tile, x:x + tile] > 0
              if tm.mean() < 0.55:
                  continue
              ya, xa = y - reach, x - reach
              if ya < 0 or xa < 0 or ya + tile + 2 * reach > oh or xa + tile + 2 * reach > ow:
                  continue
              best = None
              for a, b in ((g1f, g2f), (e1, e2)):
                  t = a[y:y + tile, x:x + tile].copy()
                  t[~tm] = t[tm].mean()                      # linework and labels drawn over the photo carry no signal
                  if t.std() < 2:
                      continue
                  rmap = cv2.matchTemplate(b[ya:ya + tile + 2 * reach, xa:xa + tile + 2 * reach], t, cv2.TM_CCOEFF_NORMED)
                  _, mx, _, loc = cv2.minMaxLoc(rmap)
                  # a clear peak: well above the next-best place away from it
                  r2 = rmap.copy()
                  cv2.circle(r2, loc, max(3, int(2.0 / res)), -1.0, -1)
                  second = float(r2.max())
                  if mx > 0.25 and mx - second > 0.03 and (best is None or mx - second > best[0]):
                      px, py = loc
                      dx = dy = 0.0                          # sub-pixel peak by a parabola through its neighbours
                      if 0 < px < rmap.shape[1] - 1 and 0 < py < rmap.shape[0] - 1:
                          l, c, r_ = rmap[py, px - 1], rmap[py, px], rmap[py, px + 1]
                          u, d_ = rmap[py - 1, px], rmap[py + 1, px]
                          if (l - 2 * c + r_) < 0:
                              dx = 0.5 * (l - r_) / (l - 2 * c + r_)
                          if (u - 2 * c + d_) < 0:
                              dy = 0.5 * (u - d_) / (u - 2 * c + d_)
                      best = (mx - second, px + dx - reach, py + dy - reach)
              if best is not None:
                  src.append((x + tile / 2, y + tile / 2))
                  dst.append((x + tile / 2 + best[1], y + tile / 2 + best[2]))
                  good.append(best[0])
    if len(good) < 4:
        return None, dict(reason="too few patches of the photo could be matched", matches=len(good))
    src, dst = np.float32(src), np.float32(dst)
    # Few tie points, or all in one part of the sheet: the scale and rotation from the street fit stand, and the
    # imagery only shifts the sheet. The shift is the one most patches agree on.
    d = dst - src
    best_i = max(range(len(d)), key=lambda i: int((np.hypot(*(d - d[i]).T) * res < 0.75).sum()))
    agree = np.hypot(*(d - d[best_i]).T) * res < 0.75
    if agree.sum() >= 4 and (agree.sum() < 15 or True):
        t = d[agree].mean(0)
        hull_t = cv2.contourArea(cv2.convexHull(dst[agree])) / max(float((wmask > 0).sum()), 1.0) if agree.sum() >= 3 else 0.0
        if agree.sum() < 15 or hull_t < 0.3:
            A3 = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1.0]])
            r = np.hypot(*(d[agree] - t).T) * res
            O2W = np.linalg.inv(W2O)
            info = dict(model="shift only", inliers=int(agree.sum()), matches=len(good), rmse_m=float(np.sqrt((r ** 2).mean())),
                        median_m=float(np.median(r)), shift_m=float(np.hypot(*t) * res), spread=float(hull_t), ortho_res=res,
                        precision_m=float(np.sqrt((r ** 2).mean()) / math.sqrt(max(agree.sum() - 1, 1))))
            ok = agree.sum() >= 5 and agree.sum() >= 0.6 * len(good)
            info["accepted"] = bool(ok)
            info["debug"] = dict(warped=warped, ortho=ortho, A=A3, src=src[agree], dst=dst[agree])
            return (O2W @ A3 @ W2O @ H if ok else None), info
    A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5 / res * 0.6,
                                         maxIters=5000, confidence=0.999)
    if A is None or inl.sum() < 8:
        return None, dict(reason="matches do not agree", matches=len(good))
    inl = inl.ravel().astype(bool)
    A3 = np.vstack([A, [0, 0, 1.0]])
    r = np.hypot(*(apply(A3, src[inl]) - dst[inl]).T) * res
    # spread of the agreeing points over the photo: a clump in one corner does not fix the sheet
    hull = cv2.contourArea(cv2.convexHull(dst[inl])) / max(float((wmask > 0).sum()), 1.0)
    O2W = np.linalg.inv(W2O)
    H2 = O2W @ A3 @ W2O @ H
    c = np.array([[ow / 2, oh / 2]])
    shift = float(np.hypot(*(apply(A3, c) - c)[0]) * res)
    scale = math.hypot(A[0, 0], A[1, 0])
    rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    info = dict(inliers=int(inl.sum()), matches=len(good), rmse_m=float(np.sqrt((r ** 2).mean())), median_m=float(np.median(r)),
                shift_m=shift, scale_change=scale, rot_deg=rot, spread=float(hull), ortho_res=res,
                precision_m=float(np.sqrt((r ** 2).mean()) / math.sqrt(max(inl.sum() - 2, 1))))
    ok = inl.sum() >= 10 and hull > 0.25 and abs(scale - 1) < 0.03 and abs(rot) < 3
    info["accepted"] = bool(ok)
    info["debug"] = dict(warped=warped, ortho=ortho, A=A3, src=src[inl], dst=dst[inl])
    return (H2 if ok else None), info
