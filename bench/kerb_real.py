"""Measure a kerb fit on real sheets (Madison, WI): how tightly a drawing can be placed against surveyed kerbs.

For each sheet: place it from the street map, fit its drawn linework to the city's kerb lines, then measure
  - how closely the drawn kerbs follow the surveyed ones,
  - whether the two halves of the sheet, fitted separately, agree (a check the fit is not luck),
  - an independent check: the drawing's right-of-way lines against the county's parcel boundaries.

usage: python bench/kerb_real.py drawing.pdf ref_dir page [page ...]
"""
import json
import math
import os
import pickle
import sys
import urllib.parse
import urllib.request

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibrelocate.geom import apply, fit_similarity  # noqa: E402

KERB = "https://maps.cityofmadison.com/arcgis/rest/services/Public/OPEN_DATA_ENGR/MapServer/9/query"
PARCEL = "https://dcimapapps.countyofdane.com/arcgissrv/rest/services/Parcels/MapServer/9/query"


def lines(url, b, epsg=26916, step=0.1):
    q = urllib.parse.urlencode(dict(geometry=f"{b[0]},{b[1]},{b[2]},{b[3]}", geometryType="esriGeometryEnvelope", inSR=epsg,
                                    outSR=epsg, spatialRel="esriSpatialRelIntersects", outFields="OBJECTID",
                                    returnGeometry="true", f="json"))
    d = json.load(urllib.request.urlopen(urllib.request.Request(url + "?" + q, headers={"User-Agent": "FibreLocate"}), timeout=120))
    pts = []
    for f in d.get("features", []):
        g = f.get("geometry") or {}
        for path in g.get("paths", []) + g.get("rings", []):
            p = np.array(path)[:, :2]
            for a, bb in zip(p[:-1], p[1:]):
                n = max(1, int(np.hypot(*(bb - a)) / step))
                pts.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (bb - a))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def best_shift(X, tree, reach, step, gate=0.35, start=(0.0, 0.0)):
    best = None
    for dx in np.arange(start[0] - reach, start[0] + reach + 1e-9, step):
        for dy in np.arange(start[1] - reach, start[1] + reach + 1e-9, step):
            d, _ = tree.query(X + [dx, dy], distance_upper_bound=gate)
            s = float(np.isfinite(d).mean())
            if best is None or s > best[0]:
                best = (s, float(dx), float(dy))
    return best


def kerb_fit(P_w, H, Q):
    """P_w: drawing points (W). Returns (H fitted, stats)."""
    tree = cKDTree(Q)
    X = apply(H, P_w)
    s0, dx, dy = best_shift(X, tree, 6.0, 0.2)
    s1, dx, dy = best_shift(X, tree, 0.2, 0.05, start=(dx, dy))
    T = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])
    Hk = T @ H
    # small similarity refinement on the points that are on a kerb
    for gate in (0.5, 0.4, 0.3):
        X = apply(Hk, P_w)
        d, j = tree.query(X, distance_upper_bound=gate)
        m = np.isfinite(d)
        if m.sum() < 200:
            break
        S = fit_similarity(X[m], Q[j[m]])
        S = S[0] if isinstance(S, tuple) else S
        Hk = S @ Hk
    X = apply(Hk, P_w)
    d, j = tree.query(X, distance_upper_bound=0.6)
    m = np.isfinite(d)
    return Hk, dict(shift=(dx, dy), on_kerb=int(m.sum()), rms=float(np.sqrt((d[m] ** 2).mean())), median=float(np.median(d[m])))


def main():
    from fibrelocate.pipeline import run
    from fibrelocate.refmap import RefMap
    path, ref = sys.argv[1:3]
    pages = [int(p) for p in sys.argv[3:]]
    R = RefMap(ref)
    A = np.diag([1.0, -1.0, 1.0])
    rows = []
    for pg in pages:
        res, ir = run(path, R, page=pg - 1)
        if res.get("H_w_to_world") is None:
            print(pg, "not placed")
            continue
        H = np.array(res["H_w_to_world"])
        P = ir.base_pts
        X = apply(H, P)
        b = (X[:, 0].min() - 10, X[:, 1].min() - 10, X[:, 0].max() + 10, X[:, 1].max() + 10)
        Q = lines(KERB, b)
        if len(Q) < 500:
            print(pg, "no kerb data here")
            continue
        Hk, st = kerb_fit(P, H, Q)
        c = np.mean(ir.frame_w, 0)
        moved = float(np.hypot(*(apply(Hk, [c])[0] - apply(H, [c])[0])))
        # halves fitted on their own: do they land in the same place?
        tree = cKDTree(Q)
        Xk = apply(Hk, P)
        halves = []
        for name, sel in (("left", P[:, 0] < np.median(P[:, 0])), ("right", P[:, 0] >= np.median(P[:, 0])),
                          ("top", P[:, 1] >= np.median(P[:, 1])), ("bottom", P[:, 1] < np.median(P[:, 1]))):
            d, _ = tree.query(Xk[sel], distance_upper_bound=0.35)
            if np.isfinite(d).sum() < 150:
                continue
            s, dx, dy = best_shift(Xk[sel], tree, 1.0, 0.05)
            halves.append((name, round(math.hypot(dx, dy), 2)))
        # independent check: drawn right-of-way lines (magenta) against county parcel boundaries
        row = dict(page=pg, moved_m=round(moved, 2), on_kerb_pts=st["on_kerb"], kerb_rms_m=round(st["rms"], 3),
                   kerb_median_m=round(st["median"], 3), halves=halves)
        try:
            iv = ir.image_vec.astype(int)
            mag = (iv[:, :, 0] > 190) & (iv[:, :, 1] < 130) & (iv[:, :, 2] > 190)
            ys, xs = np.nonzero(mag)
            if len(xs) > 500:
                k = max(1, len(xs) // 6000)
                Pm = np.c_[xs[::k], -ys[::k]].astype(float)
                Qp = lines(PARCEL, b)
                if len(Qp) > 500:
                    tp = cKDTree(Qp)
                    for tag, HH in (("before", H), ("after", Hk)):
                        d, _ = tp.query(apply(HH, Pm), distance_upper_bound=1.5)
                        m = np.isfinite(d)
                        row[f"row_{tag}"] = (round(float(np.median(d[m])), 2), round(float(m.mean()), 2)) if m.sum() > 100 else None
        except Exception as ex:
            row["row_error"] = str(ex)[:80]
        rows.append(row)
        print(row, flush=True)
        pickle.dump(dict(H=H, Hk=Hk, row=row), open(f"/tmp/realrun/img/kerb_{pg}.pkl", "wb"))
    if rows:
        print("median kerb residual over sheets:", round(float(np.median([r["kerb_median_m"] for r in rows])), 3), "m; RMS",
              round(float(np.median([r["kerb_rms_m"] for r in rows])), 3), "m")


if __name__ == "__main__":
    main()
