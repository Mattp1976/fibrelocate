"""Check placements on real drawings with no ground truth.

For each located or uncertain sheet, draw the reference roads (TIGER / OS) on the
sheet image using the fitted pose, labelled with their names. If the pose is right,
red lines sit on the drawing's streets and the names match the sheet's labels.

usage: python bench/verify_real.py drawing.pdf ref_dir out_dir [page ...]
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibrelocate.pipeline import run  # noqa: E402
from fibrelocate.refmap import RefMap  # noqa: E402


def apply(H, pts):
    pts = np.asarray(pts, float)
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H).T
    return p[:, :2] / p[:, 2:3]


def main():
    path, ref, out = sys.argv[1:4]
    pages = [int(p) for p in sys.argv[4:]]
    os.makedirs(out, exist_ok=True)
    R = RefMap(ref)
    summary = []
    for page in pages:
        try:
            res, ir = run(path, R, page=page - 1)
        except Exception as ex:
            summary.append(dict(page=page, status="error", error=f"{type(ex).__name__}: {ex}"))
            continue
        st = res.get("status")
        row = dict(page=page, status=st, labels=res.get("labels_matched"), inliers=res.get("inlier_frac"),
                   resid=res.get("median_residual_m"), elements=len(res.get("elements", [])),
                   routes=len(res.get("routes", [])), spans=len(res.get("spans", [])))
        import re as _re
        g = [_re.search(r"sit (\d+) m", l) for l in res.get("log", []) if l.startswith("lat/long check")]
        if g and g[0]:
            row["latlong_err_m"] = int(g[0].group(1))
        if res.get("callout_checks"):
            row["dist_checks"] = f"{sum(c['ok'] for c in res['callout_checks'])}/{len(res['callout_checks'])}"
        if res.get("callouts_read"):
            row["tables"] = f"{res.get('callouts_linked', 0)}/{res['callouts_read']}"
        row["scale"] = res.get("implied_scale")
        if res.get("H_w_to_world") is None or ir.preview is None:
            summary.append(row)
            continue
        H = np.array(res["H_w_to_world"]) @ ir.A_prev2w          # preview px -> world
        Hi = np.linalg.inv(H)
        img = cv2.cvtColor(ir.preview, cv2.COLOR_RGB2BGR).copy()
        h, w = img.shape[:2]
        corners = apply(H, [[0, 0], [w, 0], [w, h], [0, h]])
        x0, y0 = corners.min(0)
        x1, y1 = corners.max(0)
        roads = R.roads_in((x0, y0, x1, y1), margin=0)
        for geom, name in zip(roads.geometry.values, roads["name"].values):
            for g in getattr(geom, "geoms", [geom]):
                px = apply(Hi, np.asarray(g.coords)[:, :2])
                cv2.polylines(img, [px.round().astype(np.int32)], False, (0, 0, 230), 2, cv2.LINE_AA)
                if name and g.length > 60:
                    mid = apply(Hi, [list(g.interpolate(0.5, normalized=True).coords)[0]])[0]
                    if 0 <= mid[0] < w and 0 <= mid[1] < h:
                        cv2.putText(img, str(name).split("|")[0][:28], tuple(int(v) for v in mid),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)
        Ai = np.linalg.inv(ir.A_prev2w)
        for r in ir.routes:                                        # what was detected, in green / blue
            px = apply(Ai, np.asarray(r["coords"]))
            cv2.polylines(img, [px.round().astype(np.int32)], False, (0, 160, 0) if r["type"] == "UG" else (200, 120, 0), 3)
        for sy in ir.symbols:
            u, v = apply(Ai, [[sy["x"], sy["y"]]])[0]
            cv2.circle(img, (int(u), int(v)), 14, (255, 0, 255), 2)
            cv2.putText(img, sy["type"] + (" (ex)" if sy.get("status") == "existing" else ""), (int(u) + 14, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        c = apply(H, [[w / 2, h / 2]])[0]
        lon, lat = R.to_wgs84.transform(c[0], c[1])
        row.update(lat=round(lat, 5), lon=round(lon, 5))
        cv2.imwrite(os.path.join(out, f"p{page}_check.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        summary.append(row)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
