"""Measure a kerb fit on real sheets (Madison, WI): how tightly a drawing can be placed against surveyed kerbs.

For each sheet: place it from the street map, fit its drawn kerb linework to the city's kerb lines
(fibrelocate.kerbfit), then measure
  - how closely the drawn kerbs follow the surveyed ones,
  - whether halves of the sheet, fitted separately from scratch, agree (a check the fit is not luck),
  - against 7.6 cm aerial imagery: how far the city's kerb lines, and the drawing's kerbs as placed, sit from the
    kerb edges visible in the picture (bench/kerb_ortho.py),
  - the drawing's right-of-way lines against the county's parcel boundaries: how far the sheet would have to move
    to satisfy those instead, and where that would leave its kerbs against the picture.

usage: python bench/kerb_real.py drawing.pdf ref_dir page [page ...] [--no-imagery] [--out DIR]
Slow steps are cached in /tmp/kerbwork (bench/kerb_cache.py); a second run takes about 40 s a page.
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from fibrelocate.geom import apply  # noqa: E402
from fibrelocate import kerbfit  # noqa: E402

KERB = "https://maps.cityofmadison.com/arcgis/rest/services/Public/OPEN_DATA_ENGR/MapServer/9/query"
PARCEL = "https://dcimapapps.countyofdane.com/arcgissrv/rest/services/Parcels/MapServer/9/query"
EPSG = 26916
IMAGERY_RES = 0.0762


def lines(url, b, epsg=EPSG, step=0.1):
    q = urllib.parse.urlencode(dict(geometry=f"{b[0]},{b[1]},{b[2]},{b[3]}", geometryType="esriGeometryEnvelope", inSR=epsg,
                                    outSR=epsg, spatialRel="esriSpatialRelIntersects", outFields="OBJECTID",
                                    returnGeometry="true", f="json"))
    d = json.load(urllib.request.urlopen(urllib.request.Request(url + "?" + q, headers={"User-Agent": "FibreLocate"}), timeout=120))
    if d.get("exceededTransferLimit"):
        print("warning: the server cut the answer short; some lines are missing", file=sys.stderr)
    pts = []
    for f in d.get("features", []):
        g = f.get("geometry") or {}
        for path in g.get("paths", []) + g.get("rings", []):
            p = np.array(path)[:, :2]
            for a, bb in zip(p[:-1], p[1:]):
                n = max(1, int(np.hypot(*(bb - a)) / step))
                pts.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (bb - a))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def colour_points(image_vec, test, cell=3):
    """Points (W) on linework of one colour; `test` takes the int RGB image and returns a mask."""
    ys, xs = np.nonzero(test(image_vec.astype(int)))
    if len(xs) < 50:
        return np.zeros((0, 2))
    key = (ys // cell).astype(np.int64) * 100000 + xs // cell
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.c_[np.bincount(inv, xs) / cnt, -np.bincount(inv, ys) / cnt]


def magenta(iv):
    return (iv[:, :, 0] > 190) & (iv[:, :, 1] < 130) & (iv[:, :, 2] > 190)


def _shift(H, d):
    return np.array([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1.0]]) @ H


def picture(path, img, x0, y1, res, layers, zoom_at=None):
    """Imagery with lines drawn on it. layers: [(world points, BGR colour, radius)]. Saves a half-size overview and,
    when zoom_at (world x, y) is given, a full-resolution 60 m crop."""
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
    cv2.imwrite(path + ".jpg", cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if zoom_at is not None:
        h = int(30 / res)
        cx = int(np.clip((zoom_at[0] - x0) / res, h, im.shape[1] - h))
        cy = int(np.clip((y1 - zoom_at[1]) / res, h, im.shape[0] - h))
        z = cv2.resize(im[cy - h:cy + h, cx - h:cx + h], None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(path + "_zoom.jpg", z, [cv2.IMWRITE_JPEG_QUALITY, 90])


def one_page(path, ref_dir, pg, out, imagery=True):
    from kerb_cache import load, cached_lines, cached_ortho
    d = load(path, pg, ref_dir)
    ir, H = d["ir"], d["H"]
    if H is None:
        return dict(page=pg, error="not placed by the street map")
    F = apply(H, ir.frame_w)
    b = (F[:, 0].min() - 25, F[:, 1].min() - 25, F[:, 0].max() + 25, F[:, 1].max() + 25)
    Q = cached_lines("kerb25", path, pg, KERB, b, lines)
    if len(Q) < 500:
        return dict(page=pg, error="no kerb data here")
    P = kerbfit.kerb_points_from_render(ir.image_vec, ir.frame_w)
    stated = ir.unit_m * ir.scale_hint if (ir.unit_m and ir.scale_hint) else None
    Hk, st = kerbfit.fit(P, H, Q, scale=stated)
    row = dict(page=pg, accepted=st["accepted"], reasons=st["reasons"], moved_m=st.get("moved_m"),
               turned_deg=st.get("rot_deg"), street_fit_scale_error=st.get("scale_reset"),
               on_kerb_pts=st.get("on_kerb"), kerb_median_m=st.get("median_m"), kerb_rms_m=st.get("rms_m"),
               kerb_covered=st.get("kerb_covered"), runner_up=st.get("runner_up"),
               split_half_m=st.get("split_half_m"), split_half_raw_m=st.get("split_half_raw_m"),
               halves=[(h["half"], h.get("fixed_m"), h.get("raw_m"), h.get("fixed_directions")) for h in st.get("halves", [])],
               north_deg=round(math.degrees(math.atan2(Hk[1, 0], Hk[0, 0])), 3))
    if st.get("median_m") is None:
        return row
    # cross-check: drawn right-of-way lines (magenta) against county parcel boundaries
    Pm, Qp, rw = colour_points(ir.image_vec, magenta), None, None
    try:
        if len(Pm) > 300:
            Qp = cached_lines("parcel25", path, pg, PARCEL, b, lines)
            if len(Qp) > 500:
                rw = kerbfit.line_shift(Pm, Hk, Qp)
                row["row_to_parcel"] = rw
    except Exception as ex:
        row["row_error"] = str(ex)[:80]
    # against imagery
    if imagery:
        try:
            import kerb_ortho
            from fibrelocate import ortho
            Fk = apply(Hk, ir.frame_w)
            ob = (Fk[:, 0].min() - 8, Fk[:, 1].min() - 8, Fk[:, 0].max() + 8, Fk[:, 1].max() + 8)
            img, x0, y1, res = cached_ortho(path, pg, ob, EPSG, IMAGERY_RES, ortho.SOURCES["WI"])
            ref = kerbfit._Ref(Q)
            inside = (ref.Q[:, 0] > Fk[:, 0].min()) & (ref.Q[:, 0] < Fk[:, 0].max()) & \
                     (ref.Q[:, 1] > Fk[:, 1].min()) & (ref.Q[:, 1] < Fk[:, 1].max())
            row["city_kerbs_vs_imagery"] = kerb_ortho.measure(img, x0, y1, res, ref.Q[inside], ref.n[inside])
            Pw, Xw, nw = kerbfit.on_kerb(P, Hk, Q)
            row["drawn_kerbs_vs_imagery"] = kerb_ortho.measure(img, x0, y1, res, Xw, nw)
            if rw:
                row["drawn_kerbs_vs_imagery_if_placed_by_parcels"] = kerb_ortho.measure(
                    img, x0, y1, res, Xw + np.array(rw["shift"]), nw, boots=50)
            # picture: red = city kerbs, yellow = the drawing's kerbs as placed, cyan = county parcels,
            # magenta = the drawing's right-of-way lines as placed
            t = np.c_[nw[:, 1], -nw[:, 0]]
            minority = np.abs(t[:, 0]) > np.abs(t[:, 1])
            if minority.mean() > 0.5:
                minority = ~minority
            zoom = np.median(Xw[minority], 0) if minority.sum() > 50 else np.median(Xw, 0)
            picture(f"{out}/kerb_p{pg}", img, x0, y1, res,
                    [(Qp, (255, 255, 0), 0), (apply(Hk, Pm) if len(Pm) else None, (255, 0, 255), 1),
                     (Xw, (0, 255, 255), 1), (ref.Q, (0, 0, 255), 0)], zoom_at=zoom)
            row["pictures"] = [f"{out}/kerb_p{pg}.jpg", f"{out}/kerb_p{pg}_zoom.jpg"]
        except Exception as ex:
            row["imagery_error"] = f"{type(ex).__name__}: {str(ex)[:120]}"
    pickle.dump(dict(H=H, Hk=Hk, row=row, stats=st), open(f"{out}/kerb_{pg}.pkl", "wb"))
    if os.path.isdir("/tmp/realrun/img"):
        pickle.dump(dict(H=H, Hk=Hk, row=row), open(f"/tmp/realrun/img/kerb_{pg}.pkl", "wb"))
    return row


def main():
    args = sys.argv[1:]
    imagery = "--no-imagery" not in args
    out = "/tmp/kerbwork/out"
    if "--out" in args:
        out = args[args.index("--out") + 1]
        args = [a for i, a in enumerate(args) if a != "--out" and (i == 0 or args[i - 1] != "--out")]
    args = [a for a in args if a != "--no-imagery"]
    path, ref = args[:2]
    os.makedirs(out, exist_ok=True)
    rows = []
    for pg in [int(p) for p in args[2:]]:
        row = one_page(path, ref, pg, out, imagery)
        rows.append(row)
        print(json.dumps(row), flush=True)
    good = [r for r in rows if r.get("kerb_median_m") is not None]
    if good:
        print()
        print("page  ok   moved  kerb-median  split-half  city-kerbs-vs-image  drawn-kerbs-vs-image   if-by-parcels  ROW->parcel")
        for r in good:
            def v(k):
                m = r.get(k)
                return f"{m['shift_m']:.2f}+-{m['sd_m']:.2f}" if m else "   -     "
            rp = r.get("row_to_parcel")
            print(f"{r['page']:>4}  {'yes' if r['accepted'] else 'NO ':<3} {r['moved_m']:>6.2f}  {r['kerb_median_m']:>10.3f}  "
                  f"{(r['split_half_m'] if r['split_half_m'] is not None else float('nan')):>10.2f}  {v('city_kerbs_vs_imagery'):>19}  "
                  f"{v('drawn_kerbs_vs_imagery'):>20}  {v('drawn_kerbs_vs_imagery_if_placed_by_parcels'):>14}  "
                  f"{(str(rp['shift_m']) if rp else '-'):>10}")
        print("(metres; +- is the bootstrap spread of the imagery measurement, not its total error)")
        json.dump(rows, open(f"{out}/kerb_rows.json", "w"), indent=1)


if __name__ == "__main__":
    main()
