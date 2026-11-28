"""Does the kerb fit work in Denver? Two drawing styles in Green Valley Ranch against the City and County of
Denver's edge-of-pavement lines (a layer the city marks "NOT FOR ENGINEERING PURPOSES") and its 2018 0.30 m imagery.

  denver_hyper.pdf   page 11       site plan C1, kerbs drawn as lines broken by "EOP"/"EOC" labels
  denver_verizon.pdf pages 8, 10   aerial-photo sheets, kerbs drawn dash-dot with "BOC" labels
                                   (pages 9, 11, 12 are not placed by the street map, so there is nothing to refine)

For each sheet:
  as-is : kerbfit.fit(P, H, Q, scale=stated) with the default linework extraction, as the pipeline would call it
  wide  : kerbfit.fit_wide with broken lines joined (join_px), the pose's own scale and the stated scale both tried,
          every shift within 45 m
and for the wide fit: distance from the feature a printed latitude/longitude belongs to (located by eye on the
render) to that coordinate, before and after; and bench/kerb_ortho.py's measurement of the drawn kerbs and of the
city's kerb lines against the imagery. With 0.30 m pixels and 2018 photography that measurement cannot resolve
much below about 0.3 m, and where it reports a rival ('?') it should not be quoted at all.

usage: python bench/kerb_city_denver.py [--no-imagery]
Cached in /tmp/kerbcity (street-map poses via bench/kerb_cache.py with KERBWORK=/tmp/kerbcity).
"""
import json
import os
import pickle
import sys

import numpy as np

os.environ.setdefault("KERBWORK", os.environ.get("KERBCITY", "/tmp/kerbcity"))
from kerb_city_common import WORK, apply, cached_imagery, cached_kerbs, imagery_overlay, rescaled, scale_of, sheet_overlay  # noqa: E402
from fibrelocate import kerbfit  # noqa: E402

EPSG = 26913
REF = "data/ref_us_co"
OUT = f"{WORK}/den"
JOIN = 20
SHEETS = [("/tmp/realdl/denver_hyper.pdf", 11), ("/tmp/realdl/denver_verizon.pdf", 8), ("/tmp/realdl/denver_verizon.pdf", 10)]
# The feature each printed latitude/longitude describes, as a pixel on the 200 dpi render (read by eye, +-10 px):
# the proposed OLT cabinet on the site plan ("APPROX. LAT/LONG"), the existing handhole at 16+84 on Verizon page 10.
FEATURE = {("denver_hyper", 11): (1124, 726), ("denver_verizon", 10): (1433, 882)}
# Scale check from dimensions written on the sheets (measured by hand on the render): site plan "20'" = 80 px and
# "70'" = 277 px; Verizon page 10 "63'" = 250 px. All give 0.076-0.077 m per pixel = the stated 1 inch = 50 ft
# (1:600). The street-map poses of these two sheets are at 1:300, i.e. half the true size.


def feature_error(H, key, anchors):
    if key not in FEATURE or not anchors:
        return None
    d = apply(H, [[FEATURE[key][0], -FEATURE[key][1]]])[0] - anchors[0][1]
    return round(float(np.hypot(*d)), 1)


def brief(st):
    keys = ("accepted", "reasons", "moved_total_m", "moved_m", "rot_deg", "scale_reset", "median_m", "kerb_covered",
            "on_kerb", "drawn_points", "split_half_m", "split_half_raw_m", "fixed_directions", "runner_up", "rival")
    d = {k: st.get(k) for k in keys}
    w = st.get("wide") or {}
    d.update(wide_factor=w.get("factor"), wide_runner_up=w.get("runner_up"), wide_rival=w.get("rival"),
             wide_candidates=w.get("candidates"), halves=st.get("halves"))
    return d


def one(path, pg, R, imagery=True):
    from kerb_cache import load, stem
    from fibrelocate import locate, readers
    key = (stem(path), pg)
    f = f"{OUT}/res_{key[0]}_{pg}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    d = load(path, pg, REF)
    ir, H = d["ir"], d["H"]
    row = dict(sheet=f"{key[0]} p{pg}", street_map_status=d["res"].get("status"))
    if H is None:
        row["error"] = "not placed by the street map"
        return row
    img = ir.image_vec if ir.image_vec is not None else ir.image
    stated = ir.unit_m * ir.scale_hint
    row.update(pose_scale=round(scale_of(H) / ir.unit_m), stated_scale=ir.scale_hint)
    H6 = rescaled(H, np.asarray(ir.frame_w, float), stated / scale_of(H))
    F = apply(H6, ir.frame_w)
    b = (F[:, 0].min() - 60, F[:, 1].min() - 60, F[:, 0].max() + 60, F[:, 1].max() + 60)
    Q = cached_kerbs(f"den/kerb_{key[0]}_{pg}", b, EPSG, "CO-denver")
    row["kerb_points"] = int(len(Q))
    ref = kerbfit._Ref(Q)
    ir.geo_points = readers.geo_points(ir.map_texts)
    anchors = locate.geo_anchors(R, ir)
    row["label_to_coordinate_before_m"] = locate.geo_error(H, anchors)
    row["feature_to_coordinate_before_m"] = feature_error(H, key, anchors)
    # as the pipeline would call it today
    P0 = kerbfit.kerb_points_from_render(img, ir.frame_w)
    H0, st0 = kerbfit.fit(P0, H, Q, scale=stated, ref=ref)
    row["as_is"] = brief(st0)
    row["as_is"]["feature_to_coordinate_after_m"] = feature_error(H0, key, anchors)
    # wide: joined linework, both scales, 45 m
    P = kerbfit.kerb_points_from_render(img, ir.frame_w, join_px=JOIN)
    cur = scale_of(H)
    factors = sorted({1.0, round(stated / cur, 6)})
    Hw, stw = kerbfit.fit_wide(P, H, Q, factors=factors, reach=45.0, ref=ref)
    row["wide"] = brief(stw)
    row["wide"]["scale"] = round(scale_of(Hw) / ir.unit_m)
    row["wide"]["label_to_coordinate_after_m"] = locate.geo_error(Hw, anchors)
    row["wide"]["feature_to_coordinate_after_m"] = feature_error(Hw, key, anchors)
    sheet_overlay(f"{OUT}/sheet_{key[0]}_{pg}_start.jpg", img, H, Q)
    sheet_overlay(f"{OUT}/sheet_{key[0]}_{pg}_wide.jpg", img, Hw, Q, P=P)
    row["pictures"] = [f"{OUT}/sheet_{key[0]}_{pg}_start.jpg", f"{OUT}/sheet_{key[0]}_{pg}_wide.jpg"]
    if imagery and stw.get("median_m") is not None:
        try:
            import kerb_ortho
            Fk = apply(Hw, ir.frame_w)
            ob = tuple(np.round([Fk[:, 0].min() - 12, Fk[:, 1].min() - 12, Fk[:, 0].max() + 12, Fk[:, 1].max() + 12]))
            im, x0, y1, res = cached_imagery(f"den/ortho_{key[0]}_{pg}", ob, EPSG, 0.15, "CO-denver")
            ins = (ref.Q[:, 0] > Fk[:, 0].min()) & (ref.Q[:, 0] < Fk[:, 0].max()) & \
                  (ref.Q[:, 1] > Fk[:, 1].min()) & (ref.Q[:, 1] < Fk[:, 1].max())
            row["city_vs_imagery"] = kerb_ortho.measure(im, x0, y1, res, ref.Q[ins], ref.n[ins], boots=100)
            Pw, Xw, nw = kerbfit.on_kerb(P, Hw, Q)
            row["wide"]["drawn_vs_imagery"] = kerb_ortho.measure(im, x0, y1, res, Xw, nw, boots=100)
            imagery_overlay(f"{OUT}/image_{key[0]}_{pg}.jpg", im, x0, y1, res,
                            [(ref.Q, (0, 0, 255), 0), (apply(Hw, P), (0, 255, 255), 0)],
                            crop=(Fk[:, 0].min(), Fk[:, 1].min(), Fk[:, 0].max(), Fk[:, 1].max()))
            row["pictures"].append(f"{OUT}/image_{key[0]}_{pg}.jpg")
        except Exception as ex:
            row["imagery_error"] = f"{type(ex).__name__}: {str(ex)[:160]}"
    pickle.dump(dict(row=row, H=H, H_as_is=H0, H_wide=Hw), open(f"{OUT}/poses_{key[0]}_{pg}.pkl", "wb"))
    pickle.dump(row, open(f, "wb"))
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    from fibrelocate.refmap import RefMap
    R = RefMap(REF)
    dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    rows = []
    for path, pg in SHEETS:
        row = one(path, pg, R, imagery="--no-imagery" not in sys.argv)
        rows.append(row)
        print(json.dumps(row, default=dump), flush=True)
    json.dump(rows, open(f"{OUT}/rows.json", "w"), indent=1, default=dump)

    def g(v, n=1):
        return "    -" if v is None else f"{v:5.{n}f}"

    def im(m):
        return "    -" if not m else f"{m['shift_m']:.2f}+-{m['sd_m']:.2f}" + ("?" if m.get("second", 0) > 0.8 else "")
    print()
    print("sheet               fit    ok  scale  moved median split rival  feature-to-coordinate before -> after   drawn-vs-image  city-vs-image")
    for r in rows:
        if "wide" not in r:
            print(f"{r['sheet']:<19} {r.get('error')}")
            continue
        for tag in ("as_is", "wide"):
            h = r[tag]
            riv = h.get("wide_runner_up") if tag == "wide" else h.get("runner_up")
            print(f"{r['sheet'] if tag == 'as_is' else '':<19} {tag:<6} {'yes' if h['accepted'] else 'NO ':<3} "
                  f"{g(h.get('scale', r['stated_scale']), 0)} {g(h.get('moved_total_m', h.get('moved_m')))} {g(h.get('median_m'), 2)} "
                  f"{g(h.get('split_half_m'), 2)} {g(riv, 2)}  {g(r['feature_to_coordinate_before_m']):>20} -> "
                  f"{g(h.get('feature_to_coordinate_after_m'))}        {im(h.get('drawn_vs_imagery')):<14}  "
                  f"{im(r.get('city_vs_imagery')) if tag == 'wide' else ''}")
    print("('?' after an imagery figure: a second shift fits the picture nearly as well, so that figure is not reliable)")


if __name__ == "__main__":
    main()
