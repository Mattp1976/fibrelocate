"""Does the kerb fit fix strip-map sheets? Charlotte, NC: mcnc.pdf pages 22-45 along Providence Road.

Starts from the poses of the whole-set pass (/tmp/realrun/chain1/final.pkl, made by bench/chain_real.py), fits each
sheet's drawn kerb lines to Mecklenburg County's edge-of-pavement outlines, and measures before and after against
  (a) the GPS coordinates printed beside a handhole on six sheets (locate.geo_error: distance from where the pose
      puts the coordinate LABEL to the coordinate; the label sits roughly 10 m from its handhole), and
  (b) 15 cm NC OneMap imagery (bench/kerb_ortho.py): where the drawing's on-kerb lines sit against the kerb edges
      in the picture. This checks position ACROSS the kerbs that matched; along a straight road it says nothing.

Three fits per sheet (kerbfit.fit_wide, every shift within 60 m tried):
  held : scale of the set-pass pose kept (about 1:570-1:600)
  bar  : scale taken from the scale bar printed on every sheet: 150 ft measures 478 px at 200 dpi = 1:753.
         (The title block says 1"=100' and NTS, the map says 1"=50'; the sheets are reduced prints, so only the
         bar can be trusted. It was measured here by hand; nothing in FibreLocate reads scale bars yet.)
  free : scale searched from 1:560 to 1:820 by the kerb fit itself

The handhole each GPS callout belongs to was located by eye on the render (HANDHOLE below, +-10 px, about 1 m), so
the check can also be made at the handhole itself, and split into along-the-sheet and across.

usage: python bench/kerb_city_charlotte.py [page ...] [--no-imagery]
Results are cached per page in /tmp/kerbcity/clt/res_<page>.pkl; delete one to redo it.
"""
import json
import os
import pickle
import sys
import time

import numpy as np

from kerb_city_common import WORK, apply, cached_imagery, cached_kerbs, imagery_overlay, render, scale_of, sheet_overlay
from fibrelocate import kerbfit

PDF = "/tmp/realdl/mcnc.pdf"
CHAIN = "/tmp/realrun/chain1"
EPSG = 26917
OUT = f"{WORK}/clt"
JOIN = 20
BAR_SCALE = 150 * 0.3048 / 478 / 0.000127          # 1:753, from the printed scale bar
# page: (handhole pixel on the 200 dpi render, read by eye), for the six sheets with a GPS callout
HANDHOLE = {26: (1901, 934), 31: (953, 879), 32: (621, 973), 35: (972, 948), 44: (2500, 960), 45: (858, 1086)}


def handhole_error(H, pg, anchors):
    """(distance, along-sheet part, across-sheet part) in metres from where the pose puts the handhole to its
    printed GPS coordinate; None when the sheet has none. Along-sheet = along the sheet's long axis, which on these
    strip sheets is within about 20 degrees of the road."""
    if pg not in HANDHOLE or not anchors:
        return None
    w = anchors[0][1]
    d = apply(H, [[HANDHOLE[pg][0], -HANDHOLE[pg][1]]])[0] - w
    ax = H[:2, 0] / np.hypot(*H[:2, 0])
    return [round(float(np.hypot(*d)), 1), round(float(d @ ax), 1), round(float(d @ np.array([-ax[1], ax[0]])), 1)]


def brief(st):
    keys = ("accepted", "reasons", "moved_total_m", "moved_m", "rot_deg", "median_m", "kerb_covered", "on_kerb",
            "split_half_m", "split_half_raw_m", "fixed_directions", "runner_up", "halves_fixing_both_directions")
    d = {k: st.get(k) for k in keys}
    w = st.get("wide") or {}
    d.update(wide_factor=w.get("factor"), wide_runner_up=w.get("runner_up"), wide_rival=w.get("rival"),
             wide_candidates=w.get("candidates"))
    return d


def one(pg, R, fin, imagery=True):
    f = f"{OUT}/res_{pg}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    from fibrelocate import locate, readers
    s = fin.get(pg)
    if s is None or s["H"] is None:
        row = dict(page=pg, error="not placed by the set pass")
        pickle.dump(row, open(f, "wb"))
        return row
    ir = pickle.load(open(f"{CHAIN}/p{pg}.pkl", "rb"))["ir"]
    H = np.asarray(s["H"], float)
    img = render(PDF, pg)
    F = apply(H, ir.frame_w)
    b = (F[:, 0].min() - 120, F[:, 1].min() - 120, F[:, 0].max() + 120, F[:, 1].max() + 120)
    Q = cached_kerbs(f"clt/kerb_{pg}", b, EPSG, "NC-mecklenburg")
    P = kerbfit.kerb_points_from_render(img, ir.frame_w, join_px=JOIN)
    row = dict(page=pg, placed_by=s.get("placed_by"), kerb_points=int(len(Q)), drawn_points=int(len(P)),
               start_scale=round(scale_of(H) / ir.unit_m, 1))
    if len(Q) < 500 or len(P) < 200:
        row["error"] = "no kerb data or no linework"
        pickle.dump(row, open(f, "wb"))
        return row
    ref = kerbfit._Ref(Q)
    ir.geo_points = readers.geo_points(ir.map_texts)
    anchors = locate.geo_anchors(R, ir)
    row["gps_points"] = len(anchors)
    row["gps_before_m"] = locate.geo_error(H, anchors)
    row["handhole_before"] = handhole_error(H, pg, anchors)
    t = time.time()
    cur = scale_of(H) / ir.unit_m
    poses = dict(start=H)
    for tag, factors in (("held", (1.0,)), ("bar", (BAR_SCALE / cur,)),
                         ("free", [x / cur for x in np.arange(560, 821, 10)])):
        Hx, st = kerbfit.fit_wide(P, H, Q, factors=factors, reach=60.0, ref=ref)
        row[tag] = brief(st)
        row[tag]["gps_after_m"] = locate.geo_error(Hx, anchors)
        row[tag]["handhole_after"] = handhole_error(Hx, pg, anchors)
        row[tag]["scale"] = round(scale_of(Hx) / ir.unit_m, 1)
        poses[tag] = Hx
        sheet_overlay(f"{OUT}/sheet_{pg}_{tag}.jpg", img, Hx, Q, P=P)
    row["seconds"] = round(time.time() - t)
    sheet_overlay(f"{OUT}/sheet_{pg}_start.jpg", img, H, Q)
    row["pictures"] = [f"{OUT}/sheet_{pg}_{k}.jpg" for k in ("start", "held", "bar", "free")]
    if imagery:
        try:
            import kerb_ortho
            ob = tuple(np.round([F[:, 0].min() - 75, F[:, 1].min() - 75, F[:, 0].max() + 75, F[:, 1].max() + 75]))
            im, x0, y1, res = cached_imagery(f"clt/ortho_{pg}", ob, EPSG, 0.15, "NC")
            ins = (ref.Q[:, 0] > F[:, 0].min()) & (ref.Q[:, 0] < F[:, 0].max()) & \
                  (ref.Q[:, 1] > F[:, 1].min()) & (ref.Q[:, 1] < F[:, 1].max())
            row["city_vs_imagery"] = kerb_ortho.measure(im, x0, y1, res, ref.Q[ins], ref.n[ins], boots=100)
            for tag in ("held", "bar", "free"):
                if row[tag].get("median_m") is None:
                    continue
                Pw, Xw, nw = kerbfit.on_kerb(P, poses[tag], Q)
                row[tag]["drawn_vs_imagery"] = kerb_ortho.measure(im, x0, y1, res, Xw, nw, boots=100)
            Fb = apply(poses["bar"], ir.frame_w)
            imagery_overlay(f"{OUT}/image_{pg}_bar.jpg", im, x0, y1, res,
                            [(ref.Q, (0, 0, 255), 0), (apply(poses["bar"], P), (0, 255, 255), 1)],
                            crop=(Fb[:, 0].min(), Fb[:, 1].min(), Fb[:, 0].max(), Fb[:, 1].max()))
            row["pictures"].append(f"{OUT}/image_{pg}_bar.jpg")
        except Exception as ex:
            row["imagery_error"] = f"{type(ex).__name__}: {str(ex)[:160]}"
    pickle.dump(dict(row=row, poses=poses), open(f"{OUT}/poses_{pg}.pkl", "wb"))
    pickle.dump(row, open(f, "wb"))
    return row


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pages = [int(a) for a in args] or list(range(22, 46))
    os.makedirs(OUT, exist_ok=True)
    from fibrelocate.refmap import RefMap
    R = RefMap("data/ref_us_nc")
    fin = {s["page"] + 1: s for s in pickle.load(open(f"{CHAIN}/final.pkl", "rb"))}
    rows = []
    for pg in pages:
        row = one(pg, R, fin, imagery="--no-imagery" not in sys.argv)
        rows.append(row)
        print(json.dumps(row, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), flush=True)
    json.dump(rows, open(f"{OUT}/rows.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print()
    print("GPS = distance from the pose's position for the handhole to its printed coordinate, metres (along-sheet part in brackets)")
    print("page  start-GPS      | fit   ok  scale  moved median split rival  GPS-after       drawn-kerbs-vs-image")

    def g(v, n=1):
        return "    -" if v is None else f"{v:5.{n}f}"

    def hh(v):
        return "      -      " if not v else f"{v[0]:5.1f} ({v[1]:+6.1f})"

    def im(m):
        return "    -" if not m else f"{m['shift_m']:.2f}+-{m['sd_m']:.2f}" + ("?" if m.get("second", 0) > 0.8 else "")
    for r in rows:
        if "held" not in r:
            print(f"{r['page']:>4}  {r.get('error')}")
            continue
        for tag in ("held", "bar", "free"):
            h = r[tag]
            print(f"{r['page'] if tag == 'held' else '':>4}  {hh(r['handhole_before']) if tag == 'held' else '':<14} | {tag:<5} "
                  f"{'yes' if h['accepted'] else 'NO ':<3} {g(h.get('scale'), 0)} {g(h['moved_total_m'])} {g(h['median_m'], 2)} "
                  f"{g(h['split_half_m'], 2)} {g(h['wide_runner_up'], 2)}  {hh(h['handhole_after'])}  {im(h.get('drawn_vs_imagery'))}")
    print("('?' after an imagery figure: a second shift fits the picture nearly as well, so that figure is not reliable)")


if __name__ == "__main__":
    main()
