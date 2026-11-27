"""Run a range of strip-map sheets, then place the unplaced ones from their neighbours and check the result.

usage: python bench/chain_real.py drawing.pdf ref_dir out_dir first_page last_page [workers]

Check without ground truth: every sheet that placed itself from its own street names is also placed again from
its neighbour alone; the two positions should agree.
"""
import os
import pickle
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def one(args):
    path, ref, out, page = args
    pk = os.path.join(out, f"p{page}.pkl")
    if os.path.exists(pk):
        return page
    from fibrelocate.pipeline import run
    from fibrelocate.refmap import RefMap
    from fibrelocate import chain
    R = RefMap(ref)
    try:
        res, ir = run(path, R, page=page - 1)
        chain.matchlines(ir)                      # runs the map OCR if match lines are not in the text layer
        ir.image, ir.ocr_map = None, None
        st = dict(ir=ir, res=res)
    except Exception as ex:
        st = dict(ir=None, res=dict(status="error", error=str(ex)))
    pickle.dump(st, open(pk, "wb"))
    return page


def draw(R, st, fn):
    from fibrelocate.geom import apply
    H = st["H"] @ st["A_prev2w"]
    Hi = np.linalg.inv(H)
    img = cv2.cvtColor(st["preview"], cv2.COLOR_RGB2BGR).copy()
    h, w = img.shape[:2]
    c = apply(H, [[0, 0], [w, 0], [w, h], [0, h]])
    roads = R.roads_in((*c.min(0), *c.max(0)), margin=0)
    for geom, name in zip(roads.geometry.values, roads["name"].values):
        for g in getattr(geom, "geoms", [geom]):
            px = apply(Hi, np.asarray(g.coords)[:, :2])
            cv2.polylines(img, [px.round().astype(np.int32)], False, (0, 0, 230), 2, cv2.LINE_AA)
            if name and g.length > 60:
                m = apply(Hi, [list(g.interpolate(0.5, normalized=True).coords)[0]])[0]
                if 0 <= m[0] < w and 0 <= m[1] < h:
                    cv2.putText(img, str(name).split("|")[0][:28], (int(m[0]), int(m[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 0, 200), 2, cv2.LINE_AA)
    cv2.putText(img, f"sheet {st['page'] + 1}: {st.get('placed_by')}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 0, 0), 2)
    cv2.imwrite(fn, img, [cv2.IMWRITE_JPEG_QUALITY, 75])


def main():
    path, ref, out = sys.argv[1:4]
    p0, p1 = int(sys.argv[4]), int(sys.argv[5])
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 5
    os.makedirs(out, exist_ok=True)
    with Pool(workers) as pool:
        pool.map(one, [(path, ref, out, p) for p in range(p0, p1 + 1)], chunksize=1)
    from fibrelocate.refmap import RefMap
    from fibrelocate import chain
    from fibrelocate.geom import apply, decompose_similarity
    import math
    R = RefMap(ref)
    from fibrelocate.pipeline import run_sheet
    raw = [pickle.load(open(os.path.join(out, f"p{p}.pkl"), "rb")) for p in range(p0, p1 + 1)]
    raw = [r for r in raw if r["ir"] is not None]
    irs, results = [r["ir"] for r in raw], [r["res"] for r in raw]
    own = [ir.page + 1 for ir, r in zip(irs, results) if r.get("status") == "located"]
    print("sheets:", len(irs), "| placed one by one:", len(own), own)
    log = []
    states = chain.solve_set(R, irs, results, lambda ir: run_sheet(ir, R), log)
    print("\n".join(log))
    T = R.to_wgs84
    for st, ir in zip(states, irs):
        st["preview"], st["A_prev2w"] = ir.preview, ir.A_prev2w
        if st["H"] is not None and st["status"] == "located":
            c = apply(st["H"], [np.mean(ir.frame_w, 0)])[0]
            lon, lat = T.transform(c[0], c[1])
            sc, psi, _ = decompose_similarity(st["H"])
            from fibrelocate import locate as _lc
            from fibrelocate import readers as _rd
            ir.geo_points = _rd.geo_points(ir.map_texts)       # printed coordinates, used here only to measure
            ge = _lc.geo_error(st["H"], _lc.geo_anchors(R, ir))
            obs = _lc.street_observations(R, ir.map_texts)
            lcv = _lc.label_consistency(R, obs, st["H"]) if obs else None
            st["geo_err"], st["lc"] = ge, lcv
            print(f"  [names on street {lcv if lcv is None else round(lcv, 2)} of {len(obs)}; printed coords {None if ge is None else round(ge)} m]", end="")
            print(f"  sheet {ir.page + 1}: {lat:.5f}, {lon:.5f}  1:{sc / ir.unit_m:.0f}  rot {math.degrees(psi) % 360:.0f}  {st.get('placed_by')}"
                  + ("  (no street names of its own to confirm)" if st.get("chain_only") else ""))
        else:
            print(f"  sheet {ir.page + 1}: {st['status']}")
    pickle.dump([dict(page=s["page"], H=s["H"], status=s["status"], placed_by=s.get("placed_by"), geo_err=s.get("geo_err"))
                 for s in states], open(os.path.join(out, "final.pkl"), "wb"))
    placed = [s["page"] + 1 for s in states if s["status"] == "located"]
    print("placed after the set pass:", len(placed), "of", len(states))
    for s in states:
        if s["status"] == "located" and s.get("preview") is not None:
            draw(R, s, os.path.join(out, f"p{s['page'] + 1}_check.jpg"))


if __name__ == "__main__":
    main()
