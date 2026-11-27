"""FibreLocate pipeline: drawing in, georeferenced network out.

    python -m fibrelocate.pipeline drawing.pdf [--hint "Rugby"] [--out out_dir]

Outputs <name>[_p<page>].geojson (WGS84, with the region's grid coordinates in properties:
British National Grid in the UK, State Plane feet in the US) and .result.json (transform,
confidence, timings, log). Multi-page PDFs give one result per sheet. No GIS data is read
from the drawing; no model API is called.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import numpy as np
from scipy.spatial import cKDTree

from .readers import read_any, pdf_page_count
from .refmap import RefMap
from .geom import apply, fit_similarity, fit_homography, decompose_similarity
from . import locate, schematic, network
from .regions import transformer
ID_RE = re.compile(r"^[A-Z]{1,4}[- ]?\d{2,5}$")


def _attach_ids(ir, symbols, max_mm=7.0):
    if ir.kind == "dxf":
        lim = 4.5
    else:
        unit_mm = ir.unit_m * 1000.0
        lim = max_mm / unit_mm
    cands = [t for t in ir.map_texts if ID_RE.match(t.text.strip().replace(" ", ""))]
    for s in symbols:
        best, bd = None, 1e18
        for t in cands:
            d = math.hypot(t.cx - s["x"], t.cy - s["y"])
            if d < bd:
                best, bd = t, d
        s["id"] = best.text.strip() if best is not None and bd < lim else None


def sheets(path):
    """Sheet indices in a file (pages of a PDF design pack; one for anything else)."""
    if path.lower().endswith(".pdf"):
        return list(range(pdf_page_count(path)))
    return [0]


def assemble(ir, geo, result):
    """Turn a pose (W -> BNG) into elements, routes and confidence."""
    H = geo["H"]
    _attach_ids(ir, ir.symbols)
    co_pairs = []
    if getattr(ir, "callouts", None) and ir.symbols:
        from . import callouts as _co
        co_pairs, leaders = _co.link(ir.callouts, ir.symbols, ir.routes, ir.px_mm or 7.87)
        if leaders:                                  # leader lines from a table to its handhole are not cable
            ir.routes = [r for i, r in enumerate(ir.routes) if i not in leaders]
        for ti, si, how in co_pairs:
            f = ir.callouts[ti]["fields"]
            ir.symbols[si]["id"] = f["id"]
            ir.symbols[si]["callout"] = dict(f, linked_by=how)
            if f.get("status"):
                ir.symbols[si]["status"] = f["status"]
    P = np.array([[s["x"], s["y"]] for s in ir.symbols]) if ir.symbols else np.zeros((0, 2))
    Xw = apply(H, P) if len(P) else P
    conf = locate.element_confidence(ir, geo, Xw) if len(P) else []
    elems = []
    for s, xw, (c, band, med) in zip(ir.symbols, Xw, conf):
        elems.append(dict(type=s["type"], id=s.get("id"), x=float(xw[0]), y=float(xw[1]), confidence=c, band=band,
                          local_residual_m=med, detection_score=round(float(s["score"]), 3)))
        if s.get("status"):
            elems[-1]["status"] = s["status"]             # new / existing, from the legend wording
        if s.get("legend_label"):
            elems[-1]["legend_label"] = s["legend_label"]
        if s.get("callout"):
            elems[-1]["callout"] = s["callout"]
    if geo["status"] != "located":
        for e in elems:                       # pose failed its self-check: never present as reliable
            e["band"], e["confidence"] = "Unverified", min(e["confidence"], 0.05)
        result["notes"].append("Pose did not pass the self-check (street labels do not sit on their streets). "
                               "Coordinates are unverified and need human review.")
    routes = [dict(type=r["type"], coords=apply(H, r["coords"]).round(2).tolist()) for r in ir.routes]
    # written distance to the next handhole against the distance between the two as placed on the map
    checks = []
    by_order = [e for e in elems if e.get("callout")]
    for e in by_order:
        c = e["callout"]
        if c.get("next_ft") and str(c.get("next_on", "")).upper().startswith("THIS"):
            others = [o for o in by_order if o is not e]
            if not others:
                continue
            want = c["next_ft"] * 0.3048
            o = min(others, key=lambda o: abs(math.hypot(o["x"] - e["x"], o["y"] - e["y"]) - want))
            got = math.hypot(o["x"] - e["x"], o["y"] - e["y"])
            checks.append(dict(from_id=e["id"], to_id=o["id"], written_ft=c["next_ft"], straight_line_ft=round(got / 0.3048, 1),
                               ok=bool(0.6 * want <= got <= 1.08 * want)))
    if checks:
        result["callout_checks"] = checks
    if getattr(ir, "callouts", None):
        result["callouts_read"] = len(ir.callouts)
        result["callouts_linked"] = len(co_pairs)
    if result.get("region") == "us":                 # export in the State Plane zone the drawing actually sits in
        from .regions import state_plane_for
        ctr = np.median(Xw, 0) if len(Xw) else apply(H, [np.mean(ir.frame_w, 0) if ir.frame_w is not None else
                                                          ir.base_pts.mean(0)])[0]
        lon, lat = transformer(result.get("crs", "EPSG:4326"), "EPSG:4326").transform(*ctr)
        sp = state_plane_for(lon, lat)
        if sp:
            result.update(export_crs=sp[0], export_name=sp[1], export_units=sp[2],
                          coord_cols=["easting_ft", "northing_ft"])
    try:
        spans, boq, net = network.build(ir, H, elems, result.get("region", "gb"))
    except Exception as ex:                        # never lose the located kit over the network step
        spans, boq, net = [], None, dict(error=f"{type(ex).__name__}: {ex}")
    result.update(spans=spans, boq=boq, network=net)
    Hd = H @ np.linalg.inv(ir.A_w2dcs)
    s_, psi, _ = decompose_similarity(geo.get("H_sim", H))
    result.update(status=geo["status"], elements=elems, routes=routes, H_dcs_to_world=(Hd / Hd[2, 2]).tolist(),
                  H_w_to_world=(H / H[2, 2]).tolist(), dcs=ir.dcs, model=geo["model"],
                  inlier_frac=round(geo["inlier_frac"], 3), median_residual_m=round(geo["median_resid"], 2),
                  labels_agreeing=geo.get("labels_agreeing"), labels_matched=geo.get("labels_matched"),
                  rotation_deg=round(math.degrees(psi) % 360, 1), label_consistency=round(geo.get("label_consistency", 0), 3),
                  metres_per_unit=s_, implied_scale=(round(s_ / ir.unit_m) if ir.unit_m else None))
    return result


def result_from_pose(R, ir, H, model, notes=None, hints=None, cap_band=None, log=None):
    """A full result (kit, routes, spans, confidence) for a sheet whose pose came from outside its own locate
    step: placed from the adjoining sheet, or moved onto coordinates printed on it. The fit to the roads and the
    street-name check are measured for the pose as given; nothing is refitted.
    cap_band: 'Low' caps every item's confidence band (a sheet with no street names of its own to confirm it)."""
    H = np.asarray(H, float)
    best = dict(inl=0.0, med=99.0, d=np.full(len(ir.base_pts), np.inf))
    if len(ir.base_pts) >= 50:
        bounds = locate.frame_bounds(H, ir.frame_w, ir.base_pts)
        X = apply(H, ir.base_pts)
        for mode in ("casing", "centre"):
            Q = locate.reference_points(R, bounds, mode)
            if len(Q) < 50:
                continue
            d, _ = cKDTree(Q).query(X, distance_upper_bound=6.0)
            fin = np.isfinite(d)
            inl = float((d < 3.0).mean())
            if inl > best["inl"]:
                best = dict(inl=inl, med=float(np.median(d[fin])) if fin.any() else 99.0, d=d)
    obs = locate.street_observations(R, ir.map_texts)
    lc = locate.label_consistency(R, obs, H) if obs else 0.0
    geo = dict(status="located", H=H, model=model, inlier_frac=best["inl"], median_resid=best["med"], resid=best["d"],
               labels_agreeing=int(round(lc * len(obs))), labels_matched=len(obs), label_consistency=lc)
    result = dict(reader=ir.kind, page=ir.page, n_pages=ir.n_pages, notes=list(notes if notes is not None else ir.notes),
                  hints=list(hints or []), drawing_type="map-based", **region_info(R))
    assemble(ir, geo, result)
    if cap_band:
        order = ["High", "Medium", "Low"]
        for e in result["elements"]:
            if e["band"] in order and order.index(e["band"]) < order.index(cap_band):
                e["band"] = cap_band
                e["confidence"] = min(e["confidence"], 0.29 if cap_band == "Low" else 0.54)
    result["log"] = list(log or [])
    result["legend_learned"] = [dict(label=e.label, kind=e.kind, type=e.type, dashed=e.dashed) for e in ir.legend]
    return result


def shift_result(result, v):
    """Move a located result bodily by v = (dx, dy) in the reference grid: kit, routes, spans and the transforms.
    Used when a sheet is slid along its road onto coordinates printed on it; the fit figures stay as measured."""
    dx, dy = float(v[0]), float(v[1])
    for e in result.get("elements", []):
        e["x"], e["y"] = e["x"] + dx, e["y"] + dy
    for key in ("routes", "spans"):
        for r in result.get(key) or []:
            r["coords"] = (np.asarray(r["coords"], float) + [dx, dy]).round(2).tolist()
    T = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])
    for key in ("H_w_to_world", "H_dcs_to_world"):
        if result.get(key) is not None:
            H = T @ np.asarray(result[key], float)
            result[key] = (H / H[2, 2]).tolist()
    return result


def demote(result, note):
    """Mark a result as not trusted (set aside by the whole-set check): status and every item become unverified."""
    result["status"] = "uncertain"
    for e in result.get("elements", []):
        e["band"], e["confidence"] = "Unverified", min(e.get("confidence", 0.05), 0.05)
    if note and note not in result.setdefault("notes", []):
        result["notes"].append(note)
    return result


def region_info(R):
    """What a result needs to know about its reference map to be exported correctly."""
    p = R.prof
    return dict(region=R.region, area=p.get("label"), crs=R.crs, export_crs=R.export_crs,
                export_units=p["export_units"], export_name=p["export_name"], coord_cols=list(p["coord_cols"]),
                attribution=p["attribution"])


def run_sheet(ir, R, hints=None, progress=None):
    progress = progress or (lambda *a: None)
    t0 = time.time()
    log = []
    result = dict(reader=ir.kind, page=ir.page, n_pages=ir.n_pages, notes=list(ir.notes), hints=list(hints or []),
                  **region_info(R))
    if ir.is_schematic:
        progress("Placing schematic nodes from their labels")
        res = schematic.place(R, ir, log, hints)
        result.update(status=res["status"], model="inferred-from-labels", drawing_type="schematic",
                      elements=res.get("elements", []), routes=[], H_dcs_to_world=None, H_w_to_world=None)
        if res["status"] != "located":
            result["reason"] = res.get("reason")
    elif getattr(ir, "non_plan", ""):
        result.update(status="failed", drawing_type="not a plan", elements=[], routes=[], H_dcs_to_world=None,
                      H_w_to_world=None, reason=f'This sheet is titled "{ir.non_plan}": notes or details, not a plan to place.')
        result["notes"].append(result["reason"])
    else:
        geo = locate.georeference(R, ir, log, hints=hints, progress=progress)
        result["drawing_type"] = "map-based"
        if geo["status"] == "failed":
            result.update(status="failed", elements=[], routes=[], H_dcs_to_world=None, H_w_to_world=None,
                          reason=geo.get("reason"))
        else:
            progress("Scoring confidence")
            assemble(ir, geo, result)
    if R.region == "us":
        hint = mentioned_state(ir.title_lines + [h for h in (hints or [])])
        here = R.meta.get("state")
        if hint and here and hint != here and result.get("status") != "located":
            from .regions import US_STATES
            result["state_hint"] = hint
            result["notes"].append(f"The title block points to {US_STATES[hint][1]}, but this drawing was matched against "
                                   f"{US_STATES[here][1]}. Re-run it with {US_STATES[hint][1]} selected.")
    result["log"] = log
    result["timings_s"] = dict(locate=round(time.time() - t0, 2), **{k: round(v, 2) for k, v in ir.timings.items()})
    result["legend_learned"] = [dict(label=e.label, kind=e.kind, type=e.type, dashed=e.dashed) for e in ir.legend]
    return result


def mentioned_state(lines):
    """A US state named in the title block: 'Dover, DE 19901', 'STATE OF COLORADO', 'Denver, Colorado'."""
    from .regions import US_STATES
    names = {v[1].upper(): k for k, v in US_STATES.items()}
    votes = {}
    for ln in lines:
        u = " " + re.sub(r"[^A-Z0-9 ]", " ", str(ln).upper()) + " "
        for m in re.finditer(r"\b([A-Z]{2})\s+(\d{5})\b", u):
            if m.group(1) in US_STATES:
                votes[m.group(1)] = votes.get(m.group(1), 0) + 2
        for nm, code in names.items():
            if f" {nm} " in u:
                votes[code] = votes.get(code, 0) + 1
    return max(votes, key=votes.get) if votes else None


def solve_manual(R, ir, pairs, log=None):
    """Pose from user control points (>= 2): preview pixel <-> map lat/lng, then refined on the linework.
    pairs: [{"px": [u, v], "lat": .., "lng": ..}, ...]"""
    log = log if log is not None else []
    Pw = apply(ir.A_prev2w, [p["px"] for p in pairs])
    bx, by = R.from_wgs84.transform([p["lng"] for p in pairs], [p["lat"] for p in pairs])
    Q = np.c_[bx, by]
    H0 = fit_similarity(Pw, Q)
    cp_res0 = float(np.hypot(*(apply(H0, Pw) - Q).T).max()) if len(pairs) > 2 else 0.0
    best = dict(H=H0, inl=0.0, med=99.0, d=np.full(len(ir.base_pts), np.inf), model="manual")
    if len(ir.base_pts) >= 50:
        bounds = locate.frame_bounds(H0, ir.frame_w, ir.base_pts)
        for mode in ("casing", "centre"):
            Qr = locate.reference_points(R, bounds, mode)
            if len(Qr) < 50:
                continue
            tree = cKDTree(Qr)
            H, inl, med, d = locate.icp(ir.base_pts, H0, Qr, tree, schedule=(10, 8, 6, 5, 4, 3, 2.5))
            cp_res = float(np.hypot(*(apply(H, Pw) - Q).T).max())
            if inl > best["inl"] and cp_res < max(15.0, 2 * cp_res0):
                best = dict(H=H, inl=inl, med=med, d=d, model=f"manual + fit to roads ({mode})")
    log.append(f"manual pose from {len(pairs)} control points; fit to roads inliers@3m={best['inl']:.2f}")
    return dict(status="located", H=best["H"], model=best["model"], inlier_frac=best["inl"], median_resid=best["med"],
                labels_agreeing=max(2, len(pairs)), labels_matched=0, resid=best["d"], label_consistency=0.0, log=log)


def run(path, R: RefMap, out_dir=None, hints=None, progress=None, page=0):
    """Single sheet (first page by default). Kept for the benchmark and CLI."""
    progress = progress or (lambda *a: None)
    t_start = time.time()
    progress("Reading the sheet")
    ir = read_any(path, page_no=page)
    result = run_sheet(ir, R, hints, progress)
    result["input"] = os.path.basename(path)
    result["timings_s"]["read"] = round(sum(ir.timings.values()), 2)
    result["timings_s"]["total"] = round(time.time() - t_start, 2)
    if out_dir:
        write_outputs(result, out_dir, os.path.splitext(os.path.basename(path))[0] + (f"_p{page + 1}" if ir.n_pages > 1 else ""))
    return result, ir


def write_outputs(result, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".result.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)
    with open(os.path.join(out_dir, stem + ".geojson"), "w") as f:
        json.dump(to_geojson(result), f, default=float)


def to_geojson(result):
    crs = result.get("crs", "EPSG:27700")
    xcrs = result.get("export_crs", crs)
    cols = result.get("coord_cols") or ["easting", "northing"]
    to_ll = transformer(crs, "EPSG:4326")
    to_x = transformer(crs, xcrs)
    feats = []
    for i, e in enumerate(result.get("elements", [])):
        lon, lat = to_ll.transform(e["x"], e["y"])
        ex, ey = to_x.transform(e["x"], e["y"])
        props = {k: v for k, v in e.items() if k not in ("x", "y")}
        props.update({cols[0]: round(ex, 2), cols[1]: round(ey, 2), "fid": i})
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[round(lon, 7), round(lat, 7)]), properties=props))
    us = result.get("region") == "us"
    if result.get("spans"):                       # connected spans with their quantities
        for sp in result["spans"]:
            c = np.asarray(sp["coords"])
            lon, lat = to_ll.transform(c[:, 0], c[:, 1])
            props = {k: v for k, v in sp.items() if k not in ("coords", "a", "b")}
            props["length_ft"] = round(sp["length_m"] / 0.3048, 1) if us else None
            props["fid"] = len(feats)
            feats.append(dict(type="Feature", geometry=dict(type="LineString", coordinates=np.c_[lon, lat].round(7).tolist()),
                              properties=props))
    else:
        for j, r in enumerate(result.get("routes", [])):
            c = np.asarray(r["coords"])
            lon, lat = to_ll.transform(c[:, 0], c[:, 1])
            feats.append(dict(type="Feature", geometry=dict(type="LineString", coordinates=np.c_[lon, lat].round(7).tolist()),
                              properties=dict(type=r["type"], fid=len(feats))))
    return dict(type="FeatureCollection", features=feats,
                properties=dict(source=result.get("input"), page=result.get("page"), status=result["status"],
                                placement=(result.get("placement") or {}).get("text"),
                                placement_low_confidence=bool((result.get("placement") or {}).get("low_conf")),
                                region=result.get("region", "gb"), crs=crs, export_crs=xcrs,
                                export_units=result.get("export_units", "m"), export_name=result.get("export_name"),
                                coord_cols=cols, attribution="Reference map: " + result.get(
                                    "attribution", "contains OS data (c) Crown copyright and database right 2026")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drawings", nargs="+")
    ap.add_argument("--ref", default=os.path.join(os.path.dirname(__file__), "..", "data", "ref_gb"))
    ap.add_argument("--out", default="out")
    ap.add_argument("--hint", action="append", help="town, village, postcode or ZIP code to help locate the drawing")
    a = ap.parse_args()
    t = time.time()
    R = RefMap(a.ref, log=print)
    print(f"reference map loaded in {time.time() - t:.1f}s")
    for p in a.drawings:
        for pg in sheets(p):
            res, _ = run(p, R, a.out, hints=a.hint, page=pg)
            print(f"{os.path.basename(p)} sheet {pg + 1}: {res['status']} | elements={len(res['elements'])} | {res['timings_s']['total']}s")


if __name__ == "__main__":
    main()
