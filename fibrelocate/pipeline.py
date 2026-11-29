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
    if getattr(ir, "callouts", None) and ir.routes:
        from . import callouts as _co
        extra = _co.recover(ir.callouts, ir.symbols, ir.routes, ir.px_mm or 7.87)
        if extra:
            ir.symbols = list(ir.symbols) + extra
            result["notes"].append(f"{len(extra)} handhole(s) placed from the end of a callout's leader line, "
                                   "where the symbol itself was not recognised.")
        from .chain import station_marks as _marks
        extra = _co.by_station(ir.callouts, ir.symbols, ir.routes, _marks(ir.map_texts), ir.px_mm or 7.87)
        if extra:
            ir.symbols = list(ir.symbols) + extra
            result["notes"].append(f"{len(extra)} handhole(s) placed from the station written in their table, where "
                                   "the symbol itself was not recognised. On the sheet these sit within about 1 m "
                                   "of where the symbol is drawn, 7 m at worst.")
    if getattr(ir, "callouts", None) and ir.symbols:
        from . import callouts as _co
        from .chain import station_marks as _marks
        co_pairs, leaders = _co.link(ir.callouts, ir.symbols, ir.routes, ir.px_mm or 7.87, marks=_marks(ir.map_texts))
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
                  coords_only=bool(geo.get("coords_only")), names_only=bool(geo.get("names_only")),
                  metres_per_unit=s_, implied_scale=(round(s_ / ir.unit_m) if ir.unit_m else None))
    return result


def result_from_pose(R, ir, H, model, notes=None, hints=None, cap_band=None, log=None, place_at=None):
    """A full result (kit, routes, spans, confidence) for a sheet whose pose came from outside its own locate
    step: placed from the adjoining sheet, or moved onto coordinates printed on it. The fit to the roads and the
    street-name check are measured for the pose as given; nothing is refitted.
    cap_band: 'Low' caps every item's confidence band (a sheet with no street names of its own to confirm it).
    place_at: build the kit, routes and spans at this pose instead (a kerb fit of H); the fit to the roads and the
    street-name check are still the ones measured at H."""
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
    if place_at is not None:
        geo["H"] = np.asarray(place_at, float)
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


# ---------------------------------------------------------------------------
# fine placement against surveyed kerb lines (where a city publishes them)
# ---------------------------------------------------------------------------
KERB_MARGIN_M = 25.0            # kerbs are fetched for the sheet's footprint plus this much; the fit searches 15 m
KERB_MODEL_SUFFIX = ", then fitted to surveyed kerb lines"
ACCURACY_KERB_M = 0.5           # what we say for an accepted kerb fit; never tighter than the fit's own checks


def kerb_enabled(kerb=None):
    """Whether the kerb fit runs: the per-call value if given, else the FL_KERB environment variable (default on)."""
    if kerb is not None:
        return bool(kerb)
    return os.environ.get("FL_KERB", "1").strip().lower() not in ("0", "false", "off", "no")


def kerb_sources_approved():
    """Keys of the kerb layers the kerb fit may use (sources.KERBS). FL_KERB_SOURCES, comma separated; 'all' allows
    every registered layer. Default: Madison only, the one layer tested on real drawings. Its licence is not stated
    by the city, so it is for testing until that is confirmed."""
    v = os.environ.get("FL_KERB_SOURCES", "WI-madison").strip()
    if v.lower() == "all":
        from . import sources as _s
        return {e["key"] for e in _s.KERBS}
    return {k.strip() for k in v.split(",") if k.strip()}


def _kerb_timeout():
    try:
        return max(2.0, float(os.environ.get("FL_KERB_TIMEOUT", "20")))
    except ValueError:
        return 20.0


def _fetch_kerbs(cands, bounds, epsg, timeout):
    """Kerb points for a box from the first registered layer that answers, without ever raising and without
    waiting much longer than `timeout`: (points, source entry, problem or None)."""
    import threading
    from . import sources
    out = dict(Q=None, src=None, err=None)

    def work():
        for e in cands:
            try:
                Q = sources.fetch_kerbs(bounds, epsg, 0.1, source=e, timeout=timeout)
            except Exception as ex:                     # network down, timeout, server error, bad answer
                out["err"] = f"{type(ex).__name__}: {str(ex)[:120]}"
                continue
            if len(Q):
                out.update(Q=Q, src=e)
                return
            out["err"] = out["err"] or "the kerb layer returned nothing for this area"

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(2.5 * timeout)                               # a layer answering in many slow pages is given up on
    if t.is_alive():
        return None, None, "the kerb data server took too long to answer"
    return out["Q"], out["src"], (None if out["Q"] is not None else out["err"])


def kerb_refine(ir, R, H, image=None, timeout=None, log=None):
    """Fit a sheet placed by the street map (H: W -> reference grid) to a city's surveyed kerb lines.

    Returns (H_refined or None, record). H_refined is given only when the kerb fit passed its own checks; in every
    other case (no kerb layer here, nothing drawn to fit, the server did not answer, the fit was rejected) it is
    None and the street-map pose stands. Never raises. record is what the result keeps:
      looked (a kerb layer covers the sheet), used, why (plain words when not used), source / source_key /
      source_url / licence / licence_note (from sources.py), moved_m, turned_deg, median_m, split_half_m, reasons.
    image: the sheet render to take linework from when the reading has no photo-free render of its own."""
    rec = dict(looked=False, used=False, why="no surveyed kerb lines are published for this area")
    log = log if log is not None else []
    try:
        from . import sources, kerbfit
        if R.region != "us" or H is None or ir.frame_w is None:
            if R.region == "us" and H is not None:
                rec["why"] = "the sheet has no plan frame to take a footprint from"
            return None, rec
        H = np.asarray(H, float)
        rec["H_from"] = (H / H[2, 2]).tolist()            # the pose this answer is about
        epsg = int(str(R.crs).split(":")[-1])
        F = apply(H, ir.frame_w)
        b = (float(F[:, 0].min() - KERB_MARGIN_M), float(F[:, 1].min() - KERB_MARGIN_M),
             float(F[:, 0].max() + KERB_MARGIN_M), float(F[:, 1].max() + KERB_MARGIN_M))
        lon, lat = R.to_wgs84.transform((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        cands = sources.kerbs_for(lon, lat, R.meta.get("state"))
        if not cands:
            return None, rec
        # Only kerb layers whose terms have been read and accepted are used. Several cities attach conditions
        # ("not for engineering purposes", use limited by the publisher) or state no licence at all.
        ok = kerb_sources_approved()
        held = [e for e in cands if e["key"] not in ok]
        cands = [e for e in cands if e["key"] in ok]
        if not cands:
            rec["why"] = ("kerb data exists here (" + ", ".join(e["name"] for e in held) + ") but is not switched on: "
                          "its licence has not been confirmed")
            return None, rec
        rec["looked"] = True
        img = ir.image_vec if getattr(ir, "image_vec", None) is not None else image
        if img is None:
            rec["why"] = "no render of this sheet's linework was available to fit to the kerbs"
            return None, rec
        if b[2] - b[0] > 3000 or b[3] - b[1] > 3000:      # an overview sheet: kerbs are not drawn at that scale
            rec["why"] = "the sheet covers too large an area for a kerb fit"
            return None, rec
        t0 = time.time()
        Q, src, err = _fetch_kerbs(cands, b, epsg, timeout or _kerb_timeout())
        if src is not None:
            rec.update(source=src["name"], source_key=src["key"], source_url=src["url"], licence=src.get("licence"),
                       licence_note=f"Kerb lines: {src['name']} ({src['url']}). Licence: {src.get('licence') or 'not stated'}.")
        if Q is None or len(Q) < 500:
            rec["why"] = "the city's kerb layer has nothing under this sheet" if (Q is None and "returned nothing" in str(err)) \
                else ("the city's kerb data server could not be reached or did not answer in time" if Q is None
                      else "too little kerb data under this sheet")
            log.append("kerb fit: " + rec["why"] + (f" ({err})" if err else ""))
            return None, rec
        P = kerbfit.kerb_points_from_render(img, ir.frame_w)
        stated = ir.unit_m * ir.scale_hint if (ir.unit_m and ir.scale_hint) else None
        Hk, st = kerbfit.fit(P, H, Q, scale=stated)
        rec.update(moved_m=st.get("moved_m"), turned_deg=st.get("rot_deg"), median_m=st.get("median_m"),
                   split_half_m=st.get("split_half_m"), reasons=list(st.get("reasons") or []),
                   kerb_points=int(len(Q)), seconds=round(time.time() - t0, 1))
        ok = bool(st.get("accepted")) and Hk is not None and np.all(np.isfinite(Hk))
        log.append(f"kerb fit ({rec['source_key']}): {'accepted' if ok else 'rejected'}; moved {st.get('moved_m')} m, "
                   f"median {st.get('median_m')} m, split-half {st.get('split_half_m')} m; {'; '.join(rec['reasons'])}")
        if not ok:
            rec["why"] = "the kerb fit did not pass its checks (" + ("; ".join(rec["reasons"]) or "no reason given") + ")"
            return None, rec
        Hk = np.asarray(Hk, float)
        Hk = Hk / Hk[2, 2]
        rec.update(used=True, why=None, H_street=(H / H[2, 2]).tolist(), H_w_to_world=Hk.tolist())
        return Hk, rec
    except Exception as ex:                             # whatever goes wrong here, the street-map pose stands
        rec.update(used=False, why="the kerb fit could not be run")
        log.append(f"kerb fit: could not be run ({type(ex).__name__}: {str(ex)[:160]})")
        return None, rec


def _same_H(a, b, tol=1e-3):
    if a is None or b is None:
        return False
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.allclose(a / a[2, 2], b / b[2, 2], rtol=0, atol=tol))


def kerb_claim_holds(result):
    """True only if the result's pose is still the one the kerb fit produced. A sheet moved afterwards (by the
    whole-set pass, by hand) keeps the record but loses the claim."""
    k = result.get("kerb_fit") or {}
    return bool(k.get("used")) and _same_H(k.get("H_w_to_world"), result.get("H_w_to_world"))


def kerb_record_current(result):
    """True if the result's kerb record (used or not) is about the pose the result has now."""
    k = result.get("kerb_fit")
    if not k:
        return False
    if k.get("used"):
        return kerb_claim_holds(result)
    return "H_from" not in k or _same_H(k.get("H_from"), result.get("H_w_to_world"))


def _up(v, nd=2):
    """Round a measured figure up, so nothing printed is tighter than what was measured."""
    q = 10 ** nd
    return math.ceil(float(v) * q - 1e-9) / q


def set_pose_hint(results):
    """The scale and turn that a set's sheets agree on, where two or more were placed by their street names alone:
    (scale ratio, turn in radians) or None. Sheets of one design are plotted alike, so a sheet with too few street
    names to stand alone can be placed with them. The overview (a much smaller scale) is left out."""
    got = [(r["implied_scale"], math.radians(r["rotation_deg"])) for r in results
           if r and r.get("status") == "located" and r.get("names_only") and r.get("implied_scale")]
    if len(got) < 2:
        return None
    sc = np.array([g[0] for g in got], float)
    med = float(np.median(sc))
    keep = [g for g in got if abs(g[0] / med - 1) < 0.03]
    if len(keep) < 2:
        return None
    ang = np.array([g[1] for g in keep])
    a0 = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
    if max(abs(math.atan2(math.sin(a - a0), math.cos(a - a0))) for a in ang) > math.radians(2.5):
        return None
    return float(np.median([g[0] for g in keep])), a0


def describe_accuracy(result, low_conf=False):
    """How a sheet was placed and how far to trust it, in plain words, for the app and the exports:
    dict(method ('kerb' / 'street' / 'labels' / None), method_text, accuracy_text, detail, source, licence_note)."""
    k = result.get("kerb_fit") or {}
    st = result.get("status")
    if result.get("H_w_to_world") is None and result.get("drawing_type") != "schematic" or st not in ("located", "uncertain"):
        return None
    if result.get("drawing_type") == "schematic":
        return dict(method="labels", method_text="Placed from the place labels on it",
                    accuracy_text="Expected accuracy: approximate only. A schematic is not a scaled plan.", detail=None)
    out = dict(source=None, licence_note=None)
    if kerb_claim_holds(result):
        med, sh = k.get("median_m"), k.get("split_half_m")
        worst = max([v for v in (med, sh) if v is not None], default=None)
        out.update(method="kerb", source=k.get("source"), licence_note=k.get("licence_note"),
                   method_text=f"Placed against surveyed kerb lines ({k.get('source')})")
        bits = []
        if k.get("moved_m") is not None:
            bits.append(f"The kerb fit moved the sheet {_up(k['moved_m'], 1):.1f} m from "
                        + ("where the whole-set check had put it." if k.get("after_set") else "its street-map position."))
        if med is not None:
            bits.append(f"Drawn kerbs sit {_up(med):.2f} m from the surveyed ones (middle value).")
        if sh is not None:
            bits.append(f"Halves of the sheet fitted separately agree to within {_up(sh):.2f} m.")
        out["detail"] = " ".join(bits)
        if worst is None or worst > ACCURACY_KERB_M:      # accepted on looser checks than we quote: say what was measured
            out["accuracy_text"] = (f"Expected accuracy: about {_up(worst, 1):.1f} m." if worst is not None
                                    else "Expected accuracy: a few metres.")
        else:
            out["accuracy_text"] = f"Expected accuracy: about {ACCURACY_KERB_M} m or better."
        if st != "located":
            out["accuracy_text"] = ("Position not confirmed: the street names did not check out, and a kerb fit only "
                                    "holds if the sheet is in the right street. Check it against the map.")
    else:
        out.update(method="street", method_text="Placed from the street map only")
        if k.get("used"):
            why = "The sheet was moved after its kerb fit, so the kerb fit no longer applies."
        elif k.get("looked"):
            why = "Surveyed kerb lines were not used: " + (k.get("why") or "not available") + "."
            out["source"], out["licence_note"] = k.get("source"), k.get("licence_note")
        else:
            why = "No surveyed kerb lines are published for this area." if k else None
        out["detail"] = why
        out["accuracy_text"] = "Expected accuracy: a few metres."
        if result.get("names_only") and st == "located":
            # no roads on the drawing to fit to the map: the position rests on where the street names are lettered
            out.update(method="names", method_text="Placed from its street names alone",
                       accuracy_text="Expected accuracy: probably within about 10 m, not measured. The drawing shows "
                                     "no roads to fit to the map, so its position comes only from where its street "
                                     "names are written. Check it against the map before relying on positions.")
        if st != "located":
            out["accuracy_text"] = "Position not confirmed: the street names did not check out. Check it against the map."
        elif low_conf:
            out["accuracy_text"] = ("Position not confirmed by this sheet's own street names: it may be out by 10 m or "
                                    "more along the road. Check it against the map.")
    return out


def refit_kerbs(R, ir, result, image=None, hints=None, kerb=None, allow=True):
    """Run the kerb fit again on a finished result whose pose has changed since (the whole-set pass). Returns the
    result to keep: rebuilt at the kerb-fitted pose when the fit is accepted, otherwise the same result with the
    stale kerb claim replaced by what happened this time. With the kerb fit off, any stale claim is just dropped.
    allow=False (a sheet placed from its neighbour only, or set aside): no fit is made, the claim is cleared."""
    result.pop("placement_accuracy", None)
    if str(result.get("model") or "").find(KERB_MODEL_SUFFIX) >= 0 and not kerb_claim_holds(result):
        result["model"] = str(result["model"]).replace(KERB_MODEL_SUFFIX, "")
    if not kerb_enabled(kerb):
        result.pop("kerb_fit", None)
        return result
    if not allow or result.get("status") != "located" or result.get("H_w_to_world") is None or \
            result.get("drawing_type") != "map-based":
        if result.get("kerb_fit"):
            result["kerb_fit"] = dict(looked=bool(result["kerb_fit"].get("looked")), used=False,
                                      why="the sheet's position changed and was not confirmed, so no kerb fit was made")
        result["placement_accuracy"] = describe_accuracy(result)
        return result
    log = list(result.get("log") or [])
    H0 = np.asarray(result["H_w_to_world"], float)
    Hk, rec = kerb_refine(ir, R, H0, image=image, log=log)
    rec["after_set"] = True
    if Hk is None:
        result["kerb_fit"], result["log"] = rec, log
        result["placement_accuracy"] = describe_accuracy(result)
        return result
    keep = {k: result[k] for k in ("input", "timings_s", "set_log", "state_hint") if k in result}
    new = result_from_pose(R, ir, H0, str(result.get("model") or "fit to roads") + KERB_MODEL_SUFFIX,
                           notes=[n for n in result.get("notes", [])], hints=hints or result.get("hints"), log=log,
                           place_at=Hk)
    new.update(keep)
    new["kerb_fit"] = rec
    new["placement_accuracy"] = describe_accuracy(new)
    return new


def run_sheet(ir, R, hints=None, progress=None, kerb=None, kerb_image=None):
    """Place one sheet. kerb: None follows FL_KERB (default on), False turns the kerb fit off, True forces it on.
    kerb_image: the sheet render to fit kerbs from when the reading keeps none of its own (ir.image dropped)."""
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
            if kerb_enabled(kerb):
                progress("Checking for surveyed kerb lines")
                Hk, rec = kerb_refine(ir, R, geo["H"], image=kerb_image if kerb_image is not None else
                                      getattr(ir, "image", None), log=log)
                result["kerb_fit"] = rec
                if Hk is not None:                    # everything downstream is built from the kerb-fitted pose;
                    geo = dict(geo, H=Hk, H_sim=Hk,   # the fit-to-roads figures stay as measured on the street map
                               model=str(geo.get("model") or "fit to roads") + KERB_MODEL_SUFFIX)
            progress("Scoring confidence")
            assemble(ir, geo, result)
            if "kerb_fit" in result:
                result["placement_accuracy"] = describe_accuracy(result)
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


def run(path, R: RefMap, out_dir=None, hints=None, progress=None, page=0, kerb=None):
    """Single sheet (first page by default). Kept for the benchmark and CLI.
    kerb: None follows the FL_KERB environment variable (default on); False places from the street map only."""
    progress = progress or (lambda *a: None)
    t_start = time.time()
    progress("Reading the sheet")
    ir = read_any(path, page_no=page)
    result = run_sheet(ir, R, hints, progress, kerb=kerb)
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
    acc = result.get("placement_accuracy") or {}
    extra = {}
    if acc:                                        # how the sheet was placed, how far to trust it, and whose data
        extra = dict(placement_method=acc.get("method_text"), expected_accuracy=acc.get("accuracy_text"),
                     placement_detail=acc.get("detail"), kerb_source=acc.get("source"),
                     kerb_attribution=acc.get("licence_note"))
    return dict(type="FeatureCollection", features=feats,
                properties=dict(extra, source=result.get("input"), page=result.get("page"), status=result["status"],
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
