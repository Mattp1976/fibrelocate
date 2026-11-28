"""Exports: GeoJSON, GeoPackage, Shapefile (zip), KML, CSV, DXF, and the georeferenced drawing itself
(PNG + world file + .prj, north-up).

Coordinates follow the drawing's region: British National Grid (metres) in the UK; in the US the
state's State Plane grid (New Jersey: EPSG:3424, US survey feet). GeoJSON and KML are always WGS84.
A FeatureCollection carries its region and coordinate systems in its properties (see
pipeline.to_geojson), so edited features export correctly."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
import zipfile
from xml.sax.saxutils import escape

import numpy as np
import geopandas as gpd
from shapely.geometry import shape

from .regions import TYPE_NAMES, transformer, crs_wkt_esri, affine_between

GB_INFO = dict(region="gb", crs="EPSG:27700", export_crs="EPSG:27700", export_units="m",
               export_name="British National Grid", coord_cols=["easting", "northing"])
KML_COL = {"CAB": "ff7b2cbf", "CH": "ff2828d6", "POLE": "ffd84e1d", "SC": "ffd326c0", "DP": "ff3d8015",
           "UG": "ff0c58ea", "OH": "ffeb6325"}
TYPE_NAME = TYPE_NAMES["gb"]                      # kept for callers that predate regions


def info(fc) -> dict:
    p = (fc or {}).get("properties") or {}
    d = dict(GB_INFO)
    d.update({k: p[k] for k in GB_INFO if p.get(k)})
    return d


def type_name(t, region="gb"):
    return TYPE_NAMES.get(region, TYPE_NAMES["gb"]).get(t, t or "")


def _layer(name):
    return "FL_" + re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def _frames(fc):
    inf = info(fc)
    pts, lines = [], []
    for f in fc.get("features", []):
        if f.get("properties", {}).get("deleted"):
            continue
        g = f["geometry"]
        (pts if g["type"] == "Point" else lines).append(f)

    def gdf(feats):
        if not feats:
            return None
        props = [dict(f["properties"]) for f in feats]
        for p in props:
            for k, v in list(p.items()):
                if isinstance(v, (list, dict)):
                    p[k] = json.dumps(v)
        g = gpd.GeoDataFrame(props, geometry=[shape(f["geometry"]) for f in feats], crs="EPSG:4326").to_crs(inf["export_crs"])
        if g.geom_type.iloc[0] == "Point":
            c0, c1 = inf["coord_cols"]
            g[c0], g[c1] = g.geometry.x.round(2), g.geometry.y.round(2)
        return g
    return gdf(pts), gdf(lines)


def to_geojson(fc):
    return json.dumps(fc).encode(), "application/geo+json", "geojson"


def to_gpkg(fcs: dict):
    """fcs: {layer_prefix: FeatureCollection}. One GeoPackage, kit + routes layers per drawing."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fibrelocate.gpkg")
        for name, fc in fcs.items():
            p, l = _frames(fc)
            if p is not None:
                p.to_file(path, layer=f"{name}_kit", driver="GPKG")
            if l is not None:
                l.to_file(path, layer=f"{name}_routes", driver="GPKG")
        if not os.path.exists(path):                      # a sheet with no kit or routes: a valid, empty GeoPackage
            crs = info(next(iter(fcs.values())))["export_crs"] if fcs else "EPSG:4326"
            gpd.GeoDataFrame({"id": []}, geometry=[], crs=crs).to_file(path, layer="kit", driver="GPKG")
        return open(path, "rb").read(), "application/geopackage+sqlite3", "gpkg"


def to_shp_zip(fc, stem="fibrelocate"):
    with tempfile.TemporaryDirectory() as d:
        p, l = _frames(fc)
        if p is not None:
            p.to_file(os.path.join(d, f"{stem}_kit.shp"))
        if l is not None:
            l.to_file(os.path.join(d, f"{stem}_routes.shp"))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in os.listdir(d):
                z.write(os.path.join(d, f), f)
        return buf.getvalue(), "application/zip", "zip"


def to_csv(fc):
    """Points with WGS84 and grid coordinates (recomputed, so reviewer edits are reflected)."""
    inf = info(fc)
    tf = transformer("EPSG:4326", inf["export_crs"])
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["type", "type_name", "id", "band", "confidence", "verified", "moved_by_reviewer", "longitude", "latitude",
                *inf["coord_cols"]])
    for f in fc.get("features", []):
        p = f["properties"]
        if f["geometry"]["type"] != "Point" or p.get("deleted"):
            continue
        lon, lat = f["geometry"]["coordinates"]
        e, n = tf.transform(lon, lat)
        w.writerow([p.get("type"), type_name(p.get("type"), inf["region"]), p.get("id") or "", p.get("band"),
                    p.get("confidence"), "yes" if p.get("verified") else "", "yes" if p.get("moved") else "", lon, lat,
                    round(e, 2), round(n, 2)])
    return buf.getvalue().encode(), "text/csv", "csv"


def to_kml(fc, title="FibreLocate"):
    reg = info(fc)["region"]
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
           f"<name>{escape(title)}</name>"]
    for t, c in KML_COL.items():
        out.append(f'<Style id="{t}"><IconStyle><color>{c}</color><scale>0.8</scale>'
                   f'<Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon></IconStyle>'
                   f'<LineStyle><color>{c}</color><width>3</width></LineStyle></Style>')
    for f in fc.get("features", []):
        p = f["properties"]
        if p.get("deleted"):
            continue
        g = f["geometry"]
        tn = type_name(p.get("type"), reg)
        name = escape(str(p.get("id") or tn))
        desc = escape(f"{tn}; confidence {p.get('band', '')}")
        if g["type"] == "Point":
            lon, lat = g["coordinates"]
            out.append(f'<Placemark><name>{name}</name><description>{desc}</description><styleUrl>#{p.get("type")}</styleUrl>'
                       f"<Point><coordinates>{lon},{lat},0</coordinates></Point></Placemark>")
        else:
            cs = " ".join(f"{x},{y},0" for x, y in g["coordinates"])
            out.append(f'<Placemark><name>{escape(tn or "Route")}</name><styleUrl>#{p.get("type")}</styleUrl>'
                       f"<LineString><tessellate>1</tessellate><coordinates>{cs}</coordinates></LineString></Placemark>")
    out.append("</Document></kml>")
    return "\n".join(out).encode(), "application/vnd.google-earth.kml+xml", "kml"


def to_dxf(fc):
    """CAD hand-off in real-world grid coordinates (BNG metres, or State Plane US survey feet)."""
    import ezdxf
    inf = info(fc)
    reg = inf["region"]
    feet = inf["export_units"] in ("ftUS", "ft")
    p, l = _frames(fc)
    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = (21 if inf["export_units"] == "ftUS" else 2) if feet else 6
    msp = doc.modelspace()
    k = 3.28 if feet else 1.0                     # symbol and text sizes in drawing units
    cols = {"CAB": 6, "CH": 1, "POLE": 5, "SC": 6, "DP": 3, "UG": 1, "OH": 5}
    for t, c in cols.items():
        doc.layers.add(_layer(type_name(t, reg)), color=c)
    if p is not None:
        for _, r in p.iterrows():
            lay = _layer(type_name(r["type"], reg) or "Other")
            msp.add_circle((r.geometry.x, r.geometry.y), 1.0 * k, dxfattribs={"layer": lay})
            if r.get("id"):
                msp.add_text(str(r["id"]), height=1.2 * k,
                             dxfattribs={"layer": lay, "insert": (r.geometry.x + 1.5 * k, r.geometry.y + 1.0 * k)})
    if l is not None:
        for _, r in l.iterrows():
            lay = _layer(type_name(r["type"], reg) or "Route")
            msp.add_lwpolyline(list(r.geometry.coords), dxfattribs={"layer": lay})
    s = io.StringIO()
    doc.write(s)
    return s.getvalue().encode(), "image/vnd.dxf", "dxf"


# ---------------------------------------------------------------------------
# spans, bill of quantities, construction package
# ---------------------------------------------------------------------------
SCHEMA_DIR = os.path.join(os.path.dirname(__file__), "schemas")


def load_schema(name="fibrelocate"):
    name = re.sub(r"[^a-z0-9_-]", "", (name or "fibrelocate").lower()) or "fibrelocate"
    p = os.path.join(SCHEMA_DIR, name + ".json")
    if not os.path.exists(p):
        p = os.path.join(SCHEMA_DIR, "fibrelocate.json")
    with open(p) as f:
        return json.load(f)


def _live(fc, kind):
    return [f for f in fc.get("features", []) if not f.get("properties", {}).get("deleted")
            and f["geometry"]["type"] == kind]


def _len_m(coords, tf):
    xy = np.array([tf.transform(lon, lat) for lon, lat in coords])
    return float(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) > 1 else 0.0


def span_rows(fc):
    """One row per span, lengths re-measured from the (possibly edited) geometry in the metric grid."""
    inf = info(fc)
    reg = inf["region"]
    tf = transformer("EPSG:4326", inf["crs"])
    us = reg == "us"
    rows = []
    for f in _live(fc, "LineString"):
        p = f["properties"]
        L = _len_m(f["geometry"]["coordinates"], tf)
        wv = p.get("written_m")
        rows.append(dict(sid=p.get("sid", p.get("fid")), type=p.get("type"), type_name=type_name(p.get("type"), reg),
                         from_id=p.get("from_id") or "", to_id=p.get("to_id") or "", from_type=p.get("from_type") or "",
                         to_type=p.get("to_type") or "", length=round(L / 0.3048 if us else L, 1),
                         written=p.get("written") or "",
                         written_value=(round(wv / 0.3048 if us else wv, 1) if wv is not None else ""),
                         fibres=p.get("fibres") or "", fibres_source=p.get("fibres_source") or "", duct=p.get("duct") or "",
                         duct_source=p.get("duct_source") or "", checks="; ".join(p.get("checks") or []),
                         _m=L, _wm=wv))
    return rows


def boq_from_fc(fc):
    inf = info(fc)
    us = inf["region"] == "us"
    unit, k = ("ft", 1 / 0.3048) if us else ("m", 1.0)
    rows = span_rows(fc)
    out = []
    for t in ("UG", "OH"):
        sel = [r for r in rows if r["type"] == t]
        wr = [r for r in sel if r["_wm"] is not None]
        out.append(("Route", type_name(t, inf["region"]), len(sel), round(sum(r["_m"] for r in sel) * k, 1),
                    round(sum(r["_wm"] for r in wr) * k, 1) if wr else "", unit))
    cable, duct = {}, {}
    for r in rows:
        if r["fibres"]:
            key = f"{r['fibres']}F {'aerial' if r['type'] == 'OH' else 'underground'}"
            cable[key] = cable.get(key, 0) + r["_m"] * k
        if r["duct"]:
            duct[r["duct"]] = duct.get(r["duct"], 0) + r["_m"] * k
    for key in sorted(cable, key=lambda x: (x.split()[1], -int(x.split("F")[0]))):
        out.append(("Cable", key, "", round(cable[key], 1), "", unit))
    for key in sorted(duct):
        out.append(("Duct / conduit", key, "", round(duct[key], 1), "", unit))
    kit = {}
    for f in _live(fc, "Point"):
        t = f["properties"].get("type")
        kit[t] = kit.get(t, 0) + 1
    for t in ("CAB", "SC", "CH", "POLE", "DP"):
        if kit.get(t):
            out.append(("Kit", type_name(t, inf["region"]), kit[t], "", "", "each"))
    flagged = sum(1 for r in rows if r["checks"])
    out.append(("Checks", "spans flagged for review", flagged, "", "", "spans"))
    return out


def to_boq_csv(fc):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["section", "item", "count", "measured", "written", "unit"])
    for r in boq_from_fc(fc):
        w.writerow(r)
    return buf.getvalue().encode(), "text/csv", "csv"


def _mapped(rows, layer, schema):
    """Apply a layer's mapping: value maps (codes to the customer's names), constant fields, field renames, and
    (with only_mapped) dropping fields the customer schema does not have."""
    spec = schema["layers"][layer]
    m = spec.get("fields", {})
    vals = spec.get("values", {})
    const = spec.get("constants", {})
    only = spec.get("only_mapped", False)
    out = []
    for r in rows:
        r = {k: v for k, v in r.items() if not k.startswith("_")}
        for k, table in vals.items():
            if k in r and str(r[k]) in table:
                r[k] = table[str(r[k])]
        row = {m.get(k, k): v for k, v in r.items() if (k in m or not only)}
        row.update(const)
        out.append(row)
    return out


def _split(rows, raw, layer, schema):
    """Group mapped rows into output layers (one per kit type, say) when the schema asks for it."""
    spec = schema["layers"][layer]
    key = spec.get("split_by")
    if not key:
        return {spec.get("name", layer): list(range(len(rows)))}
    names = spec.get("layer_names", {})
    groups = {}
    for i, r in enumerate(raw):
        v = str(r.get(key))
        groups.setdefault(names.get(v, f"{spec.get('name', layer)}_{v}"), []).append(i)
    return groups


def to_spans_csv(fc, schema=None):
    schema = schema or load_schema()
    rows = _mapped(span_rows(fc), "spans", schema)
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue().encode(), "text/csv", "csv"


def kit_rows(fc):
    inf = info(fc)
    tf = transformer("EPSG:4326", inf["export_crs"])
    out = []
    for f in _live(fc, "Point"):
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"]
        x, y = tf.transform(lon, lat)
        out.append(dict(fid=p.get("fid"), id=p.get("id") or "", type=p.get("type"), type_name=type_name(p.get("type"), inf["region"]),
                        band=p.get("band"), confidence=p.get("confidence"), verified=bool(p.get("verified")),
                        moved=bool(p.get("moved")), longitude=lon, latitude=lat, x=round(x, 2), y=round(y, 2)))
    return out


def to_package(fc, stem="fibrelocate", schema_name=None):
    """Everything a construction platform imports: kit + spans (GeoPackage, CSV), bill of quantities,
    the field mapping used and a data dictionary."""
    schema = load_schema(schema_name)
    inf = info(fc)
    kit_raw = kit_rows(fc)
    spans_raw = span_rows(fc)
    units = schema.get("length_units")
    if units in ("m", "ft"):                          # the customer's length unit, whatever the region
        for r in spans_raw:
            r["length"] = round(r["_m"] / 0.3048 if units == "ft" else r["_m"], 1)
            if r["_wm"] is not None:
                r["written_value"] = round(r["_wm"] / 0.3048 if units == "ft" else r["_wm"], 1)
    kit = _mapped(kit_raw, "kit", schema)
    spans = _mapped(spans_raw, "spans", schema)
    pts, lines = _live(fc, "Point"), _live(fc, "LineString")
    layers = []                                       # (layer name, rows, geometries)
    for name, idx in _split(kit, kit_raw, "kit", schema).items():
        layers.append((name, [kit[i] for i in idx], [shape(pts[i]["geometry"]) for i in idx]))
    for name, idx in _split(spans, spans_raw, "spans", schema).items():
        layers.append((name, [spans[i] for i in idx], [shape(lines[i]["geometry"]) for i in idx]))
    lk, ls = schema["layers"]["kit"]["name"], schema["layers"]["spans"]["name"]
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as d, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        gp = os.path.join(d, f"{stem}.gpkg")
        for name, rows, geoms in layers:
            if rows:
                g = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326").to_crs(inf["export_crs"])
                g.to_file(gp, layer=name, driver="GPKG")
            sb = io.StringIO()
            if rows:
                w = csv.DictWriter(sb, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            z.writestr(f"{name}.csv", sb.getvalue())
        if os.path.exists(gp):
            z.write(gp, f"{stem}.gpkg")
        z.writestr("bill_of_quantities.csv", to_boq_csv(fc)[0])
        z.writestr("field_mapping.json", json.dumps(schema, indent=1))
        unit = "US survey feet" if inf["export_units"] == "ftUS" else "metres"
        hp = (fc or {}).get("properties") or {}
        how = []                                          # how the sheet was placed, how far to trust it, whose data
        if hp.get("placement_method") or hp.get("expected_accuracy"):
            how = ["", "Placement: " + " ".join(str(hp[k]).rstrip(".") + "." for k in
                                                ("placement_method", "expected_accuracy") if hp.get(k))]
            if hp.get("placement_detail"):
                how.append(str(hp["placement_detail"]))
            if hp.get("kerb_attribution"):
                how.append(str(hp["kerb_attribution"]))
        if hp.get("attribution"):
            how += ([""] if not how else []) + [str(hp["attribution"])]
        z.writestr("README.txt", "\n".join([
            f"FibreLocate construction package: {stem}",
            f"Grid: {inf['export_name']} ({inf['export_crs']}), lengths in {'feet' if inf['region'] == 'us' else 'metres'}.",
            f"Field mapping: {schema['name']} (field_mapping.json). Grid coordinates in {unit}.",
            "",
            f"{stem}.gpkg   layers: " + ", ".join(n for n, rows, _ in layers if rows) + " (in the grid above)",
            "<layer>.csv   the same as tables",
            "bill_of_quantities.csv   route lengths, cable by fibre count, duct, kit counts, spans flagged",
            "",
            "Spans run kit to kit. measured_length is re-measured from the reviewed geometry; written_length is what",
            "the drawing says. fibre_count_source / duct_source: 'label' = read off the drawing, 'inferred' = carried",
            "along the cable run from a labelled span. checks lists anything a reviewer should look at.",
        ] + how))
    return buf.getvalue(), "application/zip", "zip"


def _quad_world(H, quad):
    q = np.c_[quad, np.ones(len(quad))] @ np.asarray(H).T
    return q[:, :2] / q[:, 2:3]


def georef_image(img_rgb, H_px_to_world, quad_px=None, max_px=3000, res_m=None, crs="EPSG:27700", export_crs=None):
    """Warp the drawing into a north-up raster in the export grid. Returns (png_bytes, world_file_text, bounds)."""
    import cv2
    h, w = img_rgb.shape[:2]
    quad = np.array(quad_px if quad_px is not None else [[0, 0], [w, 0], [w, h], [0, h]], float)
    H = np.asarray(H_px_to_world, float)
    if export_crs and export_crs != crs:          # same projection family over a sheet: an affine is exact to < 1 mm
        qw = _quad_world(H, quad)
        H = affine_between(crs, export_crs, (*qw.min(0), *qw.max(0))) @ H
    q = _quad_world(H, quad)
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    if res_m is None:
        side_px = np.hypot(*(quad[1] - quad[0]))
        res_m = max(np.hypot(*(q[1] - q[0])) / max(side_px, 1), (x1 - x0) / max_px, (y1 - y0) / max_px)
    W, Hh = int(np.ceil((x1 - x0) / res_m)), int(np.ceil((y1 - y0) / res_m))
    # output pixel -> grid -> source pixel (inverse homography), then remap
    A = np.array([[res_m, 0, x0], [0, -res_m, y1], [0, 0, 1.0]])
    M = np.linalg.inv(H) @ A
    warped = cv2.warpPerspective(img_rgb, M, (W, Hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    mask = np.zeros((Hh, W), np.uint8)
    qp = ((q - [x0, y1]) / [res_m, -res_m]).astype(np.int32)
    cv2.fillConvexPoly(mask, qp, 255)
    rgba = np.dstack([warped, mask])
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    world = f"{res_m}\n0\n0\n{-res_m}\n{x0 + res_m / 2}\n{y1 - res_m / 2}\n"
    return png.tobytes(), world, (x0, y0, x1, y1)


def georef_image_zip(img_rgb, H_px_to_world, quad_px=None, stem="drawing", crs="EPSG:27700", export_crs=None,
                     export_name="British National Grid"):
    xcrs = export_crs or crs
    png, world, _ = georef_image(img_rgb, H_px_to_world, quad_px, crs=crs, export_crs=xcrs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}.png", png)
        z.writestr(f"{stem}.pgw", world)
        z.writestr(f"{stem}.prj", crs_wkt_esri(xcrs))
        z.writestr("README.txt", f"Georeferenced drawing in {export_name} ({xcrs}).\n"
                                 "Open the .png in QGIS / ArcGIS; the .pgw world file and .prj place it.\n")
    return buf.getvalue(), "application/zip", "zip"


def map_overlay(img_rgb, H_px_to_world, quad_px=None, max_px=2400, crs="EPSG:27700"):
    """Drawing warped into Web Mercator for a Leaflet image overlay. Returns (png_bytes, [[s, w], [n, e]])."""
    import cv2
    to3857 = transformer(crs, "EPSG:3857")
    to4326 = transformer("EPSG:3857", "EPSG:4326")
    from3857 = transformer("EPSG:3857", crs)
    h, w = img_rgb.shape[:2]
    quad = np.array(quad_px if quad_px is not None else [[0, 0], [w, 0], [w, h], [0, h]], float)
    Hm = np.asarray(H_px_to_world)
    qb = _quad_world(Hm, quad)
    mx, my = to3857.transform(qb[:, 0], qb[:, 1])
    X0, X1, Y0, Y1 = min(mx), max(mx), min(my), max(my)
    scale = max((X1 - X0), (Y1 - Y0)) / max_px
    W, Hh = int(np.ceil((X1 - X0) / scale)), int(np.ceil((Y1 - Y0) / scale))
    # dense remap via a coarse grid
    gx, gy = np.meshgrid(np.linspace(0, W - 1, 41), np.linspace(0, Hh - 1, 41))
    ex, ey = X0 + gx * scale, Y1 - gy * scale
    bx, by = from3857.transform(ex.ravel(), ey.ravel())
    Hi = np.linalg.inv(Hm)
    s = np.c_[bx, by, np.ones(len(bx))] @ Hi.T
    sx = (s[:, 0] / s[:, 2]).reshape(gx.shape).astype(np.float32)
    sy = (s[:, 1] / s[:, 2]).reshape(gx.shape).astype(np.float32)
    mapx = cv2.resize(sx, (W, Hh), interpolation=cv2.INTER_LINEAR)
    mapy = cv2.resize(sy, (W, Hh), interpolation=cv2.INTER_LINEAR)
    warped = cv2.remap(img_rgb, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    inside = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(inside, quad.astype(np.int32), 255)
    alpha = cv2.remap(inside, mapx, mapy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rgba = np.dstack([warped, alpha])
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    lon0, lat0 = to4326.transform(X0, Y0)
    lon1, lat1 = to4326.transform(X1, Y1)
    return png.tobytes(), [[lat0, lon0], [lat1, lon1]]
