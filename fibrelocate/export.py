"""Exports: GeoJSON, GeoPackage, Shapefile (zip), KML, CSV, DXF (British National Grid), and the
georeferenced drawing itself (PNG + world file + .prj, north-up in British National Grid)."""
from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import zipfile
from xml.sax.saxutils import escape

import numpy as np
import geopandas as gpd
from shapely.geometry import shape
from pyproj import Transformer

BNG_WKT = ('PROJCS["OSGB 1936 / British National Grid",GEOGCS["OSGB 1936",DATUM["OSGB_1936",SPHEROID["Airy 1830",'
           '6377563.396,299.3249646]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
           'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",49],PARAMETER["central_meridian",-2],'
           'PARAMETER["scale_factor",0.9996012717],PARAMETER["false_easting",400000],PARAMETER["false_northing",-100000],'
           'UNIT["metre",1]]')
KML_COL = {"CAB": "ff7b2cbf", "CH": "ff2828d6", "POLE": "ffd84e1d", "SC": "ffd326c0", "DP": "ff3d8015",
           "UG": "ff0c58ea", "OH": "ffeb6325"}
TYPE_NAME = {"CAB": "Cabinet", "CH": "Chamber", "POLE": "Pole", "SC": "Splice closure", "DP": "Distribution point",
             "UG": "Underground route", "OH": "Overhead route"}


def _frames(fc):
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
        g = gpd.GeoDataFrame(props, geometry=[shape(f["geometry"]) for f in feats], crs="EPSG:4326").to_crs("EPSG:27700")
        if g.geom_type.iloc[0] == "Point":
            g["easting"], g["northing"] = g.geometry.x.round(2), g.geometry.y.round(2)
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


_BNG = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)


def to_csv(fc):
    """Points with WGS84 and British National Grid coordinates (recomputed, so edits are reflected)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["type", "type_name", "id", "band", "confidence", "verified", "moved_by_reviewer", "longitude", "latitude",
                "easting", "northing"])
    for f in fc.get("features", []):
        p = f["properties"]
        if f["geometry"]["type"] != "Point" or p.get("deleted"):
            continue
        lon, lat = f["geometry"]["coordinates"]
        e, n = _BNG.transform(lon, lat)
        w.writerow([p.get("type"), TYPE_NAME.get(p.get("type"), ""), p.get("id") or "", p.get("band"), p.get("confidence"),
                    "yes" if p.get("verified") else "", "yes" if p.get("moved") else "", lon, lat, round(e, 2), round(n, 2)])
    return buf.getvalue().encode(), "text/csv", "csv"


def to_kml(fc, title="FibreLocate"):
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
        name = escape(str(p.get("id") or TYPE_NAME.get(p.get("type"), p.get("type", ""))))
        desc = escape(f"{TYPE_NAME.get(p.get('type'), p.get('type'))}; confidence {p.get('band', '')}")
        if g["type"] == "Point":
            lon, lat = g["coordinates"]
            out.append(f'<Placemark><name>{name}</name><description>{desc}</description><styleUrl>#{p.get("type")}</styleUrl>'
                       f"<Point><coordinates>{lon},{lat},0</coordinates></Point></Placemark>")
        else:
            cs = " ".join(f"{x},{y},0" for x, y in g["coordinates"])
            out.append(f'<Placemark><name>{escape(TYPE_NAME.get(p.get("type"), "Route"))}</name><styleUrl>#{p.get("type")}</styleUrl>'
                       f"<LineString><tessellate>1</tessellate><coordinates>{cs}</coordinates></LineString></Placemark>")
    out.append("</Document></kml>")
    return "\n".join(out).encode(), "application/vnd.google-earth.kml+xml", "kml"


def to_dxf(fc):
    """CAD hand-off in real-world coordinates (British National Grid, metres)."""
    import ezdxf
    p, l = _frames(fc)
    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    cols = {"CAB": 6, "CH": 1, "POLE": 5, "SC": 6, "DP": 3, "UG": 1, "OH": 5}
    for t, c in cols.items():
        doc.layers.add(f"FL_{TYPE_NAME[t].upper().replace(' ', '_')}", color=c)
    if p is not None:
        for _, r in p.iterrows():
            lay = f"FL_{TYPE_NAME.get(r['type'], 'Other').upper().replace(' ', '_')}"
            msp.add_circle((r.geometry.x, r.geometry.y), 1.0, dxfattribs={"layer": lay})
            if r.get("id"):
                msp.add_text(str(r["id"]), height=1.2, dxfattribs={"layer": lay, "insert": (r.geometry.x + 1.5, r.geometry.y + 1.0)})
    if l is not None:
        for _, r in l.iterrows():
            lay = f"FL_{TYPE_NAME.get(r['type'], 'Route').upper().replace(' ', '_')}"
            msp.add_lwpolyline(list(r.geometry.coords), dxfattribs={"layer": lay})
    s = io.StringIO()
    doc.write(s)
    return s.getvalue().encode(), "image/vnd.dxf", "dxf"


def georef_image(img_rgb, H_px_to_bng, quad_px=None, max_px=3000, res_m=None):
    """Warp the drawing into a north-up British National Grid raster. Returns (png_bytes, world_file_text)."""
    import cv2
    h, w = img_rgb.shape[:2]
    quad = np.array(quad_px if quad_px is not None else [[0, 0], [w, 0], [w, h], [0, h]], float)
    q = np.c_[quad, np.ones(len(quad))] @ np.asarray(H_px_to_bng).T
    q = q[:, :2] / q[:, 2:3]
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    if res_m is None:
        side_px = np.hypot(*(quad[1] - quad[0]))
        res_m = max(np.hypot(*(q[1] - q[0])) / max(side_px, 1), (x1 - x0) / max_px, (y1 - y0) / max_px)
    W, Hh = int(np.ceil((x1 - x0) / res_m)), int(np.ceil((y1 - y0) / res_m))
    # output pixel -> BNG -> source pixel (inverse homography), then remap
    A = np.array([[res_m, 0, x0], [0, -res_m, y1], [0, 0, 1.0]])
    M = np.linalg.inv(np.asarray(H_px_to_bng)) @ A
    warped = cv2.warpPerspective(img_rgb, M, (W, Hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    mask = np.zeros((Hh, W), np.uint8)
    qp = ((q - [x0, y1]) / [res_m, -res_m]).astype(np.int32)
    cv2.fillConvexPoly(mask, qp, 255)
    rgba = np.dstack([warped, mask])
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    world = f"{res_m}\n0\n0\n{-res_m}\n{x0 + res_m / 2}\n{y1 - res_m / 2}\n"
    return png.tobytes(), world, (x0, y0, x1, y1)


def georef_image_zip(img_rgb, H_px_to_bng, quad_px=None, stem="drawing"):
    png, world, _ = georef_image(img_rgb, H_px_to_bng, quad_px)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}.png", png)
        z.writestr(f"{stem}.pgw", world)
        z.writestr(f"{stem}.prj", BNG_WKT)
        z.writestr("README.txt", "Georeferenced drawing in British National Grid (EPSG:27700).\n"
                                 "Open the .png in QGIS / ArcGIS; the .pgw world file and .prj place it.\n")
    return buf.getvalue(), "application/zip", "zip"


def map_overlay(img_rgb, H_px_to_bng, quad_px=None, max_px=2400):
    """Drawing warped into Web Mercator for a Leaflet image overlay. Returns (png_bytes, [[s, w], [n, e]])."""
    import cv2
    to3857 = Transformer.from_crs("EPSG:27700", "EPSG:3857", always_xy=True)
    to4326 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    from3857 = Transformer.from_crs("EPSG:3857", "EPSG:27700", always_xy=True)
    h, w = img_rgb.shape[:2]
    quad = np.array(quad_px if quad_px is not None else [[0, 0], [w, 0], [w, h], [0, h]], float)
    Hm = np.asarray(H_px_to_bng)
    def px2bng(p):
        q = np.c_[p, np.ones(len(p))] @ Hm.T
        return q[:, :2] / q[:, 2:3]
    qb = px2bng(quad)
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
