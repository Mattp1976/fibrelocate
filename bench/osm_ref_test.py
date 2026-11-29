"""Test only: build a small reference store from OpenStreetMap roads for one area, to see whether its road
geometry places sheets that the TIGER roads do not. Not used by the app. OpenStreetMap data is (c) OpenStreetMap
contributors, ODbL; nothing fetched here is committed or redistributed.

usage: python bench/osm_ref_test.py base_ref_dir out_ref_dir south west north east
"""
import json, os, shutil, sys, urllib.parse, urllib.request
import numpy as np, pandas as pd, geopandas as gpd, shapely
from shapely.geometry import LineString
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibrelocate.build_us import _pieces, _node_ids
from fibrelocate.build_reference import build_streets, tile_key, TILE
from fibrelocate.regions import norm_name_us, route_aliases

API = os.environ.get("FL_OVERPASS", "https://maps.mail.ru/osm/tools/overpass/api/interpreter")
CLASS = {"motorway": "Primary Road", "trunk": "Primary Road", "primary": "Secondary Road", "secondary": "Secondary Road",
         "tertiary": "Local Road", "residential": "Local Road", "unclassified": "Local Road", "living_street": "Local Road",
         "service": "Service Drive", "track": "Vehicular Trail"}
base, out = sys.argv[1:3]
s, w, n, e = map(float, sys.argv[3:7])
q = f'[out:json][timeout:60];way["highway"]({s},{w},{n},{e});out geom tags;'
cache = os.environ.get("FL_OSM_JSON")               # a response fetched beforehand (the mirror times out now and then)
raw = open(cache, "rb").read() if cache and os.path.exists(cache) else \
    urllib.request.urlopen(API + "?data=" + urllib.parse.quote(q), timeout=90).read()
ways = [x for x in json.loads(raw)["elements"] if x.get("type") == "way" and x.get("geometry")]
meta = json.load(open(os.path.join(base, "meta.json")))
crs = meta["crs"]
rows, named = [], []
for wy in ways:
    tg = wy.get("tags", {})
    hw = tg.get("highway", "").replace("_link", "")
    if hw not in CLASS or len(wy["geometry"]) < 2:
        continue
    g = gpd.GeoSeries([LineString([(p["lon"], p["lat"]) for p in wy["geometry"]])], crs="EPSG:4326").to_crs(crs).iloc[0]
    disp = [v for v in (tg.get("name"), tg.get("alt_name"), tg.get("official_name"), tg.get("ref")) if v]
    names, shown = [], {}
    for d in disp:
        k = norm_name_us(d)
        if k and k not in names:
            names.append(k); shown[k] = d
    for k in list(names):
        for a in route_aliases(k):
            if a not in names:
                names.append(a); shown[a] = shown[k]
    for p in _pieces(g):
        if p.is_empty or p.length < 0.5:
            continue
        cc = np.asarray(p.coords)
        s_id, e_id = _node_ids(cc[[0, -1]])
        rows.append((wy["id"], disp[0] if disp else None, names[0] if names else None, "|".join(names), CLASS[hw], hw, s_id, e_id, p))
        b = p.bounds
        for k in names:
            named.append((k, shown[k], s_id, e_id, b[0], b[1], b[2], b[3], p.length))
shutil.rmtree(out, ignore_errors=True)
os.makedirs(os.path.join(out, "tiles"))
for f in ("places.parquet", "postcodes.parquet", "gnis.parquet", "READY"):
    if os.path.exists(os.path.join(base, f)):
        shutil.copy(os.path.join(base, f), os.path.join(out, f))
df = gpd.GeoDataFrame(rows, columns=["identifier", "name1", "name", "names", "function", "mtfcc", "startNode", "endNode", "geometry"], geometry="geometry", crs=crs)
mid = shapely.line_interpolate_point(df.geometry.values, 0.5, normalized=True)
df["_t"] = [tile_key(a, b) for a, b in zip(np.floor(shapely.get_x(mid) / TILE), np.floor(shapely.get_y(mid) / TILE))]
for t, part in df.groupby("_t"):
    d = os.path.join(out, "tiles", t); os.makedirs(d, exist_ok=True)
    part.drop(columns="_t").to_parquet(os.path.join(d, "osm.parquet"))
build_streets(pd.DataFrame(named, columns=["name", "display", "s", "e", "minx", "miny", "maxx", "maxy", "length"]), out, print)
meta["attribution"] = "TEST ONLY. Roads: (c) OpenStreetMap contributors, ODbL"
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
print("ways", len(ways), "pieces", len(df), "names", sorted(set(df["name1"].dropna()))[:40])
