"""Build the national reference store from OS open data (OGL), Great Britain-wide.

  data/ref_gb/tiles/<ix>_<iy>/<SQ>.parquet   road links by 10 km tile (lazy-loaded)
  data/ref_gb/streets.parquet                street instances (same name, connected) - the gazetteer
  data/ref_gb/places.parquet                 cities, towns, villages, suburbs (OS Open Names)
  data/ref_gb/postcodes.parquet              postcode centroids (OS Open Names)
  data/ref_gb/buildings/<SQ>.parquet         building outlines, fetched per 100 km square on first use

Run:  python -m fibrelocate.build_reference --raw data/raw --out data/ref_gb
Memory-conscious: one 100 km square at a time.
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .refmap import norm_name

OPENROADS_URL = "https://api.os.uk/downloads/v1/products/OpenRoads/downloads?area=GB&format=ESRI%C2%AE+Shapefile&redirect"
OPENNAMES_URL = "https://api.os.uk/downloads/v1/products/OpenNames/downloads?area=GB&format=CSV&redirect"
VMD_URL = "https://api.os.uk/downloads/v1/products/VectorMapDistrict/downloads?area={sq}&format=ESRI%C2%AE+Shapefile&redirect"
TILE = 10000.0
PLACE_TYPES = ("City", "Town", "Village", "Hamlet", "Suburban Area", "Other Settlement")


def tile_key(ix, iy):
    return f"{int(ix)}_{int(iy)}"


def bng_square(e, n):
    """100 km square letters for a BNG coordinate, e.g. (450297, 275160) -> 'SP'."""
    e100, n100 = int(e // 100000), int(n // 100000)
    first = {(0, 0): "S", (1, 0): "T", (0, 1): "N", (1, 1): "O", (0, 2): "H", (1, 2): "J"}.get((e100 // 5, n100 // 5))
    if first is None:
        return None
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    return first + letters[(4 - n100 % 5) * 5 + e100 % 5]


def download(url, path, log=print):
    import urllib.request
    log(f"downloading {os.path.basename(path)} ...")
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    os.replace(tmp, path)


def build_roads(zip_path, out_dir, log=print):
    tiles_dir = os.path.join(out_dir, "tiles")
    os.makedirs(tiles_dir, exist_ok=True)
    z = zipfile.ZipFile(zip_path)
    squares = sorted({os.path.basename(n).split("_")[0] for n in z.namelist() if n.endswith("_RoadLink.shp")})
    tmp = os.path.join(out_dir, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    name_cache = {}
    named_parts = []
    total = 0
    for sq in squares:
        t0 = time.time()
        for ext in ("shp", "shx", "dbf", "prj"):
            m = f"data/{sq}_RoadLink.{ext}"
            if m in z.namelist():
                with z.open(m) as src, open(os.path.join(tmp, f"{sq}_RoadLink.{ext}"), "wb") as dst:
                    shutil.copyfileobj(src, dst)
        import pyogrio
        df = pyogrio.read_dataframe(os.path.join(tmp, f"{sq}_RoadLink.shp"),
                                    columns=["identifier", "name1", "function", "startNode", "endNode", "formOfWay"])
        df = df[df.geometry.notna()].reset_index(drop=True)
        g = shapely.force_2d(df.geometry.values)
        df["geometry"] = g
        u = pd.unique(df["name1"].dropna())
        for s in u:
            if s not in name_cache:
                name_cache[s] = norm_name(s)
        df["name"] = df["name1"].map(name_cache)
        mid = shapely.line_interpolate_point(g, 0.5, normalized=True)
        mx, my = shapely.get_x(mid), shapely.get_y(mid)
        df["_t"] = [tile_key(a, b) for a, b in zip(np.floor(mx / TILE), np.floor(my / TILE))]
        keep = ["identifier", "name1", "name", "function", "formOfWay", "startNode", "endNode", "geometry"]
        for t, part in df.groupby("_t"):
            d = os.path.join(tiles_dir, t)
            os.makedirs(d, exist_ok=True)
            gpd.GeoDataFrame(part[keep], geometry="geometry", crs="EPSG:27700").to_parquet(os.path.join(d, f"{sq}.parquet"))
        nm = df[df["name"].notna()]
        b = shapely.bounds(nm.geometry.values)
        named_parts.append(pd.DataFrame({
            "name": nm["name"].values, "display": nm["name1"].values,
            "s": pd.util.hash_array(nm["startNode"].values.astype(object)),
            "e": pd.util.hash_array(nm["endNode"].values.astype(object)),
            "minx": b[:, 0], "miny": b[:, 1], "maxx": b[:, 2], "maxy": b[:, 3],
            "length": shapely.length(nm.geometry.values)}))
        total += len(df)
        for f in glob.glob(os.path.join(tmp, f"{sq}_RoadLink.*")):
            os.remove(f)
        log(f"  {sq}: {len(df):>7} links ({len(nm)} named) in {time.time() - t0:.1f}s")
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"road links: {total}")
    return pd.concat(named_parts, ignore_index=True)


def build_streets(named, out_dir, log=print):
    t0 = time.time()
    n = len(named)
    named["nid"] = pd.factorize(named["name"])[0]
    li = np.arange(n)
    keys = pd.DataFrame({"link": np.r_[li, li], "nid": np.r_[named["nid"].values, named["nid"].values],
                         "node": np.r_[named["s"].values, named["e"].values]})
    first = keys.groupby(["nid", "node"])["link"].transform("first").values
    A = coo_matrix((np.ones(len(keys), np.int8), (keys["link"].values, first)), shape=(n, n))
    _, comp = connected_components(A, directed=False)
    named["comp"] = comp
    agg = named.groupby("comp").agg(name=("name", "first"), display=("display", "first"),
                                    minx=("minx", "min"), miny=("miny", "min"), maxx=("maxx", "max"), maxy=("maxy", "max"),
                                    length=("length", "sum"), nlinks=("name", "size")).reset_index(drop=True)
    log(f"connected street pieces: {len(agg)} ({time.time() - t0:.0f}s)")
    # merge same-name pieces whose boxes are within 60 m (dual carriageways, broken links)
    agg = agg.sort_values("name").reset_index(drop=True)
    parent = np.arange(len(agg))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for name, idx in agg.groupby("name").indices.items():
        if len(idx) < 2:
            continue
        b = agg.loc[idx, ["minx", "miny", "maxx", "maxy"]].values
        dx = np.maximum(0, np.maximum(b[:, None, 0] - b[None, :, 2], b[None, :, 0] - b[:, None, 2]))
        dy = np.maximum(0, np.maximum(b[:, None, 1] - b[None, :, 3], b[None, :, 1] - b[:, None, 3]))
        close = np.argwhere(np.triu(np.hypot(dx, dy) < 60, 1))
        for i, j in close:
            parent[find(idx[i])] = find(idx[j])
    roots = np.array([find(i) for i in range(len(agg))])
    agg["root"] = roots
    st = agg.groupby("root").agg(name=("name", "first"), display=("display", "first"), minx=("minx", "min"),
                                 miny=("miny", "min"), maxx=("maxx", "max"), maxy=("maxy", "max"),
                                 length=("length", "sum"), nlinks=("nlinks", "sum")).reset_index(drop=True)
    st["cx"] = (st["minx"] + st["maxx"]) / 2
    st["cy"] = (st["miny"] + st["maxy"]) / 2
    st.to_parquet(os.path.join(out_dir, "streets.parquet"))
    log(f"street gazetteer: {len(st)} streets, {st['name'].nunique()} distinct names ({time.time() - t0:.0f}s)")


def build_names(zip_path, out_dir, log=print):
    t0 = time.time()
    z = zipfile.ZipFile(zip_path)
    hdr = [n for n in z.namelist() if n.lower().endswith("header.csv")]
    cols = pd.read_csv(z.open(hdr[0])).columns.tolist() if hdr else None
    use = ["NAME1", "TYPE", "LOCAL_TYPE", "GEOMETRY_X", "GEOMETRY_Y", "MBR_XMIN", "MBR_YMIN", "MBR_XMAX", "MBR_YMAX",
           "POPULATED_PLACE", "DISTRICT_BOROUGH", "COUNTY_UNITARY"]
    parts = []
    for n in z.namelist():
        if not n.lower().endswith(".csv") or n in hdr or "DATA/" not in n.upper():
            continue
        d = pd.read_csv(z.open(n), header=None, names=cols, usecols=lambda c: c in use, dtype=str)
        d = d[(d["LOCAL_TYPE"].isin(PLACE_TYPES)) | (d["LOCAL_TYPE"] == "Postcode")]
        parts.append(d)
    a = pd.concat(parts, ignore_index=True)
    for c in ("GEOMETRY_X", "GEOMETRY_Y", "MBR_XMIN", "MBR_YMIN", "MBR_XMAX", "MBR_YMAX"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    pl = a[a["LOCAL_TYPE"].isin(PLACE_TYPES)].copy()
    pl["name"] = pl["NAME1"].map(norm_name)
    pl = pl.rename(columns={"NAME1": "display", "LOCAL_TYPE": "kind", "GEOMETRY_X": "x", "GEOMETRY_Y": "y",
                            "DISTRICT_BOROUGH": "district", "COUNTY_UNITARY": "county"})
    pl[["name", "display", "kind", "x", "y", "MBR_XMIN", "MBR_YMIN", "MBR_XMAX", "MBR_YMAX", "district", "county"]] \
        .reset_index(drop=True).to_parquet(os.path.join(out_dir, "places.parquet"))
    pc = a[a["LOCAL_TYPE"] == "Postcode"].copy()
    pc["pc"] = pc["NAME1"].str.upper().str.replace(" ", "", regex=False)
    pc = pc.rename(columns={"NAME1": "display", "GEOMETRY_X": "x", "GEOMETRY_Y": "y", "POPULATED_PLACE": "place"})
    pc[["pc", "display", "x", "y", "place"]].reset_index(drop=True).to_parquet(os.path.join(out_dir, "postcodes.parquet"))
    log(f"places: {len(pl)}, postcodes: {len(pc)} ({time.time() - t0:.0f}s)")


def fetch_buildings(sq, out_dir, log=print):
    """Download OS VectorMap District for one 100 km square and keep only building outlines."""
    import pyogrio
    bdir = os.path.join(out_dir, "buildings")
    os.makedirs(bdir, exist_ok=True)
    dest = os.path.join(bdir, f"{sq}.parquet")
    if os.path.exists(dest):
        return dest
    tmpzip = os.path.join(bdir, f"_{sq}.zip")
    download(VMD_URL.format(sq=sq), tmpzip, log)
    z = zipfile.ZipFile(tmpzip)
    tmp = os.path.join(bdir, f"_{sq}")
    os.makedirs(tmp, exist_ok=True)
    for n in z.namelist():
        if os.path.basename(n).startswith(f"{sq}_Building."):
            with z.open(n) as src, open(os.path.join(tmp, os.path.basename(n)), "wb") as dst:
                shutil.copyfileobj(src, dst)
    shp = os.path.join(tmp, f"{sq}_Building.shp")
    if os.path.exists(shp):
        b = pyogrio.read_dataframe(shp, columns=[])
        b["geometry"] = shapely.force_2d(b.geometry.values)
        b.to_parquet(dest)
    else:
        gpd.GeoDataFrame(geometry=[], crs="EPSG:27700").to_parquet(dest)
    shutil.rmtree(tmp, ignore_errors=True)
    os.remove(tmpzip)
    log(f"buildings for {sq} cached")
    return dest


def build_all(raw_dir, out_dir, log=print):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    roads_zip = os.path.join(raw_dir, "openroads_gb_shp.zip")
    names_zip = os.path.join(raw_dir, "opennames_gb_csv.zip")
    if not os.path.exists(roads_zip):
        download(OPENROADS_URL, roads_zip, log)
    if not os.path.exists(names_zip):
        download(OPENNAMES_URL, names_zip, log)
    named = build_roads(roads_zip, out_dir, log)
    build_streets(named, out_dir, log)
    del named
    build_names(names_zip, out_dir, log)
    open(os.path.join(out_dir, "READY"), "w").write(time.strftime("%Y-%m-%d %H:%M"))
    log("reference store ready")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/ref_gb")
    a = ap.parse_args()
    build_all(a.raw, a.out)
