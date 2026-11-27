"""Build a US state reference store from Census TIGER/Line 2024 (public domain).

  data/ref_us_nj/tiles/<ix>_<iy>/<county>.parquet   road centrelines by 10 km tile (lazy-loaded)
  data/ref_us_nj/streets.parquet                    street instances (same name, connected): the gazetteer
  data/ref_us_nj/places.parquet                     municipalities, cities and communities (Census gazetteer)
  data/ref_us_nj/postcodes.parquet                  ZIP code (ZCTA) centroids
  data/ref_us_nj/meta.json                          region, coordinate systems, attribution

Every road keeps all its names: the primary TIGER name, the alternates from the
feature-names table ("Main St" is also "State Rte 24") and the names people use for
numbered routes ("Route 202" for US 202), so a label written any of those ways matches.

Run:  python -m fibrelocate.build_us --state NJ --raw data/raw_us --out data/ref_us_nj
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.ops import substring

from .regions import US_FUNCTION, US_STATES, norm_name_us, norm_place_us, route_aliases, strip_lsad, state_plane_for, utm_for
from .build_reference import build_streets, tile_key, TILE

TIGER = "https://www2.census.gov/geo/tiger/TIGER2024"
GAZ = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer"


def _state_entry(st):
    """(state FIPS, name, internal metric CRS, default export CRS, export units, export CRS name).
    Internal grid: NJ State Plane in metres (the first store built), otherwise NAD83 UTM for the state's centre
    (conformal: shapes and local scale hold, which is what the fit needs). Exports pick the State Plane zone
    for each drawing's own location."""
    fips, name, lat, lon, _ = US_STATES[st]
    if st == "NJ":
        return (fips, name, "EPSG:32111", "EPSG:3424", "ftUS", "NAD83 / New Jersey State Plane (US ft)")
    sp = state_plane_for(lon, lat)
    crs = utm_for(lon, lat)
    if sp:
        return (fips, name, crs, sp[0], sp[2], sp[1])
    return (fips, name, crs, crs, "m", f"NAD83 / UTM ({crs})")


class _States(dict):
    def __missing__(self, st):
        if st not in US_STATES:
            raise KeyError(st)
        self[st] = _state_entry(st)
        return self[st]


# USPS code -> entry, computed on first use
STATES = _States()
MAX_PIECE = 500.0          # long TIGER features are cut so every tile loads what passes through it


def _download(url, path, log=print, tries=4):
    import urllib.request
    for k in range(tries):
        try:
            tmp = path + ".part"
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            os.replace(tmp, path)
            return
        except Exception as ex:                      # census.gov drops connections now and then
            if k == tries - 1:
                raise
            log(f"  retrying {os.path.basename(path)} ({ex})")
            time.sleep(3 * (k + 1))


def _gaz(zip_path):
    z = zipfile.ZipFile(zip_path)
    n = [m for m in z.namelist() if m.endswith(".txt")][0]
    d = pd.read_csv(z.open(n), sep="\t", dtype=str)
    d.columns = [c.strip() for c in d.columns]
    for c in ("INTPTLAT", "INTPTLONG"):
        d[c] = pd.to_numeric(d[c].str.strip(), errors="coerce")
    return d


def _gaz_path(raw_dir, name):
    """National gazetteers are shared by every state build: keep them beside the per-state folders."""
    d = os.path.join(os.path.dirname(os.path.abspath(raw_dir)), "_gaz") if os.path.basename(os.path.abspath(raw_dir)) in US_STATES \
        else raw_dir
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def counties(state, raw_dir, log=print):
    fips = STATES[state][0]
    cz = _gaz_path(raw_dir, "2024_Gaz_cousubs_national.zip")
    if not os.path.exists(cz):
        _download(f"{GAZ}/2024_Gaz_cousubs_national.zip", cz, log)
    g = _gaz(cz)
    return sorted({x[2:5] for x in g["GEOID"] if x.startswith(fips)})


def download_state(state, raw_dir, log=print):
    os.makedirs(raw_dir, exist_ok=True)
    fips = STATES[state][0]
    cs = counties(state, raw_dir, log)
    log(f"downloading TIGER/Line roads for {len(cs)} {STATES[state][1]} counties ...")
    for n, c in enumerate(cs):
        for kind in ("roads", "featnames"):
            f = f"tl_2024_{fips}{c}_{kind}.zip"
            p = os.path.join(raw_dir, f)
            if not os.path.exists(p):
                _download(f"{TIGER}/{kind.upper()}/{f}", p, log)
        if (n + 1) % 25 == 0:
            log(f"  {n + 1} of {len(cs)} counties downloaded")
    for g in ("2024_Gaz_place_national.zip", "2024_Gaz_zcta_national.zip"):
        p = _gaz_path(raw_dir, g)
        if not os.path.exists(p):
            _download(f"{GAZ}/{g}", p, log)
    return cs


def _node_ids(xy):
    q = np.round(np.asarray(xy) * 2.0).astype(np.int64)        # 0.5 m grid
    return q[:, 0] * 10_000_000_000 + q[:, 1]


def _pieces(geom):
    L = geom.length
    if L <= MAX_PIECE * 1.6:
        return [geom]
    n = int(math.ceil(L / MAX_PIECE))
    return [substring(geom, L * i / n, L * (i + 1) / n) for i in range(n)]


def build_county(state, c, raw_dir, out_dir, crs, log=print):
    import pyogrio
    fips = STATES[state][0]
    roads = pyogrio.read_dataframe(f"zip://{os.path.join(raw_dir, f'tl_2024_{fips}{c}_roads.zip')}")
    roads = roads[roads["MTFCC"].isin(US_FUNCTION.keys()) & roads.geometry.notna()].to_crs(crs)
    fn = pyogrio.read_dataframe(f"zip://{os.path.join(raw_dir, f'tl_2024_{fips}{c}_featnames.zip')}",
                                read_geometry=False, columns=["TLID", "FULLNAME", "LINEARID", "PAFLAG"])
    prim = fn[fn["PAFLAG"] == "P"].set_index("TLID")["LINEARID"]
    alt = fn[(fn["PAFLAG"] == "A") & fn["FULLNAME"].notna()]
    alt = alt.assign(PLID=alt["TLID"].map(prim)).dropna(subset=["PLID"])
    alt_by_lid = alt.groupby("PLID")["FULLNAME"].apply(lambda s: list(dict.fromkeys(s))).to_dict()

    rows, named = [], []
    cache = {}

    def nn(s):
        if s not in cache:
            cache[s] = norm_name_us(s)
        return cache[s]
    for lid, full, mtfcc, geom in zip(roads["LINEARID"].values, roads["FULLNAME"].values, roads["MTFCC"].values,
                                      shapely.force_2d(roads.geometry.values)):
        disp = [full] if isinstance(full, str) else []
        disp += [a for a in alt_by_lid.get(lid, []) if a not in disp]
        names, shown = [], {}
        for d in disp:
            k = nn(d)
            if k and k not in names:
                names.append(k)
                shown[k] = d
        for k in list(names):
            for a in route_aliases(k):
                if a not in names:
                    names.append(a)
                    shown[a] = shown[k]
        parts = getattr(geom, "geoms", [geom])
        for part in parts:
            for p in _pieces(part):
                if p.is_empty or p.length < 0.5:
                    continue
                cc = np.asarray(p.coords)
                s_id, e_id = _node_ids(cc[[0, -1]])
                rows.append((lid, disp[0] if disp else None, names[0] if names else None, "|".join(names),
                             US_FUNCTION[mtfcc], mtfcc, s_id, e_id, p))
                if names:
                    b = p.bounds
                    for k in names:
                        named.append((k, shown[k], s_id, e_id, b[0], b[1], b[2], b[3], p.length))
    df = gpd.GeoDataFrame(rows, columns=["identifier", "name1", "name", "names", "function", "mtfcc", "startNode",
                                         "endNode", "geometry"], geometry="geometry", crs=crs)
    mid = shapely.line_interpolate_point(df.geometry.values, 0.5, normalized=True)
    df["_t"] = [tile_key(a, b) for a, b in zip(np.floor(shapely.get_x(mid) / TILE), np.floor(shapely.get_y(mid) / TILE))]
    for t, part in df.groupby("_t"):
        d = os.path.join(out_dir, "tiles", t)
        os.makedirs(d, exist_ok=True)
        part.drop(columns="_t").to_parquet(os.path.join(d, f"{c}.parquet"))
    nm = pd.DataFrame(named, columns=["name", "display", "s", "e", "minx", "miny", "maxx", "maxy", "length"])
    return nm, len(df), df.total_bounds


def build_places(state, raw_dir, out_dir, crs, bounds, log=print):
    from .regions import transformer
    fips = STATES[state][0]
    tf = transformer("EPSG:4269", crs)
    cs = _gaz(_gaz_path(raw_dir, "2024_Gaz_cousubs_national.zip"))
    cs = cs[cs["GEOID"].str.startswith(fips) & ~cs["NAME"].str.contains("not defined", case=False)]
    pl = _gaz(_gaz_path(raw_dir, "2024_Gaz_place_national.zip"))
    pl = pl[pl["GEOID"].str.startswith(fips)]
    a = pd.DataFrame(dict(display=cs["NAME"].map(strip_lsad), kind="Municipality",
                          lat=cs["INTPTLAT"], lon=cs["INTPTLONG"]))
    is_cdp = pl["NAME"].str.endswith(" CDP")
    b = pd.DataFrame(dict(display=pl["NAME"].map(strip_lsad), kind=np.where(is_cdp, "Community", "City"),
                          lat=pl["INTPTLAT"], lon=pl["INTPTLONG"]))
    P = pd.concat([a, b], ignore_index=True).dropna(subset=["lat", "lon"])
    P["x"], P["y"] = tf.transform(P["lon"].values, P["lat"].values)
    P["name"] = P["display"].map(norm_place_us)
    P = P.dropna(subset=["name"])
    # an incorporated place that is also the municipality (NJ boroughs, cities) appears once
    P["_r"] = P["kind"].map({"Municipality": 0, "City": 1, "Community": 2})
    P = P.sort_values("_r")
    keep, seen = [], {}
    for i, r in P.iterrows():
        prev = seen.get(r["name"], [])
        if any(math.hypot(r["x"] - x, r["y"] - y) < 2500 for x, y in prev):
            continue
        seen.setdefault(r["name"], []).append((r["x"], r["y"]))
        keep.append(i)
    P = P.loc[keep]
    P[["name", "display", "kind", "x", "y"]].reset_index(drop=True).to_parquet(os.path.join(out_dir, "places.parquet"))
    # ZIP codes (ZCTA internal points) within reach of the state
    z = _gaz(_gaz_path(raw_dir, "2024_Gaz_zcta_national.zip"))
    z["x"], z["y"] = tf.transform(z["INTPTLONG"].values, z["INTPTLAT"].values)
    x0, y0, x1, y1 = bounds
    m = (z["x"] > x0 - 5000) & (z["x"] < x1 + 5000) & (z["y"] > y0 - 5000) & (z["y"] < y1 + 5000)
    Z = z[m].copy()
    Z["pc"] = Z["GEOID"].str.strip()
    Z["display"] = Z["pc"]
    Z["place"] = ""
    Z[["pc", "display", "x", "y", "place"]].reset_index(drop=True).to_parquet(os.path.join(out_dir, "postcodes.parquet"))
    log(f"places: {len(P)}, ZIP codes: {len(Z)}")


def build_state(state, raw_dir, out_dir, log=print):
    t0 = time.time()
    fips, label, crs, xcrs, xunits, xname = STATES[state]
    os.makedirs(out_dir, exist_ok=True)
    cs = download_state(state, raw_dir, log)
    shutil.rmtree(os.path.join(out_dir, "tiles"), ignore_errors=True)
    named, total, bb = [], 0, []
    for c in cs:
        nm, n, b = build_county(state, c, raw_dir, out_dir, crs, log)
        named.append(nm)
        total += n
        bb.append(b)
        if len(named) % 25 == 0:
            log(f"  {len(named)} of {len(cs)} counties built")
    log(f"road pieces: {total} in {time.time() - t0:.0f}s")
    named = pd.concat(named, ignore_index=True)
    build_streets(named, out_dir, log)
    bb = np.array(bb)
    bounds = (bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max())
    build_places(state, raw_dir, out_dir, crs, bounds, log)
    meta = dict(region="us", state=state, label=label, crs=crs, export_crs=xcrs, export_units=xunits, export_name=xname,
                coord_cols=["easting_ft", "northing_ft"] if xunits in ("ftUS", "ft") else ["easting", "northing"],
                buildings=False, built=time.strftime("%Y-%m-%d %H:%M"),
                attribution="Road, place and ZIP data: US Census Bureau TIGER/Line 2024 (public domain)")
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    open(os.path.join(out_dir, "READY"), "w").write(time.strftime("%Y-%m-%d %H:%M"))
    log(f"{label} reference store ready ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="NJ")
    ap.add_argument("--raw", default="data/raw_us")
    ap.add_argument("--out", default="data/ref_us_nj")
    a = ap.parse_args()
    build_state(a.state, a.raw, a.out)
