"""Street-address look-up for US sheets, from the Census TIGER/Line address ranges (public domain).

A sheet that states an address ("3735 BROOKLYN AVE NE") says where it is even when its street names are missing or
blanked out. TIGER's ADDRFEAT layer gives, for each stretch of a street, the house numbers on its left and right;
the address is placed along the stretch in proportion. Good to a lot or two: a starting point, not a survey.

Each county's ranges are downloaded on first use (5-10 MB) and kept beside the reference store.
"""
import math
import os
import re
import zipfile

import numpy as np

ADDR = re.compile(r"^\s*(\d{1,6})\s+((?:\d+(?:ST|ND|RD|TH)\b|[A-Z])[A-Z0-9 .']{3,}?)\s*$", re.I)
TYPE = re.compile(r"\b(ST|STREET|AVE|AVENUE|RD|ROAD|DR|DRIVE|LN|LANE|CT|COURT|BLVD|BOULEVARD|WAY|PL|PLACE|CIR|TRL|TRAIL|PKWY|HWY)\b", re.I)
YEAR = 2024


def parse(text):
    """'3735 BROOKLYN AVE NE' -> (3735, 'BROOKLYN AVE NE'), or None."""
    m = ADDR.match(text or "")
    if not m or not TYPE.search(m.group(2)):
        return None
    return int(m.group(1)), m.group(2).strip()


def _county_ranges(R, county, log=print):
    """Address ranges of one county as a GeoDataFrame in the store's grid, with normalised street names."""
    import geopandas as gpd
    from .build_us import STATES, _download as fetch
    cache = getattr(R, "_addr_cache", None)
    if cache is None:
        cache = R._addr_cache = {}
    if county in cache:
        return cache[county]
    d = os.path.join(R.ref_dir, "addr")
    os.makedirs(d, exist_ok=True)
    pq = os.path.join(d, f"{county}.parquet")
    g = None
    if os.path.exists(pq):
        g = gpd.read_parquet(pq)
    else:
        try:
            fips = STATES[R.meta["state"]][0]
            name = f"tl_{YEAR}_{fips}{county}_addrfeat"
            z = os.path.join(d, name + ".zip")
            fetch(f"https://www2.census.gov/geo/tiger/TIGER{YEAR}/ADDRFEAT/{name}.zip", z, log)
            g = gpd.read_file(f"zip://{z}")[["FULLNAME", "LFROMHN", "LTOHN", "RFROMHN", "RTOHN", "geometry"]]
            g = g[g["FULLNAME"].notna()].to_crs(R.crs)
            g["name"] = [R.norm(n) or "" for n in g["FULLNAME"]]
            for c in ("LFROMHN", "LTOHN", "RFROMHN", "RTOHN"):
                g[c] = [int(v) if isinstance(v, str) and v.isdigit() else -1 for v in g[c]]
            g = g.drop(columns=["FULLNAME"]).reset_index(drop=True)
            g.to_parquet(pq)
            os.remove(z)
        except Exception as ex:                          # no network, or a county without the layer
            log(f"address ranges for county {county} unavailable ({ex})")
            g = None
    cache[county] = g
    return g


def _counties_of(R, name, cap=8):
    """Counties (3-digit codes) in which a street of this name runs, nearest tiles first."""
    out = []
    st = R.streets
    for iid in list(R.name_to_iids.get(name, []))[:40]:
        row = st.iloc[iid] if hasattr(st, "iloc") else None
        if row is None:
            continue
        tdir = os.path.join(R.ref_dir, "tiles", f"{int(row['cx'] // 10000)}_{int(row['cy'] // 10000)}")
        if os.path.isdir(tdir):
            for f in os.listdir(tdir):
                c = f.split(".")[0]
                if c not in out:
                    out.append(c)
    return out[:cap]


def geocode(R, number, street, log=print):
    """World points (store grid) for a house number on a street: [(x, y)], possibly several (the same address in
    different towns). Empty when the street or the number is not in the ranges."""
    if getattr(R, "region", "") != "us":
        return []
    ms = [n for n, sc in R.match_street(street, limit=3, cutoff=92) if sc >= 96]
    pts = []
    for nm in ms:
        for county in _counties_of(R, nm):
            g = _county_ranges(R, county, log)
            if g is None or not len(g):
                continue
            for _, r in g[g["name"] == nm].iterrows():
                for a, b in ((r["LFROMHN"], r["LTOHN"]), (r["RFROMHN"], r["RTOHN"])):
                    if a < 0 or b < 0 or not (min(a, b) <= number <= max(a, b)) or (a % 2) != (number % 2):
                        continue
                    f = 0.5 if a == b else (number - a) / (b - a)
                    geom = r.geometry
                    if geom.geom_type == "MultiLineString":
                        geom = max(geom.geoms, key=lambda q: q.length)
                    p = geom.interpolate(f, normalized=True)
                    pts.append((float(p.x), float(p.y)))
                    break
    # one point per place: merge points of the same block
    out = []
    for p in pts:
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 150 for q in out):
            out.append(p)
    return out


def sheet_addresses(R, texts, log=print):
    """Addresses written on a sheet, geocoded: [(W point of the label, world point, 'label text')]. Only addresses
    that resolve to a single place are returned: an address found in several towns says nothing by itself."""
    seen, out = set(), []
    for t in texts or []:
        a = parse(t.text)
        if not a or a in seen:
            continue
        seen.add(a)
        if len(seen) > 12:                               # a parcel map: the address vote handles those
            return []
        pts = geocode(R, a[0], a[1], log)
        if len(pts) == 1:
            out.append((np.array([t.cx, t.cy], float), np.array(pts[0], float), t.text.strip()))
    return out
