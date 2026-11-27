"""Reference mapping system: road network, street-name gazetteer, buildings, places.

Built from Ordnance Survey open data (OS Open Roads + OS VectorMap District),
used under the Open Government Licence. Contains OS data (c) Crown copyright and
database right 2026.
"""
from __future__ import annotations

import glob
import os
import re
import unicodedata

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely import STRtree
from shapely.geometry import box, MultiLineString, LineString
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from rapidfuzz import process, fuzz

# --------------------------------------------------------------------------
# Name normalisation (street and place names)
# --------------------------------------------------------------------------
SUFFIX = {
    "RD": "ROAD", "ST": "STREET", "STR": "STREET", "AVE": "AVENUE", "AV": "AVENUE",
    "LN": "LANE", "LA": "LANE", "CL": "CLOSE", "CRES": "CRESCENT", "CRS": "CRESCENT",
    "DR": "DRIVE", "DRV": "DRIVE", "GDNS": "GARDENS", "GDN": "GARDENS", "GRN": "GREEN",
    "GR": "GROVE", "GRV": "GROVE", "PL": "PLACE", "SQ": "SQUARE", "TER": "TERRACE",
    "TERR": "TERRACE", "TCE": "TERRACE", "CT": "COURT", "CRT": "COURT", "PK": "PARK",
    "WY": "WAY", "HL": "HILL", "WK": "WALK", "MS": "MEWS", "PDE": "PARADE",
    "BVD": "BOULEVARD", "BLVD": "BOULEVARD", "APP": "APPROACH", "CNR": "CORNER",
}
PREFIX = {"ST": "SAINT", "GT": "GREAT", "LT": "LITTLE", "UPR": "UPPER", "LWR": "LOWER"}
DIRECTIONS = {"NORTH", "SOUTH", "EAST", "WEST", "UPPER", "LOWER"}


def norm_name(s: str | None) -> str | None:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    s = s.replace("'", "").replace("`", "").replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    toks = s.split()
    out = []
    for i, t in enumerate(toks):
        last = i == len(toks) - 1
        nxt = toks[i + 1] if not last else None
        if i == 0 and t in PREFIX and len(toks) > 1:
            t = PREFIX[t]
        elif t in SUFFIX and (last or nxt in DIRECTIONS):
            t = SUFFIX[t]
        out.append(t)
    return " ".join(out) if out else None


# Half-widths (metres) used to model kerb lines ("casings") from centrelines.
HALF_WIDTH = {
    "Motorway": 9.0, "A Road": 5.0, "B Road": 4.5, "Minor Road": 4.0,
    "Local Road": 3.5, "Local Access Road": 3.0, "Restricted Local Access Road": 2.75,
    "Secondary Access Road": 2.5,
}


POSTCODE_RE = re.compile(r"\b([A-Z]{1,2}[0-9][0-9A-Z]?)\s*([0-9][A-Z]{2})\b")
PLACE_RANK = {"City": 0, "Town": 1, "Suburban Area": 2, "Village": 3, "Other Settlement": 4, "Hamlet": 5}


class RefMap:
    """National reference map (OS open data), loaded lazily.

    The street gazetteer, places and postcodes live in memory; road geometry is read per
    10 km tile on demand (LRU cache); building outlines are fetched per 100 km square the
    first time a drawing lands there.
    """

    def __init__(self, ref_dir: str, cache_tiles: int = 600, fetch_buildings: bool = True, log=None):
        from collections import OrderedDict
        self.ref_dir = ref_dir
        self.log = log or (lambda m: None)
        self.fetch_buildings = fetch_buildings
        self.streets = pd.read_parquet(os.path.join(ref_dir, "streets.parquet"))
        self.S_b = self.streets[["minx", "miny", "maxx", "maxy"]].values
        self.name_to_iids = self.streets.reset_index().groupby("name")["index"].apply(list).to_dict()
        self.street_names = list(self.name_to_iids.keys())
        pl = pd.read_parquet(os.path.join(ref_dir, "places.parquet"))
        pl["rank"] = pl["kind"].map(PLACE_RANK).fillna(9)
        self.places = pl.sort_values("rank").reset_index(drop=True)
        self._place_idx = self.places.reset_index().groupby("name")["index"].apply(list).to_dict()
        self.place_names = list(self._place_idx.keys())
        pc = pd.read_parquet(os.path.join(ref_dir, "postcodes.parquet")).sort_values("pc")
        self._pc_keys = pc["pc"].values.astype(str)            # sorted; looked up by binary search (compact)
        self._pc_xy = pc[["x", "y"]].values
        self._pc_disp = pc["display"].values
        self._tiles = OrderedDict()
        self._cache_n = cache_tiles
        self._bld = {}
        b = self.S_b
        self.extent = (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()))

    # ---- roads (tiles) -----------------------------------------------------
    def _tile(self, key):
        if key in self._tiles:
            self._tiles.move_to_end(key)
            return self._tiles[key]
        d = os.path.join(self.ref_dir, "tiles", key)
        parts = [gpd.read_parquet(f) for f in sorted(glob.glob(os.path.join(d, "*.parquet")))] if os.path.isdir(d) else []
        g = pd.concat(parts, ignore_index=True) if parts else None
        self._tiles[key] = g
        if len(self._tiles) > self._cache_n:
            self._tiles.popitem(last=False)
        return g

    def roads_in(self, bounds, margin=1500.0):
        x0, y0, x1, y1 = bounds
        ix0, iy0 = int((x0 - margin) // 10000), int((y0 - margin) // 10000)
        ix1, iy1 = int((x1 + margin) // 10000), int((y1 + margin) // 10000)
        parts = [t for ix in range(ix0, ix1 + 1) for iy in range(iy0, iy1 + 1)
                 if (t := self._tile(f"{ix}_{iy}")) is not None]
        if not parts:
            return gpd.GeoDataFrame({"name1": [], "name": [], "function": []}, geometry=[], crs="EPSG:27700")
        g = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
        m = shapely.intersects(g.geometry.values, box(*bounds))
        return g[m]

    def street_lines(self, names, bounds):
        r = self.roads_in(bounds)
        return r[r["name"].isin(set(names))]

    # ---- buildings (per 100 km square, fetched on first use) ----------------
    def _bld_square(self, sq):
        if sq in self._bld:
            return self._bld[sq]
        f = os.path.join(self.ref_dir, "buildings", f"{sq}.parquet")
        if not os.path.exists(f) and self.fetch_buildings:
            try:
                from .build_reference import fetch_buildings
                self.log(f"Fetching building outlines for grid square {sq} (one-off)")
                fetch_buildings(sq, self.ref_dir, self.log)
            except Exception as ex:                               # offline: carry on without buildings
                self.log(f"Building outlines for {sq} unavailable ({ex}); using roads only")
        if os.path.exists(f):
            g = gpd.read_parquet(f)
            self._bld[sq] = (g, STRtree(g.geometry.values) if len(g) else None)
        else:
            self._bld[sq] = (None, None)
        return self._bld[sq]

    def buildings_in(self, bounds):
        from .build_reference import bng_square
        x0, y0, x1, y1 = bounds
        sqs = {bng_square(x, y) for x in (x0, x1) for y in (y0, y1)} - {None}
        parts = []
        for sq in sorted(sqs):
            g, tree = self._bld_square(sq)
            if g is None or tree is None:
                continue
            idx = tree.query(box(*bounds))
            parts.append(g.iloc[np.sort(idx)])
        if not parts:
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:27700")
        return pd.concat(parts, ignore_index=True)

    # ---- gazetteer ------------------------------------------------------------
    def streets_in(self, bounds):
        b = self.S_b
        m = (b[:, 2] >= bounds[0]) & (b[:, 0] <= bounds[2]) & (b[:, 3] >= bounds[1]) & (b[:, 1] <= bounds[3])
        return self.streets[m]

    def match_street(self, text: str, limit: int = 4, cutoff: float = 82):
        q = norm_name(text)
        if not q or len(q) < 4:
            return []
        res = process.extract(q, self.street_names, scorer=fuzz.ratio, limit=limit, score_cutoff=cutoff)
        return [(name, score) for name, score, _ in res]

    def match_place(self, text: str, limit: int = 3, cutoff: float = 88):
        q = norm_name(text)
        if not q or len(q) < 4:
            return []
        res = process.extract(q, self.place_names, scorer=fuzz.ratio, limit=limit, score_cutoff=cutoff)
        return [(name, score) for name, score, _ in res]

    def match_postcodes(self, text: str):
        out = []
        for a, b in POSTCODE_RE.findall(str(text).upper()):
            k = a + b
            i = int(np.searchsorted(self._pc_keys, k))
            if i < len(self._pc_keys) and self._pc_keys[i] == k:
                out.append(dict(pc=str(self._pc_disp[i]), x=float(self._pc_xy[i, 0]), y=float(self._pc_xy[i, 1])))
        return out

    def instances(self, name: str):
        return self.streets.loc[self.name_to_iids.get(name, [])]

    def place_points(self, name: str):
        idx = self._place_idx.get(name, [])
        d = self.places.loc[idx]
        return gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["x"], d["y"]), crs="EPSG:27700")

    # ---- sampling helpers for registration --------------------------------
    def sample_centrelines(self, bounds, step=2.0, functions=None):
        r = self.roads_in(bounds)
        if functions is not None:
            r = r[r["function"].isin(functions)]
        return sample_lines(r.geometry.values, step)

    def casing_lines(self, bounds, width_scale=1.0):
        r = self.roads_in(bounds)
        if len(r) == 0:
            return []
        hw = r["function"].map(HALF_WIDTH).fillna(3.0).values * width_scale
        polys = shapely.buffer(r.geometry.values, hw, quad_segs=4, cap_style="flat", join_style="round")
        merged = shapely.union_all(polys)
        bnd = shapely.boundary(merged)
        return list(getattr(bnd, "geoms", [bnd]))

    def building_lines(self, bounds):
        b = self.buildings_in(bounds)
        return list(shapely.boundary(b.geometry.values)) if len(b) else []


def sample_lines(geoms, step=2.0):
    """Sample points (and unit direction) every `step` metres along line geometries."""
    pts, dirs = [], []
    for g in geoms:
        parts = getattr(g, "geoms", [g])
        for ln in parts:
            if ln.is_empty or ln.length < step:
                continue
            c = np.asarray(ln.coords)[:, :2]
            seg = np.diff(c, axis=0)
            sl = np.hypot(seg[:, 0], seg[:, 1])
            keep = sl > 1e-6
            c0, seg, sl = c[:-1][keep], seg[keep], sl[keep]
            if len(sl) == 0:
                continue
            cum = np.concatenate([[0], np.cumsum(sl)])
            d = np.arange(0, cum[-1], step)
            k = np.clip(np.searchsorted(cum, d, side="right") - 1, 0, len(sl) - 1)
            t = (d - cum[k]) / sl[k]
            p = c0[k] + seg[k] * t[:, None]
            u = seg[k] / sl[k][:, None]
            pts.append(p)
            dirs.append(u)
    if not pts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.vstack(pts), np.vstack(dirs)


