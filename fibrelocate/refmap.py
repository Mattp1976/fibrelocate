"""Reference mapping system: road network, street-name gazetteer, buildings, places.

UK stores are built from Ordnance Survey open data (OS Open Roads, OS Open Names, OS
VectorMap District) under the Open Government Licence: contains OS data (c) Crown
copyright and database right 2026. US stores are built from Census TIGER/Line (public
domain). A store's meta.json names its region; see regions.py for what differs.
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


# Half-widths (metres) used to model kerb lines ("casings") from centrelines (UK; US in regions.py).
from .regions import HALF_WIDTH_GB as HALF_WIDTH  # noqa: E402
from .regions import profile, norm_name_us, place_queries_us, ZIP_STRICT, ZIP_ANY, transformer  # noqa: E402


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
        import json
        self.ref_dir = ref_dir
        self.log = log or (lambda m: None)
        mp = os.path.join(ref_dir, "meta.json")
        self.meta = json.load(open(mp)) if os.path.exists(mp) else {}
        self.prof = profile(self.meta)
        self.region = self.prof["region"]
        self.crs = self.prof["crs"]
        self.export_crs = self.prof["export_crs"]
        self.half_width = self.prof["half_width"]
        self.postcode_radius = self.prof["postcode_radius"]
        self.place_radius = self.prof["place_radius"]
        self.has_buildings = bool(self.prof["buildings"])
        self.norm = norm_name_us if self.region == "us" else norm_name
        self.fetch_buildings = fetch_buildings and self.has_buildings
        self.to_wgs84 = transformer(self.crs, "EPSG:4326")
        self.from_wgs84 = transformer("EPSG:4326", self.crs)
        self.streets = pd.read_parquet(os.path.join(ref_dir, "streets.parquet"))
        self.S_b = self.streets[["minx", "miny", "maxx", "maxy"]].values
        self.name_to_iids = self.streets.reset_index().groupby("name")["index"].apply(list).to_dict()
        self.street_names = list(self.name_to_iids.keys())
        pl = pd.read_parquet(os.path.join(ref_dir, "places.parquet"))
        pl["rank"] = pl["kind"].map(self.prof["place_rank"]).fillna(9)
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
            return gpd.GeoDataFrame({"name1": [], "name": [], "function": []}, geometry=[], crs=self.crs)
        g = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
        m = shapely.intersects(g.geometry.values, box(*bounds))
        return g[m]

    def street_lines(self, names, bounds):
        r = self.roads_in(bounds)
        return r[has_name(r, names)]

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
        if not self.has_buildings:
            return gpd.GeoDataFrame(geometry=[], crs=self.crs)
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
            return gpd.GeoDataFrame(geometry=[], crs=self.crs)
        return pd.concat(parts, ignore_index=True)

    # ---- gazetteer ------------------------------------------------------------
    def streets_in(self, bounds):
        b = self.S_b
        m = (b[:, 2] >= bounds[0]) & (b[:, 0] <= bounds[2]) & (b[:, 3] >= bounds[1]) & (b[:, 1] <= bounds[3])
        return self.streets[m]

    def match_street(self, text: str, limit: int = 4, cutoff: float = 82):
        q = self.norm(text)
        if not q or len(q) < 4:
            return []
        res = process.extract(q, self.street_names, scorer=fuzz.ratio, limit=limit, score_cutoff=cutoff)
        out = {name: score for name, score, _ in res}
        if self.region == "us":                 # "N Picadilly Rd" on the sheet, plain "Picadilly Road" in TIGER
            m = re.match(r"^(NORTH|SOUTH|EAST|WEST|NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST) (.{4,})$", q)
            if m and len(m.group(2).split()) >= 2 and m.group(2) in self.name_to_iids:
                out[m.group(2)] = max(out.get(m.group(2), 0), 96.0)
            top = sorted(out.items(), key=lambda kv: -kv[1])[:limit]
            # "Maxwell Pl" on the sheet, "East Maxwell Place" in TIGER (gridded cities prefix every street, drawings
            # often do not): the prefixed forms of a name that matched outright are the same street name
            extra = []
            if not m:
                for name, sc in top:
                    if sc >= 97:
                        for d in ("NORTH", "SOUTH", "EAST", "WEST", "NORTHEAST", "NORTHWEST", "SOUTHEAST", "SOUTHWEST"):
                            v = f"{d} {name}"
                            if v in self.name_to_iids and out.get(v, 0) < 96.0:
                                extra.append((v, 96.0))
            if not top and not m and len(q.split()) >= 2:
                for d in ("NORTH", "SOUTH", "EAST", "WEST"):
                    v = f"{d} {q}"
                    if v in self.name_to_iids:
                        extra.append((v, 96.0))
            if not top and not extra:
                # "Talkeetna Spur Rd" on the sheet, "S Talkeetna Spr" in TIGER: a road known by its name without the
                # street type, with or without a direction (TIGER abbreviates Spur as Spr)
                mt = re.match(r"^(.{5,}) (ROAD|STREET|AVENUE|DRIVE|HIGHWAY|LANE|WAY|BOULEVARD)$", q)
                if mt and len(mt.group(1).split()) >= 2:
                    for base in dict.fromkeys((mt.group(1), re.sub(r"\bSPUR$", "SPR", mt.group(1)))):
                        for d in ("", "NORTH ", "SOUTH ", "EAST ", "WEST "):
                            if d + base in self.name_to_iids:
                                extra.append((d + base, 95.0))
            got = {n for n, _ in extra}
            return [t for t in top if t[0] not in got] + extra
        return sorted(out.items(), key=lambda kv: -kv[1])[:limit]

    def match_place(self, text: str, limit: int = 3, cutoff: float = 88):
        qs = place_queries_us(text) if self.region == "us" else [norm_name(text)]
        best = {}
        for k, q in enumerate(qs):
            if not q or len(q) < 4:
                continue
            if k > 0 and any(v >= 99.5 for v in best.values()):     # written form matched exactly ("Union City")
                break
            for name, score, _ in process.extract(q, self.place_names, scorer=fuzz.ratio, limit=limit, score_cutoff=cutoff):
                best[name] = max(best.get(name, 0), score)
        return sorted(best.items(), key=lambda kv: -kv[1])[:limit]

    def match_postcodes(self, text: str, hint: bool = False):
        out = []
        if self.region == "us":
            t = str(text).upper()
            for z in (ZIP_ANY if hint else ZIP_STRICT).findall(t):
                i = int(np.searchsorted(self._pc_keys, z))
                if i < len(self._pc_keys) and self._pc_keys[i] == z:
                    out.append(dict(pc=str(self._pc_disp[i]), x=float(self._pc_xy[i, 0]), y=float(self._pc_xy[i, 1])))
            return out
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
        return gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["x"], d["y"]), crs=self.crs)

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
        hw = r["function"].map(self.half_width).fillna(3.0).values * width_scale
        polys = shapely.buffer(r.geometry.values, hw, quad_segs=4, cap_style="flat", join_style="round")
        merged = shapely.union_all(polys)
        bnd = shapely.boundary(merged)
        return list(getattr(bnd, "geoms", [bnd]))

    def building_lines(self, bounds):
        b = self.buildings_in(bounds)
        return list(shapely.boundary(b.geometry.values)) if len(b) else []


def has_name(roads, names):
    """Boolean mask: road rows carrying any of `names` (US rows carry all their names in 'names')."""
    want = set(names)
    if "names" in roads.columns:
        return roads["names"].fillna("").map(lambda s: any(n in want for n in s.split("|"))).values.astype(bool)
    return roads["name"].isin(want).values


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


