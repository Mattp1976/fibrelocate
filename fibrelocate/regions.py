"""Region profiles: what differs between the UK (Ordnance Survey) and US (Census TIGER/Line) builds.

A reference store says which region it is in its meta.json. Everything region-specific
the pipeline needs hangs off the profile: name normalisation, road widths for the kerb
model, place and postcode handling, coordinate systems for export, and kit names.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# kit and route names shown to people (codes stay the same everywhere)
# ---------------------------------------------------------------------------
TYPE_NAMES = {
    "gb": {"CAB": "Cabinet", "CH": "Chamber", "POLE": "Pole", "SC": "Splice closure", "DP": "Distribution point",
           "UG": "Underground route", "OH": "Overhead route"},
    "us": {"CAB": "Hub / cabinet (FDH)", "CH": "Handhole / vault", "POLE": "Pole", "SC": "Splice case",
           "DP": "Terminal (MST / pedestal)", "UG": "Underground (conduit / bore)", "OH": "Aerial (strand)"},
}

# half-widths (metres) of the carriageway / pavement, for the kerb-line ("casing") model
HALF_WIDTH_GB = {
    "Motorway": 9.0, "A Road": 5.0, "B Road": 4.5, "Minor Road": 4.0,
    "Local Road": 3.5, "Local Access Road": 3.0, "Restricted Local Access Road": 2.75,
    "Secondary Access Road": 2.5,
}
HALF_WIDTH_US = {
    "Primary Road": 12.0, "Secondary Road": 7.0, "Local Road": 5.0, "Ramp": 4.5, "Service Drive": 3.5,
    "Alley": 2.5, "Private Road": 3.0, "Vehicular Trail": 2.5,
}
# TIGER MTFCC road classes kept in the reference (footpaths, parking aisles etc. are left out)
US_FUNCTION = {"S1100": "Primary Road", "S1200": "Secondary Road", "S1400": "Local Road", "S1500": "Vehicular Trail",
               "S1630": "Ramp", "S1640": "Service Drive", "S1730": "Alley", "S1740": "Private Road"}

PROFILES = {
    "gb": dict(
        region="gb", label="United Kingdom", crs="EPSG:27700", export_crs="EPSG:27700", export_units="m",
        export_name="British National Grid", coord_cols=("easting", "northing"), half_width=HALF_WIDTH_GB,
        place_rank={"City": 0, "Town": 1, "Suburban Area": 2, "Village": 3, "Other Settlement": 4, "Hamlet": 5},
        main_place_kinds=("City", "Town", "Suburban Area", "Village"), postcode_name="postcode",
        postcode_radius=1500.0, place_radius=2500.0, buildings=True,
        attribution="Contains OS data (c) Crown copyright and database right 2026",
        view=dict(lat=52.6, lng=-1.5, zoom=7), hint_example="Rugby or CV21 3BH"),
    "us": dict(
        region="us", label="United States", crs="EPSG:32111", export_crs="EPSG:3424", export_units="ftUS",
        export_name="NAD83 / New Jersey State Plane (US ft)", coord_cols=("easting_ft", "northing_ft"),
        half_width=HALF_WIDTH_US, place_rank={"City": 0, "Municipality": 1, "Community": 3},
        main_place_kinds=("City", "Municipality", "Community"), postcode_name="ZIP code",
        postcode_radius=3500.0, place_radius=4000.0, buildings=False,
        attribution="Road, place and ZIP data: US Census Bureau TIGER/Line 2024 (public domain)",
        view=dict(lat=40.15, lng=-74.6, zoom=8), hint_example="Morristown, NJ or 07960"),
}


def profile(meta: dict | None) -> dict:
    meta = meta or {}
    p = dict(PROFILES[meta.get("region", "gb")])
    p.update({k: v for k, v in meta.items() if k in p or k in ("state", "built")})
    return p


# ---------------------------------------------------------------------------
# US name normalisation (USPS Publication 28 abbreviations, numbered routes)
# ---------------------------------------------------------------------------
US_SUFFIX = {
    "ALY": "ALLEY", "ANX": "ANNEX", "ARC": "ARCADE", "AVE": "AVENUE", "AV": "AVENUE", "AVN": "AVENUE", "AVNUE": "AVENUE",
    "BCH": "BEACH", "BLVD": "BOULEVARD", "BLV": "BOULEVARD", "BND": "BEND", "BR": "BRANCH", "BRG": "BRIDGE",
    "BRK": "BROOK", "BYP": "BYPASS", "CIR": "CIRCLE", "CIRC": "CIRCLE", "CMN": "COMMON", "COR": "CORNER",
    "CRES": "CRESCENT", "CRK": "CREEK", "CRSE": "COURSE", "CSWY": "CAUSEWAY", "CT": "COURT", "CTR": "CENTER",
    "CTS": "COURTS", "CV": "COVE", "DR": "DRIVE", "DRV": "DRIVE", "EST": "ESTATE", "ESTS": "ESTATES",
    "EXPY": "EXPRESSWAY", "EXPWY": "EXPRESSWAY", "EXT": "EXTENSION", "FLD": "FIELD", "FLDS": "FIELDS",
    "FRST": "FOREST", "FWY": "FREEWAY", "GDN": "GARDEN", "GDNS": "GARDENS", "GLN": "GLEN", "GRN": "GREEN",
    "GRV": "GROVE", "HBR": "HARBOR", "HL": "HILL", "HLS": "HILLS", "HOLW": "HOLLOW", "HTS": "HEIGHTS",
    "HWY": "HIGHWAY", "IS": "ISLAND", "JCT": "JUNCTION", "KNL": "KNOLL", "LK": "LAKE", "LKS": "LAKES",
    "LN": "LANE", "LNDG": "LANDING", "MDW": "MEADOW", "MDWS": "MEADOWS", "ML": "MILL", "MNR": "MANOR",
    "MTN": "MOUNTAIN", "PK": "PARK", "PKWY": "PARKWAY", "PKY": "PARKWAY", "PL": "PLACE", "PLZ": "PLAZA",
    "PNE": "PINE", "PNES": "PINES", "PT": "POINT", "RD": "ROAD", "RDG": "RIDGE", "SHR": "SHORE",
    "SPG": "SPRING", "SPGS": "SPRINGS", "SQ": "SQUARE", "ST": "STREET", "STR": "STREET", "STA": "STATION",
    "TER": "TERRACE", "TERR": "TERRACE", "TPKE": "TURNPIKE", "TPK": "TURNPIKE", "TRCE": "TRACE", "TRL": "TRAIL",
    "VIS": "VISTA", "VLG": "VILLAGE", "VLY": "VALLEY", "VW": "VIEW", "WY": "WAY", "XING": "CROSSING",
}
US_FULL_TYPES = set(US_SUFFIX.values()) | {"WAY", "RUN", "WALK", "PATH", "ROW", "LOOP", "OVAL", "PASS", "PIKE"}
US_DIR = {"N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST", "NE": "NORTHEAST", "NW": "NORTHWEST",
          "SE": "SOUTHEAST", "SW": "SOUTHWEST"}
US_DIR_FULL = set(US_DIR.values())
US_QUAL = {"ALT", "BUS", "BYP", "EXT", "SPUR", "CONN", "TRUCK", "OLD"}
US_PREFIX = {"ST": "SAINT", "MT": "MOUNT", "FT": "FORT", "PT": "POINT"}
ORDINAL_WORDS = {"FIRST": "1ST", "SECOND": "2ND", "THIRD": "3RD", "FOURTH": "4TH", "FIFTH": "5TH", "SIXTH": "6TH",
                 "SEVENTH": "7TH", "EIGHTH": "8TH", "NINTH": "9TH", "TENTH": "10TH", "ELEVENTH": "11TH",
                 "TWELFTH": "12TH"}
BOUND = {"WB", "EB", "NB", "SB", "WESTBOUND", "EASTBOUND", "NORTHBOUND", "SOUTHBOUND"} | US_DIR_FULL | set(US_DIR)

# numbered routes: TIGER writes "State Rte 24", "US Hwy 202", "Co Rd 513", "I- 287"; drawings write
# "RT 24", "NJ-24", "ROUTE 202", "CR 513", "I-287". Everything maps to one canonical form.
_ROUTE_PATTERNS = [
    (re.compile(r"^(?:I|IH|INTERSTATE)\s*(\d{1,3})\b(.*)$"), "I {}"),
    (re.compile(r"^(?:US|U S)\s*(?:HWY|HIGHWAY|RTE|RT|ROUTE)?\s*(\d{1,3}[A-Z]?)\b(.*)$"), "US {}"),
    (re.compile(r"^(?:CO|COUNTY|CNTY)\s*(?:RD|ROAD|RTE|RT|ROUTE|HWY|HIGHWAY)?\s*(\d{1,4}[A-Z]?)\b(.*)$"), "COUNTY {}"),
    (re.compile(r"^(?:CR|C R)\s*(\d{1,4}[A-Z]?)\b(.*)$"), "COUNTY {}"),
    (re.compile(r"^(?:STATE\s*(?:RTE|RT|ROUTE|HWY|HIGHWAY|RD|ROAD)?|NJ|N J|SR|RTE|RT|ROUTE|HWY|HIGHWAY)\s*(\d{1,3}[A-Z]?)\b(.*)$"),
     "ROUTE {}"),
    # any state's own highways: "NC Highway 16", "WI-73", "TX SH 6", "PA RT 100"
    (re.compile(r"^(?:A[KLRZ]|C[AT]|DE|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|N[CDEHMVY]|O[HKR]|PA|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY])"
                r"\s*(?:STATE\s*)?(?:HWY|HIGHWAY|RTE|RT|ROUTE|SR|SH)?\s*(\d{1,3}[A-Z]?)\b(.*)$"), "ROUTE {}"),
]


def _ascii_upper(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    s = s.replace("'", "").replace("`", "").replace("&", " AND ").replace(".", "")
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", s)).strip()


def _route(s: str):
    for rx, fmt in _ROUTE_PATTERNS:
        m = rx.match(s)
        if m:
            rest = [t for t in m.group(2).split() if t not in BOUND]
            rest = [t for t in rest if t in US_QUAL]
            return " ".join([fmt.format(m.group(1))] + rest)
    return None


def norm_name_us(s) -> str | None:
    if s is None or (isinstance(s, float) and s != s):
        return None
    s = _ascii_upper(s)
    if not s:
        return None
    r = _route(s)
    if r:
        return r
    toks = [ORDINAL_WORDS.get(t, t) for t in s.split()]
    n = len(toks)
    out = []
    for i, t in enumerate(toks):
        rest = toks[i + 1:]
        tail_ok = all(x in US_DIR or x in US_DIR_FULL or x in US_QUAL for x in rest)
        if i == 0 and n == 2 and t in US_SUFFIX and len(toks[1]) <= 2:      # "Ave E", "Ave A" (lettered avenues)
            t = US_SUFFIX[t]
        elif i == 0 and n > 1 and t in US_PREFIX:
            t = US_PREFIX[t]
        elif i == 0 and n > 1 and t in US_DIR:
            t = US_DIR[t]
        elif t in US_SUFFIX and (i == n - 1 or tail_ok) and i > 0:
            t = US_SUFFIX[t]
        elif i == n - 1 and n > 1 and t in US_DIR and (toks[i - 1] in US_SUFFIX or toks[i - 1] in US_FULL_TYPES):
            t = US_DIR[t]
        out.append(t)
    return " ".join(out)


def route_aliases(name: str | None):
    """Other canonical names people use for a numbered route (NJ says "Route 1" for US 1)."""
    if not name:
        return []
    m = re.match(r"^(US|COUNTY) (\d{1,4}[A-Z]?)\b", name)
    return [f"ROUTE {m.group(2)}"] if m else []


_MUNI_PREFIX = re.compile(r"^(?:TOWNSHIP|TWP|BOROUGH|BORO|CITY|TOWN|VILLAGE|MUNICIPALITY)\s+OF\s+")
_MUNI_SUFFIX = {"TWP", "TOWNSHIP", "BORO", "BOROUGH", "CITY", "TOWN", "VILLAGE", "CDP", "MUNICIPALITY"}
_STATE_WORDS = {"NJ", "N J", "NEW JERSEY", "USA", "US"}
LSAD_WORDS = ("charter township", "township", "borough", "city", "town", "village", "CDP", "municipality",
              "plantation", "comunidad", "zona urbana", "(balance)")


def strip_lsad(name: str) -> str:
    """'Morristown town' -> 'Morristown'; 'Jersey City city' -> 'Jersey City' (one suffix only)."""
    n = str(name).strip()
    for w in LSAD_WORDS:
        if n.lower().endswith(" " + w.lower()) and len(n) > len(w) + 1:
            return n[: -len(w) - 1].strip()
    return n


def norm_place_us(name) -> str | None:
    """Store-side place name, LSAD suffix already removed: 'Mount Olive' -> 'MOUNT OLIVE'."""
    s = _ascii_upper(name)
    if not s:
        return None
    t = s.split()
    if len(t) > 1 and t[0] in US_PREFIX:
        t[0] = US_PREFIX[t[0]]
    return " ".join(t)


def place_queries_us(text) -> list[str]:
    """Variants of a title-block / hint place string: as written, and without municipal words."""
    s = _ascii_upper(text)
    if not s:
        return []
    s = re.sub(r"\b(?:NJ|NEW JERSEY)\b\s*\d{5}(?:\s*\d{4})?$", "", s).strip()
    s = re.sub(r"\s+\d{5}(?:\s*\d{4})?$", "", s).strip()
    toks = s.split()
    while toks and " ".join(toks[-2:]) in _STATE_WORDS:
        toks = toks[:-2]
    while toks and toks[-1] in _STATE_WORDS:
        toks = toks[:-1]
    if len(toks) > 1 and toks[0] in US_PREFIX:
        toks = [US_PREFIX[toks[0]]] + toks[1:]
    base = " ".join(toks)
    out = [base] if base else []
    t2 = _MUNI_PREFIX.sub("", base)
    tt = t2.split()
    if len(tt) > 1 and tt[-1] in _MUNI_SUFFIX:
        tt = tt[:-1]
    if tt and tt[0] in US_PREFIX and len(tt) > 1:
        tt = [US_PREFIX[tt[0]]] + tt[1:]
    v = " ".join(tt)
    if v and v not in out:
        out.append(v)
    return out


STATE_ABBR = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND "
              "OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()
ZIP_STRICT = re.compile(r"\b(?:" + "|".join(STATE_ABBR) + r"|NEW JERSEY|ZIP(?: CODE)?)\W{0,3}(\d{5})(?:-\d{4})?\b")
ZIP_ANY = re.compile(r"(?<![\d.])(\d{5})(?:-\d{4})?(?![\d.])")


# ---------------------------------------------------------------------------
# coordinate helpers
# ---------------------------------------------------------------------------
_TF = {}


def transformer(src, dst):
    from pyproj import Transformer
    k = (src, dst)
    if k not in _TF:
        _TF[k] = Transformer.from_crs(src, dst, always_xy=True)
    return _TF[k]


def crs_wkt_esri(epsg: str) -> str:
    from pyproj import CRS
    from pyproj.enums import WktVersion
    return CRS.from_user_input(epsg).to_wkt(WktVersion.WKT1_ESRI)


def affine_between(src, dst, bounds):
    """3x3 affine fitted between two projected CRSs over a small area (sub-mm for a drawing)."""
    import numpy as np
    x0, y0, x1, y1 = bounds
    gx, gy = np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 5))
    X, Y = gx.ravel(), gy.ravel()
    U, V = transformer(src, dst).transform(X, Y)
    A = np.c_[X, Y, np.ones_like(X)]
    cu, *_ = np.linalg.lstsq(A, U, rcond=None)
    cv, *_ = np.linalg.lstsq(A, V, rcond=None)
    return np.array([cu, cv, [0, 0, 1.0]])


# ---------------------------------------------------------------------------
# US states: FIPS, name, approximate centre and map zoom (for the state picker)
# ---------------------------------------------------------------------------
US_STATES = {
    "AL": ("01", "Alabama", 32.8, -86.8, 6), "AK": ("02", "Alaska", 63.5, -150.0, 4), "AZ": ("04", "Arizona", 34.3, -111.7, 6),
    "AR": ("05", "Arkansas", 34.9, -92.4, 7), "CA": ("06", "California", 37.2, -119.5, 5), "CO": ("08", "Colorado", 39.0, -105.5, 7),
    "CT": ("09", "Connecticut", 41.6, -72.7, 8), "DE": ("10", "Delaware", 39.0, -75.5, 8), "DC": ("11", "District of Columbia", 38.9, -77.03, 11),
    "FL": ("12", "Florida", 28.6, -82.4, 6), "GA": ("13", "Georgia", 32.7, -83.4, 7), "HI": ("15", "Hawaii", 20.8, -157.5, 7),
    "ID": ("16", "Idaho", 44.4, -114.6, 6), "IL": ("17", "Illinois", 40.0, -89.2, 6), "IN": ("18", "Indiana", 39.9, -86.3, 7),
    "IA": ("19", "Iowa", 42.1, -93.5, 7), "KS": ("20", "Kansas", 38.5, -98.4, 7), "KY": ("21", "Kentucky", 37.5, -85.3, 7),
    "LA": ("22", "Louisiana", 31.1, -92.0, 7), "ME": ("23", "Maine", 45.4, -69.2, 7), "MD": ("24", "Maryland", 39.0, -76.8, 8),
    "MA": ("25", "Massachusetts", 42.3, -71.8, 8), "MI": ("26", "Michigan", 44.3, -85.4, 6), "MN": ("27", "Minnesota", 46.3, -94.3, 6),
    "MS": ("28", "Mississippi", 32.7, -89.7, 7), "MO": ("29", "Missouri", 38.4, -92.5, 7), "MT": ("30", "Montana", 47.0, -109.6, 6),
    "NE": ("31", "Nebraska", 41.5, -99.8, 7), "NV": ("32", "Nevada", 39.3, -116.6, 6), "NH": ("33", "New Hampshire", 43.7, -71.6, 8),
    "NJ": ("34", "New Jersey", 40.15, -74.6, 8), "NM": ("35", "New Mexico", 34.4, -106.1, 6), "NY": ("36", "New York", 42.9, -75.5, 7),
    "NC": ("37", "North Carolina", 35.5, -79.4, 7), "ND": ("38", "North Dakota", 47.5, -100.5, 7), "OH": ("39", "Ohio", 40.3, -82.8, 7),
    "OK": ("40", "Oklahoma", 35.6, -97.5, 7), "OR": ("41", "Oregon", 43.9, -120.6, 6), "PA": ("42", "Pennsylvania", 40.9, -77.8, 7),
    "RI": ("44", "Rhode Island", 41.7, -71.5, 9), "SC": ("45", "South Carolina", 33.9, -80.9, 7), "SD": ("46", "South Dakota", 44.4, -100.2, 7),
    "TN": ("47", "Tennessee", 35.9, -86.4, 7), "TX": ("48", "Texas", 31.5, -99.3, 5), "UT": ("49", "Utah", 39.3, -111.7, 6),
    "VT": ("50", "Vermont", 44.1, -72.7, 8), "VA": ("51", "Virginia", 37.5, -78.8, 7), "WA": ("53", "Washington", 47.4, -120.5, 7),
    "WV": ("54", "West Virginia", 38.6, -80.6, 7), "WI": ("55", "Wisconsin", 44.6, -89.9, 6), "WY": ("56", "Wyoming", 43.0, -107.6, 6),
}


_SPCS = {}


def state_plane_for(lon: float, lat: float):
    """The NAD83 State Plane zone (US feet) for a location: (EPSG code, name, units) or None.
    Zones are found from EPSG areas of use; where two overlap (a zone boundary), the zone the point sits
    deepest inside wins."""
    key = (round(lon, 1), round(lat, 1))
    if key in _SPCS:
        return _SPCS[key]
    out = None
    try:
        from pyproj.database import query_crs_info
        from pyproj.aoi import AreaOfInterest
        from pyproj.enums import PJType
        infos = query_crs_info(auth_name="EPSG", pj_types=PJType.PROJECTED_CRS,
                               area_of_interest=AreaOfInterest(lon - 1e-3, lat - 1e-3, lon + 1e-3, lat + 1e-3), contains=True)
        best = None
        for i in infos:
            n = i.name
            if not n.startswith("NAD83 / ") or not (n.endswith("(ftUS)") or n.endswith("(ft)")):
                continue
            if any(w in n for w in ("HARN", "CSRS", "(2011)", "NSRS", "Conus", "BLM", "UTM", "Albers", "Great Lakes")):
                continue
            a = i.area_of_use
            depth = min((lon - a.west) / max(a.east - a.west, 1e-6), (a.east - lon) / max(a.east - a.west, 1e-6),
                        (lat - a.south) / max(a.north - a.south, 1e-6), (a.north - lat) / max(a.north - a.south, 1e-6))
            if best is None or depth > best[0]:
                best = (depth, i)
        if best:
            i = best[1]
            out = (f"EPSG:{i.code}", i.name, "ftUS" if i.name.endswith("(ftUS)") else "ft")
    except Exception:
        out = None
    _SPCS[key] = out
    return out


def utm_for(lon: float, lat: float) -> str:
    """NAD83 UTM zone (metres) for a location: the internal grid for US state stores."""
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{26900 + zone}" if 1 <= zone <= 23 and lat >= 0 else "EPSG:3857"
