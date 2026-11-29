"""Place names beyond the census list: the US Geological Survey's Geographic Names (GNIS, public domain).

The census place list has towns and census-designated places only. A drawing titled "PORTAGE, AK" names a spot the
census does not list, but the creek, lake and pass named after it are in GNIS and sit around it. A state's file
(1-10 MB) is downloaded on first use and kept beside the reference store.
"""
import csv
import io
import os
import re
import zipfile

import numpy as np

URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_{st}_Text.zip"
TOWNISH = ("Populated Place", "Locale", "Census", "Civil")


def _load(R, log=print):
    g = getattr(R, "_gnis", None)
    if g is not None:
        return g
    import pandas as pd
    pq = os.path.join(R.ref_dir, "gnis.parquet")
    if os.path.exists(pq):
        g = pd.read_parquet(pq)
    else:
        try:
            from .build_us import _download
            st = R.meta["state"]
            z = os.path.join(R.ref_dir, "gnis.zip")
            _download(URL.format(st=st), z, log)
            zf = zipfile.ZipFile(z)
            f = [n for n in zf.namelist() if n.endswith(".txt")][0]
            rows = []
            for r in csv.DictReader(io.TextIOWrapper(zf.open(f), encoding="utf-8-sig"), delimiter="|"):
                try:
                    lat, lon = float(r["prim_lat_dec"]), float(r["prim_long_dec"])
                except Exception:
                    continue
                if lat == 0 or lon == 0:
                    continue
                X, Y = R.from_wgs84.transform(lon, lat)
                rows.append((r["feature_name"].upper(), r["feature_class"], (r["county_name"] or "").upper(), X, Y))
            g = pd.DataFrame(rows, columns=["name", "cls", "county", "x", "y"])
            g.to_parquet(pq)
            os.remove(z)
        except Exception as ex:
            log(f"place names (GNIS) unavailable ({ex})")
            import pandas as pd
            g = pd.DataFrame(columns=["name", "cls", "county", "x", "y"])
    R._gnis = g
    return g


def counties(R):
    return sorted(set(_load(R)["county"]) - {""})


def lookup(R, place, county=None, log=print):
    """World points a place name may refer to: [(x, y, 'what')]. The place itself where GNIS has it as a town or
    locale; otherwise the features named after it (Portage Creek, Portage Lake...), within the county if given."""
    g = _load(R, log)
    q = re.sub(r"[^A-Z ]", "", (place or "").upper()).strip()
    if not q or not len(g):
        return []
    c = (county or "").upper().strip()
    exact = g[(g["name"] == q) & g["cls"].isin(TOWNISH)]
    if c and (exact["county"] == c).any():
        exact = exact[exact["county"] == c]
    if len(exact):
        return [(float(r.x), float(r.y), f"{r.name.title()} ({r.cls.lower()})") for r in exact.itertuples()][:6]
    after = g[g["name"].str.startswith(q + " ")]
    if c:
        after = after[after["county"] == c]
    return [(float(r.x), float(r.y), f"{r.name.title()} ({r.cls.lower()})") for r in after.itertuples()][:8]


def places_in_text(R, text):
    """('PLACE', county or None) pairs stated in a title block: 'PORTAGE, AK' with 'ANCHORAGE' borough."""
    st = R.meta.get("state", "")
    names = []
    for m in re.finditer(r"([A-Z][A-Z .'\-]{2,30}),\s*" + st + r"\b(?!\.?\s*,?\s*\d{5})", text.upper()):
        n = m.group(1).strip()
        n = re.sub(r"^.*\b(CITY|LOCATION|TOWN|OF)\s*:?\s*", "", n).strip()
        if n and n not in names and not re.search(r"\d", n):
            names.append(n)
    cs = [c for c in counties(R) if re.search(r"(?<![A-Z])" + re.escape(c) + r"(?![A-Z])", text.upper())]
    return [(n, (cs[0] if cs else None)) for n in names]
