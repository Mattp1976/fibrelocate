"""Public reference data by place: sharp aerial imagery and surveyed kerb lines.

Street centrelines place a drawing to a few metres. Getting to a few decimetres needs something sharper to fit
against: aerial imagery with pixels of 30 cm or better, or a city's own kerb / edge-of-pavement lines. Which of
those exists depends entirely on where the drawing is. This module is the list of what we have found and tested,
and the two calls that fetch it:

    img, x0, y1, res = fetch_imagery(bounds, epsg, res)          # same contract as ortho.fetch_ortho
    pts = fetch_kerbs(bounds, epsg)                              # same contract as lines() in bench/kerb_real.py

Every entry here answered a small test request on 27 Nov 2026 (bench/sources_check.py repeats the test). Sources
that could not be reached, need a key, or returned nothing are not listed; docs/reference-data.md records them
along with licences and published accuracy. Listing a source here says it is technically reachable, not that its
terms allow a given commercial use: read the `licence` field and the document before relying on one.
"""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

UA = {"User-Agent": "FibreLocate"}

# kind: "image" ArcGIS ImageServer; "map" ArcGIS MapServer export; "wms" OGC WMS 1.1.1; "tiles" ArcGIS tile cache.
# bbox: (lon0, lat0, lon1, lat1) the service says it covers; coverage inside it can still have holes.
# px: ground size of a source pixel in metres as published (None: not published). srs: the only projections the
# service can draw in (omitted: any). test: (lon, lat) of the sample point used by bench/sources_check.py.
IMAGERY = [
    dict(key="WI", state="WI", name="Wisconsin WROC leaf-off mosaic (WI DNR)", kind="image", px=0.076, year="2018-2025",
         url="https://dnrmaps.wi.gov/arcgis_image/rest/services/DW_Imagery/EN_Image_Basemap_Latest_Leaf_Off/ImageServer",
         bbox=(-92.75, 42.46, -86.70, 47.05), accuracy=None, licence="not stated in service metadata",
         note="3 to 12 inch pixels depending on county", test=(-89.3838, 43.0747)),
    dict(key="CO-jeffco", state="CO", name="Jefferson County DRAPP 2022 (Denver Regional Aerial Photography Project)",
         kind="image", px=0.152, year="2022",
         url="https://gisportal.jeffco.us/image/rest/services/DRAPP/DRAPP2022/ImageServer",
         bbox=(-105.41, 39.12, -105.03, 39.93), accuracy=None,
         licence="CC BY 3.0 plus DRCOG terms (https://drcog.org/legal-terms)",
         note="Jefferson County only; blank over the City of Denver", test=(-105.0813, 39.7047)),
    dict(key="CO-denver", state="CO", name="City and County of Denver 2018 aerial tile cache", kind="tiles", px=0.30,
         year="2018", url="https://tiles.arcgis.com/tiles/zdB7qR0BtYrg0Xpl/arcgis/rest/services/Aerial2018_tilecache/MapServer",
         srs=[3857], bbox=(-105.13, 39.59, -104.58, 39.93), accuracy=None, licence="not stated on the item",
         note="finest cached level is 0.30 m; eight years old", test=(-104.9736, 39.7305)),
    dict(key="NC", state="NC", name="NC OneMap Orthoimagery Latest", kind="image", px=0.152, year="2020-2027 cycle",
         url="https://services.nconemap.gov/secure/rest/services/Imagery/Orthoimagery_Latest/ImageServer",
         bbox=(-84.28, 33.68, -75.40, 36.59), accuracy="RMSE 1.0 ft (0.30 m) in X and Y, as published",
         licence="NC OneMap terms (https://www.nconemap.gov/pages/terms)", test=(-80.8431, 35.2271)),
    dict(key="TX-caparea", state="TX", name="Texas StratMap 2021 6-inch (Capital Area, Brazos, Kerr)", kind="image", px=0.152,
         year="2021", url="https://imagery.geographic.texas.gov/server/rest/services/StratMap/StratMap21_NCCIR_CapArea_Brazos_Kerr/ImageServer",
         bbox=(-99.55, 29.62, -96.01, 31.05), accuracy=None, licence="not stated in service metadata",
         note="15 central Texas counties; does not cover Houston or Fort Bend County", test=(-97.7431, 30.2672)),
    dict(key="WA-king", state="WA", name="King County 2025 aerial base map", kind="map", px=0.076, year="2025",
         url="https://gismaps.kingcounty.gov/arcgis/rest/services/BaseMaps/KingCo_Aerial_2025/MapServer",
         bbox=(-122.55, 47.05, -121.05, 47.95), accuracy=None,
         licence="RESTRICTED: EagleView imagery under King County's licence; 'Any sale of this map or information on "
                 "this map is prohibited except by written permission of King County'",
         note="3 inch urban, 6 inch rural", test=(-122.3554, 47.6792)),
    dict(key="NJ", state="NJ", name="New Jersey 2020 natural colour orthophotography (NJOGIS)", kind="wms", px=0.305,
         year="2020", url="https://img.nj.gov/imagerywms/Natural2020", layers="Natural2020",
         srs=[3424, 6527, 4326, 4269, 3857, 3616, 2959], bbox=(-75.60, 38.90, -73.88, 41.36), accuracy=None,
         licence="WMS capabilities: AccessConstraints 'none'", test=(-74.1724, 40.7357)),
    dict(key="PA-philadelphia", state="PA", name="Philadelphia 2025 imagery (PASDA)", kind="map", layers=0, px=None,
         year="2025", url="https://imagery.pasda.psu.edu/arcgis/rest/services/pasda/PhiladelphiaImagery2025/MapServer",
         bbox=(-75.34, 39.81, -74.94, 40.15), accuracy=None, licence="not stated in service metadata",
         test=(-75.1552, 39.9326)),
    dict(key="PA-dvrpc", state="PA", name="DVRPC 2025 imagery, south-east Pennsylvania (PASDA)", kind="map", px=None,
         year="2025", url="https://imagery.pasda.psu.edu/arcgis/rest/services/pasda/DVRPC2025/MapServer",
         bbox=(-76.0, 39.5, -74.4, 40.65), accuracy=None, licence="not stated in service metadata",
         test=(-75.3499, 40.1146)),
    dict(key="PA", state="PA", name="Pennsylvania PEMA statewide imagery 2021-2023 (PASDA)", kind="map", layers=0, px=None,
         year="2021-2023", url="https://imagery.pasda.psu.edu/arcgis/rest/services/pasda/PEMAImagery2021_2023/MapServer",
         bbox=(-80.66, 39.65, -74.60, 42.31), accuracy=None, licence="not stated in service metadata",
         test=(-76.8867, 40.2732)),
    dict(key="MN-hennepin", state="MN", name="MnGeo WMS: Hennepin County 2022 6-inch", kind="wms", layers="hen22", px=0.152,
         year="2022", url="https://imageserver.gisdata.mn.gov/cgi-bin/wms", srs=[26915], format="image/jpeg",
         bbox=(-93.77, 44.78, -93.18, 45.25), accuracy=None, licence="not stated in WMS capabilities",
         test=(-93.2650, 44.9778)),
    dict(key="MN-dakota", state="MN", name="MnGeo WMS: Dakota County 2026 6-inch", kind="wms", layers="dak26", px=0.152,
         year="2026", url="https://imageserver.gisdata.mn.gov/cgi-bin/wms", srs=[26915], format="image/jpeg",
         bbox=(-93.35, 44.46, -92.71, 44.94), accuracy=None, licence="not stated in WMS capabilities",
         test=(-93.0900, 44.7400)),
    dict(key="MN-ramsey", state="MN", name="MnGeo WMS: Ramsey County 2020 6-inch", kind="wms", layers="rams20", px=0.152,
         year="2020", url="https://imageserver.gisdata.mn.gov/cgi-bin/wms", srs=[26915], format="image/jpeg",
         bbox=(-93.23, 44.88, -92.96, 45.14), accuracy=None, licence="not stated in WMS capabilities",
         test=(-93.0900, 44.9537)),
    dict(key="MN-metro", state="MN", name="MnGeo WMS: Twin Cities 7-county 2025", kind="wms", layers="met25", px=0.30,
         year="2025", url="https://imageserver.gisdata.mn.gov/cgi-bin/wms", srs=[26915], format="image/jpeg",
         bbox=(-94.08, 44.43, -92.68, 45.44), accuracy=None, licence="not stated in WMS capabilities",
         note="covers Anoka County", test=(-93.2388, 45.1688)),
    dict(key="DC", state="DC", name="District of Columbia 2025 orthophoto (DC OCTO)", kind="image", px=0.08, year="2025",
         url="https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2025/ImageServer",
         bbox=(-77.12, 38.79, -76.90, 39.00), accuracy=None, licence="CC BY 4.0", test=(-77.0334, 38.9196)),
    dict(key="VA-fairfax", state="VA", name="Fairfax County 2026 3-inch aerial photography", kind="image", px=0.076,
         year="2026", url="https://www.fairfaxcounty.gov/gisimagery/rest/services/AerialPhotography/2026AerialPhotography3inch/ImageServer",
         bbox=(-77.54, 38.61, -77.03, 39.06), accuracy=None, licence="not stated in service metadata",
         test=(-77.3064, 38.8462)),
    dict(key="MD", state="MD", name="Maryland six-inch imagery (MD iMAP)", kind="image", px=0.152, year="2023-2025",
         url="https://mdgeodata.md.gov/imagery/rest/services/SixInch/SixInchImagery/ImageServer",
         bbox=(-79.51, 37.88, -75.03, 39.74), accuracy=None, licence="not stated in service metadata",
         test=(-76.6122, 39.2904)),
    dict(key="NY", state="NY", name="New York State latest orthoimagery (NYS ITS)", kind="map", px=0.30, year="2022-2025",
         url="https://orthos.its.ny.gov/arcgis/rest/services/wms/Latest/MapServer",
         bbox=(-79.80, 40.49, -71.84, 45.04), accuracy=None,
         licence="no restriction stated; provided 'as is' (NYS ITS disclaimer)",
         note="service draws at about 12 inch; source imagery is 6 or 12 inch", test=(-73.7562, 42.6526)),
    dict(key="CT", state="CT", name="Connecticut 2023 orthoimagery (CT ECO)", kind="image", px=0.076, year="2023",
         url="https://cteco.uconn.edu/ctraster/rest/services/images/Ortho_2023_tiled/ImageServer",
         bbox=(-73.74, 40.97, -71.78, 42.06), accuracy=None, licence="not stated in service metadata",
         test=(-72.6734, 41.7658)),
    dict(key="MA", state="MA", name="Massachusetts 2025 aerial imagery (MassGIS tile cache)", kind="tiles", px=0.15,
         year="2025", url="https://tiles.arcgis.com/tiles/hGdibHYSPO59RG1h/arcgis/rest/services/Massachusetts_Aerial_Imagery_2025/MapServer",
         srs=[3857], bbox=(-73.52, 41.22, -69.92, 42.90), accuracy=None,
         licence="'No restrictions apply to these data'; acknowledgement of MassGIS requested", test=(-71.0789, 42.3501)),
    dict(key="VT", state="VT", name="Vermont best-of colour imagery (VCGI)", kind="image", px=0.15, year="2021-2025",
         url="https://maps.vcgi.vermont.gov/arcgis/rest/services/EGC_services/IMG_VCGI_CLR_WM_CACHE/ImageServer",
         bbox=(-73.47, 42.71, -71.44, 45.03), accuracy=None, licence="service lists licence as 'NONE'",
         test=(-73.2121, 44.4759)),
    dict(key="IN", state="IN", name="Indiana current orthophotography (Indiana GIO)", kind="image", px=0.152,
         year="2022-2025", url="https://di-ingov.img.arcgis.com/arcgis/rest/services/DynamicWebMercator/Indiana_Current_Imagery/ImageServer",
         bbox=(-88.25, 37.74, -84.73, 41.83), accuracy=None, licence="CC0", note="6 inch, some areas 3 inch",
         test=(-86.1581, 39.7684)),
    dict(key="KY", state="KY", name="Kentucky KyFromAbove Phase 3 3-inch imagery", kind="image", px=0.076, year=None,
         url="https://kyraster.ky.gov/arcgis/rest/services/ImageServices/Ky_KYAPED_Phase3_3IN/ImageServer",
         bbox=(-89.58, 36.45, -81.90, 39.20), accuracy=None, licence="not stated in service metadata",
         test=(-84.5037, 38.0406)),
    dict(key="TN", state="TN", name="Tennessee TDOT orthoimagery base map", kind="map", px=0.152, year="rolling",
         url="https://tnmap.tn.gov/arcgis/rest/services/BASEMAPS/IMAGERY_WEB_MERCATOR/MapServer",
         bbox=(-90.32, 34.98, -81.64, 36.68), accuracy=None, licence="not stated in service metadata",
         note="6 inch for 2022 and later flights, 1 foot before", test=(-86.7816, 36.1627)),
    dict(key="AR", state="AR", name="Arkansas 2023 9-inch imagery (Arkansas GIS Office)", kind="image", px=0.23, year="2023",
         url="https://gis.arkansas.gov/arcgis/rest/services/ImageServices/IMAGERY_9IN_2023/ImageServer",
         bbox=(-94.64, 32.95, -89.58, 36.54), accuracy=None, licence="not stated in service metadata",
         test=(-92.2896, 34.7465)),
    dict(key="IA", state="IA", name="Iowa 2023-2025 natural colour orthos (Iowa State University)", kind="image", px=None,
         year="2023-2025", url="https://ortho.gis.iastate.edu/arcgis/rest/services/ortho/ortho_2023_2025_nc/ImageServer",
         bbox=(-96.70, 40.35, -90.10, 43.55), accuracy=None, licence="not stated in service metadata",
         test=(-93.6250, 41.5868)),
    dict(key="OR", state="OR", name="Oregon Statewide Imagery Program 2024", kind="image", px=0.305, year="2024",
         url="https://imagery.oregonexplorer.info/arcgis/rest/services/OSIP_2024/OSIP_2024_WM/ImageServer",
         bbox=(-124.63, 41.97, -116.43, 46.35), accuracy=None, licence="service lists licence as 'None.'",
         test=(-122.6765, 45.5231)),
    # National fallback: sharp in some cities, 0.6 m over most of the country (and all we found for Alaska and Houston).
    dict(key="US", state=None, name="USGS NAIP Plus (The National Map)", kind="image", px=None, year="varies",
         url="https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer",
         bbox=(-179.3, -14.7, 179.9, 71.5), accuracy=None, licence="US Government work, public domain",
         note="0.15 to 1 m depending on area; typically 0.6 m", test=(-104.9876, 39.7405)),
]

# Kerb, edge-of-pavement and road-surface outlines. `where` keeps only the kerb-like features of a mixed layer.
KERBS = [
    dict(key="WI-madison", state="WI", name="City of Madison curb line",
         url="https://maps.cityofmadison.com/arcgis/rest/services/Public/OPEN_DATA_ENGR/MapServer/9",
         bbox=(-89.57, 43.00, -89.24, 43.17), geometry="line", accuracy=None, licence="not stated in service metadata",
         test=(-89.4038, 43.0647)),
    dict(key="CO-denver", state="CO", name="City and County of Denver edge of pavement (lines)",
         url="https://services1.arcgis.com/zdB7qR0BtYrg0Xpl/arcgis/rest/services/ODC_TRANS_EDGEOFPAVEMENT_L/FeatureServer/204",
         bbox=(-105.40, 39.50, -104.59, 39.92), geometry="line", accuracy=None,
         licence="Denver open data: provided as is, user indemnifies the City; 'NOT FOR ENGINEERING PURPOSES'",
         test=(-104.9736, 39.7305)),
    dict(key="CO-jeffco", state="CO", name="Jefferson County edge of pavement 2024 (lines)",
         url="https://gisportal.jeffco.us/server2/rest/services/Planimetric/Edge_Of_Pavement_Line_Static/MapServer/15",
         bbox=(-105.40, 39.40, -105.02, 39.92), geometry="line", accuracy=None, licence="not stated in service metadata",
         test=(-105.0813, 39.7047)),
    dict(key="CO-centennial", state="CO", name="City of Centennial edge of pavement 2024 (polygons, flowline of kerb)",
         url="https://maps.centennialco.gov/arcgis/rest/services/Planimetrics_2024/MapServer/1",
         bbox=(-104.99, 39.57, -104.73, 39.64), geometry="polygon", accuracy=None, licence="not stated in service metadata",
         test=(-104.8772, 39.5807)),
    dict(key="NC-mecklenburg", state="NC", name="Mecklenburg County edge-of-pavement impervious (polygons)",
         url="https://meckgis.mecklenburgcountync.gov/server/rest/services/EdgeOfPavementImpervious/MapServer/0",
         where="subtheme='Edge-of-Pavement'", bbox=(-81.05, 35.01, -80.56, 35.52), geometry="polygon", accuracy=None,
         licence="not stated in service metadata", test=(-80.8331, 35.2071)),
    dict(key="WA-seattle", state="WA", name="Seattle Public Utilities surface drainage curb and gutter",
         url="https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/SPU_DWW_Surface_Drainage_Curb_and_Gutter/FeatureServer/1",
         bbox=(-122.43, 47.48, -122.24, 47.76), geometry="line", accuracy=None,
         licence="'The City of Seattle makes no representation or warranty as to its accuracy'",
         note="a drainage asset layer, not a street survey: only streets with formal kerb and gutter; gaps elsewhere",
         test=(-122.3554, 47.6792)),
    dict(key="PA-philadelphia", state="PA", name="City of Philadelphia curb lines",
         url="https://services.arcgis.com/fLeGjb7u4uXqeF9q/arcgis/rest/services/curblines/FeatureServer/0",
         bbox=(-75.29, 39.85, -74.96, 40.14), geometry="line", accuracy=None,
         licence="City of Philadelphia: provided as is, no warranty, user holds the City harmless",
         test=(-75.1552, 39.9326)),
    dict(key="NY-nyc", state="NY", name="New York City planimetric curb 2022",
         url="https://services6.arcgis.com/yG5s3afENB5iO9fj/arcgis/rest/services/Curb_2022/FeatureServer/4",
         bbox=(-74.26, 40.50, -73.70, 40.91), geometry="line",
         accuracy="ASPRS Class 1 horizontal at 1 inch = 100 ft mapping, as published",
         licence="'Limited to use defined by the New York City Office of Technology & Innovation'",
         test=(-73.9557, 40.6784)),
    dict(key="DC", state="DC", name="District of Columbia curb (DC OCTO planimetrics)",
         url="https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Transportation_WebMercator/MapServer/115",
         where="DESCRIPTION='Curb'", bbox=(-77.12, 38.81, -76.91, 39.00), geometry="line", accuracy=None,
         licence="not stated on the layer (DC open data is generally CC BY 4.0)", test=(-77.0334, 38.9196)),
    dict(key="TX-sugarland", state="TX", name="City of Sugar Land street pavement (polygons)",
         url="https://interactivemaps.sugarlandtx.gov/512/rest/services/Street_Pavement/MapServer/0",
         where="TYPE='PAVE'", bbox=(-95.72, 29.50, -95.56, 29.67), geometry="polygon", accuracy=None,
         licence="not stated in service metadata", note="Sugar Land city only, not the rest of Fort Bend County",
         test=(-95.6349, 29.5994)),
    dict(key="AK-dot", state="AK", name="Alaska DOT&PF curbs on state routes",
         url="https://services.arcgis.com/r4A0V7UzH9fcLVvv/arcgis/rest/services/Curbs_AKDOT/FeatureServer/0",
         bbox=(-152.83, 55.12, -124.65, 63.66), geometry="line", accuracy=None,
         licence="State of Alaska DOT&PF terms: commercial use permitted with attribution",
         note="state-maintained roads only, from a vehicle survey; nothing at Talkeetna", test=(-149.8803, 61.2081)),
]


def _inside(e, lon, lat):
    x0, y0, x1, y1 = e["bbox"]
    return x0 <= lon <= x1 and y0 <= lat <= y1


def imagery_for(lon, lat, state=None):
    """Imagery sources that claim to cover (lon, lat), sharpest local ones first, the national fallback last.
    `state` (two-letter code) drops other states' services where their boxes overlap near a border."""
    out = [e for e in IMAGERY if _inside(e, lon, lat) and (state is None or e["state"] in (None, state.upper()))]
    return sorted(out, key=lambda e: (e["state"] is None, e["px"] if e["px"] is not None else 0.2))


def kerbs_for(lon, lat, state=None):
    """Kerb layers that claim to cover (lon, lat). Often empty: most places publish none."""
    return [e for e in KERBS if _inside(e, lon, lat) and (state is None or e["state"] == state.upper())]


def _entry(source, table):
    if isinstance(source, dict):
        return source
    for e in table:
        if source in (e["key"], e["url"]):
            return e
    raise KeyError(f"no registered source {source!r}")


def _centre_lonlat(bounds, epsg):
    from pyproj import Transformer
    x0, y0, x1, y1 = bounds
    return Transformer.from_crs(epsg, 4326, always_xy=True).transform((x0 + x1) / 2, (y0 + y1) / 2)


def _get(url, timeout):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _decode(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("imagery service returned no image: " + data[:120].decode("latin1", "replace"))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


_TILEINFO = {}


def _tiles(src, bounds, w, h, timeout):
    """Mosaic from an ArcGIS tile cache; bounds are in the cache's own projection."""
    url = src["url"]
    if url not in _TILEINFO:
        _TILEINFO[url] = json.loads(_get(url + "?f=json", timeout))["tileInfo"]
    ti = _TILEINFO[url]
    x0, y0, x1, y1 = bounds
    want = (x1 - x0) / w
    lods = sorted(ti["lods"], key=lambda l: -l["resolution"])
    lod = next((l for l in lods if l["resolution"] <= want * 1.01), lods[-1])     # coarsest level that is fine enough
    r, ts, ox, oy = lod["resolution"], ti["rows"], ti["origin"]["x"], ti["origin"]["y"]
    c0, c1 = int((x0 - ox) // (r * ts)), int((x1 - ox) // (r * ts))
    r0, r1 = int((oy - y1) // (r * ts)), int((oy - y0) // (r * ts))
    if (c1 - c0 + 1) * (r1 - r0 + 1) > 400:
        raise ValueError("area too large for one request")
    mos = np.zeros(((r1 - r0 + 1) * ts, (c1 - c0 + 1) * ts, 3), np.uint8)
    for row in range(r0, r1 + 1):
        for col in range(c0, c1 + 1):
            try:
                t = _decode(_get(f"{url}/tile/{lod['level']}/{row}/{col}", timeout))
            except (ValueError, urllib.error.HTTPError):
                continue                                                         # no tile here: leave it black
            mos[(row - r0) * ts:(row - r0 + 1) * ts, (col - c0) * ts:(col - c0 + 1) * ts] = t
    mx0, my1 = ox + c0 * r * ts, oy - r0 * r * ts                                # world position of the mosaic corner
    k = want / r
    M = np.float32([[k, 0, (x0 - mx0) / r + 0.5 * k - 0.5], [0, k, (my1 - y1) / r + 0.5 * k - 0.5]])
    return cv2.warpAffine(mos, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _request(src, bounds, epsg, w, h, timeout):
    x0, y0, x1, y1 = bounds
    kind, url = src["kind"], src["url"]
    if kind == "tiles":
        return _tiles(src, bounds, w, h, timeout)
    if kind == "image":
        q = dict(bbox=f"{x0},{y0},{x1},{y1}", bboxSR=epsg, imageSR=epsg, size=f"{w},{h}", format="png",
                 interpolation="RSP_BilinearInterpolation", f="image")
        url += "/exportImage"
    elif kind == "map":
        q = dict(bbox=f"{x0},{y0},{x1},{y1}", bboxSR=epsg, imageSR=epsg, size=f"{w},{h}", format="png24",
                 transparent="false", f="image")
        if src.get("layers") is not None:
            q["layers"] = f"show:{src['layers']}"
        url += "/export"
    elif kind == "wms":
        q = dict(SERVICE="WMS", VERSION="1.1.1", REQUEST="GetMap", LAYERS=src["layers"], STYLES="", SRS=f"EPSG:{epsg}",
                 BBOX=f"{x0},{y0},{x1},{y1}", WIDTH=w, HEIGHT=h, FORMAT=src.get("format", "image/png"))
    else:
        raise ValueError(f"unknown service kind {kind!r}")
    return _decode(_get(url + ("&" if "?" in url else "?") + urllib.parse.urlencode(q), timeout))


def _fetch_one(src, bounds, epsg, res, timeout):
    x0, y0, x1, y1 = bounds
    w, h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    if w > 4000 or h > 4000:
        raise ValueError("area too large for one request")
    native = src.get("srs")
    if native is None or epsg in native:
        return _request(src, bounds, epsg, w, h, timeout)
    # The service cannot draw in this projection: ask in one it can, then resample onto the wanted grid.
    from pyproj import Transformer
    via = native[0]
    tf = Transformer.from_crs(epsg, via, always_xy=True)
    gx, gy = np.meshgrid(np.linspace(x0, x1, 9), np.linspace(y1, y0, 9))
    vx, vy = (np.asarray(a) for a in tf.transform(gx, gy))
    vres = res * math.hypot(vx[0, -1] - vx[0, 0], vy[0, -1] - vy[0, 0]) / (x1 - x0)     # same ground size per pixel
    bx0, by1 = vx.min() - 2 * vres, vy.max() + 2 * vres
    vw = int(math.ceil((vx.max() + 2 * vres - bx0) / vres))
    vh = int(math.ceil((by1 - vy.min() + 2 * vres) / vres))
    if vw > 4100 or vh > 4100:
        raise ValueError("area too large for one request")
    img = _request(src, (bx0, by1 - vh * vres, bx0 + vw * vres, by1), via, vw, vh, timeout)
    # wanted pixel -> fetched pixel, as a quadratic fitted to the grid (exact to well under a millimetre at this size)
    u, v = (gx.ravel() - x0) / res - 0.5, (y1 - gy.ravel()) / res - 0.5
    A = np.c_[np.ones_like(u), u, v, u * v, u * u, v * v]
    cx = np.linalg.lstsq(A, (vx.ravel() - bx0) / vres - 0.5, rcond=None)[0]
    cy = np.linalg.lstsq(A, (by1 - vy.ravel()) / vres - 0.5, rcond=None)[0]
    U, V = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    B = (1.0, U, V, U * V, U * U, V * V)
    mx = sum(c * b for c, b in zip(cx, B)).astype(np.float32)
    my = sum(c * b for c, b in zip(cy, B)).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR)


def _blank(img):
    return float(img.std()) < 3.0


def fetch_imagery(bounds, epsg, res, source=None, state=None, timeout=90, info=None):
    """RGB orthoimage for bounds (x0, y0, x1, y1) in EPSG:`epsg`, `res` units of that projection per pixel.
    Returns (img, x0, y1, res), the same as ortho.fetch_ortho.

    source: a key or URL from IMAGERY, or an entry dict; None picks the sharpest registered source covering the
    area and falls back down the list (ending at USGS NAIP Plus) when one is blank or fails. `info`, if a dict,
    is filled with the entry used and the sources skipped."""
    x0, y0, x1, y1 = bounds
    if source is not None:
        cands = [_entry(source, IMAGERY)]
    else:
        lon, lat = _centre_lonlat(bounds, epsg)
        cands = imagery_for(lon, lat, state)
    skipped, err = [], None
    for e in cands:
        try:
            img = _fetch_one(e, bounds, epsg, res, timeout)
        except Exception as ex:                                # one dead service must not sink the others
            err = ex
            skipped.append((e["key"], str(ex)[:120]))
            continue
        if _blank(img) and source is None:
            skipped.append((e["key"], "blank here"))
            continue
        if info is not None:
            info.update(source=e, skipped=skipped)
        return img, x0, y1, res
    raise ValueError(f"no imagery for this area ({'; '.join(f'{k}: {m}' for k, m in skipped) or err or 'no source registered'})")


def lines(url, b, epsg=26916, step=0.1, where="1=1", clip=True, timeout=120):
    """Points every `step` along the lines (or polygon outlines) of an ArcGIS layer inside box b, in EPSG:`epsg`.
    As lines() in bench/kerb_real.py, plus paging, an attribute filter and clipping to the box."""
    url = url[:-6] if url.endswith("/query") else url
    pts, offset = [], 0
    while True:
        q = dict(geometry=f"{b[0]},{b[1]},{b[2]},{b[3]}", geometryType="esriGeometryEnvelope", inSR=epsg, outSR=epsg,
                 spatialRel="esriSpatialRelIntersects", where=where, outFields="OBJECTID", returnGeometry="true", f="json")
        if offset:
            q["resultOffset"] = offset
        d = json.loads(_get(url + "/query?" + urllib.parse.urlencode(q), timeout))
        if "error" in d:
            raise ValueError(f"layer query failed: {d['error'].get('message')}")
        feats = d.get("features", [])
        for f in feats:
            g = f.get("geometry") or {}
            for path in g.get("paths", []) + g.get("rings", []):
                p = np.array(path, dtype=float)[:, :2]
                for a, bb in zip(p[:-1], p[1:]):
                    n = max(1, int(np.hypot(*(bb - a)) / step))
                    pts.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (bb - a))
        if not d.get("exceededTransferLimit") or not feats:
            break
        offset += len(feats)
    if not pts:
        return np.zeros((0, 2))
    P = np.vstack(pts)
    if clip:                                                   # a polygon touching the box can run far outside it
        P = P[(P[:, 0] >= b[0]) & (P[:, 0] <= b[2]) & (P[:, 1] >= b[1]) & (P[:, 1] <= b[3])]
    return P


def fetch_kerbs(bounds, epsg=26916, step=0.1, source=None, state=None, timeout=120, info=None):
    """Kerb / edge-of-pavement lines as points every `step` (projection units) inside bounds, in EPSG:`epsg`.
    Returns an (n, 2) array; empty when no registered layer covers the area or the layer has nothing there.
    source: a key or URL from KERBS, or an entry dict; None tries every registered layer covering the area."""
    if source is not None:
        cands = [_entry(source, KERBS)]
    else:
        lon, lat = _centre_lonlat(bounds, epsg)
        cands = kerbs_for(lon, lat, state)
    for e in cands:
        P = lines(e["url"], bounds, epsg, step, where=e.get("where", "1=1"), timeout=timeout)
        if len(P):
            if info is not None:
                info.update(source=e)
            return P
    return np.zeros((0, 2))
