"""Fetch a tiny sample from every source registered in fibrelocate/sources.py and print pass or fail.

Imagery: an 80 m square at 0.2 m (400 x 400 pixels) at each entry's test point; passes if a real picture comes
back (not blank). `detail` is how much is lost when the picture is halved and blown back up: near zero means the
source is coarser than the 0.2 m asked for. Kerbs: a 300 m square; passes if the layer returns lines there.

usage: python bench/sources_check.py [key ...]
"""
import os
import sys
import time

import cv2
import numpy as np
from pyproj import Transformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibrelocate import sources  # noqa: E402


def box(lon, lat, half):
    epsg = 26900 + int((lon + 180) // 6) + 1                   # NAD83 UTM zone, metres
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    return (x - half, y - half, x + half, y + half), epsg


def main():
    only = set(sys.argv[1:])
    ok_n = bad_n = 0
    print("IMAGERY")
    for e in sources.IMAGERY:
        if only and e["key"] not in only:
            continue
        b, epsg = box(*e["test"], 40.0)
        t = time.time()
        try:
            img, x0, y1, res = sources.fetch_imagery(b, epsg, 0.2, source=e, timeout=60)
            g = img.astype(float)
            small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            detail = float(np.abs(g - cv2.resize(small, img.shape[1::-1], interpolation=cv2.INTER_LINEAR)).mean())
            ok = img.shape[:2] == (400, 400) and g.std() > 8
            msg = f"{img.shape[1]}x{img.shape[0]} contrast={g.std():.0f} detail={detail:.1f}"
        except Exception as ex:
            ok, msg = False, str(ex)[:110]
        ok_n, bad_n = ok_n + ok, bad_n + (not ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {e['key']:16} {msg:44} {time.time() - t:4.1f}s  {e['name']}")
    print("KERBS")
    for e in sources.KERBS:
        if only and e["key"] not in only:
            continue
        b, epsg = box(*e["test"], 150.0)
        t = time.time()
        try:
            P = sources.fetch_kerbs(b, epsg, step=0.1, source=e, timeout=60)
            ok = len(P) > 1000                                 # more than 100 m of line in the square
            msg = f"{len(P) * 0.1:.0f} m of line in a 300 m square"
        except Exception as ex:
            ok, msg = False, str(ex)[:110]
        ok_n, bad_n = ok_n + ok, bad_n + (not ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {e['key']:16} {msg:44} {time.time() - t:4.1f}s  {e['name']}")
    # the automatic pick: Madison should use Wisconsin's imagery and the city's kerbs, not the national fallback
    if not only:
        b, epsg = box(-89.4038, 43.0647, 40.0)
        info, kinfo = {}, {}
        sources.fetch_imagery(b, epsg, 0.2, info=info)
        P = sources.fetch_kerbs(b, epsg, info=kinfo)
        ok = info["source"]["key"] == "WI" and kinfo.get("source", {}).get("key") == "WI-madison" and len(P) > 0
        ok_n, bad_n = ok_n + ok, bad_n + (not ok)
        print(f"AUTO PICK\n  {'PASS' if ok else 'FAIL'}  Madison -> imagery {info['source']['key']}, kerbs {kinfo.get('source', {}).get('key')}")
    print(f"\n{ok_n} passed, {bad_n} failed")
    return 1 if bad_n else 0


if __name__ == "__main__":
    sys.exit(main())
