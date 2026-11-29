"""Key maps: the small area map on a cover sheet that shows where each plan sheet falls.

Many construction sets carry no street names on their plan sheets (aerial strips along a railway, rural routes) but
their cover has an aerial area map with the sheet numbers marked on it. That map is wide enough to be found in
public imagery (rivers, junctions, bends), and once it is, every marked sheet has a position to start from.

    km = find(pdf_path)                         # the key map picture and its sheet labels
    fit = locate(R, km, seeds)                  # where that picture is on the ground
    priors = sheet_positions(km, fit)           # {sheet label: (x, y)} and the typical spacing between sheets

Imagery: USGS NAIP Plus (public domain), through ortho.fetch_ortho.
"""
import math
import re

import cv2
import numpy as np

from . import ortho

LABEL = re.compile(r"^[A-Z]{0,3}-?\d{1,3}[A-Z]?$")


def find(path, max_pages=4):
    """The key map of a drawing set: an embedded picture near the front with three or more sheet labels on it.
    Returns dict(page, gray, labels={label: (u, v) in picture pixels}) or None."""
    import pymupdf
    doc = pymupdf.open(path)
    best = None
    for pno in range(min(max_pages, len(doc))):
        page = doc[pno]
        words = page.get_text("words")
        for info in page.get_images():
            rects = page.get_image_rects(info[0])
            if not rects:
                continue
            r = rects[0]
            if r.width < 60 or r.height < 60 or r.width * r.height > 0.6 * page.rect.width * page.rect.height:
                continue
            labs = {}
            for w in words:
                t = w[4].strip().upper()
                cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
                if LABEL.match(t) and r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1:
                    labs[t] = (cx, cy)
            # sheet labels share a prefix and count up: C1, C2, C3 ...
            pre = {}
            for t in labs:
                pre.setdefault(re.match(r"^[A-Z]*-?", t).group(0), []).append(t)
            fam = max(pre.values(), key=len) if pre else []
            if len(fam) < 3:
                continue
            try:
                pm = pymupdf.Pixmap(doc, info[0])
                if pm.n - pm.alpha != 3:
                    pm = pymupdf.Pixmap(pymupdf.csRGB, pm)
                im = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n)[:, :, :3]
            except Exception:
                continue
            h, w_ = im.shape[:2]
            out = {t: ((labs[t][0] - r.x0) / r.width * w_, (labs[t][1] - r.y0) / r.height * h) for t in fam}
            cand = dict(page=pno, gray=cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY), labels=out)
            if best is None or len(out) > len(best["labels"]):
                best = cand
    return best


def _prep(a):
    return cv2.createCLAHE(2.0, (8, 8)).apply(cv2.GaussianBlur(a, (0, 0), 1.0))


def locate(R, km, seeds, radius=7000.0, res=6.0, log=None):
    """Find the key map in public imagery around each seed point (x, y), north up, at any scale from 3 to 16 m per
    picture pixel. Returns dict(scale, x0, y0, score, runner_up, ok): picture pixel (u, v) is at
    (x0 + u * scale, y0 - v * scale). ok only when the best place stands clear of the next best."""
    epsg = int(str(R.crs).split(":")[1])
    T = km["gray"]
    T = T[: int(T.shape[0] * 0.9)]                       # imagery credits run along the bottom edge
    hits = []
    for sx, sy in seeds:
        try:
            O, _, _, _ = ortho.fetch_ortho((sx - radius, sy - radius, sx + radius, sy + radius), epsg, res)
        except Exception as ex:
            if log is not None:
                log.append(f"key map: imagery not available ({ex})")
            continue
        OG = _prep(cv2.cvtColor(O, cv2.COLOR_RGB2GRAY))
        for k in range(26):
            sc = 3.0 * 1.07 ** k
            f = sc / res
            t = cv2.resize(T, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            if t.shape[0] < 60 or t.shape[1] < 60 or t.shape[0] >= OG.shape[0] or t.shape[1] >= OG.shape[1]:
                continue
            r = cv2.matchTemplate(OG, _prep(t), cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            hits.append((float(mx), sc, sx - radius + loc[0] * res, sy + radius - loc[1] * res))
    if not hits:
        return None
    hits.sort(reverse=True)
    mx, sc, x0, y0 = hits[0]
    rival = next((h[0] for h in hits[1:] if math.hypot(h[2] - x0, h[3] - y0) > 400 and abs(h[1] / sc - 1) > 0.2), 0.0)
    ok = mx >= 0.33 and mx >= 1.06 * rival
    if log is not None:
        log.append(f"key map found in public imagery: {sc:.1f} m per pixel, match {mx:.2f} (next best {rival:.2f})"
                   + ("" if ok else "; not clear enough to use"))
    return dict(scale=sc, x0=x0, y0=y0, score=mx, runner_up=rival, ok=bool(ok))


def sheet_positions(km, fit):
    """{label: (x, y)} for the sheets marked on the key map, and the typical distance between consecutive sheets."""
    pos = {t: (fit["x0"] + u * fit["scale"], fit["y0"] - v * fit["scale"]) for t, (u, v) in km["labels"].items()}
    num = lambda t: int(re.search(r"\d+", t).group(0))
    order = sorted(pos, key=num)
    gaps = [math.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]) for a, b in zip(order, order[1:]) if num(b) - num(a) == 1]
    return pos, (float(np.median(gaps)) if gaps else None)


def pages_of(path, labels):
    """Which page is each marked sheet: {label: page index}. A title block reads "SHEET C3 OF C12" in its largest
    lettering, with neighbouring sheets named smaller nearby: the page's own number is the first of the largest."""
    import pymupdf
    doc = pymupdf.open(path)
    out = {}
    for pno in range(len(doc)):
        page = doc[pno]
        W, Hh = page.rect.width, page.rect.height
        c = [(round(w[3] - w[1], 1), (w[0] + w[2]) / 2, w[4].strip().upper()) for w in page.get_text("words")
             if w[4].strip().upper() in labels and ((w[0] + w[2]) / 2 > 0.6 * W or (w[1] + w[3]) / 2 > 0.75 * Hh)]
        if not c:
            continue
        top = max(h for h, _, _ in c)
        own = min((x, t) for h, x, t in c if h >= top - 0.3)[1]
        out.setdefault(own, pno)
    return out


def place_set(R, path, read_page, need, log=None):
    """Positions for the sheets of a set that could not be placed on their own, from the cover's key map and each
    sheet's own aerial photo.

    read_page(page index) -> the sheet as read (needs .image and .image_vec); need: page indices to place.
    Returns {page index: dict(H_w, label, distinct, info)}: H_w maps the sheet's W coordinates to world metres.
    A sheet whose photo match is not distinct is still given its best place: good across the route, loose along it
    (a strip of railway looks the same a hundred metres on), so it must be reported as approximate.
    """
    from . import gazetteer
    import pymupdf
    log = log if log is not None else []
    km = find(path)
    if km is None:
        return {}
    pages = pages_of(path, set(km["labels"]))
    want = {t: p for t, p in pages.items() if p in need}
    if not want:
        return {}
    doc = pymupdf.open(path)
    txt = doc[km["page"]].get_text() + doc[min(pages.values())].get_text()
    seeds = []
    for n, c in gazetteer.places_in_text(R, txt):
        seeds += [(x, y) for x, y, _ in gazetteer.lookup(R, n, c, log=lambda m: log.append(str(m)))]
    if not seeds:
        log.append("key map: the set's place name could not be found, so there is nowhere to start the search")
        return {}
    fit = locate(R, km, seeds, log=log)
    if not fit or not fit["ok"]:
        return {}
    pos, gap = sheet_positions(km, fit)
    if not gap:
        return {}
    epsg = int(str(R.crs).split(":")[1])
    flip = np.diag([1.0, -1.0, 1.0])                     # W = (u, -v)
    out = {}
    for t, pno in sorted(want.items(), key=lambda kv: kv[1]):
        ir = read_page(pno)
        if ir is None or getattr(ir, "image", None) is None or getattr(ir, "image_vec", None) is None:
            continue
        lg = []
        H, info = ortho.locate_photo(ir.image, ir.image_vec, pos[t], gap, epsg, log=lg)
        if H is None:
            continue
        log.append(f"sheet {t} (page {pno + 1}): " + "; ".join(lg))
        out[pno] = dict(H_w=H @ flip, label=t, distinct=bool(info.get("distinct")), info=info,
                        key_map_xy=pos[t], spacing_m=gap)
    return out


def approx_set(R, path, log=None):
    """Rough positions for the sheets of a set, from the cover's key map alone: {page index: dict(x, y, label,
    radius_m)}. Empty when there is no key map, no place name to start from, or the key map is not found clearly.

    The position is where the sheet's number is printed on the key map, so it is good to a few hundred metres and
    says nothing of the sheet's turn or scale: enough to say which stretch of road or railway a sheet is on."""
    from . import gazetteer
    import pymupdf
    log = log if log is not None else []
    km = find(path)
    if km is None:
        return {}
    pages = pages_of(path, set(km["labels"]))
    if not pages:
        return {}
    doc = pymupdf.open(path)
    txt = doc[km["page"]].get_text() + doc[min(pages.values())].get_text()
    seeds = []
    for n, c in gazetteer.places_in_text(R, txt):
        seeds += [(x, y) for x, y, _ in gazetteer.lookup(R, n, c, log=lambda m: log.append(str(m)))]
    if not seeds:
        log.append("key map: the set's place name could not be found, so there is nowhere to start the search")
        return {}
    fit = locate(R, km, seeds, log=log)
    if not fit or not fit["ok"]:
        return {}
    pos, gap = sheet_positions(km, fit)
    # a label is set beside its sheet's outline, not at its middle: allow the sheet spacing, and never under 300 m
    rad = float(max(300.0, round((gap or 300.0) / 50.0) * 50.0))
    return {p: dict(x=float(pos[t][0]), y=float(pos[t][1]), label=t, radius_m=rad) for t, p in pages.items()}
