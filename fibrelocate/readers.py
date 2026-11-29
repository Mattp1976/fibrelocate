"""Sheet readers: PDF (vector), raster scans (JPG/PNG/TIF) and CAD (DXF) -> one common
intermediate representation (SheetIR) that the locator works on.

Working coordinates "W": right-handed, y up. For rasters W = (u, -v) in pixels; for
DXF W = drawing units. A_w2dcs maps W to the drawing's native coordinates (sheet mm
for PDFs, pixels for scans, drawing units for DXF) so results can be reported there.
"""
from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytesseract
from scipy.spatial import cKDTree

from . import vision


@dataclass
class Text:
    text: str
    cx: float
    cy: float
    angle: float          # radians, CCW, in W (y-up); undirected for labels
    size: float           # text height (working units: px or drawing units)
    length: float
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    conf: float = 100.0
    source: str = "pdf"
    layer: str = ""


@dataclass
class SheetIR:
    kind: str
    A_w2dcs: np.ndarray
    dcs: str
    map_texts: list
    panel_texts: list
    title_lines: list
    legend: list
    symbols: list           # dict(type, x, y (W), score, ...)
    routes: list            # dict(type, coords (W))
    base_pts: np.ndarray    # (N,2) in W
    frame_w: np.ndarray | None
    unit_m: float | None    # metres per W unit at 1:1 (e.g. px -> mm on paper), None if unknown
    scale_hint: int | None
    is_schematic: bool
    gray: bool = False
    notes: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    image: np.ndarray | None = None
    image_vec: np.ndarray | None = None              # render without embedded pictures (when the sheet has a photo)
    ocr_map: object = None                           # callable: read the map's drawn lettering by OCR (PDFs)
    non_plan: str = ""                               # the sheet's own title, when it says notes / details / legend
    callouts: list = field(default_factory=list)     # handhole callout tables: dict(bbox px, fields)
    px_mm: float = 0.0
    geo_points: list = field(default_factory=list)   # lat/long written on the sheet: dict(x, y (W), lat, lon)
    preview: np.ndarray | None = None        # RGB preview of the sheet for the UI
    A_prev2w: np.ndarray | None = None       # preview pixel -> W
    page: int = 0
    n_pages: int = 1


SCALE_RE = re.compile(r"(?<![\d/.])1\s*:\s*(\d{3,6})(?![\d/])")
# US engineering scales: 1" = 100' (1:1200), 1 IN = 50 FT (1:600) ...
US_SCALE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\"|''|\u201d|IN(?:CH(?:ES)?)?\.?)\s*=\s*(\d+(?:\.\d+)?)\s*"
                         r"(?:'|\u2019|FT\.?|FEET|FOOT)", re.I)
US_SCALE_LOOSE = re.compile(r"(?<![\d.])1\s*(?:\"|''|\u201d|IN\.?|INCH)?\s*=\s*(\d{2,4})(?!\d)")
STD_SCALES = (200, 250, 500, 1000, 1250, 2000, 2500, 5000, 10000, 120, 240, 360, 480, 600, 1200, 2400, 4800)
ID_RE = re.compile(r"\b([A-Z]{1,4})[- ]?(\d{2,5})\b")


def _title_info(panel_texts):
    lines = [t.text for t in panel_texts]
    scale = None
    for s in sorted(lines, key=lambda x: 0 if ("SCALE" in x.upper() or "@" in x) else 1):
        m = SCALE_RE.search(s)
        if m and 100 <= int(m.group(1)) <= 100000:
            scale = int(m.group(1))
            break
    if scale is None:                      # US: 1" = 100' -> 1:1200
        for s in sorted(lines, key=lambda x: 0 if "SCALE" in x.upper() else 1):
            m = US_SCALE_RE.search(s)
            if m and float(m.group(1)) > 0:
                v = int(round(float(m.group(2)) * 12.0 / float(m.group(1))))
                if 60 <= v <= 100000:
                    scale = v
                    break
            m = US_SCALE_LOOSE.search(s) if "SCALE" in s.upper() else None
            if m:                          # OCR dropped the inch / foot marks
                v = int(m.group(1)) * 12
                if 120 <= v <= 12000:
                    scale = v
                    break
    if scale is None:                      # OCR often reads "1:1250" as "11250" / "111250"
        for s in lines:
            if "SCALE" in s.upper() or "@" in s:
                for run in re.findall(r"\d{4,7}", s.replace(" ", "")):
                    hit = [v for v in sorted(STD_SCALES, key=lambda v: -len(str(v))) if run.endswith(str(v)) and len(run) > len(str(v))]
                    if hit:
                        scale = hit[0]
                        break
            if scale:
                break
    if scale is None:                      # US civil sheets write 1" = 50' as "1:50" (a metric 1:50 is never a street plan)
        said = any(re.search(r"SCALE|HORIZ", s, re.I) for s in lines)
        for s in lines:
            if re.search(r"SCALE|HORIZ", s, re.I) or (said and re.fullmatch(r"\s*1\s*:\s*\d{2}\s*", s)):
                m = re.search(r"(?<![\d/.:])1\s*:\s*(\d{2})(?![\d/:])", s)
                if m and 10 <= int(m.group(1)) <= 99:
                    scale = int(m.group(1)) * 12
                    break
    if scale is None:                      # a form-style title block: "HORIZONTAL:" in one field, "50'" in the next
        for t in panel_texts:
            if not re.search(r"HORIZ", t.text, re.I):
                continue
            for u in panel_texts:
                if u is t or abs(u.cy - t.cy) > 0.9 * max(t.size, u.size) or not 0 < u.cx - t.cx < 14 * max(t.size, 4):
                    continue
                m = re.fullmatch(r"\s*(?:1\s*(?:\"|''|IN\.?)?\s*=\s*)?(\d{2,3})\s*(?:'|FT\.?|FEET)\s*", u.text, re.I)
                if m and 10 <= int(m.group(1)) <= 400:
                    scale = int(m.group(1)) * 12
                    break
            if scale:
                break
    joined = " ".join(lines).upper()
    schem = ("SCHEMATIC" in joined) or ("NOT TO SCALE" in joined) or ("N.T.S" in joined) or \
        bool(re.search(r"\bNTS\b", joined))
    return lines, scale, schem


# ---------------------------------------------------------------------------
# OCR for rasters
# ---------------------------------------------------------------------------
NON_PLAN_TITLE = re.compile(r"\b(GENERAL NOTES|TYPICAL .*DETAILS?|DETAILS?\s*$|DETAILS?:|SYMBOLOGY|^\s*PROFILES?\s*$|"
                            r"LEGENDS?\s*$|TRAFFIC CONTROL|LANE CLOSURE|COVER SHEET|SHEET INDEX|BILL OF MATERIALS|"
                            r"SPECIFICATIONS|EROSION CONTROL|PLACEMENT GUIDELINES|^\s*TERMINAL SHEET\s*$|"
                            r"CABLE (AND|&) TAIL|SPLICE (SHEET|DIAGRAM|DETAIL)|SPLITTER (SHEET|TABLE|ASSIGNMENT)|^\s*COMMENT REPORT\s*$|"
                            r"REVIEW COMMENTS)\b", re.I)
LAT_RE = re.compile(r"\bLAT(?:ITUDE)?\.?\s*[:=]?\s*(-?\d{1,2}\.\d{4,})", re.I)
LON_RE = re.compile(r"\bLONG?(?:ITUDE)?\.?\s*[:=]?\s*(-?\d{1,3}\.\d{4,})", re.I)
PAIR_RE = re.compile(r"(?<![\d.])(-?\d{1,2}\.\d{4,})\s*\u00b0?\s*[,/ ]\s*(-?\d{1,3}\.\d{4,})(?![\d.])")


def geo_points(texts):
    """Latitude / longitude written on the sheet, with where they are written (W units).
    Callouts give 'LAT: 39.798147' / 'LONG: -104.734198' on separate lines, or '39.7778,-104.7692'."""
    out = []
    used = set()
    for i, t in enumerate(texts):
        m = PAIR_RE.search(t.text)
        if m:
            out.append(dict(x=t.cx, y=t.cy, lat=float(m.group(1)), lon=float(m.group(2)), size=t.size))
            used.add(i)
    lats = [(i, t, float(m.group(1))) for i, t in enumerate(texts) if i not in used and (m := LAT_RE.search(t.text))]
    lons = [(i, t, float(m.group(1))) for i, t in enumerate(texts) if i not in used and (m := LON_RE.search(t.text))]
    for i, t, la in lats:
        if i in [j for j, _, _ in lons]:          # both on one line
            lo = [v for j, _, v in lons if j == i][0]
            out.append(dict(x=t.cx, y=t.cy, lat=la, lon=lo, size=t.size))
            continue
        best = None
        for j, u, lo in lons:
            d = math.hypot(u.cx - t.cx, u.cy - t.cy)
            if d < 6 * max(t.size, u.size) and (best is None or d < best[0]):
                best = (d, u, lo)
        if best:
            out.append(dict(x=(t.cx + best[1].cx) / 2, y=(t.cy + best[1].cy) / 2, lat=la, lon=best[2], size=t.size))
    # bare pairs on two lines beside a "GPS" tag: "35.177055" over "-80.817055"
    bare = [(i, t, float(t.text.strip().rstrip("\u00b0"))) for i, t in enumerate(texts)
            if i not in used and re.fullmatch(r"\s*-?\d{1,3}\.\d{5,}\u00b0?\s*", t.text)]
    taken = set()
    for i, t, a in bare:
        a = abs(a)                                     # OCR sometimes reads a stray mark as a minus sign
        if i in taken or not (0 < a <= 85):
            continue
        cands = [(math.hypot(u.cx - t.cx, u.cy - t.cy), j, u, b) for j, u, b in bare
                 if j != i and j not in taken and b < 0 and abs(b) > 20 and math.hypot(u.cx - t.cx, u.cy - t.cy) < 3.5 * t.size]
        if cands:
            _, j, u, b = min(cands)
            taken.update((i, j))
            out.append(dict(x=(t.cx + u.cx) / 2, y=(t.cy + u.cy) / 2, lat=a, lon=b, size=t.size))
    return [g for g in out if 0 < abs(g["lat"]) <= 85 and 0 < abs(g["lon"]) <= 180]


def _clean(s):
    s = re.sub(r"[^A-Za-z0-9 '/&().:-]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def ocr_panel(img, quad, px_mm):
    """OCR the legend / title panel. The panel is rectified (scans are skewed), read in two
    whole-panel passes, then row by row between the title block's ruled lines, because
    Tesseract's layout analysis sometimes drops short rows. Returns Text list (original pixel coords)."""
    if quad is None:
        return []
    q = np.asarray(quad, np.float32)
    Wp = int(round(max(np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[3])))))
    Hp = int(round(max(np.hypot(*(q[3] - q[0])), np.hypot(*(q[2] - q[1])))))
    f = max(1.0, 11.0 / px_mm)                       # aim for ~11 px/mm for tesseract
    Wr, Hr = int(Wp * f), int(Hp * f)
    dst = np.array([[0, 0], [Wr, 0], [Wr, Hr], [0, Hr]], np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    Mi = np.linalg.inv(M)
    crop = cv2.warpPerspective(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), M, (Wr, Hr), flags=cv2.INTER_CUBIC, borderValue=255)

    def back(x, y):
        p = Mi @ np.array([x, y, 1.0])
        return p[0] / p[2], p[1] / p[2]
    words = []

    def add_words(d, dx=0, dy=0):
        for i in range(len(d["text"])):
            t = d["text"][i].strip()
            if not t or float(d["conf"][i]) <= 20:
                continue
            w = (t, d["left"][i] + dx, d["top"][i] + dy, d["width"][i], d["height"][i], float(d["conf"][i]))
            if not any(t == q_[0] and abs(w[1] - q_[1]) < 0.5 * q_[4] and abs(w[2] - q_[2]) < 0.5 * q_[4] for q_ in words):
                words.append(w)
    for cfg in ("--psm 11", "--psm 6"):
        add_words(pytesseract.image_to_data(crop, config=cfg, output_type=pytesseract.Output.DICT))
    # row-by-row reading between ruled lines (title blocks are tables)
    paper = float(np.median(crop))
    bw = (crop < min(205.0, 0.85 * paper)).astype(np.uint8)          # thin grey rules survive scanning blur
    bw = cv2.dilate(bw, np.ones((3, 1), np.uint8))                      # tolerate a pixel of residual skew
    cov = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, Wr // 3), 1))).sum(1)
    rules = np.where(cov > 0.5 * Wr)[0]
    ys = []
    for y in rules:
        if not ys or y - ys[-1][-1] > 3:
            ys.append([y])
        else:
            ys[-1].append(y)
    ys = [int(np.mean(g)) for g in ys]
    for a, b in zip(ys[:-1], ys[1:]):
        hmm = (b - a) / (px_mm * f)
        if 3.0 <= hmm <= 25.0:
            strip = crop[a + 3:b - 2, 4:Wr - 4]
            if strip.size:
                add_words(pytesseract.image_to_data(strip, config="--psm 7", output_type=pytesseract.Output.DICT), 4, a + 3)
    # group words into lines: walk left-to-right, attach to a line whose right end is close
    words.sort(key=lambda w: w[1])
    lines = []
    for w in words:
        cyw = w[2] + w[4] / 2
        best = None
        for L in lines:
            hh = max(L["h"], w[4])
            if abs(L["cy"] - cyw) < 0.55 * hh and -0.4 * hh <= w[1] - L["x1"] < 2.6 * hh:
                best = L
                break
        if best is None:
            lines.append(dict(words=[w], cy=cyw, x1=w[1] + w[3], h=w[4]))
        else:
            best["words"].append(w)
            best["x1"] = max(best["x1"], w[1] + w[3])
            best["cy"] = np.mean([q_[2] + q_[4] / 2 for q_ in best["words"]])
            best["h"] = max(best["h"], w[4])
    out = []
    seen = set()
    for L in lines:
        ws = sorted(L["words"], key=lambda w: w[1])
        # drop leading tokens that are legend symbols misread as characters: short, and set apart from the label
        while len(ws) > 1 and len(ws[0][0]) <= 3 and (ws[1][1] - (ws[0][1] + ws[0][3])) > 1.3 * max(ws[1][4], 1):
            ws = ws[1:]
        while len(ws) > 1 and sum(ch.isalnum() for ch in ws[0][0]) < 2 and not ws[0][0].startswith("("):
            ws = ws[1:]
        s_ = _clean(" ".join(w[0] for w in ws))
        key = (s_, int(L["cy"] // max(L["h"], 1)))
        if not s_ or key in seen:
            continue
        seen.add(key)
        rx0, rx1 = ws[0][1], ws[-1][1] + ws[-1][3]
        ry0, ry1 = min(w[2] for w in ws), max(w[2] + w[4] for w in ws)
        c = np.array([back(x, y) for x, y in ((rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1))])
        lx0, ly0 = c.min(0)
        lx1, ly1 = c.max(0)
        x0l, _ = back(rx0, (ry0 + ry1) / 2)
        out.append(Text(s_, (lx0 + lx1) / 2, (ly0 + ly1) / 2, 0.0, (ry1 - ry0) / f, (rx1 - rx0) / f, x0l, ly0, lx1, ly1,
                        float(np.mean([w[5] for w in ws])), "ocr"))
    return out


def spot_text(gray, region_mask, px_mm, exclude_mask=None):
    """Find rotated text lines in the map frame and OCR them in one batched tesseract call."""
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 22)
    thr[region_mask == 0] = 0
    if exclude_mask is not None:
        thr[exclude_mask > 0] = 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(thr, 8)
    W, H, A = stats[:, 2], stats[:, 3], stats[:, 4]
    size = np.maximum(W, H).astype(float)
    lo, hi = 0.55 * px_mm, 3.6 * px_mm
    cand = np.where((size >= lo) & (size <= hi) & (A >= 4) & (A <= 0.75 * size * size))[0]
    cand = cand[cand != 0]
    if len(cand) < 3:
        return []
    P = cent[cand]
    S = size[cand]
    parent = np.arange(len(cand))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    tree = cKDTree(P)
    for i, j in tree.query_pairs(r=1.35 * hi):
        d = np.hypot(*(P[i] - P[j]))
        m = max(S[i], S[j])
        if d < 1.25 * m and 0.4 < S[i] / S[j] < 2.5:
            parent[find(i)] = find(j)
    groups = {}
    for i in range(len(cand)):
        groups.setdefault(find(i), []).append(i)
    glist = []
    for g in groups.values():
        if len(g) < 3:
            continue
        pts = P[g]
        c = pts.mean(0)
        if len(g) >= 3:
            u, s_, vt = np.linalg.svd(pts - c)
            ax = vt[0]
        if ax[0] < 0:
            ax = -ax
        ang = math.atan2(ax[1], ax[0])        # image coords (y down)
        nrm = np.array([-ax[1], ax[0]])
        # extents from member bounding boxes
        corners = []
        for i in g:
            x, y, w, h = stats[cand[i], :4]
            corners += [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
        corners = np.array(corners, float) - c
        a_ext = corners @ ax
        n_ext = corners @ nrm
        glist.append(dict(c=c, ang=ang, ax=ax, along=(a_ext.min(), a_ext.max()), across=(n_ext.min(), n_ext.max()),
                          h=float(np.median(S[g])), n=len(g)))
    # merge collinear groups (word gaps)
    merged = True
    while merged:
        merged = False
        for i in range(len(glist)):
            for j in range(i + 1, len(glist)):
                a, b = glist[i], glist[j]
                if abs(math.sin(a["ang"] - b["ang"])) > 0.17:
                    continue
                d = b["c"] - a["c"]
                off = abs(d @ np.array([-a["ax"][1], a["ax"][0]]))
                gap = abs(d @ a["ax"]) - (a["along"][1] - a["along"][0]) / 2 - (b["along"][1] - b["along"][0]) / 2
                hm = max(a["h"], b["h"])
                if off < 0.6 * hm and gap < 1.6 * hm:
                    # merge b into a
                    pts = []
                    for gg in (a, b):
                        for e in gg["along"]:
                            pts.append(gg["c"] + gg["ax"] * e)
                    pts = np.array(pts)
                    c = pts.mean(0)
                    ax = a["ax"]
                    al = (pts - c) @ ax
                    across = (min(a["across"][0], b["across"][0]), max(a["across"][1], b["across"][1]))
                    glist[i] = dict(c=c, ang=a["ang"], ax=ax, along=(al.min(), al.max()), across=across, h=hm, n=a["n"] + b["n"])
                    glist.pop(j)
                    merged = True
                    break
            if merged:
                break
    if not glist:
        return []
    # batch OCR: deskew each group, normalise height, stack both orientations
    target_h = 34
    tiles, meta = [], []
    for gi, g in enumerate(glist):
        L = g["along"][1] - g["along"][0]
        Hh = g["across"][1] - g["across"][0]
        if L < 1.5 * g["h"]:
            continue
        M = cv2.getRotationMatrix2D((float(g["c"][0]), float(g["c"][1])), math.degrees(g["ang"]), 1.0)
        wpad, hpad = L + 1.2 * g["h"], Hh + 0.9 * g["h"]
        M[0, 2] += wpad / 2 - g["c"][0]
        M[1, 2] += hpad / 2 - g["c"][1]
        crop = cv2.warpAffine(gray, M, (int(wpad), int(hpad)), flags=cv2.INTER_CUBIC, borderValue=255)
        f = target_h / max(hpad, 1)
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        for flip in (0, 1):
            t = crop if flip == 0 else cv2.rotate(crop, cv2.ROTATE_180)
            tiles.append(t)
            meta.append((gi, flip))
    if not tiles:
        return []
    gap = 26
    Wc = max(t.shape[1] for t in tiles) + 40
    Hc = sum(t.shape[0] + gap for t in tiles) + gap
    canvas = np.full((Hc, Wc), 255, np.uint8)
    spans = []
    y = gap
    for t in tiles:
        canvas[y:y + t.shape[0], 20:20 + t.shape[1]] = t
        spans.append((y, y + t.shape[0]))
        y += t.shape[0] + gap
    d = pytesseract.image_to_data(canvas, config="--psm 6", output_type=pytesseract.Output.DICT)
    res = {}
    starts = np.array([s[0] for s in spans])
    for i in range(len(d["text"])):
        w = d["text"][i].strip()
        if not w:
            continue
        cyw = d["top"][i] + d["height"][i] / 2
        k = int(np.searchsorted(starts, cyw, side="right") - 1)
        if k < 0 or not (spans[k][0] - 4 <= cyw <= spans[k][1] + 4):
            continue
        res.setdefault(k, []).append((d["left"][i], w, float(d["conf"][i])))
    out = []
    for gi, g in enumerate(glist):
        best = None
        for k, (gj, flip) in enumerate(meta):
            if gj != gi or k not in res:
                continue
            ws = sorted(res[k])
            s = _clean(" ".join(w for _, w, _ in ws))
            conf = float(np.mean([c for _, _, c in ws]))
            alpha = sum(ch.isalpha() for ch in s)
            score = conf + 2 * alpha
            if s and (best is None or score > best[0]):
                best = (score, s, conf)
        if best is None:
            continue
        ang_w = -g["ang"]                       # y-up
        L = g["along"][1] - g["along"][0]
        out.append(Text(best[1], float(g["c"][0]), float(g["c"][1]), ang_w, g["h"], L,
                        conf=best[2], source="ocr"))
    return out


# ---------------------------------------------------------------------------
# PDF / raster -> IR
# ---------------------------------------------------------------------------
QTY_CHARS = "0123456789'\"-.,xX/FfHDPECTmMSRductsN "
_QTY_HINT = re.compile(r"\d\s*(?:'|\"|F\b|FT\b|M\b|MM\b|CT\b)|\d\s*[-xX]\s*\d", re.I)


def read_route_text(gray, routes, px_mm, max_tiles=260):
    """Quantities are written along the cable they describe ("235' 144F 2-1.25\" HDPE"). Small text over linework is
    lost by whole-page spotting, so read strips either side of each traced route instead: each strip is cut parallel
    to the route, uprighted, cleaned of the long parallel lines (the route itself, kerbs) and read in one batched
    Tesseract call with a quantity-only character set. Returns Text in image pixels (like spot_text)."""
    near, far = 0.3 * px_mm, 4.4 * px_mm
    hgt = far - near
    win, step = 55 * px_mm, 38 * px_mm
    f = 20.0 / px_mm                                  # ~20 px per mm for tesseract
    tiles, meta = [], []

    def windows(P):
        seg = np.hypot(*np.diff(P, axis=0).T)
        cum = np.r_[0, np.cumsum(seg)]
        L = cum[-1]
        if L < 7 * px_mm:
            return []
        out = []
        starts = list(np.arange(0, max(L - win, 0) + 1e-6, step)) or [0.0]
        if starts[-1] + win < L:
            starts.append(max(0.0, L - win))

        def at(d):
            k = int(np.clip(np.searchsorted(cum, d, side="right") - 1, 0, len(seg) - 1))
            t = (d - cum[k]) / max(seg[k], 1e-9)
            return P[k] + (P[k + 1] - P[k]) * t

        def add(d0, d1, depth=0):
            a, b = at(d0), at(d1)
            ch = b - a
            n_ = float(np.hypot(*ch))
            if n_ < 6 * px_mm:
                return
            u = ch / n_
            mid = P[(cum >= d0) & (cum <= d1)]
            dev = np.abs((mid - a) @ np.array([-u[1], u[0]])).max() if len(mid) else 0.0
            if dev > 1.2 * px_mm and depth < 3:
                m = (d0 + d1) / 2
                add(d0, m, depth + 1)
                add(m, d1, depth + 1)
                return
            out.append((a, b))
        for d0 in starts:
            add(d0, min(L, d0 + win))
        return out

    for ri, r in enumerate(routes):
        P = np.asarray(r["pix"], float)
        if len(P) < 2:
            continue
        for a, b in windows(P):
            d = b - a
            n_ = float(np.hypot(*d))
            d = d / n_
            if d[0] < -1e-6 or (abs(d[0]) <= 1e-6 and d[1] > 0):    # read left to right (or upwards)
                a, b, d = b, a, -d
            nrm = np.array([-d[1], d[0]])                           # strip 'down' in the image
            for t0 in (-far, near):
                M = np.array([[d[0], nrm[0], a[0] + t0 * nrm[0]], [d[1], nrm[1], a[1] + t0 * nrm[1]]], np.float64)
                crop = cv2.warpAffine(gray, M, (int(n_), int(hgt)), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                      borderValue=255)
                ink = crop < 150
                if ink.mean() < 0.01:
                    continue
                lines = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, max(8, int(5 * px_mm))), np.uint8))
                crop = crop.copy()
                crop[cv2.dilate(lines, np.ones((3, 1), np.uint8)) > 0] = 255
                if (crop < 150).mean() < 0.006:
                    continue
                crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
                tiles.append(crop)
                meta.append((a, d, nrm, t0))
                if len(tiles) >= max_tiles:
                    break
    if not tiles:
        return []
    gap = 30
    Wc = max(t.shape[1] for t in tiles) + 40
    Hc = sum(t.shape[0] + gap for t in tiles) + gap
    canvas = np.full((Hc, Wc), 255, np.uint8)
    spans = []
    y = gap
    for t in tiles:
        canvas[y:y + t.shape[0], 20:20 + t.shape[1]] = t
        spans.append((y, y + t.shape[0]))
        y += t.shape[0] + gap
    import shlex                                     # the set holds ' and ": quote it for pytesseract's shlex split
    cfg = "--psm 6 -c tessedit_char_whitelist=" + shlex.quote(QTY_CHARS.replace(" ", "")) + " -c preserve_interword_spaces=1"
    dd = pytesseract.image_to_data(canvas, config=cfg, output_type=pytesseract.Output.DICT)
    words = {}
    starts = np.array([s_[0] for s_ in spans])
    for i in range(len(dd["text"])):
        w = dd["text"][i].strip()
        if not w:
            continue
        cyw = dd["top"][i] + dd["height"][i] / 2
        k = int(np.searchsorted(starts, cyw, side="right") - 1)
        if k < 0 or not (spans[k][0] - 4 <= cyw <= spans[k][1] + 4):
            continue
        words.setdefault(k, []).append((dd["left"][i] - 20, dd["width"][i], w, float(dd["conf"][i])))
    out = []
    for k, ws in words.items():
        ws.sort()
        # split a strip into separate labels where the gap between words is large (two labels on one long span)
        groups, cur = [], [ws[0]]
        for w in ws[1:]:
            if w[0] - (cur[-1][0] + cur[-1][1]) > 3.0 * 20:
                groups.append(cur)
                cur = [w]
            else:
                cur.append(w)
        groups.append(cur)
        a, d, nrm, t0 = meta[k]
        for g in groups:
            txt = " ".join(w[2] for w in g).replace(",", ".")
            if not _QTY_HINT.search(txt):
                continue
            x0, x1 = g[0][0] / f, (g[-1][0] + g[-1][1]) / f
            c = a + d * ((x0 + x1) / 2) + nrm * (t0 + hgt / 2)
            out.append(Text(txt, float(c[0]), float(c[1]), float(math.atan2(-d[1], d[0])), 1.8 * px_mm,
                            max(x1 - x0, px_mm), conf=float(np.mean([w[3] for w in g])), source="route-ocr"))
    return out


def _text_rect_mask(shape, texts, pad):
    m = np.zeros(shape[:2], np.uint8)
    for t in texts:
        a = -t.angle                            # back to image coords
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        c = np.array([t.cx, t.cy])
        hl, hh = t.length / 2 + pad, t.size * 0.6 + pad
        poly = np.array([c - u * hl - v * hh, c + u * hl - v * hh, c + u * hl + v * hh, c - u * hl + v * hh], np.int32)
        cv2.fillConvexPoly(m, poly, 1)
    return m


def _inside(quad, x, y):
    return quad is not None and cv2.pointPolygonTest(quad.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0


def _raster_common(img, texts_all, px_mm, kind, A_w2dcs, dcs, have_text_layer, timings, img_vec=None, legend_fallback=None,
                   marker=None):
    """img_vec: the same page rendered without its embedded pictures (aerial photo backdrops). When given, all the
    vision runs on it; `img` stays the preview."""
    t0 = time.time()
    img_show = img
    if img_vec is not None:
        img = img_vec
    img_wb, paper = vision.white_balance(img)
    frame, panel = vision.find_frame_panel(img)
    fmask = vision.quad_mask(img.shape, frame, shrink_px=int(1.0 * px_mm))
    # colour present? Count clearly chromatic pixels on the white-balanced sheet (paper tint removed). A sparse
    # US design (white space, grey right-of-way lines) can have well under 0.5% coloured ink, so no percentile test.
    lab = cv2.cvtColor(img_wb[::4, ::4], cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    gray_mode = bool((chroma > 18).mean() < 0.0001)
    timings["frame"] = time.time() - t0
    t0 = time.time()
    if have_text_layer:
        panel_texts = [t for t in texts_all if _inside(panel, t.cx, t.cy)]
        map_texts = [t for t in texts_all if _inside(frame, t.cx, t.cy) or frame is None]
    else:
        panel_texts = ocr_panel(img, panel, px_mm)
        gray = cv2.cvtColor(img_wb, cv2.COLOR_RGB2GRAY)
        map_texts = spot_text(gray, fmask, px_mm)
    timings["text"] = time.time() - t0
    t0 = time.time()
    title_lines, scale, schem = _title_info(panel_texts)
    if scale is None:                      # title panel not found or scale written elsewhere: look over the whole sheet
        _, scale, _ = _title_info(texts_all if have_text_layer else map_texts + panel_texts)
    if schem and scale is not None and "SCHEMATIC" not in " ".join(title_lines).upper():
        schem = False                      # "NTS" in one title-block field, a real scale in another: a scaled plan
    legend = vision.parse_legend(img_wb, panel, panel_texts, px_mm)
    from_set = False
    if not [e for e in legend if e.type] and legend_fallback is not None:
        ext = legend_fallback()
        if ext:
            legend, from_set = ext, True
    symbols = vision.detect_symbols(img_wb, fmask, legend, px_mm, gray_mode=gray_mode, strict=from_set)
    if from_set and have_text_layer:
        # symbols learned from a legend sheet are small outlines: a hit inside a piece of text is a letter (O, 0, D)
        def in_text(d):
            return any(t.x0 - 2 <= d["u"] <= t.x1 + 2 and t.y0 - 2 <= d["v"] <= t.y1 + 2 for t in texts_all)
        symbols = [d for d in symbols if not in_text(d)]
    marker_legend = []
    if marker:
        # a GIS export: the symbols are glyphs in the file, read exactly; picture matching is not needed
        inside = lambda u, v: 0 <= int(v) < fmask.shape[0] and 0 <= int(u) < fmask.shape[1] and fmask[int(v), int(u)] > 0
        msyms, marker_legend = marker_assign(marker[0], marker[1], inside)
        if msyms:
            symbols = msyms
    timings["symbols"] = time.time() - t0
    t0 = time.time()
    routes = vision.extract_routes(img_wb, fmask, legend, symbols, px_mm, gray_mode=gray_mode)
    if from_set and have_text_layer and routes:
        # callout tables are often drawn in the cable's colour: a traced line that runs through text is table ruling
        tm = np.zeros(img.shape[:2], np.uint8)
        pad = int(1.2 * px_mm)
        for t in texts_all:
            if len(t.text.strip()) >= 2:
                cv2.rectangle(tm, (int(t.x0) - pad, int(t.y0) - pad), (int(t.x1) + pad, int(t.y1) + pad), 1, -1)
        kept = []
        for r in routes:
            px = np.asarray(r["pix"])
            # sample along the polyline, not just its vertices
            seg = np.diff(px, axis=0)
            n = np.maximum(1, (np.hypot(seg[:, 0], seg[:, 1]) / (2 * px_mm)).astype(int))
            pts = np.vstack([px[i] + np.linspace(0, 1, k + 1)[:, None] * seg[i] for i, k in enumerate(n)]) if len(seg) else px
            u = np.clip(pts[:, 0].astype(int), 0, tm.shape[1] - 1)
            v = np.clip(pts[:, 1].astype(int), 0, tm.shape[0] - 1)
            length = float(np.hypot(seg[:, 0], seg[:, 1]).sum()) if len(seg) else 0.0
            if tm[v, u].mean() < 0.3 and length >= 10 * px_mm:      # and not a stray dab of the cable's colour
                kept.append(r)
        routes = kept
    route_texts = []
    if not have_text_layer and routes:              # scans: read the quantities written along the routes
        t1 = time.time()
        try:
            route_texts = read_route_text(cv2.cvtColor(img_wb, cv2.COLOR_RGB2GRAY), routes, px_mm)
        except Exception:
            route_texts = []
        timings["route_text"] = time.time() - t1
    # (route texts stay out of the base-map exclusion: their strips overlap the kerb lines beside the cable)
    excl = _text_rect_mask(img.shape, map_texts, pad=0.4 * px_mm)
    map_texts = map_texts + route_texts
    for d in symbols:
        cv2.circle(excl, (int(d["u"]), int(d["v"])), int(d["size"] * 0.75), 1, -1)
    lab_wb = cv2.cvtColor(img_wb, cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma_wb = np.hypot(lab_wb[:, :, 1] - 128, lab_wb[:, :, 2] - 128)
    for e in legend:
        if e.kind == "line" and e.chromatic and not gray_mode:
            # cable colours are left out of the base map; on a scan a washed-out blue sits close to grey, so only
            # clearly coloured pixels count (grey kerb lines must survive)
            ev = (vision.colour_evidence(lab_wb, e.colour, de_max=45) > 0.3) & (chroma_wb > 12)
            excl |= cv2.dilate(ev.astype(np.uint8), np.ones((5, 5), np.uint8))
    base = vision.base_linework(img_wb, fmask, excl, px_mm)
    timings["routes_linework"] = time.time() - t0

    def toW(u, v):
        return np.c_[np.asarray(u, float), -np.asarray(v, float)]
    for t in map_texts + panel_texts:
        t.cy_img = t.cy
    syms = [dict(type=d["type"], x=d["u"], y=-d["v"], score=d["score"], size=d["size"], status=d.get("status", ""),
                 legend_label=d.get("legend_label", "")) for d in symbols]
    rts = [dict(type=r["type"], coords=toW(r["pix"][:, 0], r["pix"][:, 1])) for r in routes]
    base_w = toW(base[:, 0], base[:, 1]) if len(base) else np.zeros((0, 2))
    frame_w = toW(frame[:, 0], frame[:, 1]) if frame is not None else None
    # texts to W (keep pixel copies for neighbourhood lookups)
    for t in map_texts + panel_texts:
        t.u, t.v = t.cx, t.cy
        t.cx, t.cy = t.cx, -t.cy
    ir = SheetIR(kind=kind, A_w2dcs=A_w2dcs, dcs=dcs, map_texts=map_texts, panel_texts=panel_texts,
                 title_lines=title_lines, legend=legend, symbols=syms, routes=rts, base_pts=base_w, frame_w=frame_w,
                 unit_m=1.0 / px_mm / 1000.0, scale_hint=scale, is_schematic=schem, gray=gray_mode, timings=timings,
                 image=img_show)
    if have_text_layer:
        # CAD plots often draw street names as line-font strokes that never reach the PDF text layer. If the text
        # layer yields too few street names, the locator calls this to read the map by OCR, as a scan would be.
        def _ocr_map(ir=ir, img_wb=img_wb, fmask=fmask, px_mm=px_mm):
            ir.ocr_map = None
            gray = cv2.cvtColor(img_wb, cv2.COLOR_RGB2GRAY)
            em = np.zeros(img_wb.shape[:2], np.uint8)
            pad = int(0.4 * px_mm)
            for t in ir.map_texts:
                cv2.rectangle(em, (int(t.x0) - pad, int(t.y0) - pad), (int(t.x1) + pad, int(t.y1) + pad), 1, -1)
            new = spot_text(gray, fmask, px_mm, exclude_mask=em)
            for t in new:
                t.cy_img = t.cy
                t.u, t.v = t.cx, t.cy
                t.cx, t.cy = t.cx, -t.cy
            ir.map_texts = ir.map_texts + new
            ir.geo_points = geo_points(ir.map_texts)      # coordinates lettered beside handholes are read too
            ir.notes.append("Street names on this sheet are drawn, not typed: read by OCR.")
            return len(new)
        ir.ocr_map = _ocr_map
    ir.geo_points = geo_points(map_texts + panel_texts)
    # a sheet whose own title says it is notes, details, a legend or traffic control is not a plan to place
    if have_text_layer:
        big = sorted([t for t in texts_all if len(t.text.strip()) >= 8 and sum(c.isalpha() for c in t.text) >= 6],
                     key=lambda t: -t.size)[:3]
        for t in big:
            if NON_PLAN_TITLE.search(t.text.replace("\xa0", " ")) and t.size >= 1.5 * float(np.median([x.size for x in texts_all])):
                ir.non_plan = t.text.strip()
                break
    try:                                   # handhole callout tables (pixel coords; cy_img is the image-space row)
        from . import callouts as _co
        _own = [t for t in map_texts if getattr(t, "source", "") != "route-ocr"]
        ir.callouts = _co.read_tables(_own, px_mm)
        _notes = _co.read_notes(_own, px_mm) if have_text_layer else []
        if _notes:
            ir.callouts = ir.callouts + _notes
            _new = [m for m in _co.note_marks(_own, px_mm, _notes)
                    if not any(np.hypot(m["x"] - o["x"], m["y"] - o["y"]) < 3 * px_mm for o in ir.symbols)]
            if _new:
                ir.symbols = list(ir.symbols) + _new
                ir.notes.append(f"{len(_new)} handhole(s) read from the lettered marks and note blocks on the sheet.")
    except Exception:
        ir.callouts = []
    ir.px_mm = px_mm
    ir.marker_legend = marker_legend
    ir.image_vec = img if img_vec is not None else None      # the sheet without its aerial photo
    if img_vec is not None:
        ir.notes.append("Aerial photo backdrop ignored when reading the linework.")
    if gray_mode:
        ir.notes.append("Greyscale image: symbols matched on shape only; cable routes not separable by colour.")
    if from_set:
        ir.notes.append("Symbols learned from the legend sheet in this drawing set.")
    if not legend:
        ir.notes.append("No legend found on the sheet.")
    return ir


def pdf_page_count(path):
    import pymupdf as fitz
    return len(fitz.open(path))


def make_preview(ir, max_w=1800):
    """Downscaled preview image + preview-pixel -> W mapping (rasters: W = (u, -v))."""
    if ir.image is None:
        return ir
    h, w = ir.image.shape[:2]
    k = min(1.0, max_w / w)
    ir.preview = cv2.resize(ir.image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else ir.image.copy()
    ir.A_prev2w = np.array([[1 / k, 0, 0], [0, -1 / k, 0], [0, 0, 1.0]])
    return ir


# GIS exports (ArcGIS) draw every map symbol as a glyph from a marker font: the symbol is a piece of "text"
SYMBOL_FONT = re.compile(r"^(?:[A-Z]{6}\+)?ESRI(?!North)", re.I)



def scale_bar(page):
    """The drawn scale bar of a sheet that states no scale in words: a row of numbers starting at 0 ("0  20.7  41.5
    Feet") whose spacing on the paper is in proportion to their values. Returns the scale ratio (1:n) or None.
    Rows that are not in proportion (the axes of a profile view) are not scale bars."""
    import pymupdf as fitz
    R = page.rotation_matrix if page.rotation else fitz.Matrix(1, 1)
    nums, words = [], []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for sp in l["spans"]:
                t = sp["text"].strip()
                r = fitz.Rect(sp["bbox"]) * R
                if re.fullmatch(r"\d{1,4}(?:\.\d+)?", t):
                    nums.append((float(t), (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, sp["size"]))
                elif t:
                    words.append((t.upper(), (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    best = None
    for v0, x0, y0, sz in nums:
        if v0 != 0:
            continue
        row = sorted([(v, x) for v, x, y, s2 in nums if v > 0 and abs(y - y0) < 0.6 * sz and 0 < x - x0 < 600
                      and abs(s2 - sz) < 0.3 * sz], key=lambda q: q[1])
        if not row or any(b_[0] <= a_[0] for a_, b_ in zip(row, row[1:])):
            continue
        per = [v / (x - x0) for v, x in row]                 # units per point of paper
        if len(row) >= 2 and max(per) / min(per) > 1.04:
            continue
        near = [w for w, x, y in words if abs(y - y0) < 4 * sz and x0 - 350 < x < row[-1][1] + 120]
        unit = None
        if any(re.fullmatch(r"(FEET|FOOT|FT\.?|')", w) or re.search(r"\bFEET\b", w) for w in near):
            unit = 12.0 * 72.0                               # feet per point -> ratio
        elif any(re.fullmatch(r"(METRES|METERS|M)", w) for w in near):
            unit = 72.0 / 0.0254
        said = any("SCALE" in w for w in near)
        if unit is None or (len(row) < 2 and not said) or not (said or len(row) >= 2):
            continue
        ratio = float(np.median(per)) * unit
        if 60 <= ratio <= 30000 and (best is None or len(row) > best[0]):
            best = (len(row), ratio)
    return None if best is None else best[1]


_LETTERED = {}
MARK_KIT = [
    (re.compile(r"\b(MST|MULTIPORT)\b", re.I), "DP"),
    (re.compile(r"\b(HAND\s*HOLE|H/H|HH|MAN\s*HOLE|VAULT|PULL\s*BOX)\b", re.I), "CH"),
    (re.compile(r"\b(FLOWER\s*POT|PEDESTAL|TERMINAL|MST|MULTIPORT)\b", re.I), "DP"),
    (re.compile(r"\b(CABINET|FDH|CFDH|OLT)\b", re.I), "CAB"),
    (re.compile(r"\bSPLICE\b", re.I), "SC"),
    (re.compile(r"\bPOLE\b", re.I), "POLE"),
]


def _view_spans(page):
    """Text spans of a page in the sheet as viewed: (text, x0, y0, x1, y1, size, colour)."""
    import pymupdf as fitz
    R = page.rotation_matrix if page.rotation else fitz.Matrix(1, 1)
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for sp in l["spans"]:
                t = sp["text"].replace("\xa0", " ").strip()
                if t:
                    r = fitz.Rect(sp["bbox"]) * R
                    out.append((t, r.x0, r.y0, r.x1, r.y1, float(sp["size"]), int(sp["color"])))
    return out


def lettered_legend(path, max_pages=10):
    """Kit that a drawing set marks with letters ("HH", "FP", "P", "MH"), learned from its legend: a legend row whose
    symbol is a short lettered mark and whose label names a kind of kit. Returns {(mark, colour): dict(type, label,
    status)}; empty when the set has no such legend."""
    if path in _LETTERED:
        return _LETTERED[path]
    import pymupdf as fitz
    out = {}
    try:
        doc = fitz.open(path)
        for pno in range(min(max_pages, len(doc))):
            sp = _view_spans(doc[pno])
            if not any(re.fullmatch(r"LEGENDS?|SYMBOL(OGY)?\s*LEGEND|SYMBOLS", t, re.I) for t, *_ in sp):
                continue
            # every row where the same letters sit beside a kit label, whatever their size: a mark the legend gives
            # for both new and existing kit cannot tell them apart on the sheet
            both = {}
            for t, x0, y0, x1, y1, sz, col in sp:
                if not re.fullmatch(r"[A-Z]{1,4}", t):
                    continue
                for u, a0, b0, a1, b1, sz2, _ in sp:
                    if len(u) >= 4 and abs((b0 + b1) / 2 - (y0 + y1) / 2) < 0.7 * max(sz, sz2) and 0 < a0 - x1 < 8 * sz2 \
                            and any(rx.search(u) for rx, _ in MARK_KIT):
                        both.setdefault((t, col), set()).add(
                            "existing" if re.search(r"\bEX(IST(ING)?)?\b\.?", u, re.I) else "new")
            # the page may be lettered sideways: rows then run down the page, so try both ways
            for horiz in (True, False):
                marks = [q for q in sp if re.fullmatch(r"[A-Z]{1,4}", q[0])]
                for t, x0, y0, x1, y1, sz, col in marks:
                    c_row = (y0 + y1) / 2 if horiz else (x0 + x1) / 2
                    end = x1 if horiz else y1
                    best = None
                    for u, a0, b0, a1, b1, sz2, _ in sp:
                        if u == t or len(u) < 4:
                            continue
                        r2 = (b0 + b1) / 2 if horiz else (a0 + a1) / 2
                        start = a0 if horiz else b0
                        gap = start - end
                        # the mark is drawn as a symbol: clearly larger than its label, or small lettering inside a
                        # little box or circle (clearly smaller); lettering the same size is a table of abbreviations
                        if abs(r2 - c_row) < 0.7 * max(sz, sz2) and 0 < gap < (12 if sz > sz2 else 8) * sz2 \
                                and (sz >= 1.2 * sz2 or sz <= 0.8 * sz2) and (best is None or gap < best[0]):
                            best = (gap, u)
                    if best is None:
                        continue
                    label = best[1]
                    if re.match(r"\s*TO\b", label, re.I):
                        continue
                    # a mark set on a line names the line, and other utilities' plant is not this design's kit
                    if re.search(r"\b(CONDUIT|BORING|BORE|AERIAL|CABLE|DUCT|STRAND|WATER|SEWER|STORM|GAS|ELECTRIC|POWER|"
                                 r"TELEPHONE|TELCO|SANITARY|IRRIGATION|TRAFFIC)\b", label, re.I):
                        continue
                    typ = next((ty for rx, ty in MARK_KIT if rx.search(label)), None)
                    if typ is None:
                        continue
                    # the letters stand for the label: they start one of its words and follow in order ("HH" in
                    # "EX. HANDHOLE", "FP" in "FLOWERPOT"); a column of abbreviations beside unrelated words does not
                    L = re.sub(r"[^A-Z ]", " ", label.upper())
                    def _stands(mk, L=L):
                        for m0 in re.finditer(r"\b" + mk[0], L):
                            i, ok = m0.start() + 1, True
                            for ch in mk[1:]:
                                i = L.find(ch, i)
                                if i < 0:
                                    ok = False
                                    break
                                i += 1
                            if ok:
                                return True
                        return False
                    if not _stands(t):
                        continue
                    st_new = "existing" if re.search(r"\bEX(IST(ING)?)?\b\.?", label, re.I) else "new"
                    if (t, col) in out and out[(t, col)]["status"] != st_new:
                        out[(t, col)]["ambiguous"] = True       # one mark for both new and existing kit
                        continue
                    if (t, col) in out and out[(t, col)]["label"] != label:
                        # one mark under two labels ("NEW ACCESS BOX HH (UG300)" / "... (TIER 22)"): keep what they share
                        a, b2 = out[(t, col)]["label"].split(), label.split()
                        k = 0
                        while k < min(len(a), len(b2)) and a[k] == b2[k]:
                            k += 1
                        if k:
                            pre = " ".join(a[:k])
                            if not any(rx.search(pre) for rx, _ in MARK_KIT):     # keep what the mark is
                                pre += " " + {"CH": "HANDHOLE", "DP": "TERMINAL", "CAB": "CABINET", "SC": "SPLICE",
                                              "POLE": "POLE"}.get(typ, "")
                            out[(t, col)]["label"] = pre.strip()
                        continue
                    out[(t, col)] = dict(type=typ, label=label,
                                         status="existing" if re.search(r"\bEX(IST(ING)?)?\b\.?", label, re.I) else "new")
            out = {k: v for k, v in out.items() if not v.get("ambiguous") and len(both.get(k, ())) < 2}
            if len(out) >= 2:
                break
            out = {}                                   # one stray pairing is not a legend
    except Exception:
        out = {}
    _LETTERED[path] = out
    return out


def lettered_marks(page, f, legend):
    """One symbol for each lettered mark on the sheet that the set's legend explains (same letters, same colour)."""
    if not legend:
        return []
    want = {k[0] for k in legend}
    # letters the legend shows in one colour only mean the same thing in any colour (a layer plotted black);
    # where it shows them in two (red new, blue existing), the colour decides
    colours = {}
    for (mk, c) in legend:
        colours.setdefault(mk, set()).add(c)
    out = []
    seen = []
    for t, x0, y0, x1, y1, sz, col in _view_spans(page):
        if t in want and (t, col) not in legend and len(colours[t]) == 1 and len(t) >= 2:
            col = next(iter(colours[t]))
        if t in want and (t, col) in legend:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            # one mark drawn more than once (overlapping layers): count it once
            if any(k == (t, col) and abs(cx - a) < 6 and abs(cy - b) < 6 for k, a, b in seen):
                continue
            seen.append(((t, col), cx, cy))
            g = legend[(t, col)]
            out.append(dict(type=g["type"], x=float((x0 + x1) / 2 * f), y=float(-(y0 + y1) / 2 * f), score=0.9,
                            size=max(2.0 * sz * f, 12.0), status=g["status"], legend_label=g["label"], source="lettered mark"))
    return out


KIT_WORDS = [
    (re.compile(r"\b(HAND\s*HOLE|HH|VAULT|MAN\s*HOLE|PULL\s*BOX)\b", re.I), "CH"),
    (re.compile(r"\b(CABINET|OLT|HUB|SHELTER)\b", re.I), "CAB"),
    (re.compile(r"\b(PEDESTAL|FIBER PED|FLOWER\s*POT)\b", re.I), "DP"),
    (re.compile(r"\bSPLICE\s*(CASE|CLOSURE|ENCLOSURE|POINT)\b", re.I), "SC"),
]
NOT_KIT = re.compile(r"\b(TRANSFORMER|CONDUIT|DUCT|DETAIL|BORE|METER|SEE SHEET|TYP(ICAL)?\b)", re.I)


def leader_notes(page, f):
    """Kit named by a note with an arrow to it: a short text (often boxed) saying HANDHOLE, CABINET and so on, a
    leader line from it, and an arrowhead at the thing itself. Read from the file's own lines, so the point is
    exact. Returns symbols in W (x, y up) at the working resolution."""
    import pymupdf as fitz
    R = page.rotation_matrix if page.rotation else fitz.Matrix(1, 1)
    heads, lines = [], []
    for d in page.get_drawings():
        its = d["items"]
        if not its or any(it[0] != "l" for it in its):
            continue
        its = [("l", it[1] * R, it[2] * R) for it in its]      # work in the sheet as viewed
        pts = [q for it in its for q in it[1:3]]
        r = d["rect"] * R
        d = dict(d, rect=r)
        if d.get("fill") is not None and len(its) in (3, 4) and max(r.width, r.height) < 14 and min(r.width, r.height) > 0.8:
            heads.append((d, pts))
        elif d.get("fill") is None and 1 <= len(its) <= 3 and max(r.width, r.height) > 8:
            chain = [its[0][1]] + [it[2] for it in its]
            if all(abs(a[2].x - b[1].x) < 0.5 and abs(a[2].y - b[1].y) < 0.5 for a, b in zip(its[:-1], its[1:])):
                lines.append((d, chain))
    if not heads or not lines:
        return []
    words = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            t = " ".join(sp["text"] for sp in l["spans"]).strip()
            if len(t) >= 2:
                words.append((t, fitz.Rect(l["bbox"]) * R, l["spans"][0]["size"]))
    out = []
    # each arrowhead belongs to the one leader that ends closest to the middle of its base
    owner = {}
    for hi, (hd, hp) in enumerate(heads):
        hr = hd["rect"] + (-1.5, -1.5, 1.5, 1.5)
        for li, (ld, ch) in enumerate(lines):
            if (ld.get("color") or ()) != (hd.get("fill") or ()):
                continue
            for e in (0, -1):
                a = ch[e]
                if hr.contains(a):
                    far = max(hp, key=lambda q: (q.x - a.x) ** 2 + (q.y - a.y) ** 2)
                    base = [q for q in hp if (q.x - far.x) ** 2 + (q.y - far.y) ** 2 > 0.25]
                    if not base:
                        continue
                    mx, my = sum(q.x for q in base) / len(base), sum(q.y for q in base) / len(base)
                    dd = (a.x - mx) ** 2 + (a.y - my) ** 2
                    if hi not in owner or dd < owner[hi][0]:
                        owner[hi] = (dd, li, e)
    best_for_line = {}
    for hi, (dd, li, e) in owner.items():
        if (li, e) not in best_for_line or dd < best_for_line[(li, e)][0]:
            best_for_line[(li, e)] = (dd, hi)
    for (li, e), (dd, hi) in best_for_line.items():
        hd, hp = heads[hi]
        ld, ch = lines[li]
        for a, b in (((ch[0], ch[-1]),) if e == 0 else ((ch[-1], ch[0]),)):   # a: end at the arrowhead, b: at the note
            if True:
                tip = max(hp, key=lambda q: (q.x - a.x) ** 2 + (q.y - a.y) ** 2)
                near = [(t, r, sz) for t, r, sz in words
                        if (r + (-1.6 * sz, -1.6 * sz, 1.6 * sz, 1.6 * sz)).contains(b)]
                if not near:
                    continue
                t0, r0, sz0 = min(near, key=lambda w: abs((w[1].x0 + w[1].x1) / 2 - b.x) + abs((w[1].y0 + w[1].y1) / 2 - b.y))
                # the rest of the same note: lines of the same size stacked against it
                same = [(t, r) for t, r, sz in words if abs(sz - sz0) < 0.2 * sz0]
                got, grew = [r0], True
                block = []
                while grew and len(block) < 10:
                    grew = False
                    for t, r in same:
                        # the same note: stacked against it and starting or centred where it does
                        if t not in block and any((r + (-0.3 * sz0, -1.4 * sz0, 0.3 * sz0, 1.4 * sz0)).intersects(g) and
                                                  (abs(r.x0 - g.x0) < 1.5 * sz0 or abs((r.x0 + r.x1) - (g.x0 + g.x1)) < 3 * sz0)
                                                  for g in got):
                            block.append(t), got.append(r)
                            grew = True
                text = " ".join([t0] + [t for t in block if t != t0])
                typ = next((ty for rx, ty in KIT_WORDS if rx.search(t0)), None) or \
                    next((ty for rx, ty in KIT_WORDS if rx.search(text)), None)
                if typ is None or NOT_KIT.search(t0):
                    continue
                q = fitz.Point(tip)
                st = "existing" if re.search(r"\bEX(IST(ING)?)?\b", text, re.I) else \
                    ("new" if re.search(r"\b(PROPOSED|NEW|PROP)\b", text, re.I) else None)
                out.append(dict(type=typ, x=float(q.x * f), y=float(-q.y * f), score=0.9, size=4.0 * f * 72 / 25.4 / 4,
                                status=st, legend_label=t0[:60].title(), source="note with a leader", note_text=text))
    keep = []
    for s_ in out:
        if not any(o["type"] == s_["type"] and np.hypot(s_["x"] - o["x"], s_["y"] - o["y"]) < 4 for o in keep):
            keep.append(s_)
    return keep


def marker_symbols(page, f):
    """Kit drawn as marker-font glyphs on a GIS export, read exactly: each glyph (or stack of glyphs at one spot)
    is a symbol, and the legend row showing the same glyph beside a label says what it is.
    Returns (symbols, legend): symbols as detections (type, u, v in image px, score 1, size, legend_label);
    legend as [(label, type, count)] for the notes. Symbols whose legend label names no kit are left out."""
    import pymupdf as fitz
    marks, words = [], []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for sp in l["spans"]:
                t = sp["text"].strip()
                if not t:
                    continue
                r = fitz.Rect(sp["bbox"])
                if page.rotation:
                    r = r * page.rotation_matrix
                if SYMBOL_FONT.match(sp.get("font", "")):
                    if sp["size"] >= 4:
                        marks.append(dict(key=(sp["font"], t, sp["color"]), cx=(r.x0 + r.x1) / 2 * f,
                                          cy=(r.y0 + r.y1) / 2 * f, x1=r.x1 * f, size=max(r.width, r.height) * f))
                else:
                    words.append((t, r.x0 * f, (r.y0 + r.y1) / 2 * f, r.height * f))
    if len(marks) < 3:
        return None
    # glyphs stacked at one spot make one symbol (a fill and its outline)
    groups = []
    for m in sorted(marks, key=lambda m: (round(m["cx"]), round(m["cy"]))):
        g = next((g for g in groups if abs(g["cx"] - m["cx"]) < 2 and abs(g["cy"] - m["cy"]) < 2), None)
        if g is None:
            groups.append(dict(cx=m["cx"], cy=m["cy"], x1=m["x1"], size=m["size"], keys=[m["key"]]))
        else:
            g["keys"].append(m["key"])
            g["x1"], g["size"] = max(g["x1"], m["x1"]), max(g["size"], m["size"])
    for g in groups:
        g["key"] = tuple(sorted(map(str, g["keys"])))
    return groups, words


def marker_assign(groups, words, in_map):
    """Give the marker-font symbols their meaning from the legend: the sample outside the map with a label just to
    its right. in_map(u, v) -> bool. Returns (symbols on the map that are network kit, [(label, type, count)])."""
    # legend rows: symbols whose labels start just to their right AND line up in one column (map notes beside a
    # symbol are scattered; the map frame itself is not relied on, it can be misread)
    cand = []
    for g in groups:
        g["legend"] = False
        lab = [(abs(cy - g["cy"]), t, x0) for t, x0, cy, h in words
               if abs(cy - g["cy"]) < 0.6 * max(h, g["size"]) and -0.3 * g["size"] <= x0 - g["x1"] <= 4.0 * g["size"]
               and len(t) >= 3]                          # the label on the symbol's own line, nearest in height
        if lab:
            d, t, x0 = min(lab)
            cand.append((g, t, x0))
    meaning = {}
    found = []
    if cand:
        cols = {}
        for g, t, x0 in cand:
            cols.setdefault(int(round(x0 / 6.0)), []).append((g, t))
        merged = {}
        for k, v in cols.items():                         # neighbouring bins are one column
            merged.setdefault(min(k2 for k2 in cols if abs(k2 - k) <= 1), []).extend(v)
        found = []
        for col in sorted(merged.values(), key=lambda v: -len({g["key"] for g, _ in v})):
            # a legend column: different symbols stacked closely above one another, symbols and labels aligned
            col = sorted(col, key=lambda gt: gt[0]["cy"])
            run = [col[0]]
            runs = [run]
            for gt in col[1:]:
                p_ = run[-1][0]
                if gt[0]["cy"] - p_["cy"] <= 4.0 * max(gt[0]["size"], p_["size"]) and abs(gt[0]["cx"] - p_["cx"]) < 1.5 * p_["size"]:
                    run.append(gt)
                else:
                    run = [gt]
                    runs.append(run)
            for run in runs:
                if len({g["key"] for g, _ in run}) >= 2 and len(run) == len({g["key"] for g, _ in run}):
                    found.append(run)
        # three or more rows make a legend; two alone only when nothing better is on the sheet (two labelled symbols
        # that happen to line up on the map look the same)
        best_n = max((len(r) for r in found), default=0)
        for run in found:
            if len(run) >= (3 if best_n >= 3 else 2):
                for g, t in run:
                    if g["key"] not in meaning:
                        g["legend"] = True
                        meaning[g["key"]] = t
    syms, counts = [], {}
    for g in groups:
        label = meaning.get(g["key"])
        if label is None and len(g["key"]) > 1:
            # layers drawn on top of one another at one spot (a splice point that is also a handhole): one item,
            # named by the most specific of the legend rows its glyphs belong to
            parts = [meaning[(k,)] for k in g["key"] if (k,) in meaning]
            parts = sorted(parts, key=lambda t: (vision.classify_label(re.sub(r"\([^)]*\)", " ", t), "point") is None, -len(t)))
            label = parts[0] if parts else None
        if g.get("legend") or label is None:
            continue
        typ = vision.classify_label(re.sub(r"\([^)]*\)", " ", label), "point")
        counts[(label, typ)] = counts.get((label, typ), 0) + 1
        if typ is None:
            continue
        up = label.upper()
        status = "existing" if re.search(r"\b(EXISTING|EXIST|CONSTRUCTED)\b", up) else ("new" if re.search(r"\b(NEW|PROPOSED)\b", up) else "")
        syms.append(dict(type=typ, u=float(g["cx"]), v=float(g["cy"]), score=1.0, angle=0.0, size=float(g["size"]),
                         entry=-1, status=status, legend_label=label))
    return syms, [(lab, typ, n) for (lab, typ), n in sorted(counts.items(), key=lambda kv: -kv[1])]


def _pdf_texts(page, f):
    import pymupdf as fitz
    texts = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            spans = [sp for sp in l["spans"] if not SYMBOL_FONT.match(sp.get("font", ""))]   # map symbols, not words
            s = "".join(sp["text"] for sp in spans).strip()
            if not s:
                continue
            bb, (dx, dy) = l["bbox"], l["dir"]
            if len(spans) < len(l["spans"]):
                bx = [sp["bbox"] for sp in spans if sp["text"].strip()]
                bb = (min(q[0] for q in bx), min(q[1] for q in bx), max(q[2] for q in bx), max(q[3] for q in bx))
            if page.rotation:                   # text geometry comes unrotated; the render is rotated
                r_ = fitz.Rect(bb) * page.rotation_matrix
                bb = (r_.x0, r_.y0, r_.x1, r_.y1)
                v_ = fitz.Point(dx, dy) * fitz.Matrix(page.rotation)
                dx, dy = v_.x, v_.y
            x0, y0, x1, y1 = [v * f for v in bb]
            ang = math.atan2(-dy, dx)
            size = max(sp["size"] for sp in l["spans"]) * f * 0.75
            c, s_ = abs(dx), abs(dy)
            w, h = x1 - x0, y1 - y0
            L = (w - size * s_) / max(c, 1e-3) if c >= s_ else (h - size * c) / max(s_, 1e-3)
            texts.append(Text(s, (x0 + x1) / 2, (y0 + y1) / 2, ang, size, max(L, size), x0, y0, x1, y1, 100.0, "pdf"))
    return _join_fragments(texts)


def _join_fragments(texts):
    """Some CAD exports break one label into pieces ("DELA" + "- WARE ST(50')", "DELAWARE" + "ST"): join pieces that
    continue each other on the same baseline."""
    if len(texts) < 2 or len(texts) > 6000:
        return texts
    from scipy.spatial import cKDTree
    for _ in range(3):
        d = np.array([[math.cos(t.angle), -math.sin(t.angle)] for t in texts])
        c = np.array([[t.cx, t.cy] for t in texts])
        half = np.array([t.length / 2 for t in texts])[:, None]
        start, end = c - d * half, c + d * half
        tree = cKDTree(start)
        used, out, merged = set(), [], False
        for i in np.argsort([-t.length for t in texts]):
            if i in used:
                continue
            a = texts[i]
            best = None
            for j in tree.query_ball_point(end[i], 1.8 * a.size):
                b = texts[j]
                if j == i or j in used or len(a.text) + len(b.text) > 40:
                    continue
                if abs(math.remainder(a.angle - b.angle, 2 * math.pi)) > 0.09 or not 0.7 < a.size / max(b.size, 1e-6) < 1.4:
                    continue
                v = start[j] - end[i]
                gap, perp = float(v @ d[i]), abs(float(v[0] * -d[i][1] + v[1] * d[i][0]))
                if -0.5 * a.size <= gap <= 1.6 * a.size and perp < 0.45 * a.size and (best is None or gap < best[1]):
                    best = (j, gap)
            if best is None:
                continue
            j, gap = best
            b = texts[j]
            bt = b.text.lstrip()
            txt = a.text.rstrip() + bt.lstrip("- ") if bt.startswith("-") else \
                a.text.rstrip() + ("" if gap < 0.3 * a.size else " ") + bt
            x0, y0, x1, y1 = min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1)
            cc = (start[i] + end[j]) / 2
            out.append(Text(txt, float(cc[0]), float(cc[1]), a.angle, a.size, float(np.hypot(*(end[j] - start[i]))),
                            x0, y0, x1, y1, 100.0, "pdf"))
            used.update((int(i), int(j)))
            merged = True
        texts = [t for k, t in enumerate(texts) if k not in used] + out
        if not merged:
            break
    return texts


def glyph_image(page, work_dpi=400, max_pt=14):
    """The page's lettering alone, when it is drawn as small filled outlines (CAD plots): (gray image at work_dpi,
    number of shapes). Roads, cables and every other stroked line are left out."""
    S = work_dpi / 72.0
    M = page.rotation_matrix
    r = page.rect
    img = np.full((int(round(r.height * S)) + 2, int(round(r.width * S)) + 2), 255, np.uint8)
    n_g = 0
    for g in page.get_drawings():
        b = g["rect"]
        if "f" not in g["type"] or g.get("fill") is None or max(b.width, b.height) > 14:
            continue
        pts = []
        for it in g["items"]:
            if it[0] == "l":
                q = [it[1], it[2]]
            elif it[0] == "c":
                q = [it[1], it[2], it[3], it[4]]
            elif it[0] == "qu":
                q = [it[1].ul, it[1].ur, it[1].lr, it[1].ll]
            elif it[0] == "re":
                q = [it[1].tl, it[1].tr, it[1].br, it[1].bl]
            else:
                continue
            pts.extend([((a * M).x * S, (a * M).y * S) for a in q])
        if len(pts) >= 3:
            cv2.fillPoly(img, [np.array(pts, np.float32).round().astype(np.int32)], 0)
            n_g += 1
    return img, n_g


def glyph_stations(page, f, work_dpi=400):
    """Station marks ("165+00") on a CAD plot whose lettering is drawn as filled outlines rather than typed.
    The lettering is the only small filled shapes on such a page, so it can be drawn alone, free of the road and
    cable lines that defeat OCR. A station is a short run of digits with one smaller glyph, the plus sign, third
    from its end; that fixes which way up it reads, and only the digits are sent to OCR.
    Returns Text in image pixels at `f` px per point (like _pdf_texts)."""
    from scipy.spatial import cKDTree
    S = work_dpi / 72.0
    img, n_g = glyph_image(page, work_dpi)
    if n_g < 300:                                        # typed lettering, or a scan: nothing to do here
        return []
    n, lab, st, cen = cv2.connectedComponentsWithStats(255 - img, 8)
    sz = np.maximum(st[:, 2], st[:, 3]).astype(float)
    mm = work_dpi / 25.4
    ok = np.where((sz > 0.5 * mm) & (sz < 3.5 * mm))[0]
    ok = ok[ok != 0]
    if len(ok) < 5:
        return []
    P, Z = cen[ok], sz[ok]
    par = np.arange(len(ok))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for i, j in cKDTree(P).query_pairs(2.6 * mm):
        if np.hypot(*(P[i] - P[j])) < 1.15 * max(Z[i], Z[j]) and 0.5 < Z[i] / Z[j] < 2:
            par[find(i)] = find(j)
    groups = {}
    for i in range(len(ok)):
        groups.setdefault(find(i), []).append(i)
    tiles, meta = [], []
    for g in groups.values():
        if not 5 <= len(g) <= 8:
            continue
        Q = P[g]
        c = Q.mean(0)
        _, sv, vt = np.linalg.svd(Q - c)
        if sv[1] > 0.25 * sv[0]:
            continue
        ax = vt[0]
        nrm = np.array([-ax[1], ax[0]])
        g = [g[i] for i in np.argsort(Q @ ax)]
        hs = []
        for i in g:
            k = ok[i]
            x, y, w_, h_ = st[k, :4]
            ys, xs = np.nonzero(lab[y:y + h_, x:x + w_] == k)
            hs.append(np.ptp(np.c_[xs, ys] @ nrm) + 1)
        hs = np.array(hs)
        h = float(np.median(hs))
        small = np.where(hs < 0.78 * h)[0]
        if len(small) != 1:
            continue
        k, n_ = int(small[0]), len(g)
        flips = [fl for fl, cond in ((0, k == n_ - 3), (180, k == 2)) if cond]
        if not flips:
            continue
        x0, y0 = (Q.min(0) - 3 * h).astype(int).clip(0)
        x1, y1 = (Q.max(0) + 3 * h).astype(int)
        keep = np.isin(lab[y0:y1, x0:x1], [ok[i] for j, i in enumerate(g) if j != k])
        sub = np.where(keep, 0, 255).astype(np.uint8)
        cc = c - np.array([x0, y0])
        ang = math.degrees(math.atan2(ax[1], ax[0]))
        L = np.ptp(Q @ ax) + 3 * h
        for fl in flips:
            A = cv2.getRotationMatrix2D((float(cc[0]), float(cc[1])), ang + fl, 1.0)
            w, hh = int(L), int(2.4 * h)
            A[0, 2] += w / 2 - cc[0]
            A[1, 2] += hh / 2 - cc[1]
            t = cv2.warpAffine(sub, A, (w, hh), flags=cv2.INTER_LINEAR, borderValue=255)
            k_up = 44.0 / h
            tiles.append(cv2.resize(t, None, fx=k_up, fy=k_up, interpolation=cv2.INTER_CUBIC))
            meta.append((c / S * f, ang + fl, n_, h / S * f, L / S * f))
    if not tiles:
        return []
    gap = 30
    canvas = np.full((sum(t.shape[0] + gap for t in tiles) + gap, max(t.shape[1] for t in tiles) + 40), 255, np.uint8)
    y, spans = gap, []
    for t in tiles:
        canvas[y:y + t.shape[0], 20:20 + t.shape[1]] = t
        spans.append((y, y + t.shape[0]))
        y += t.shape[0] + gap
    dd = pytesseract.image_to_data(canvas, config="--psm 6 -c tessedit_char_whitelist=0123456789",
                                   output_type=pytesseract.Output.DICT)
    rows = {}
    for i, w in enumerate(dd["text"]):
        w = w.strip()
        if not w:
            continue
        yc = dd["top"][i] + dd["height"][i] / 2
        k = next((k for k, (a_, b_) in enumerate(spans) if a_ - 5 <= yc <= b_ + 5), None)
        if k is not None:
            rows.setdefault(k, []).append((dd["left"][i], w))
    out = {}
    for k, ws in rows.items():
        txt = "".join(w for _, w in sorted(ws))
        c, ang, n_, h, L = meta[k]
        if len(txt) != n_ - 1:                           # every digit accounted for, or not at all
            continue
        out.setdefault((round(c[0]), round(c[1])), Text(f"{txt[:-2]}+{txt[-2:]}", float(c[0]), float(c[1]),
                                                         -math.radians(ang), h, L, c[0] - L / 2, c[1] - h, c[0] + L / 2,
                                                         c[1] + h, 90.0, "glyph"))
    return list(out.values())


_SET_LEGENDS = {}


def set_legend(path, dpi=200, skip_page=None):
    """Legend from the design pack's own legend sheet (or cover-sheet legend box), for plan sheets that carry none."""
    import pymupdf as fitz
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key in _SET_LEGENDS:
        return _SET_LEGENDS[key]
    best = []
    try:
        doc = fitz.open(path)
        cands = [i for i in range(min(len(doc), 40)) if "LEGEND" in doc[i].get_text().upper()]
        # a sheet titled as a legend first, then the rest
        cands.sort(key=lambda i: 0 if re.search(r"SYMBOL|LEGEND\s*(SHEET|/)", doc[i].get_text().upper()) else 1)
        for i in cands[:4]:
            page = doc[i]
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].copy()
            f = pix.w / page.rect.width
            img_wb, _ = vision.white_balance(img)
            ent = vision.parse_legend_sheet(img_wb, _pdf_texts(page, f), f * 72 / 25.4)
            if len(ent) > len(best):
                best = ent
            if len(best) >= 4:
                break
    except Exception:
        best = []
    _SET_LEGENDS[key] = best
    return best


def read_pdf(path, dpi=200, page_no=0):
    import pymupdf as fitz
    timings = {}
    t0 = time.time()
    doc = fitz.open(path)
    page = doc[page_no]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].copy()
    f = pix.w / page.rect.width                 # px per pt
    px_mm = f * 72 / 25.4
    texts = _pdf_texts(page, f)
    try:                                        # station marks lettered as outlines (CAD plots): read from the vectors
        have = {t.text.replace(" ", "") for t in texts}
        texts += [t for t in glyph_stations(page, f) if t.text not in have]
    except Exception:
        pass
    img_vec = None
    try:
        pic = sum(max(0, (b[2] - b[0])) * max(0, (b[3] - b[1])) for b in (i["bbox"] for i in page.get_image_info()))
        if pic > 0.15 * page.rect.width * page.rect.height:      # an aerial photo backdrop: read the vectors alone
            d2 = fitz.open()
            d2.insert_pdf(doc, from_page=page_no, to_page=page_no)
            p2 = d2[0]
            p2.add_redact_annot(p2.rect)
            p2.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                                text=fitz.PDF_REDACT_TEXT_NONE)
            pv = p2.get_pixmap(dpi=dpi, alpha=False)
            if (pv.w, pv.h) == (pix.w, pix.h):
                img_vec = np.frombuffer(pv.samples, np.uint8).reshape(pv.h, pv.w, pv.n)[:, :, :3].copy()
                # a scanned sheet is one big picture: with it removed nothing is left, so keep the picture
                if (img_vec[::4, ::4].min(2) < 200).mean() < 0.004:
                    img_vec = None
    except Exception:
        img_vec = None
    timings["load"] = time.time() - t0
    H_mm = page.rect.height / 72 * 25.4
    A = np.array([[1 / px_mm, 0, 0], [0, 1 / px_mm, H_mm], [0, 0, 1.0]])   # W(px, y-up) -> sheet mm
    try:
        marker = marker_symbols(page, f)
    except Exception:
        marker = None
    ir = _raster_common(img, texts, px_mm, "pdf", A, "sheet_mm", True, timings, img_vec=img_vec,
                        legend_fallback=(lambda: set_legend(path)) if len(doc) > 1 else None, marker=marker)
    try:
        if not ir.scale_hint and not ir.is_schematic and not ir.non_plan:
            sb = scale_bar(page)
            if sb:
                ir.scale_hint = int(round(sb))
                ir.notes.append(f"Scale taken from the drawn scale bar: 1:{ir.scale_hint}.")
    except Exception:
        pass
    try:
        # the title block's own "SHEET TITLE" field: the lettering under it names the sheet
        if not ir.non_plan:
            sp_ = _view_spans(page)
            for lab in [q for q in sp_ if re.fullmatch(r"\s*SHEET\s+TITLE\s*:?\s*", q[0], re.I)]:
                cands = [q for q in sp_ if q is not lab and lab[4] - 1 < q[2] < lab[4] + 45 and abs(q[1] - lab[1]) < 160
                         and q[5] >= 1.5 * lab[5] and sum(c.isalpha() for c in q[0]) >= 4]
                if not cands:
                    continue
                top = min(q[2] for q in cands)
                title = " ".join(q[0] for q in sorted([q for q in cands if q[2] < top + 2.6 * max(c[5] for c in cands)],
                                                      key=lambda q: (round(q[2]), q[1])))
                if NON_PLAN_TITLE.search(title.replace("\xa0", " ")):
                    ir.non_plan = title.strip()
                    break
    except Exception:
        pass
    try:
        lg = lettered_legend(path)
        if lg and not ir.non_plan:
            lm = [m for m in lettered_marks(page, f, lg)
                  if not any(o["type"] == m["type"] and np.hypot(m["x"] - o["x"], m["y"] - o["y"]) < 2.5 * px_mm for o in ir.symbols)]
            fw = ir.frame_w
            if fw is not None and len(fw):
                lm = [m for m in lm if fw[:, 0].min() <= m["x"] <= fw[:, 0].max() and fw[:, 1].min() <= m["y"] <= fw[:, 1].max()]
            if lm:
                ir.symbols = list(ir.symbols) + lm
                kinds = {}
                for m in lm:
                    kinds[m["legend_label"]] = kinds.get(m["legend_label"], 0) + 1
                ir.notes.append("Kit read from lettered marks explained in the set's legend: " +
                                ", ".join(f"{n} x {k}" for k, n in sorted(kinds.items())))
    except Exception:
        pass
    try:
        ln = [m for m in leader_notes(page, f)
              if not any(o["type"] == m["type"] and np.hypot(m["x"] - o["x"], m["y"] - o["y"]) < 5 * px_mm
                         for o in ir.symbols)]
        if ir.frame_w is not None and len(ir.frame_w):
            fw = np.asarray(ir.frame_w)
            ln = [m for m in ln if fw[:, 0].min() <= m["x"] <= fw[:, 0].max() and fw[:, 1].min() <= m["y"] <= fw[:, 1].max()]
        # the same handhole described a second time (in a profile view, say) is not a second handhole
        ids = [str(c["fields"].get("id")) for c in (ir.callouts or []) if c["fields"].get("id")]
        ids += [str(c["fields"].get("station")) for c in (ir.callouts or []) if c["fields"].get("station")]
        ln = [m for m in ln if not any(len(i) >= 4 and i in m.get("note_text", "") for i in ids)]
        for m in ln:
            m.pop("note_text", None)
        if ln and not ir.non_plan:
            ir.symbols = list(ir.symbols) + ln
            ir.notes.append(f"{len(ln)} item(s) of kit read from notes with an arrow to them: " +
                            "; ".join(m["legend_label"] for m in ln[:6]))
    except Exception:
        pass
    ml = getattr(ir, "marker_legend", None)
    if ml:
        ir.notes.append("Map symbols read exactly from the file (GIS export): " + "; ".join(
            f"{n} x {lab}" + ("" if typ else " (not network kit)") for lab, typ, n in ml[:8]))
    ir.page, ir.n_pages = page_no, len(doc)
    if ir.ocr_map is not None:
        # Drawn lettering is read by OCR over the whole render, where road and cable lines run through the names.
        # On a CAD plot the lettering can be drawn alone: read that too, and let it replace what it overlaps.
        base_ocr = ir.ocr_map

        def _ocr_map2(ir=ir, path=path, page_no=page_no, f=f, px_mm=px_mm, base_ocr=base_ocr):
            n = base_ocr()
            try:
                import pymupdf
                pg = pymupdf.open(path)[page_no]
                k = 300 / 72.0
                gimg, n_g = glyph_image(pg, 300, max_pt=20)
                if n_g >= 300:
                    new = spot_text(gimg, np.full(gimg.shape, 255, np.uint8), 300 / 25.4)
                    r = f / k
                    keep = []
                    fw = ir.frame_w
                    for t in new:
                        if sum(c.isalpha() for c in t.text) < 4:
                            continue
                        t.cx, t.cy, t.size, t.length = t.cx * r, t.cy * r, t.size * r, t.length * r
                        t.x0, t.y0, t.x1, t.y1 = t.x0 * r, t.y0 * r, t.x1 * r, t.y1 * r
                        t.cy_img = t.cy
                        t.u, t.v = t.cx, t.cy
                        t.cy = -t.cy
                        t.source = "glyph-ocr"
                        if fw is not None and not (fw[:, 0].min() <= t.cx <= fw[:, 0].max() and fw[:, 1].min() <= t.cy <= fw[:, 1].max()):
                            continue
                        keep.append(t)
                    if keep:
                        def over(a, b):
                            return math.hypot(a.cx - b.cx, a.cy - b.cy) < 0.5 * b.length + b.size
                        # where both readings cover the same lettering, the longer one is the more complete
                        ln = lambda t: sum(c.isalnum() for c in t.text)
                        olds = [t for t in ir.map_texts if getattr(t, "source", "") == "ocr"]
                        keep = [g for g in keep if all(ln(g) > ln(t) for t in olds if over(t, g))]
                        ir.map_texts = [t for t in ir.map_texts if getattr(t, "source", "") != "ocr"
                                        or not any(over(t, g) for g in keep)] + keep
                        ir.geo_points = geo_points(ir.map_texts)
                        n += len(keep)
            except Exception:
                pass
            return n
        ir.ocr_map = _ocr_map2
    return make_preview(ir)


def read_raster(path, assume_sheet_mm=420.0):
    timings = {}
    t0 = time.time()
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    px_mm = max(img.shape[:2]) / assume_sheet_mm      # assumption: A-series landscape sheet (A3)
    timings["load"] = time.time() - t0
    A = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1.0]])   # W -> pixel
    ir = _raster_common(img, [], px_mm, "raster", A, "pixel", False, timings)
    ir.notes.append(f"Paper size assumed A3 for scale ({px_mm:.1f} px/mm); refined during registration.")
    return make_preview(ir)


# ---------------------------------------------------------------------------
# DXF -> IR
# ---------------------------------------------------------------------------
NET_WORDS = ("FTTP", "FTTH", "FIBRE", "FIBER", "NET", "DUCT", "CABLE", "TELECOM", "OSP", "_OH", "OH_", "_UG", "UG_")
OH_WORDS = ("_OH", "OH_", "AERIAL", "OVERHEAD")


def read_dxf(path):
    import ezdxf
    timings = {}
    t0 = time.time()
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    units = doc.header.get("$INSUNITS", 0)
    unit_m = {6: 1.0, 4: 0.001, 5: 0.01, 1: 0.0254, 2: 0.3048}.get(units)
    texts, symbols, routes, base, render = [], [], [], [], []
    for e in msp:
        t = e.dxftype()
        layer = e.dxf.layer.upper()
        if t == "TEXT":
            try:
                align, p1, p2 = e.get_placement()
            except Exception:
                p1 = e.dxf.insert
            s = e.dxf.text
            h = e.dxf.height
            texts.append(Text(s, p1.x, p1.y, math.radians(e.dxf.get("rotation", 0.0)), h, 0.6 * h * len(s),
                              source="dxf", layer=layer))
        elif t == "MTEXT":
            p = e.dxf.insert
            s = e.plain_text()
            h = e.dxf.char_height
            texts.append(Text(s, p.x, p.y, math.radians(e.dxf.get("rotation", 0.0)), h, 0.6 * h * len(s), source="dxf", layer=layer))
        elif t == "INSERT":
            name = e.dxf.name
            typ = vision.classify_label(re.sub(r"[_\-]+", " ", name), "point") or vision.classify_label(layer.replace("_", " "), "point")
            if typ:
                symbols.append(dict(type=typ, x=e.dxf.insert.x, y=e.dxf.insert.y, score=1.0, block=name, size=0))
        elif t in ("LWPOLYLINE", "LINE", "POLYLINE"):
            if t == "LWPOLYLINE":
                pts = np.array([(p[0], p[1]) for p in e.get_points("xy")], float)
                if e.closed and len(pts) > 2:
                    pts = np.vstack([pts, pts[:1]])
            elif t == "LINE":
                pts = np.array([[e.dxf.start.x, e.dxf.start.y], [e.dxf.end.x, e.dxf.end.y]])
            else:
                pts = np.array([(v.dxf.location.x, v.dxf.location.y) for v in e.vertices], float)
            if len(pts) < 2:
                continue
            if any(w in layer for w in NET_WORDS):
                routes.append(dict(type="OH" if any(w in layer for w in OH_WORDS) else "UG", coords=pts))
            else:
                base.append(pts)
            render.append((("net_oh" if any(w in layer for w in OH_WORDS) else "net") if any(w in layer for w in NET_WORDS) else "base", pts))
    # sample base linework every 1 unit
    pts_all = []
    for p in base:
        seg = np.diff(p, axis=0)
        sl = np.hypot(seg[:, 0], seg[:, 1])
        for a, d, l in zip(p[:-1], seg, sl):
            k = max(1, int(l / 1.0))
            tt = np.linspace(0, 1, k, endpoint=False)
            pts_all.append(a + d * tt[:, None])
    bp = np.vstack(pts_all) if pts_all else np.zeros((0, 2))
    rng = np.random.default_rng(0)
    if len(bp) > 14000:
        bp = bp[rng.choice(len(bp), 14000, replace=False)]
    title = [t for t in texts if ":" in t.text and t.text.split(":")[0].strip().upper() in
             ("CLIENT", "PROJECT", "LOCATION", "AREA", "TITLE", "DRAWING NO", "UNITS", "DATE", "SITE", "TOWN")]
    maptexts = [t for t in texts if t not in title]
    lines, scale, schem = _title_info(title)
    timings["load"] = time.time() - t0
    ir = SheetIR(kind="dxf", A_w2dcs=np.eye(3), dcs="dxf_units", map_texts=maptexts, panel_texts=title,
                 title_lines=lines, legend=[], symbols=symbols, routes=routes, base_pts=bp,
                 frame_w=None, unit_m=unit_m, scale_hint=None, is_schematic=False, timings=timings)
    if unit_m is None:
        ir.notes.append("DXF units not declared; scale searched.")
    _dxf_preview(ir, render, symbols, texts)
    return ir


def _dxf_preview(ir, render, symbols, texts, max_px=1800):
    allp = np.vstack([p for _, p in render]) if render else np.zeros((0, 2))
    if len(allp) == 0:
        return
    lo, hi = np.percentile(allp, 0.5, axis=0), np.percentile(allp, 99.5, axis=0)
    span = max(hi - lo)
    r = span / max_px
    W, H = int((hi[0] - lo[0]) / r) + 40, int((hi[1] - lo[1]) / r) + 40
    img = np.full((H, W, 3), 255, np.uint8)
    A = np.array([[r, 0, lo[0] - 20 * r], [0, -r, hi[1] + 20 * r], [0, 0, 1.0]])     # preview px -> W
    Ai = np.linalg.inv(A)

    def px(p):
        q = np.c_[p, np.ones(len(p))] @ Ai.T
        return q[:, :2].astype(np.int32)
    col = {"base": (120, 120, 120), "net": (220, 40, 40), "net_oh": (40, 80, 220)}
    for kind, p in render:
        cv2.polylines(img, [px(p)], False, col[kind], 2 if kind != "base" else 1, cv2.LINE_AA)
    for s_ in symbols:
        c = px(np.array([[s_["x"], s_["y"]]]))[0]
        cv2.circle(img, tuple(int(v) for v in c), 5, (200, 0, 120), 2, cv2.LINE_AA)
    for t in texts:
        c = px(np.array([[t.cx, t.cy]]))[0]
        if 0 <= c[0] < W and 0 <= c[1] < H and len(t.text) < 40:
            cv2.putText(img, t.text, (int(c[0]), int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
    ir.preview, ir.A_prev2w = img, A


def read_any(path, page_no=0):
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        return read_pdf(path, page_no=page_no)
    if ext in ("jpg", "jpeg", "png", "tif", "tiff", "bmp"):
        return read_raster(path)
    if ext == "dxf":
        return read_dxf(path)
    raise ValueError(f"unsupported file type: {ext}")
