"""Raster analysis: map frame / panel, legend learning, symbol detection, routes, base linework.

Nothing here is tuned to a particular operator: symbols, colours and line styles are
learned from the legend printed on each sheet, and mapped to network types through a
small domain vocabulary (LEXICON).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.morphology import skeletonize

# ---------------------------------------------------------------------------
# domain vocabulary: legend wording -> network element type
# ---------------------------------------------------------------------------
LEXICON = {
    "CAB": ["cabinet", "street cabinet", "cab", "pcp", "fdh", "fibre distribution hub", "fiber distribution hub",
            "primary connection point", "hub", "odf", "olt", "flexibility point", "splitter cabinet",
            "fiber hub", "fibre hub", "hub cabinet", "fdh cabinet"],
    "CH": ["joint box", "jb", "chamber", "underground chamber", "footway box", "fw", "carriageway box", "cw",
           "manhole", "handhole", "hand hole", "pit", "toby", "access chamber", "box",
           "vault", "hh", "pull box", "pullbox", "flowerpot", "ug vault", "handhole vault"],
    "POLE": ["pole", "telegraph pole", "wooden pole", "wood pole", "tp", "wp", "column", "steel pole",
             "utility pole", "joint use pole"],
    "SC": ["splice", "splice closure", "splice joint", "closure", "joint closure", "aggregation node", "agn",
           "joint", "enclosure", "sj", "splice enclosure", "fibre joint", "splice case", "fosc", "fiber splice",
           "splice point"],
    "DP": ["distribution point", "dp", "cbt", "customer access point", "access point", "nap", "multiport",
           "terminal", "dpt", "fat", "drop point", "premises dp", "mst", "multiport service terminal", "pedestal",
           "ped", "drop terminal", "service terminal"],
    "UG": ["duct", "underground", "ug", "subduct", "trench", "proposed duct", "duct route", "in duct",
           "underground cable", "buried", "conduit", "bore", "directional bore", "hdd", "innerduct", "microduct",
           "underground fiber", "underground fibre", "buried fiber"],
    "OH": ["overhead", "aerial", "oh", "catenary", "drop wire", "pole route", "overhead cable", "aerial cable",
           "strand", "aerial strand", "aerial fiber", "aerial fibre", "lashed", "overlash", "messenger"],
}
POINT_TYPES = ("CAB", "CH", "POLE", "SC", "DP")
LINE_TYPES = ("UG", "OH")


def classify_label(text: str, kind: str):
    t = " " + re.sub(r"[^a-z0-9 ]", " ", text.lower()) + " "
    t = re.sub(r"\s+", " ", t)
    best, best_len = None, 0
    allowed = POINT_TYPES if kind == "point" else LINE_TYPES
    for typ, phrases in LEXICON.items():
        if typ not in allowed:
            continue
        for ph in phrases:
            if f" {ph} " in t and len(ph) > best_len:
                best, best_len = typ, len(ph)
    return best


# ---------------------------------------------------------------------------
@dataclass
class LegendEntry:
    label: str
    kind: str                      # "point" | "line"
    type: str | None
    colour: np.ndarray             # RGB (white-balanced)
    crop: np.ndarray               # RGB crop of the sample
    dashed: bool = False
    chromatic: bool = True
    gap_px: float = 0.0
    width_px: float = 0.0          # stroke thickness of a line sample
    status: str = ""               # "new" | "existing" | "" from the legend wording


def white_balance(img):
    """Scale channels so the paper is white (robust to scan tint / uneven light)."""
    small = cv2.resize(img, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA)
    flat = small.reshape(-1, 3).astype(np.float32)
    lum = flat.mean(1)
    paper = np.percentile(flat[lum >= np.percentile(lum, 60)], 75, axis=0)
    # local illumination correction: divide by blurred background
    bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), 25).astype(np.float32)
    out = img.astype(np.float32) / np.maximum(bg, 1) * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out, paper


def find_frame_panel(img):
    """Return (frame_quad, panel_quad) as 4x2 arrays in pixel coords (either may be None).

    Works on the outer outlines of large dark structures; uses convex hulls + minimum-area
    rectangles so frames clipped by the scan edge or slightly rotated are still found.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    bw = (gray < 120).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for c in cnts:
        hull = cv2.convexHull(c)
        ha = cv2.contourArea(hull)
        if ha < 0.03 * h * w:              # hull, not contour: a frame cut open by the scan edge encloses nothing
            continue
        rect = cv2.minAreaRect(hull)
        ra = max(rect[1][0] * rect[1][1], 1)
        if ha / ra > 0.85:
            quads.append((ha, cv2.boxPoints(rect).astype(np.float32)))
    quads.sort(key=lambda q: -q[0])
    if not quads:
        return None, None
    frame = quads[0][1]
    panel = None
    for a, q in quads[1:]:
        qc = q.mean(0)
        if not cv2.pointPolygonTest(frame.reshape(-1, 1, 2), (float(qc[0]), float(qc[1])), False) >= 0:
            panel = q
            break
    return order_quad(frame), (order_quad(panel) if panel is not None else None)


def order_quad(q):
    q = np.asarray(q, np.float32)
    s = q.sum(1)
    d = np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], np.float32)  # tl, tr, br, bl


def quad_mask(shape, quad, shrink_px=0):
    m = np.zeros(shape[:2], np.uint8)
    if quad is None:
        m[:] = 1
        return m
    cv2.fillConvexPoly(m, quad.astype(np.int32), 1)
    if shrink_px > 0:
        m = cv2.erode(m, np.ones((2 * shrink_px + 1, 2 * shrink_px + 1), np.uint8))
    return m


# ---------------------------------------------------------------------------
# legend
# ---------------------------------------------------------------------------
STOP_WORDS = ("CROWN", "COPYRIGHT", "OS DATA", "BASE MAPPING", "CLIENT", "PROJECT", "DRAWING", "SCALE", "ORDNANCE")


def _legend_entry(img_wb, t, u0, u1, px_mm, mask=None, label=None, sheet=False, half=None):
    """One legend row: the sample drawn between u0 and u1 (image px) on the text's line."""
    half = 2.4 * px_mm if half is None else half
    v0, v1 = int(t.cy - half), int(t.cy + half)
    u0, v0 = max(int(u0), 0), max(v0, 0)
    u1 = int(u1)
    reg = img_wb[v0:v1, u0:u1]
    if reg.size == 0:
        return None
    dev = (255 - reg.astype(np.int16)).max(2)
    ink = dev > 60
    if mask is not None:
        ink &= mask[v0:v1, u0:u1] > 0
    if sheet:                                   # the legend box's own ruled border crossing the row
        ink[:, ink.mean(0) > 0.9] = False
    if ink.sum() < 6:
        return None
    ys, xs = np.nonzero(ink)
    bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw_, bh_ = bx1 - bx0 + 1, by1 - by0 + 1
    kind = "line" if (bw_ > 3 * bh_ and bh_ < (3.0 if sheet else 1.4) * px_mm) else "point"
    if sheet and kind == "point":
        # several samples can share the row: keep the ink cluster nearest the label
        cols = np.nonzero(ink.any(0))[0]
        cut = np.nonzero(np.diff(cols) > 2.0 * px_mm)[0]
        if len(cut):
            keep = xs >= cols[cut[-1] + 1]
            ink = ink & (np.arange(ink.shape[1])[None, :] >= cols[cut[-1] + 1])
            ys, xs = ys[keep], xs[keep]
            bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
            bw_, bh_ = bx1 - bx0 + 1, by1 - by0 + 1
        if not (1.2 * px_mm <= bw_ <= 9 * px_mm and 1.0 * px_mm <= bh_ <= 4.6 * px_mm):
            return None                       # a ruled border or a run of unrelated ink, not a symbol
    pad = 3
    crop = reg[max(by0 - pad, 0):by1 + pad + 1, max(bx0 - pad, 0):bx1 + pad + 1].copy()
    inkpix = reg[ink]
    sat = inkpix.max(1).astype(int) - inkpix.min(1).astype(int)
    colour = np.median(inkpix[sat > 40], 0) if (sat > 40).sum() > 5 else np.median(inkpix, 0)
    chromatic = bool((sat > 40).mean() > 0.3)
    dashed = False
    gap_px = 0.0
    if kind == "line":
        # occupancy along the principal axis (robust to slight rotation of scans)
        pts = np.c_[xs, ys].astype(float)
        pts -= pts.mean(0)
        ax = np.linalg.svd(pts, full_matrices=False)[2][0]
        tproj = pts @ ax
        nb = max(int(tproj.max() - tproj.min()), 1)
        occ = np.histogram(tproj, bins=nb)[0] > 0
        dashed = bool(occ.mean() < 0.85)
        if dashed:
            runs, cur = [], 0
            for o in occ:
                if not o:
                    cur += 1
                elif cur:
                    runs.append(cur)
                    cur = 0
            gap_px = float(max(runs)) if runs else 0.0
    text = (label if label is not None else t.text).strip()
    width_px = 0.0
    if kind == "line":
        colsum = ink.sum(0)
        width_px = float(np.median(colsum[colsum > 0])) if (colsum > 0).any() else 0.0
    up = text.upper()
    status = "existing" if re.search(r"\b(EXISTING|EXIST|EX)\b", up) and not re.search(r"\b(NEW|PROPOSED)\b", up) else \
        ("new" if re.search(r"\b(NEW|PROPOSED|PROP)\b", up) else "")
    if sheet:
        return LegendEntry(width_px=width_px, status=status, label=text, kind=kind, type=classify_label(re.sub(r"\([^)]*\)", " ", text), kind),
                           colour=colour.astype(np.float32), crop=crop, dashed=dashed, chromatic=chromatic,
                           gap_px=gap_px if kind == "line" else 0.0)
    return LegendEntry(width_px=width_px, status=status, label=text, kind=kind, type=classify_label(text, kind), colour=colour.astype(np.float32),
                       crop=crop, dashed=dashed, chromatic=chromatic, gap_px=gap_px if kind == "line" else 0.0)


def parse_legend(img_wb, panel_quad, panel_texts, px_mm):
    if panel_quad is None or not panel_texts:
        return []
    header = None
    for t in panel_texts:
        if re.search(r"\b(LEGEND|KEY)\b", t.text.upper()):
            header = t
            break
    if header is None:
        return []
    rows = sorted([t for t in panel_texts if t.cy > header.cy + 0.5 * header.size and t.text.strip()], key=lambda t: t.cy)
    pmask = quad_mask(img_wb.shape, panel_quad, shrink_px=int(1.2 * px_mm))
    entries = []
    prev = header.cy
    for t in rows:
        up = t.text.upper()
        if any(s in up for s in STOP_WORDS):
            break
        if entries and t.cy - prev > 14 * px_mm:
            break
        prev = t.cy
        e = _legend_entry(img_wb, t, t.x0 - 16 * px_mm, t.x0 - 0.8 * px_mm, px_mm, pmask)
        if e is not None:
            entries.append(e)
    return entries


# legend rows for other utilities and site furniture: never the fibre network's own kit
OTHER_UTILITY = re.compile(r"\b(ELECTRIC|CABLE TV|CATV|TELCO|TELEPHONE|GAS|WATER|SEWER|STORM|TRANSFORMER|TRAFFIC|LIGHT|TREE|"
                           r"SIGNS?|HYDRANT|CATCH BASIN|ANCHOR|GUY|BORE PIT|RAILROAD|FENCE|CULVERT|BRIDGE|POWER LINE|"
                           r"DIRECTION|ACRONYM)\b", re.I)


def parse_legend_sheet(img_wb, texts, px_mm):
    """Legend that fills a sheet of its own (a design pack's 'SYMBOLOGY LEGEND' or a cover-sheet legend box):
    every text that names network kit or a route, with the sample drawn to its left. Texts in image px."""
    if not any(re.search(r"\bLEGEND\b", t.text.upper()) for t in texts):
        return []
    entries = []
    for t in texts:
        label = re.sub(r"^\s*=\s*", "", t.text).strip()
        if len(label) < 3 or len(label) > 48 or ":" in label or re.match(r"TO\b", label, re.I) or OTHER_UTILITY.search(label):
            continue
        if classify_label(label, "point") is None and classify_label(label, "line") is None:
            continue
        rows = [abs(o.cy - t.cy) for o in texts if o is not t and abs(o.x0 - t.x0) < 3 * px_mm
                and abs(o.cy - t.cy) > 0.3 * t.size]
        half = min(2.4 * px_mm, 0.56 * min(rows)) if rows else 2.4 * px_mm    # closely set rows: stay on this one
        # the sample sits between this text and whatever text is next on its left (short strings are tags drawn
        # inside a line sample: HDPE, R/W, TV)
        left = [o.x1 for o in texts if o is not t and o.x1 < t.x0 and o.y1 > t.cy - half and o.y0 < t.cy + half
                and len(o.text.strip()) > 4]
        u0 = max([t.x0 - 55 * px_mm] + [x + 0.5 * px_mm for x in left])
        e = _legend_entry(img_wb, t, u0, t.x0 - 0.8 * px_mm, px_mm, None, label=label, sheet=True, half=half)
        if e is not None and e.type is not None:
            entries.append(e)
    return entries


# ---------------------------------------------------------------------------
# symbol detection (template matching on colour evidence learned from the legend)
# ---------------------------------------------------------------------------
def _lab(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)


def hue_evidence(lab_img, rgb, hue_tol_deg=20.0, min_chroma=18.0):
    """Evidence that a pixel carries the given hue, regardless of lightness (anti-aliasing,
    overlap with black linework). Lab a*/b* angle within tolerance and enough chroma."""
    ref = _lab(np.uint8([[rgb]]))[0, 0]
    ra, rb = ref[1] - 128, ref[2] - 128
    if math.hypot(ra, rb) < 15:
        return None
    a, b = lab_img[:, :, 1] - 128, lab_img[:, :, 2] - 128
    ch = np.hypot(a, b)
    dh = np.abs(np.angle(np.exp(1j * (np.arctan2(b, a) - math.atan2(rb, ra)))))
    return ((dh < math.radians(hue_tol_deg)) & (ch > min_chroma)).astype(np.float32)


def colour_evidence(lab_img, rgb, de_max=42.0):
    ref = _lab(np.uint8([[rgb]]))[0, 0]
    d = np.sqrt(((lab_img - ref) ** 2).sum(2))
    return np.clip(1.0 - d / de_max, 0, 1)


def _rotate_tmpl(t, ang_deg):
    if abs(ang_deg) < 1e-6:
        return t
    h, w = t.shape
    diag = int(math.ceil(math.hypot(h, w))) + 2
    pad = np.zeros((diag, diag), np.float32)
    y0, x0 = (diag - h) // 2, (diag - w) // 2
    pad[y0:y0 + h, x0:x0 + w] = t
    M = cv2.getRotationMatrix2D((diag / 2, diag / 2), ang_deg, 1.0)
    r = cv2.warpAffine(pad, M, (diag, diag), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(r > 0.05)
    if len(xs) == 0:
        return t
    return r[max(ys.min() - 1, 0):ys.max() + 2, max(xs.min() - 1, 0):xs.max() + 2]


def _symmetry_period(t):
    """Smallest rotation (deg) mapping the template onto itself (None = fully symmetric)."""
    def score(a):
        r = _rotate_tmpl(t, a)
        hh, ww = min(r.shape[0], t.shape[0]), min(r.shape[1], t.shape[1])
        a1 = cv2.resize(r, (t.shape[1], t.shape[0]))
        return float(np.corrcoef(a1.ravel(), t.ravel())[0, 1])
    if score(45) > 0.85 and score(30) > 0.85:
        return None
    if score(90) > 0.8:
        return 90
    if score(120) > 0.8:
        return 120
    return 180


def _entry_template(e, gray_mode):
    if e.chromatic and not gray_mode:
        tl = _lab(e.crop)
        ref = _lab(np.uint8([[e.colour]]))[0, 0]
        return np.clip(1.0 - np.sqrt(((tl - ref) ** 2).sum(2)) / 42.0, 0, 1).astype(np.float32), True
    return (255.0 - cv2.cvtColor(e.crop, cv2.COLOR_RGB2GRAY).astype(np.float32)), False


def probe_symbol_scale(img_wb, frame_mask, entries, gray_mode, scales=(1.0, 1.25, 1.6, 0.8, 2.0)):
    """Map symbols are usually drawn at legend size, but not always (schematics, plots).
    Score each scale by the mean strength of the best few matches per legend symbol."""
    pts = [e for e in entries if e.kind == "point" and e.type is not None]
    if not pts:
        return 1.0
    ys, xs = np.nonzero(frame_mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    roi = img_wb[y0:y1, x0:x1]
    lab = _lab(roi)
    gray = 255.0 - cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)
    feats = {}
    scores = {}
    for sc in scales:
        vals = []
        for e in pts:
            t, col = _entry_template(e, gray_mode)
            t = cv2.resize(t, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR) if sc != 1.0 else t
            if min(t.shape) < 4 or t.std() < 1e-3:
                continue
            key = tuple(np.round(e.colour / 8).astype(int)) if col else "gray"
            if key not in feats:
                feats[key] = (colour_evidence(lab, e.colour) if col else gray).astype(np.float32)
            f = feats[key]
            r = cv2.matchTemplate(f, t.astype(np.float32), cv2.TM_CCOEFF_NORMED)
            r[~np.isfinite(r)] = 0
            ink = cv2.boxFilter(f, -1, (t.shape[1], t.shape[0]), normalize=False, anchor=(0, 0),
                                borderType=cv2.BORDER_CONSTANT)[:r.shape[0], :r.shape[1]]
            tk = float(t.sum())
            r[(ink < 0.6 * tk) | (ink > 2.4 * tk)] = 0
            k = max(3, int(min(t.shape)) | 1)
            mx = cv2.dilate(r, np.ones((k, k), np.uint8))
            pk = r[(r >= mx - 1e-6) & (r > 0.3)]
            top = np.sort(pk)[-5:] if len(pk) else np.array([0.0])
            vals.append(float(top.mean()))
        scores[sc] = float(np.mean(vals)) if vals else 0.0
        if sc == 1.0 and scores[sc] >= 0.84:
            return 1.0
    return max(scores, key=scores.get)


TILE = 384


def active_tiles(img32, t, sparse):
    """Tiles worth matching: those holding enough evidence to contain a symbol."""
    H, W = img32.shape
    th, tw = t.shape
    need = 0.6 * float(t.sum())
    ii = cv2.integral(img32)
    tiles = []
    for y in range(0, H, TILE):
        for x in range(0, W, TILE):
            y1, x1 = min(H, y + TILE + th), min(W, x + TILE + tw)
            tot = ii[y1, x1] - ii[y, x1] - ii[y1, x] + ii[y, x]
            if not sparse or tot >= need:
                tiles.append((y, x, y1, x1))
    return tiles


def match_tiled(img32, tr32, tiles):
    """TM_CCOEFF_NORMED evaluated tile by tile (skipping empty tiles), plus an ink-amount gate:
    the window must hold a similar amount of ink as the template (rejects flat / sparse areas)."""
    H, W = img32.shape
    th, tw = tr32.shape
    res = np.zeros((max(H - th + 1, 1), max(W - tw + 1, 1)), np.float32)
    tink = float(tr32.sum())
    for (y, x, y1, x1) in tiles:
        y1, x1 = min(H, y1), min(W, x1)
        if y1 - y < th or x1 - x < tw:
            continue
        sub = img32[y:y1, x:x1]
        r = cv2.matchTemplate(sub, tr32, cv2.TM_CCOEFF_NORMED)
        r[~np.isfinite(r)] = 0
        ink = cv2.boxFilter(sub, -1, (tw, th), normalize=False, anchor=(0, 0),
                            borderType=cv2.BORDER_CONSTANT)[:r.shape[0], :r.shape[1]]
        r[(ink < 0.6 * tink) | (ink > 2.4 * tink)] = 0
        hh, ww = r.shape
        np.maximum(res[y:y + hh, x:x + ww], r, out=res[y:y + hh, x:x + ww])
    return res


def detect_symbols(img_wb, frame_mask, entries, px_mm, gray_mode=False, thr=None, strict=False):
    lab = _lab(img_wb)
    chroma_img = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128) > 20
    gray = cv2.cvtColor(img_wb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ys, xs = np.nonzero(frame_mask)
    if len(xs) == 0:
        return []
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    dets = []
    feats = {}
    sym_scale = probe_symbol_scale(img_wb, frame_mask, entries, gray_mode)
    for ei, e in enumerate(entries):
        if e.kind != "point" or e.type is None:
            continue
        use_colour = e.chromatic and not gray_mode
        if use_colour:
            key = tuple(np.round(e.colour / 8).astype(int))
            if key not in feats:
                feats[key] = colour_evidence(lab[y0:y1, x0:x1], e.colour)
            img_f = feats[key]
            tl = _lab(e.crop)
            ref = _lab(np.uint8([[e.colour]]))[0, 0]
            t = np.clip(1.0 - np.sqrt(((tl - ref) ** 2).sum(2)) / 42.0, 0, 1).astype(np.float32)
            tau = thr or 0.62
        else:
            img_f = 255.0 - gray[y0:y1, x0:x1]
            t = 255.0 - cv2.cvtColor(e.crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
            tau = thr or (0.8 if strict else 0.62)   # plain black outlines on a busy plan: only near-exact matches
        if t.max() <= 0 or min(t.shape) < 4:
            continue
        per = _symmetry_period(t / max(t.max(), 1e-6))
        angles = [0.0] if per is None else list(np.arange(0, per, 15.0))
        img32 = img_f.astype(np.float32)
        tiles = active_tiles(img32, t, use_colour)
        for sc in (sym_scale,):
            ts = cv2.resize(t, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR) if sc != 1.0 else t
            for a in angles:
                tr = _rotate_tmpl(ts, a)
                if tr.shape[0] >= img_f.shape[0] or tr.shape[1] >= img_f.shape[1] or tr.std() < 1e-3:
                    continue
                tr32 = tr.astype(np.float32)
                res = match_tiled(img32, tr32, tiles)
                k = max(3, int(min(tr.shape) * 0.6) | 1)
                mx = cv2.dilate(res, np.ones((k, k), np.uint8))
                pk = np.argwhere((res >= tau) & (res >= mx - 1e-6))
                for (py, px) in pk:
                    cu = x0 + px + tr.shape[1] / 2.0
                    cv_ = y0 + py + tr.shape[0] / 2.0
                    if frame_mask[int(cv_), int(cu)] == 0:
                        continue
                    if strict and not use_colour:      # a black symbol does not sit on coloured ink (trees, hatching)
                        hh, ww = tr.shape[0] // 2, tr.shape[1] // 2
                        if chroma_img[max(int(cv_) - hh, 0):int(cv_) + hh + 1, max(int(cu) - ww, 0):int(cu) + ww + 1].mean() > 0.08:
                            continue
                    dets.append(dict(type=e.type, u=float(cu), v=float(cv_), score=float(res[py, px]),
                                     angle=float(a), size=float(max(tr.shape)), entry=ei, status=e.status,
                                     legend_label=e.label))
    # non-maximum suppression across all entries
    dets.sort(key=lambda d: -d["score"])
    keep = []
    for d in dets:
        r = 0.55 * d["size"]
        if all((d["u"] - k["u"]) ** 2 + (d["v"] - k["v"]) ** 2 > (0.55 * max(d["size"], k["size"])) ** 2 for k in keep):
            keep.append(d)
    return keep


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
def trace_skeleton(skel):
    """Skeleton image -> list of polylines (pixel coords, (u, v))."""
    pts = np.argwhere(skel)
    if len(pts) == 0:
        return []
    S = set(map(tuple, pts))
    nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def neighbours(p):
        return [(p[0] + a, p[1] + b) for a, b in nbr if (p[0] + a, p[1] + b) in S]
    deg = {p: len(neighbours(p)) for p in S}
    nodes = {p for p, d in deg.items() if d != 2}
    visited_edges = set()
    lines = []

    def walk(start, nxt):
        path = [start, nxt]
        prev, cur = start, nxt
        while cur not in nodes:
            nb = [q for q in neighbours(cur) if q != prev]
            if not nb:
                break
            prev, cur = cur, nb[0]
            if (prev, cur) in visited_edges:
                break
            visited_edges.add((prev, cur))
            visited_edges.add((cur, prev))
            path.append(cur)
            if len(path) > 200000:
                break
        return path
    for n in nodes:
        for q in neighbours(n):
            if (n, q) in visited_edges:
                continue
            visited_edges.add((n, q))
            visited_edges.add((q, n))
            lines.append(walk(n, q))
    # pure cycles
    rest = S - set(p for l in lines for p in l)
    while rest:
        s = rest.pop()
        nb = neighbours(s)
        if not nb:
            continue
        l = walk(s, nb[0])
        lines.append(l)
        rest -= set(l)
    return [np.array([(p[1], p[0]) for p in l], float) for l in lines if len(l) >= 2]


def extract_routes(img_wb, frame_mask, entries, symbols, px_mm, gray_mode=False):
    if gray_mode:
        return []
    lab = _lab(img_wb)
    line_entries = [e for e in entries if e.kind == "line" and e.type is not None and e.chromatic]
    out = []
    done_colours = []
    for e in line_entries:
        key = tuple(np.round(e.colour / 10).astype(int))
        same = [x for x in line_entries if tuple(np.round(x.colour / 10).astype(int)) == key]
        if key in done_colours:
            continue
        done_colours.append(key)
        ref_lab = _lab(np.uint8([[e.colour]]))[0, 0]
        ref_ch = float(np.hypot(ref_lab[1] - 128, ref_lab[2] - 128))
        # low-chroma inks (browns, olives) need a lower chroma floor to survive scan fading
        hev = hue_evidence(lab, e.colour, hue_tol_deg=20.0 if ref_ch > 35 else 26.0,
                           min_chroma=18.0 if ref_ch > 35 else max(8.0, 0.45 * ref_ch))
        ev = colour_evidence(lab, e.colour, de_max=45)
        raw = (((ev > 0.35) | ((hev if hev is not None else 0) > 0)) & (frame_mask > 0)).astype(np.uint8)
        # other point symbols of this colour must not become route; keep symbol interiors out
        for d in symbols:
            cv2.circle(raw, (int(d["u"]), int(d["v"])), int(d["size"] * 0.62), 0, -1)
        # a thick cable line in the legend: thin strokes of the same colour (other utilities, table rulings,
        # lettering, tree outlines) are not it
        ws = [x.width_px for x in same if x.width_px > 0]
        if ws and min(ws) >= 5:
            ko = max(3, int(round(0.6 * min(ws))))
            raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
        gap = max([x.gap_px for x in same] + [0.0])
        k = max(3, int(round(max(1.8 * px_mm, 1.35 * gap + 2))))
        closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        if any(x.dashed for x in same):
            # dash scale on the map can differ from the legend (CAD linetype scaling): grow the
            # closing until the dashes fuse into continuous lines
            n0 = cv2.connectedComponents(raw, connectivity=8)[0]
            for mm_ in (2.4, 3.0, 3.8, 4.8):
                if cv2.connectedComponents(closed, connectivity=8)[0] <= 0.35 * n0:
                    break
                kk = int(round(mm_ * px_mm))
                closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
        small = stats[:, cv2.CC_STAT_AREA] < 3 * px_mm * px_mm
        closed[small[lab_cc]] = 0
        sk = skeletonize(closed > 0)
        polys = trace_skeleton(sk)
        for p in polys:
            if len(p) < 3:
                continue
            seglen = np.hypot(*np.diff(p, axis=0).T).sum()
            if seglen < 3 * px_mm:
                continue
            if len(same) > 1:
                cov = raw[p[:, 1].astype(int), p[:, 0].astype(int)].mean()
                dashed = cov < 0.8
                ent = next((x for x in same if x.dashed == dashed), same[0])
            else:
                ent = e
            pp = p[:: max(1, int(px_mm))]
            if not np.array_equal(pp[-1], p[-1]):
                pp = np.vstack([pp, p[-1]])
            out.append(dict(type=ent.type, pix=pp))
    # connect route ends to the symbol they run into
    if symbols:
        C = np.array([[d["u"], d["v"]] for d in symbols])
        S = np.array([d["size"] for d in symbols])
        for r in out:
            for end in (0, -1):
                q = r["pix"][end]
                dd = np.hypot(*(C - q).T)
                j = int(np.argmin(dd))
                if dd[j] < 1.4 * S[j]:
                    r["pix"] = np.vstack([C[j], r["pix"]]) if end == 0 else np.vstack([r["pix"], C[j]])
    return out


# ---------------------------------------------------------------------------
# base-map linework (for registration)
# ---------------------------------------------------------------------------
def base_linework(img_wb, frame_mask, exclude_mask, px_mm, max_pts=24000, rng=None):
    lab = _lab(img_wb)
    L = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    ink = (L < 185) & (chroma < 20) & (frame_mask > 0) & (exclude_mask == 0)
    ink = ink.astype(np.uint8)
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    small = (stats[:, cv2.CC_STAT_WIDTH] < 2.5 * px_mm) & (stats[:, cv2.CC_STAT_HEIGHT] < 2.5 * px_mm)
    ink[small[lab_cc]] = 0
    # Roads drawn as filled grey areas (no edge lines): a fill has no meaningful skeleton, its OUTLINE is the kerb.
    edge_pts = np.zeros((0, 2))
    k = max(3, int(round(1.2 * px_mm)) | 1)
    shade = ((L < 228) & (chroma < 20) & (frame_mask > 0)).astype(np.uint8)      # pavement is often a pale grey fill
    fills = cv2.morphologyEx(shade, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if fills.any():
        nf, lf, sf, _ = cv2.connectedComponentsWithStats(fills, 8)
        big = (np.maximum(sf[:, cv2.CC_STAT_WIDTH], sf[:, cv2.CC_STAT_HEIGHT]) >= 12 * px_mm) & (sf[:, cv2.CC_STAT_AREA] >= (4 * px_mm) ** 2)
        big[0] = False
        if big.any():
            fm = big[lf].astype(np.uint8)
            fm = cv2.dilate(fm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            ink[fm > 0] = 0
            cs, _ = cv2.findContours(fm, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            e = [c[:, 0, :].astype(float) for c in cs if len(c) >= 8 * px_mm]
            if e:
                e = np.vstack(e)
                h_, w_ = ink.shape
                inside = (e[:, 0] > 2) & (e[:, 1] > 2) & (e[:, 0] < w_ - 3) & (e[:, 1] < h_ - 3)
                e = e[inside]
                e = e[frame_mask[e[:, 1].astype(int), e[:, 0].astype(int)] > 0]
                edge_pts = e[::2]
    sk = skeletonize(ink > 0)
    pts = np.argwhere(sk)[:, ::-1].astype(float)        # (u, v)
    if len(edge_pts):
        pts = np.vstack([pts, edge_pts])
    rng = rng or np.random.default_rng(0)
    if len(pts) > max_pts:
        # base maps draw kerbs dark and parcel / lot lines screened (lighter): when thinning, keep the dark first
        Ld = L[pts[:, 1].astype(int), pts[:, 0].astype(int)]
        dark = np.where(Ld < 140)[0]
        light = np.where(Ld >= 140)[0]
        if len(dark) >= max_pts:
            keep = rng.choice(dark, max_pts, replace=False)
        else:
            keep = np.r_[dark, rng.choice(light, max_pts - len(dark), replace=False)]
        pts = pts[keep]
    return pts
