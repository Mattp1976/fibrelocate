"""Handhole callout tables.

Real construction sheets describe each handhole in a small table beside it, joined to it by a leader line:

    STATIONING 29+85 / NEW TYPE V
    HANDHOLE #                 5-1
    DIMENSIONS:                24X36X36
    LOOP FOOTAGE               75
    SPLICE CASE                NO
    DISTANCE TO NEXT HANDHOLE  254'
    NEXT HANDHOLE              THIS PRINT

This module reads those tables from the sheet's text, ties each to the handhole it points at, and checks the
written distance to the next handhole against the distance between the two handholes as placed on the map.
All geometry here is in image pixels (x right, y down); W coordinates are (x, -y).
"""
from __future__ import annotations

import re

import numpy as np

KEYS = [
    (re.compile(r"^HAND\s*HOLE\s*(#|NO\.?|ID)", re.I), "id"),
    (re.compile(r"^(VAULT|MANHOLE|PULL\s*BOX)\s*(#|NO\.?|ID)", re.I), "id"),
    (re.compile(r"^DIMENSIONS?|^SIZE\b", re.I), "size"),
    (re.compile(r"^(LOOP|SLACK|COIL)\b", re.I), "slack_ft"),
    (re.compile(r"^SPLICE\s*(CASE|CLOSURE)?", re.I), "splice_case"),
    (re.compile(r"^DISTANCE TO NEXT", re.I), "next_ft"),
    (re.compile(r"^NEXT\b", re.I), "next_on"),
    (re.compile(r"^PREV(IOUS)?\b", re.I), "previous_on"),
    (re.compile(r"^LOCATE\b", re.I), "locate_station"),
]
STATION = re.compile(r"\bSTA(?:TION(?:ING)?)?\.?\s*:?\s*(\d+\+\d{2}(?:\.\d+)?)", re.I)
TYPE_LINE = re.compile(r"^(NEW|EXISTING|PROPOSED|EX\.?)\s+(TYPE\s+\S+.*)$", re.I)


def _num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group(0)) if m else None


def read_tables(texts, px_mm):
    """Find callout tables. Returns [dict(bbox=(x0, y0, x1, y1) px, fields={...})]."""
    anchors = [t for t in texts if KEYS[0][0].match(t.text.strip()) or KEYS[1][0].match(t.text.strip())]
    out = []
    for a in anchors:
        pitch = 1.9 * a.size
        # rows of the table: texts stacked above and below the anchor row, in the same column band
        x_lo, x_hi = a.x0 - 14 * px_mm, a.x1 + 55 * px_mm
        band = [t for t in texts if t.x1 > x_lo and t.x0 < x_hi and abs(t.cy_img - a.cy_img) < 16 * pitch
                and abs(t.size - a.size) < 0.35 * a.size]
        band.sort(key=lambda t: t.cy_img)
        ys = sorted({round(t.cy_img / (0.5 * a.size)) for t in band})
        # walk out from the anchor row while rows stay evenly close
        rows_y = [a.cy_img]
        for direction in (-1, 1):
            cur = a.cy_img
            while True:
                nxt = [t.cy_img for t in band if 0.4 * a.size < (t.cy_img - cur) * direction < pitch]
                if not nxt:
                    break
                cur = min(nxt) if direction == 1 else max(nxt)
                rows_y.append(cur)
        y_lo, y_hi = min(rows_y) - 0.7 * a.size, max(rows_y) + 0.7 * a.size
        cells = [t for t in band if y_lo <= t.cy_img <= y_hi]
        if len(cells) < 4:
            continue
        fields = {}
        # the value column: where the anchor row's own value sits
        av = [v for v in cells if v is not a and abs(v.cy_img - a.cy_img) < 0.5 * a.size and v.x0 > a.x1]
        col_x = min(av, key=lambda v: v.x0).cx if av else None
        for t in cells:
            s = t.text.strip()
            m = STATION.search(s)
            if m:
                fields["station"] = m.group(1)
            m = TYPE_LINE.match(s)
            if m:
                fields["status"] = "existing" if m.group(1).upper().startswith("EX") else "new"
                fields["kit_type"] = m.group(2).strip()
            for rx, key in KEYS:
                if rx.match(s) and key not in fields:
                    vals = [v for v in cells if v is not t and abs(v.cy_img - t.cy_img) < 0.5 * a.size and v.x0 > t.x0 + 0.5 * t.size]
                    if not vals:
                        break
                    if col_x is not None:
                        vals = [v for v in vals if abs(v.cx - col_x) < 10 * px_mm]
                        if not vals:
                            break
                        v = min(vals, key=lambda v: abs(v.cx - col_x)).text.strip()
                    else:
                        v = min(vals, key=lambda v: v.x0).text.strip()
                    if key in ("slack_ft", "next_ft"):
                        n = _num(v)
                        if n is not None:
                            fields[key] = n
                    elif key == "splice_case":
                        fields[key] = v.upper().startswith("Y")
                    else:
                        fields[key] = v
                    break
        if "id" not in fields:
            continue
        bbox = (min(t.x0 for t in cells), min(t.y0 for t in cells), max(t.x1 for t in cells), max(t.y1 for t in cells))
        if any(_overlap(bbox, o["bbox"]) for o in out):
            continue
        out.append(dict(bbox=tuple(float(v) for v in bbox), fields=fields))
    return out


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _dist_to_box(p, b):
    dx = max(b[0] - p[0], 0, p[0] - b[2])
    dy = max(b[1] - p[1], 0, p[1] - b[3])
    return float(np.hypot(dx, dy))


def link(tables, symbols, routes, px_mm, types=("CH",)):
    """Tie each table to a symbol. First by leader line (a traced line running from the table to a symbol),
    then nearest symbol. Returns (pairs [(table index, symbol index, how)], route indices that were leaders).
    symbols: dicts with W x, y; routes: dicts with W coords."""
    S = [(i, np.array([s["x"], -s["y"]]), s.get("size", 4 * px_mm)) for i, s in enumerate(symbols) if s["type"] in types]
    pairs, leaders, used_t, used_s = [], set(), set(), set()
    cands = []
    for ri, r in enumerate(routes):
        c = np.asarray(r["coords"], float)
        ends = [np.array([c[0, 0], -c[0, 1]]), np.array([c[-1, 0], -c[-1, 1]])]
        for ti, tb in enumerate(tables):
            for e in (0, 1):
                if _dist_to_box(ends[e], tb["bbox"]) < 3.5 * px_mm:
                    other = ends[1 - e]
                    for si, p, size in S:
                        d = float(np.hypot(*(p - other)))
                        if d < 1.6 * size + 1.5 * px_mm:
                            cands.append((d, ti, si, ri))
    for d, ti, si, ri in sorted(cands):
        if ti in used_t or si in used_s:
            continue
        used_t.add(ti)
        used_s.add(si)
        pairs.append((ti, si, "leader line"))
        leaders.add(ri)
    # leader lines found for any table: every traced line that starts on a table is a leader, not cable
    for ri, r in enumerate(routes):
        c = np.asarray(r["coords"], float)
        for e in (c[0], c[-1]):
            if any(_dist_to_box((e[0], -e[1]), tb["bbox"]) < 2.0 * px_mm for tb in tables):
                leaders.add(ri)
    rest = sorted((_dist_to_box(p, tb["bbox"]), ti, si) for ti, tb in enumerate(tables) if ti not in used_t
                  for si, p, _ in S if si not in used_s)
    for d, ti, si in rest:
        if ti in used_t or si in used_s or d > 60 * px_mm:
            continue
        used_t.add(ti)
        used_s.add(si)
        pairs.append((ti, si, "nearest"))
    return pairs, leaders
