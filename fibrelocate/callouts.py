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


def link(tables, symbols, routes, px_mm, types=("CH",), marks=None):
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
    if marks:                                        # then by the station the table states
        for ti, si, how in link_by_station(tables, symbols, marks, px_mm, used_t, used_s, types):
            used_t.add(ti), used_s.add(si)
            pairs.append((ti, si, how))
    rest = sorted((_dist_to_box(p, tb["bbox"]), ti, si) for ti, tb in enumerate(tables) if ti not in used_t
                  for si, p, _ in S if si not in used_s)
    for d, ti, si in rest:
        if ti in used_t or si in used_s or d > 60 * px_mm:
            continue
        used_t.add(ti)
        used_s.add(si)
        pairs.append((ti, si, "nearest"))
    return pairs, leaders


def recover(tables, symbols, routes, px_mm, types=("CH",)):
    """Handholes the symbol finder missed: a table that no symbol answers to, whose leader line was traced, puts
    one at the far end of that leader. Returns new symbol dicts (W x, y)."""
    pairs, _ = link(tables, symbols, routes, px_mm, types)
    done = {ti for ti, _, _ in pairs}
    like = next((s for s in symbols if s["type"] in types), None)
    out = []
    for ti, tb in enumerate(tables):
        if ti in done:
            continue
        best = None
        for r in routes:
            c = np.asarray(r["coords"], float)
            ends = [np.array([c[0, 0], -c[0, 1]]), np.array([c[-1, 0], -c[-1, 1]])]
            for e in (0, 1):
                d = _dist_to_box(ends[e], tb["bbox"])
                far = _dist_to_box(ends[1 - e], tb["bbox"])
                if d < 3.5 * px_mm and far > 3 * px_mm and (best is None or d < best[0]):
                    best = (d, ends[1 - e])
        if best is None:
            continue
        q = best[1]
        if any(np.hypot(q[0] - o["x"], q[1] + o["y"]) < 6 * px_mm for o in list(symbols) + out):
            continue
        out.append(dict(type=types[0], x=float(q[0]), y=float(-q[1]), score=0.5, size=(like or {}).get("size", 4 * px_mm),
                        status=(like or {}).get("status"), legend_label=(like or {}).get("legend_label"),
                        source="callout leader"))
    return out


def _feet(st):
    m = re.match(r"\s*(\d+)\s*\+\s*(\d+(?:\.\d+)?)", str(st or ""))
    return float(m.group(1)) * 100 + float(m.group(2)) if m else None


def _on_stationing(ft, marks):
    """Point at a station along the row of station labels, and the direction of the run there. marks: (x, y, feet)."""
    if len(marks) < 2:
        return None
    M = sorted(marks, key=lambda m: m[2])
    lo = [m for m in M if m[2] <= ft]
    hi = [m for m in M if m[2] > ft]
    if lo and hi:
        a, b = lo[-1], hi[0]
    elif lo and len(lo) >= 2 and ft - lo[-1][2] <= 60:
        a, b = lo[-2], lo[-1]
    elif hi and len(hi) >= 2 and hi[0][2] - ft <= 60:
        a, b = hi[0], hi[1]
    else:
        return None
    if b[2] - a[2] <= 0 or b[2] - a[2] > 250:
        return None
    k = (ft - a[2]) / (b[2] - a[2])
    p = np.array([a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1])])
    d = np.array([b[0] - a[0], b[1] - a[1]])
    n = float(np.hypot(*d))
    return (p, d / n) if n > 1 else None


def by_station(tables, symbols, routes, marks, px_mm, types=("CH",)):
    """Handholes the symbol finder missed, placed from the station written in their table: along the row of station
    labels to that station, then across to the cable by the same offset the sheet's recognised handholes sit at
    (or onto the nearest traced line where there are none). Returns new symbol dicts (W x, y)."""
    pairs, _ = link(tables, symbols, routes, px_mm, types, marks)
    done = {ti: si for ti, si, _ in pairs}
    offs = []
    for ti, si in done.items():
        ft = _feet(tables[ti]["fields"].get("station"))
        at = _on_stationing(ft, marks) if ft is not None else None
        if at is None:
            continue
        p, d = at
        v = np.array([symbols[si]["x"], symbols[si]["y"]]) - p
        offs.append((float(v @ d), float(v @ np.array([-d[1], d[0]]))))
    like = next((s for s in symbols if s["type"] in types), None)
    out = []
    for ti, tb in enumerate(tables):
        if ti in done:
            continue
        ft = _feet(tb["fields"].get("station"))
        at = _on_stationing(ft, marks) if ft is not None else None
        if at is None:
            continue
        p, d = at
        nrm = np.array([-d[1], d[0]])
        q, how = None, None
        best = None
        for r in routes:                                 # across to the traced cable, square to the run
            c = np.asarray(r["coords"], float)
            if len(c) < 2 or any(_dist_to_box((e[0], -e[1]), t2["bbox"]) < 3.5 * px_mm for e in (c[0], c[-1]) for t2 in tables):
                continue
            seg = np.hypot(*np.diff(c, axis=0).T)
            for (u, v, L) in zip(c[:-1], c[1:], seg):
                for k in np.linspace(0, 1, max(2, int(L / (0.5 * px_mm)) + 1)):
                    z = u + k * (v - u) - p
                    al, ac = abs(float(z @ d)), abs(float(z @ nrm))
                    if al < 1.0 * px_mm and ac < 14 * px_mm and (best is None or ac < best[0]):
                        best = (ac, p + z)
        if best is not None:
            q, how = best[1], "station in its table"
        else:
            good = [o for o in offs if abs(o[0]) < 6 * px_mm]
            if good:
                q, how = p + float(np.median([o[1] for o in good])) * nrm, "station in its table"
        if q is None:
            continue
        if any(np.hypot(q[0] - o["x"], q[1] - o["y"]) < 5 * px_mm for o in list(symbols) + out):
            continue
        out.append(dict(type=types[0], x=float(q[0]), y=float(q[1]), score=0.5, size=(like or {}).get("size", 4 * px_mm),
                        status=tb["fields"].get("status") or (like or {}).get("status"),
                        legend_label=(like or {}).get("legend_label"), source=how))
    return out


# Note blocks: a few lines of plain text beside the handhole instead of a ruled table, e.g.
#   5+26 / ACPT:HH::502577236 / PROPOSED: 24"x36"x24" / (MCI METRO) / LAT: 39.796888 / LONG: -104.736690 / SPLICE: NO
NOTE_ID = re.compile(r"^\s*(?:[A-Z]{2,6}\s*:\s*)?(HH|HANDHOLE|MH|MANHOLE|VAULT|PB|PULL\s*BOX)\s*:{1,2}\s*#?\s*([A-Z0-9\-]{3,})\s*$", re.I)
NOTE_STA = re.compile(r"^\s*(?:STA\.?\s*)?(\d+\+\d{2}(?:\.\d+)?)\s*$", re.I)
NOTE_STATUS = re.compile(r"^\s*(PROPOSED|NEW|EXISTING|EX\.?)\s*:\s*(.*)$", re.I)
NOTE_LL = re.compile(r"^\s*(LAT|LONG?)(?:ITUDE)?\s*[:=]\s*(-?\d{1,3}\.\d{3,})", re.I)
NOTE_SPLICE = re.compile(r"^\s*SPLICE\s*:\s*(\w+)", re.I)
MARK = re.compile(r"^\s*(HH|MH)\s*$")


def read_notes(texts, px_mm):
    """Note blocks naming a handhole. Returns the same shape as read_tables: [dict(bbox, fields)]."""
    out = []
    for a in texts:
        m = NOTE_ID.match(a.text)
        if not m:
            continue
        pitch = 2.1 * a.size
        col = [t for t in texts if abs(t.x0 - a.x0) < 1.2 * a.size and abs(t.size - a.size) < 0.3 * a.size]
        rows = [a]
        for direction in (-1, 1):
            cur = a
            for _ in range(2 if direction == -1 else 8):
                nxt = [t for t in col if 0.4 * a.size < (t.cy_img - cur.cy_img) * direction < pitch]
                if not nxt:
                    break
                cur = min(nxt, key=lambda t: abs(t.cy_img - cur.cy_img))
                rows.append(cur)
        fields = dict(id=m.group(2), kind="note")
        for t in rows:
            s = t.text.strip()
            k = NOTE_STA.match(s)
            if k and t.cy_img < a.cy_img:
                fields["station"] = k.group(1)
            k = NOTE_STATUS.match(s)
            if k:
                fields["status"] = "existing" if k.group(1).upper().startswith("EX") else "new"
                if k.group(2).strip():
                    fields["size"] = k.group(2).strip()
            k = NOTE_LL.match(s)
            if k:
                fields["lat" if k.group(1).upper() == "LAT" else "lon"] = float(k.group(2))
            k = NOTE_SPLICE.match(s)
            if k:
                fields["splice_case"] = k.group(1).upper().startswith("Y")
        if len(rows) < 3 or not ({"station", "status", "lat"} & set(fields)):
            continue
        bbox = (min(t.x0 for t in rows), min(t.y0 for t in rows), max(t.x1 for t in rows), max(t.y1 for t in rows))
        out.append(dict(bbox=tuple(float(v) for v in bbox), fields=fields))
    return out


def note_marks(texts, px_mm, notes):
    """Handholes drawn as a small box lettered HH or MH: one symbol per mark. Only on sheets whose notes describe
    handholes this way; elsewhere the same letters are the survey's record of other people's plant."""
    if not notes:
        return []
    big = max(float(np.median([t.size for t in texts if MARK.match(t.text)] or [0])), 0)
    out = []
    for t in texts:
        if MARK.match(t.text) and t.size >= 0.7 * big:
            out.append(dict(type="CH", x=float(t.cx), y=float(t.cy), score=0.9, size=max(3.0 * t.size, 2.5 * px_mm),
                            status=None, legend_label="Handhole" if t.text.strip() == "HH" else "Manhole",
                            source="lettered mark"))
    return out


def _station_of(xy, marks, px_mm):
    """The station a point sits at, read off the row of station labels; None when it is not beside the run."""
    M = sorted(marks, key=lambda m: m[2])
    best = None
    for u, v in zip(M[:-1], M[1:]):
        if not 0 < v[2] - u[2] <= 250:
            continue
        d = np.array([v[0] - u[0], v[1] - u[1]])
        L2 = float(d @ d)
        if L2 < 1:
            continue
        w = np.array([xy[0] - u[0], xy[1] - u[1]])
        k = float(w @ d) / L2
        if not -0.35 <= k <= 1.35:
            continue
        ac = abs(float(w[0] * d[1] - w[1] * d[0])) / L2 ** 0.5
        cost = ac + 4 * px_mm * max(0.0, -k, k - 1)
        if ac < 16 * px_mm and (best is None or cost < best[0]):
            best = (cost, u[2] + k * (v[2] - u[2]))
    return None if best is None else best[1]


def link_by_station(tables, symbols, marks, px_mm, taken_t=(), taken_s=(), types=("CH",), tol_ft=40.0):
    """Pair tables or notes to symbols by the station they state, keeping their order along the run (two handholes a
    few feet apart must not cross over). Returns [(table index, symbol index, "station")]."""
    if not marks or len(marks) < 2:
        return []
    T = sorted((ft, ti) for ti, tb in enumerate(tables) if ti not in taken_t
               for ft in [_feet(tb["fields"].get("station"))] if ft is not None)
    S = sorted((st, si) for si, s in enumerate(symbols) if si not in taken_s and s["type"] in types
               for st in [_station_of((s["x"], s["y"]), marks, px_mm)] if st is not None)
    if not T or not S:
        return []
    n, m = len(T), len(S)
    INF = 1e18
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c >= INF:
                continue
            if i < n and c + tol_ft < cost[i + 1][j]:
                cost[i + 1][j], back[i + 1][j] = c + tol_ft, (i, j, None)
            if j < m and c < cost[i][j + 1]:
                cost[i][j + 1], back[i][j + 1] = c, (i, j, None)
            if i < n and j < m:
                d = abs(T[i][0] - S[j][0])
                if d < tol_ft and c + d < cost[i + 1][j + 1]:
                    cost[i + 1][j + 1], back[i + 1][j + 1] = c + d, (i, j, (T[i][1], S[j][1]))
    pairs, i, j = [], n, m
    while back[i][j] is not None:
        pi, pj, pr = back[i][j]
        if pr:
            pairs.append((pr[0], pr[1], "station"))
        i, j = pi, pj
    return pairs[::-1]
