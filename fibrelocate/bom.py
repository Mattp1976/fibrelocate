"""The drawing set's own bill of materials, read from its cover, and a check of the kit found against it.

Many construction sets state their totals on the cover ("MST WITH SPLICE MODULE ... 79"). Where they do, the kit
the tool finds across the set's sheets can be counted against those totals, so the person sees at a glance what was
found and what may be missing.

    rows = read_bom(pdf_path)                 # [dict(desc, qty, unit)]
    check = compare(rows, {legend label: count})
"""
from __future__ import annotations

import re

import numpy as np

HEADING = re.compile(r"BILL\s+OF\s+MATERIALS?|MATERIALS?\s+(TAKE\s*-?\s*OFF|LIST)|^\s*QUANTITIES\s*$|"
                     r"THIS\s+OSP\s+SHEET\s+REQUIRES", re.I)
QTY = re.compile(r"^(.*?[A-Za-z].*?)[\s|:.\-_]+([\d][\d,]*(?:\.\d+)?)\s*('|FT|LF|L\.?\s*F\.?|EA|EACH)?\s*$", re.I)
FOOTAGE = re.compile(r"FOOTAGE|MICRODUCT|CONDUIT|CABLE|FIBER|FIBRE|DUCT|BORE(?!\s*PIT)|TRENCH|\bFT\b|'", re.I)
SKIP = re.compile(r"^\s*(DESCRIPTION|ITEM|QUANTITY|QTY|UNIT)\b", re.I)


def _rows_from_lines(lines):
    """lines: [(text, x0, y0, x1, y1)] of one table, top to bottom. Each row: description and the number after it."""
    out = []
    for t, *_ in lines:
        t = t.replace("’", "'").replace(" ", " ").strip()
        if not t or SKIP.match(t) or HEADING.search(t):
            continue
        # cells read separately are joined by two spaces; the row is the first run of cells ending in a number
        m = None
        cells = [c.strip(" |") for c in re.split(r"\s{2,}", t)]
        for k in range(len(cells), 0, -1):
            m = QTY.match(" ".join(cells[:k]))
            if m:
                break
        if not m:
            continue
        desc, num, unit = m.group(1).strip(" .:|-_"), m.group(2), (m.group(3) or "")
        try:
            q = float(num.replace(",", ""))
        except ValueError:
            continue
        # a unit column ("EACH", "L. FT.", "SQ. FT.") read into the description decides the unit
        mu = re.search(r"\s+(EACH|EA|L\.?\s*F\.?\s*T?\.?|LF|SQ\.?\s*F\.?\s*T\.?|SF|S\.?\s*Y\.?|CY)\s*$", desc, re.I)
        if mu:
            unit, desc = mu.group(1), desc[:mu.start()].strip(" .:|-_")
        if sum(c.isalpha() for c in desc) < 4 or re.fullmatch(r"\d*\s*OF", desc.strip(), re.I):
            continue
        u = unit.strip().upper().replace(" ", "").replace(".", "")
        if u in ("SQFT", "SF", "SY", "CY"):
            continue                                       # areas and volumes: restoration, not network
        if u in ("EACH", "EA"):
            foot = False
        else:
            foot = bool(u.startswith("'") or u.startswith("FT") or u.startswith("LF") or FOOTAGE.search(desc))
        out.append(dict(desc=desc, qty=q, unit="ft" if foot else "each"))
    return out


def _from_text(page):
    """A bill of materials in the page's text layer."""
    import pymupdf
    R = page.rotation_matrix if page.rotation else pymupdf.Matrix(1, 1)
    words = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            t = " ".join(s["text"] for s in l["spans"]).strip()
            if t:
                r = pymupdf.Rect(l["bbox"]) * R               # as the sheet is viewed
                words.append((t, r.x0, r.y0, r.x1, r.y1))
    heads = [w for w in words if HEADING.search(w[0])]
    if not heads:
        return []
    out = []
    for h in heads:
        hx0, hy0, hx1, hy1 = h[1:]
        width = max(hx1 - hx0, 120)
        # lines below the heading, in its column, until a gap of more than a few rows
        cand = sorted([w for w in words if w[2] > hy1 - 1 and w[1] > hx0 - 1.2 * width and w[3] < hx1 + 1.6 * width],
                      key=lambda w: (round(w[2]), w[1]))
        rows, last = [], hy1
        # join pieces on the same row (description and quantity are often separate text lines)
        bands = []
        for w in cand:
            if bands and abs(w[2] - bands[-1][0]) < 3:
                bands[-1][1].append(w)
            else:
                bands.append([w[2], [w]])
        for y, ws in bands:
            if y - last > 60:
                break
            ws.sort(key=lambda w: w[1])
            rows.append((" ".join(w[0] for w in ws), ws[0][1], y, ws[-1][3], ws[-1][4]))
            last = y
        out += _rows_from_lines(rows)
    return out


def _from_picture(page, dpi=200):
    """A bill of materials drawn as shapes or scanned: find its heading by OCR, then read each ruled row."""
    import cv2
    import pymupdf
    import pytesseract
    pm = page.get_pixmap(dpi=dpi)
    im = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n)[:, :, :3]
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    data = pytesseract.image_to_data(g, config="--psm 3", output_type=pytesseract.Output.DICT)
    n = len(data["text"])
    lines = {}
    for i in range(n):
        if data["text"][i].strip():
            k = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(k, []).append(i)
    heads = []
    for k, ids in lines.items():
        t = " ".join(data["text"][i] for i in ids)
        if HEADING.search(t) or re.search(r"\bMATERIALS\b", t, re.I):
            x0 = min(data["left"][i] for i in ids)
            y0 = min(data["top"][i] for i in ids)
            x1 = max(data["left"][i] + data["width"][i] for i in ids)
            y1 = max(data["top"][i] + data["height"][i] for i in ids)
            heads.append((x0, y0, x1, y1))
    out = []
    f = 72.0 / dpi
    for x0, y0, x1, y1 in heads[:2]:
        w = x1 - x0
        # the table sits under its heading, usually centred on it; take a generous box and let the ruled lines decide
        cx = (x0 + x1) / 2
        box = pymupdf.Rect((cx - 3.0 * w) * f, y1 * f, (cx + 3.0 * w) * f, (y1 + 30 * (y1 - y0) + 0.25 * pm.h) * f) \
            & page.rect
        hi = page.get_pixmap(dpi=400, clip=box)
        G = cv2.cvtColor(np.frombuffer(hi.samples, np.uint8).reshape(hi.h, hi.w, hi.n)[:, :, :3], cv2.COLOR_RGB2GRAY)
        bw = (G < 140).astype(np.uint8)
        hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, hi.w // 4), 1)))
        ys = np.where(hl.sum(1) > 0.25 * hi.w)[0]
        if len(ys) < 3:
            continue
        rules = [int(ys[0])]
        for y in ys[1:]:
            if y - rules[-1] > 6:
                rules.append(int(y))
        # the table's own width is where its ruled lines run; its columns are vertical rules spanning its rows
        r0, r1 = rules[0], rules[-1]
        row_x = np.where(hl[r0 - 2:r0 + 3].max(0) > 0)[0]
        lo_x, hi_x = (int(row_x.min()), int(row_x.max())) if len(row_x) else (0, hi.w)
        span = bw[r0:r1, :]
        vl = cv2.morphologyEx(span, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, (r1 - r0) // 3))))
        xs = [int(x) for x in np.where(vl.sum(0) > 0.6 * (r1 - r0))[0] if lo_x - 3 <= x <= hi_x + 3]
        rows = []
        empty = 0
        for a, b in zip(rules[:-1], rules[1:]):
            if b - a < 20 or b - a > 200:
                continue
            cell = G[a + 4:b - 3, lo_x + 4:hi_x - 3]
            if cell.size == 0:
                continue
            if (cell < 140).mean() < 0.004:              # an empty row: the table has ended
                empty += 1
                if empty >= 2:
                    break
                continue
            # read cell by cell between the table's vertical rules (description, quantity, ...)
            cuts = [lo_x]
            for x in xs:
                if x - cuts[-1] > 12:
                    cuts.append(int(x))
            if hi_x - cuts[-1] > 12:
                cuts.append(hi_x)
            parts = []
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                c = G[a + 4:b - 3, c0 + 6:c1 - 4]
                if c.size and (c < 140).mean() > 0.003:
                    parts.append(pytesseract.image_to_string(c, config="--psm 7").strip())
            t = "  ".join(x for x in parts if x)
            if t:
                rows.append((t, 0, a, 0, b))
        out += _rows_from_lines(rows)
        if out:
            break
    return out


def read_bom(path, max_pages=3):
    """Bill-of-materials rows stated on the first pages of a set: [dict(desc, qty, unit ('each' / 'ft'))]."""
    import pymupdf
    try:
        doc = pymupdf.open(path)
    except Exception:
        return []
    for pno in range(min(max_pages, len(doc))):
        page = doc[pno]
        rows = _from_text(page)
        if not rows and len(page.get_text().strip()) < 400:
            try:
                rows = _from_picture(page)
            except Exception:
                rows = []
        rows = [dict(r, page=pno) for r in rows if r["qty"] > 0]
        if len(rows) >= 2:
            return rows
    return []


GENERIC = {"HANDHOLE", "HH", "BOX", "VAULT", "NEW", "PROPOSED", "WITH", "AND", "THE"}
SYN = {"HH": "HANDHOLE", "H/H": "HANDHOLE", "PED": "PEDESTAL", "MULTIPORT": "MST", "FLOWER": "FLOWERPOT",
       "TERM": "TERMINAL"}


def _tokens(s):
    out = set()
    for w in re.findall(r"[A-Za-z]{2,}", s.upper().replace("FLOWER POT", "FLOWERPOT")):
        out.add(SYN.get(w, w))
    return out - {"NEW", "PROPOSED", "WITH", "AND", "THE", "EX", "EXISTING"}


def compare(rows, found):
    """Match each counted bill-of-materials row to the kit found under the legend label that names it best.

    rows: from read_bom; found: {legend label: count}, existing kit left out. Returns [dict(desc, stated, found)]
    with found None where no kit the tool reads matches the row (bore pits, say)."""
    each = [r for r in rows if r["unit"] == "each"]
    labels = [l for l in found if not re.search(r"\bEX(IST(ING)?)?\b\.?", l, re.I)]
    scores = []
    for i, r in enumerate(each):
        rt = _tokens(r["desc"])
        for l in labels:
            lt = _tokens(l)
            sc = sum(0.4 if w in GENERIC else 1.0 for w in rt & lt)
            if sc >= 0.8:
                scores.append((sc, i, l))
    scores.sort(key=lambda t: -t[0])
    used_r, used_l, match = set(), set(), {}
    for sc, i, l in scores:
        if i in used_r or l in used_l:
            continue
        used_r.add(i), used_l.add(l)
        match[i] = l
    return [dict(desc=r["desc"], stated=int(r["qty"]), found=(found[match[i]] if i in match else None),
                 label=match.get(i)) for i, r in enumerate(each)]


PATH = re.compile(r"\b(BORE|BORING|TRENCH|PLOW|PLOUGH|DIRECTIONAL|MICRO\s*-?\s*TRENCH|SAW\s*CUT)\b", re.I)


def path_footage(rows):
    """The length of route the set says will be dug or bored: its bore and trench footage rows added up (not duct
    or cable, of which several run in one bore). Returns (feet, [descriptions]) or (None, [])."""
    got = [r for r in rows if r["unit"] == "ft" and PATH.search(r["desc"]) and not re.search(r"\bPIT\b", r["desc"], re.I)]
    if not got:
        return None, []
    return float(sum(r["qty"] for r in got)), [r["desc"] for r in got]
