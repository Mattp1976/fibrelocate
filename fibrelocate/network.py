"""From traced routes, kit and the text on the sheet to a connected, quantified network.

A construction platform needs more than dots and lines: which box connects to which, how
long each span is, and what cable and duct it carries. This module

1. splits every traced route at the kit it passes through, giving spans from kit to kit,
   and rejoins route pieces a label or a gap broke apart;
2. reads the quantities written along spans (feet or metres, fibre counts, duct / conduit)
   and attaches each to the span it labels (nearest, running the same way);
3. carries a cable's fibre count and duct along the run, through boxes where exactly two
   spans of the same kind meet;
4. checks the network (open ends, kit with no connection, written vs measured length) and
   totals a bill of quantities.
All geometry is in the reference map's metric grid.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import substring

from .geom import apply, decompose_similarity

FT = 0.3048
_INCH = r'(?:"|”|\'\'|IN\b|INCH(?:ES)?\b)'
DUCT_US = re.compile(r"(?<![\d.])(\d)\s*[-xX×]\s*(\d(?:\.\d{1,2})?)\s*" + _INCH + r"\s*(HDPE|PVC|SDR\s?\d+|DUCT|CONDUIT|MICRODUCT)?",
                     re.I)
DUCT_GB = re.compile(r"(?<![\d.])(\d)\s*[xX×]\s*(\d{2,3}(?:/\d{2,3})?)\s*MM\s*(DUCT|SUBDUCT|SD|MICRODUCT)?", re.I)
LEN_FT = re.compile(r"(?<![\d.])(\d{1,5}(?:\.\d)?)\s*(?:'|’|′|FT\b|FEET\b)", re.I)
LEN_M = re.compile(r"(?<![\d.])(\d{1,4}(?:\.\d)?)\s*(?:M|MTRS?|METRES?|METERS?)\b", re.I)
FIBRE = re.compile(r"(?<![\d.])(\d{1,4})\s*(?:F|FIBRES?|FIBERS?|FIB|CT|CNT|FO)\b", re.I)
# a cable passes through these boxes without ending (underground through handholes, aerial through poles);
# ambiguous kit only counts when the line runs right through it; a route can still END at any kit (risers etc.)
PASS_THROUGH = {"UG": {"CH": 1.0, "SC": 1.0, "DP": 0.4, "CAB": 0.4},
                "OH": {"POLE": 1.0, "DP": 1.0, "SC": 0.4, "CAB": 0.4}}
FIBRE_COUNTS = {2, 4, 6, 8, 12, 16, 24, 36, 48, 72, 96, 144, 192, 216, 240, 288, 360, 432, 576, 864, 1728, 3456}


def parse_quantity(text: str, region: str = "gb"):
    """'262' 144F 2-1.25" HDPE' -> {length_m, length_text, fibres, duct}; None if the text holds no quantity."""
    t = " " + str(text).strip() + " "
    out = {}
    m = (DUCT_US if region == "us" else DUCT_GB).search(t)
    if m:
        n, size, kind = m.group(1), m.group(2), (m.group(3) or "").upper()
        out["duct"] = (f'{n}-{size}" {kind}' if region == "us" else f"{n}x {size}mm {kind.lower() or 'duct'}").strip()
        t = t[:m.start()] + " " + t[m.end():]
    m = FIBRE.search(t)
    if m and int(m.group(1)) in FIBRE_COUNTS:
        out["fibres"] = int(m.group(1))
        t = t[:m.start()] + " " + t[m.end():]
    m = (LEN_FT if region == "us" else LEN_M).search(t)
    if m:
        v = float(m.group(1))
        if v > 0:
            out["length_m"] = v * FT if region == "us" else v
            out["length_text"] = m.group(0).strip()
    return out or None


def _line(coords):
    c = np.asarray(coords, float)
    keep = np.r_[True, np.hypot(*np.diff(c, axis=0).T) > 1e-6]
    c = c[keep]
    return LineString(c) if len(c) >= 2 else None


def _dir_at(line: LineString, d: float):
    a = line.interpolate(max(0.0, d - 1.0))
    b = line.interpolate(min(line.length, d + 1.0))
    return math.atan2(b.y - a.y, b.x - a.x)


def _angdiff_pi(a, b):
    d = abs((a - b) % math.pi)
    return min(d, math.pi - d)


def build(ir, H, elements, region="gb", world_per_mm=None):
    """elements: assembled kit (world x, y, type, id). Returns (spans, boq, summary)."""
    s, psi, _ = decompose_similarity(H)
    if world_per_mm is None:
        world_per_mm = s / (ir.unit_m * 1000.0) if (ir.unit_m and ir.kind != "dxf") else 1.0
    K = np.array([[e["x"], e["y"]] for e in elements]) if elements else np.zeros((0, 2))
    sym_w = np.array([float(sy.get("size") or 0) * s for sy in ir.symbols]) if ir.symbols else np.zeros(0)
    snap = np.maximum(sym_w * 0.75, 1.6 * world_per_mm) if len(sym_w) == len(K) else np.full(len(K), 1.6 * world_per_mm)
    end_snap = 2.8 * world_per_mm
    gap = 7.0 * world_per_mm
    tree = shapely.STRtree([Point(*k) for k in K]) if len(K) else None

    # 1. split traced routes at kit -------------------------------------------------
    pieces = []                                  # dict(type, line, a, b): a/b = kit index or None
    for r in ir.routes:
        ln = _line(apply(H, r["coords"]))
        if ln is None or ln.length < 0.8 * world_per_mm:
            continue
        hits = []
        pt = PASS_THROUGH.get(r["type"], {})
        if tree is not None:
            for k in tree.query(ln.buffer(float(snap.max()) if len(snap) else 1.0)):
                f = pt.get(elements[k]["type"], 0.0)
                if f and ln.distance(Point(*K[k])) <= snap[k] * f:
                    hits.append((ln.project(Point(*K[k])), int(k)))
        # route ends that stop just short of a box belong to it
        for end_d in (0.0, ln.length):
            p = ln.interpolate(end_d)
            if len(K):
                dk = np.hypot(K[:, 0] - p.x, K[:, 1] - p.y)
                k = int(np.argmin(dk))
                if dk[k] <= end_snap and all(k != h[1] for h in hits):
                    hits.append((end_d, k))
        hits.sort()
        cuts = [(0.0, None)] + hits + [(ln.length, None)]
        for (d0, a), (d1, b) in zip(cuts[:-1], cuts[1:]):
            if a is not None and a == b:
                continue
            if d1 - d0 < 0.6 * world_per_mm:
                continue
            g = substring(ln, d0, d1)
            if g.geom_type != "LineString" or g.length <= 0:
                continue
            c = np.asarray(g.coords)[:, :2].copy()
            if a is not None:
                c[0] = K[a]
            if b is not None:
                c[-1] = K[b]
            pieces.append(dict(type=r["type"], coords=c, a=a, b=b))
    # drop stubs: open pieces shorter than a symbol (overshoot past a box)
    pieces = [p for p in pieces if not ((p["a"] is None or p["b"] is None) and
                                        LineString(p["coords"]).length < 2.5 * world_per_mm and
                                        (p["a"] is not None or p["b"] is not None))]

    # 2. rejoin pieces a label or a gap broke apart ------------------------------------
    changed = True
    while changed:
        changed = False
        opens = [(i, end) for i, p in enumerate(pieces) for end in ("a", "b") if p[end] is None]
        best = None
        for x in range(len(opens)):
            i, ei = opens[x]
            pi_ = pieces[i]["coords"][0 if ei == "a" else -1]
            for y in range(x + 1, len(opens)):
                j, ej = opens[y]
                if i == j or pieces[i]["type"] != pieces[j]["type"]:
                    continue
                pj = pieces[j]["coords"][0 if ej == "a" else -1]
                d = float(np.hypot(*(pi_ - pj)))
                if d < gap and (best is None or d < best[0]):
                    best = (d, i, ei, j, ej)
        if best:
            _, i, ei, j, ej = best
            ci = pieces[i]["coords"] if ei == "b" else pieces[i]["coords"][::-1]
            cj = pieces[j]["coords"] if ej == "a" else pieces[j]["coords"][::-1]
            a = pieces[i]["a"] if ei == "b" else pieces[i]["b"]
            b = pieces[j]["b"] if ej == "a" else pieces[j]["a"]
            merged = dict(type=pieces[i]["type"], coords=np.vstack([ci, cj]), a=a, b=b)
            pieces = [p for k, p in enumerate(pieces) if k not in (i, j)] + [merged]
            changed = True
    # open ends that stop short of a box they are heading for (a dashed line or a label broke the trace)
    reach = 12.0 * world_per_mm
    for p in pieces:
        for end in ("a", "b"):
            if p[end] is not None or not len(K):
                continue
            c = p["coords"] if end == "b" else p["coords"][::-1]
            tip = c[-1]
            back = c[max(0, len(c) - 1 - 8)]
            u = tip - back
            nu = float(np.hypot(*u))
            if nu < 1e-6:
                continue
            u = u / nu
            v = K - tip
            dist = np.hypot(v[:, 0], v[:, 1])
            other = p["a"] if end == "b" else p["b"]
            ok = (dist <= reach) & (dist > 1e-6) & (np.arange(len(K)) != (other if other is not None else -1))
            ahead = (v @ u) / np.maximum(dist, 1e-9)
            ok &= ahead > math.cos(math.radians(25))
            if ok.any():
                k = int(np.argmin(np.where(ok, dist, np.inf)))
                c2 = np.vstack([c, K[k]])
                p["coords"] = c2 if end == "b" else c2[::-1]
                p[end] = k
    # duplicates (the same span traced twice): keep the longer
    byk = {}
    for p in pieces:
        if p["a"] is not None and p["b"] is not None:
            key = (p["type"], min(p["a"], p["b"]), max(p["a"], p["b"]))
            L = LineString(p["coords"]).length
            if key not in byk or L > byk[key][0]:
                byk[key] = (L, p)
    pieces = [p for p in pieces if p["a"] is None or p["b"] is None] + [v[1] for v in byk.values()]

    spans = []
    for n, p in enumerate(pieces):
        g = LineString(p["coords"])
        ea = elements[p["a"]] if p["a"] is not None else None
        eb = elements[p["b"]] if p["b"] is not None else None
        spans.append(dict(sid=n, type=p["type"], coords=np.asarray(p["coords"]).round(2).tolist(),
                          a=p["a"], b=p["b"], from_id=(ea or {}).get("id"), to_id=(eb or {}).get("id"),
                          from_type=(ea or {}).get("type"), to_type=(eb or {}).get("type"),
                          length_m=round(float(g.length), 2), _g=g))

    # 3. quantities written along spans ---------------------------------------------------
    tol = 5.0 * world_per_mm
    for t in ir.map_texts:
        q = parse_quantity(t.text, region)
        if not q:
            continue
        P = apply(H, [[t.cx, t.cy]])[0]
        ang = (t.angle or 0.0) + psi
        best = None
        for sp in spans:
            d = sp["_g"].distance(Point(*P))
            if d > tol:
                continue
            da = _angdiff_pi(ang, _dir_at(sp["_g"], sp["_g"].project(Point(*P))))
            score = d * (1 + 3 * math.sin(da))
            if best is None or score < best[0]:
                best = (score, sp)
        if best is None:
            continue
        sp = best[1]
        sp.setdefault("labels", []).append(t.text)
        if "length_m" in q and "written_m" not in sp:
            sp["written_m"], sp["written"] = round(q["length_m"], 2), q["length_text"]
        for k in ("fibres", "duct"):
            if k in q and k not in sp:
                sp[k], sp[k + "_source"] = q[k], "label"

    # 4. carry cable and duct along the run (through boxes where exactly two same-kind spans meet)
    inc = defaultdict(list)
    for sp in spans:
        for end in ("a", "b"):
            if sp[end] is not None:
                inc[(sp[end], sp["type"])].append(sp)
    for _ in range(60):
        moved = False
        for (k, typ), lst in inc.items():
            if len(lst) != 2:
                continue
            x, y = lst
            for key in ("fibres", "duct"):
                if key in x and key not in y:
                    y[key], y[key + "_source"], moved = x[key], "inferred", True
                elif key in y and key not in x:
                    x[key], x[key + "_source"], moved = y[key], "inferred", True
        if not moved:
            break

    # 5. checks and the bill of quantities ------------------------------------------------
    deg = np.zeros(len(K), int)
    for sp in spans:
        for end in ("a", "b"):
            if sp[end] is not None:
                deg[sp[end]] += 1
    for sp in spans:
        flags = []
        if sp["a"] is None or sp["b"] is None:
            flags.append("open end")
        if "written_m" in sp:
            diff = abs(sp["written_m"] - sp["length_m"])
            sp["length_diff_m"] = round(diff, 2)
            if diff > max(0.12 * sp["written_m"], 4.0):
                flags.append("written length differs from drawn")
        sp["checks"] = flags
        del sp["_g"]
    us = region == "us"
    unit, f_unit = ("ft", 1 / FT) if us else ("m", 1.0)

    def tot(lst, key="length_m"):
        return round(sum(sp.get(key) or 0 for sp in lst) * f_unit, 1)
    by_type = {t: [sp for sp in spans if sp["type"] == t] for t in ("UG", "OH")}
    boq = dict(unit=unit,
               routes={t: dict(spans=len(v), measured=tot(v), written=tot([sp for sp in v if "written_m" in sp], "written_m"),
                               labelled_spans=sum("written_m" in sp for sp in v)) for t, v in by_type.items()},
               cable={}, duct={}, kit={})
    for sp in spans:
        if sp.get("fibres"):
            key = f"{sp['fibres']}F {'aerial' if sp['type'] == 'OH' else 'underground'}"
            boq["cable"][key] = round(boq["cable"].get(key, 0) + sp["length_m"] * f_unit, 1)
        if sp.get("duct"):
            boq["duct"][sp["duct"]] = round(boq["duct"].get(sp["duct"], 0) + sp["length_m"] * f_unit, 1)
    for e in elements:
        boq["kit"][e["type"]] = boq["kit"].get(e["type"], 0) + 1
    # connected pieces of network (kit joined by spans)
    parent = list(range(len(K)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for sp in spans:
        if sp["a"] is not None and sp["b"] is not None:
            parent[find(sp["a"])] = find(sp["b"])
    linked = [i for i in range(len(K)) if deg[i] > 0]
    summary = dict(spans=len(spans), closed_spans=sum(sp["a"] is not None and sp["b"] is not None for sp in spans),
                   open_ends=sum((sp["a"] is None) + (sp["b"] is None) for sp in spans),
                   unconnected_kit=int((deg == 0).sum()), pieces=len({find(i) for i in linked}),
                   labelled_spans=sum("written_m" in sp for sp in spans),
                   length_mismatches=sum("written length differs from drawn" in sp["checks"] for sp in spans),
                   with_fibre_count=sum(bool(sp.get("fibres")) for sp in spans))
    return spans, boq, summary
