"""Schematics: topology, not geography. Nodes are placed by inference from their labels.

'Jct A / B'     -> the junction of streets A and B
'o/s 23 Street' -> along Street, ~9 m of frontage per same-side house number from one
                   end; which end is chosen so connected nodes sit close together.
Output is flagged as inferred (low confidence). With an address gazetteer (e.g.
AddressBase), 'o/s 23' resolves to the property itself.
"""
from __future__ import annotations

import math
import re

import numpy as np
import shapely
from shapely.geometry import Point, box
from shapely.ops import nearest_points
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

from . import locate
from .refmap import has_name

OS_RE = re.compile(r"o\s*/\s*s\.?\s*(\d+)\s*[a-z]?\s+(.+)", re.I)
JCT_RE = re.compile(r"j(?:n|un)?ct(?:ion)?\.?\s+(?:of\s+)?(.+?)\s*/\s*(.+)", re.I)
ID_RE = re.compile(r"^[A-Z]{1,4}[- ]?\d{2,5}$")
FRONTAGE_M = 9.0


def _node_texts(ir, sym, unit_mm):
    out = []
    for t in ir.map_texts:
        dx = (t.cx - (t.length / 2 if t.angle == 0 else 0)) - sym["x"]
        dy = t.cy - sym["y"]
        if -2 / unit_mm <= dx <= 12 / unit_mm and abs(dy) <= 4.5 / unit_mm:
            out.append(t)
    return out


def place(R, ir, log, hints=None):
    unit_mm = ir.unit_m * 1000.0                 # mm of paper per W unit
    nodes = []
    for s in ir.symbols:
        near = _node_texts(ir, s, unit_mm)
        node = dict(type=s["type"], x=s["x"], y=s["y"], id=None, loc=None, score=s["score"])
        for t in sorted(near, key=lambda t: -t.cy):
            txt = t.text.strip()
            if ID_RE.match(txt) and node["id"] is None:
                node["id"] = txt
            elif (OS_RE.search(txt) or JCT_RE.search(txt)) and node["loc"] is None:
                node["loc"] = txt
        nodes.append(node)
    obs = []
    seen = set()
    for n in nodes:
        if not n["loc"]:
            continue
        m = JCT_RE.search(n["loc"])
        names = [m.group(1), m.group(2)] if m else [OS_RE.search(n["loc"]).group(2)]
        n["streets"] = []
        for nm in names:
            mt = R.match_street(nm, limit=3, cutoff=84)
            if mt:
                n["streets"].append(mt[0][0])
                if mt[0][0] not in seen:
                    seen.add(mt[0][0])
                    obs.append(dict(text=None, matches=mt, dup=False))
        if not m:
            n["num"] = int(OS_RE.search(n["loc"]).group(1))
    places = locate.place_observations(R, ir.title_lines, hints)
    cands = locate.coarse_candidates(R, obs, places)
    log.append(f"schematic: {len(nodes)} nodes, {len(obs)} distinct streets matched, places={sorted(set(p['name'] for p in places))}")
    if not cands:
        return dict(status="failed", reason="no streets matched", nodes=nodes, log=log)
    cx, cy = cands[0][:2]
    # choose one instance per street near the area, then re-centre and re-choose
    centre = np.array([cx, cy])
    chosen = {}
    for it in range(2):
        for nm in seen:
            iids = R.name_to_iids.get(nm, [])
            if not iids:
                continue
            b = R.S_b[iids]
            dx = np.maximum(0, np.maximum(b[:, 0] - centre[0], centre[0] - b[:, 2]))
            dy = np.maximum(0, np.maximum(b[:, 1] - centre[1], centre[1] - b[:, 3]))
            j = int(np.argmin(np.hypot(dx, dy)))
            if np.hypot(dx[j], dy[j]) < 2500:
                chosen[nm] = iids[j]
        if chosen:
            cs = np.array([[R.streets.at[i, "cx"], R.streets.at[i, "cy"]] for i in chosen.values()])
            centre = np.median(cs, 0)
    clip = box(centre[0] - 1500, centre[1] - 1500, centre[0] + 1500, centre[1] + 1500)
    area = R.roads_in(clip.bounds, margin=300)

    def line_of(nm):
        b = R.S_b[chosen[nm]]
        sel = area[has_name(area, [nm])]
        sel = sel[shapely.intersects(sel.geometry.values, box(b[0] - 5, b[1] - 5, b[2] + 5, b[3] + 5))]
        if len(sel) == 0:
            return None
        g = shapely.line_merge(shapely.union_all(sel.geometry.values))
        if g.geom_type == "MultiLineString":
            g = max(g.geoms, key=lambda q: q.length)
        return g if g.geom_type == "LineString" and g.length > 0 else None
    lines = {nm: line_of(nm) for nm in chosen}
    pos = [None] * len(nodes)
    for i, n in enumerate(nodes):
        st = [s for s in n.get("streets", []) if lines.get(s) is not None]
        if len(st) >= 2:
            a, b = lines[st[0]], lines[st[1]]
            pa, pb = nearest_points(a, b)
            pos[i] = np.array([(pa.x + pb.x) / 2, (pa.y + pb.y) / 2])
    # o/s nodes: choose direction per street to keep connected nodes together
    S = np.array([[n["x"], n["y"]] for n in nodes])
    mst = minimum_spanning_tree(cdist(S, S)).tocoo() if len(S) > 1 else None
    edges = list(zip(mst.row, mst.col)) if mst is not None else []
    streets_os = {}
    for i, n in enumerate(nodes):
        st = [s for s in n.get("streets", []) if lines.get(s) is not None]
        if pos[i] is None and len(st) == 1 and "num" in n:
            streets_os.setdefault(st[0], []).append(i)
    orient = {nm: 0 for nm in streets_os}

    def place_street(nm, o):
        ln = lines[nm]
        for i in streets_os[nm]:
            d = min(ln.length, (nodes[i]["num"] // 2) * FRONTAGE_M + 3)
            d = d if o == 0 else ln.length - d
            p = ln.interpolate(d)
            pos[i] = np.array([p.x, p.y])

    if R.region == "us":
        # UK frontage interpolation (house number x ~9 m) does not hold for US address ranges; US schematics
        # are placed at junctions only until TIGER address ranges are wired in
        streets_os, orient = {}, {}
    for nm in streets_os:
        place_street(nm, 0)

    def cost():
        c = 0.0
        for a, b in edges:
            if pos[a] is not None and pos[b] is not None:
                c += min(np.hypot(*(pos[a] - pos[b])), 400)
        return c
    for _ in range(3):
        for nm in streets_os:
            c0 = cost()
            place_street(nm, 1 - orient[nm])
            if cost() < c0:
                orient[nm] = 1 - orient[nm]
            else:
                place_street(nm, orient[nm])
    elems = []
    for n, p in zip(nodes, pos):
        if p is None:
            continue
        elems.append(dict(type=n["type"], id=n["id"], x=float(p[0]), y=float(p[1]), confidence=0.15, band="Low",
                          inferred=True, loc_text=n["loc"]))
    log.append(f"placed {len(elems)} of {len(nodes)} nodes by label inference (junctions + house-number interpolation)")
    return dict(status="located" if elems else "failed", elements=elems, area=tuple(centre), log=log,
                model="inferred", labels_matched=len(obs))
