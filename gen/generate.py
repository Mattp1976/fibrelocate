"""Test-set generator: realistic FTTP design drawings over real OS geography, with ground truth.

Deliberately separate from the pipeline. The pipeline only ever receives the drawing
file; everything here (true coordinates, transforms, styles) is used for scoring.

Realism knobs: four fictional operators with different drawing standards (symbols,
colours, legend wording, ID formats); the drawn base map is warped and edited
relative to the reference (so it never matches the reference exactly); scans get
rotation, perspective, noise, blur and JPEG damage; CAD files use local site grids.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import shapely
from shapely.geometry import Point, LineString, Polygon, MultiLineString, box
import networkx as nx
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm as MM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibrelocate.refmap import RefMap, HALF_WIDTH, norm_name  # noqa: E402
from fibrelocate.regions import norm_place_us, place_queries_us  # noqa: E402

A3W, A3H = 420.0, 297.0
FRAME = (10.0, 10.0, 308.0, 287.0)          # map frame on the sheet, mm
PANEL = (314.0, 10.0, 410.0, 287.0)         # legend + title panel, mm
NET_FUNCS = ["Local Road", "Minor Road", "B Road", "A Road", "Local Access Road", "Restricted Local Access Road"]

STYLES = {
    "northfield": dict(
        operator="Northfield Fibre Ltd", base_ink=(0.12, 0.12, 0.12), bld_fill=(0.88, 0.88, 0.86), bld_line=(0.55, 0.55, 0.55),
        sym=dict(CAB=("rect_filled", (0.80, 0.05, 0.05)), CH=("square_open", (0.80, 0.05, 0.05)),
                 POLE=("circle_open", (0.05, 0.30, 0.80)), SC=("triangle_filled", (0.62, 0.0, 0.62)),
                 DP=("circle_filled", (0.0, 0.55, 0.15))),
        routes=dict(UG=((0.85, 0.05, 0.05), "solid"), OH=((0.05, 0.30, 0.85), "dash")),
        labels=dict(CAB="Street cabinet (PCP)", CH="Joint box (JB)", POLE="Pole", SC="Splice closure",
                    DP="Distribution point (DP)", UG="Proposed duct", OH="Overhead cable"),
        ids=dict(CAB="CAB{:02d}", CH="JB{:04d}", POLE="P{:03d}", SC="SC{:02d}", DP="DP{:03d}"),
        blocks=dict(CAB="CAB_PCP", CH="JB_CHAMBER", POLE="POLE_WOOD", SC="SPLICE_CLOSURE", DP="DP_POLETOP")),
    "altus": dict(
        operator="Altus Full Fibre", base_ink=(0.35, 0.35, 0.35), bld_fill=(0.92, 0.90, 0.86), bld_line=(0.60, 0.58, 0.55),
        sym=dict(CAB=("rect_diag", (0.10, 0.20, 0.70)), CH=("square_cross", (0.80, 0.0, 0.55)),
                 POLE=("circle_filled", (0.45, 0.25, 0.05)), SC=("diamond_filled", (0.95, 0.45, 0.0)),
                 DP=("circle_dot", (0.0, 0.50, 0.40))),
        routes=dict(UG=((0.80, 0.0, 0.55), "solid"), OH=((0.45, 0.25, 0.05), "dash")),
        labels=dict(CAB="Fibre distribution hub (FDH)", CH="Footway box (FW)", POLE="Telegraph pole",
                    SC="Aggregation node (AgN)", DP="Customer access point (CBT)", UG="Underground duct route",
                    OH="Aerial cable route"),
        ids=dict(CAB="FDH-{:02d}", CH="FW-{:04d}", POLE="TP-{:03d}", SC="AGN-{:02d}", DP="CBT-{:03d}"),
        blocks=dict(CAB="FDH_600", CH="FW2_BOX", POLE="TP_STD", SC="AGN_ENCL", DP="CBT_UNIT")),
    "brightwire": dict(
        operator="Brightwire Networks", base_ink=(0.0, 0.0, 0.0), bld_fill=(0.90, 0.90, 0.90), bld_line=(0.50, 0.50, 0.50),
        sym=dict(CAB=("rect_filled", (0.0, 0.45, 0.20)), CH=("square_open", (0.0, 0.50, 0.25)),
                 POLE=("circle_open", (0.0, 0.50, 0.25)), SC=("triangle_open", (0.0, 0.50, 0.25)),
                 DP=("circle_filled", (0.0, 0.50, 0.25))),
        routes=dict(UG=((0.0, 0.55, 0.25), "solid"), OH=((0.0, 0.55, 0.25), "dash")),
        labels=dict(CAB="Cabinet", CH="Chamber", POLE="Pole", SC="Joint closure", DP="DP",
                    UG="UG cable in duct", OH="OH cable"),
        ids=dict(CAB="C{:02d}", CH="CH{:03d}", POLE="PL{:03d}", SC="J{:02d}", DP="D{:03d}"),
        blocks=dict(CAB="CABINET", CH="CHAMBER", POLE="POLE", SC="JOINT", DP="DP")),
    "fibrewave": dict(
        operator="Fibrewave Communications", base_ink=(0.20, 0.20, 0.25), bld_fill=(0.86, 0.88, 0.90), bld_line=(0.55, 0.57, 0.60),
        sym=dict(CAB=("rect_filled", (0.45, 0.10, 0.60)), CH=("square_open", (0.95, 0.45, 0.0)),
                 POLE=("circle_open", (0.0, 0.45, 0.75)), SC=("triangle_filled", (0.85, 0.0, 0.10)),
                 DP=("diamond_open", (0.0, 0.55, 0.55))),
        routes=dict(UG=((0.95, 0.45, 0.0), "solid"), OH=((0.0, 0.45, 0.75), "dash")),
        labels=dict(CAB="Primary connection point", CH="Underground chamber", POLE="Wooden pole",
                    SC="Splice joint", DP="Distribution point", UG="Duct (proposed)", OH="Overhead route"),
        ids=dict(CAB="PCP{:02d}", CH="UC{:04d}", POLE="WP{:03d}", SC="SJ{:02d}", DP="DPT{:03d}"),
        blocks=dict(CAB="PCP_CAB", CH="UC_JB", POLE="WP_POLE", SC="SJ_SPLICE", DP="DPT_DIST")),
}
# US operators (fictional): US kit names, ID formats and drafting habits
STYLES.update({
    "keystone": dict(
        us=True, operator="Keystone Fiber Partners LLC", base_ink=(0.15, 0.15, 0.15), bld_fill=(0.9, 0.9, 0.9), bld_line=(0.6, 0.6, 0.6),
        sym=dict(CAB=("rect_filled", (0.75, 0.10, 0.10)), CH=("square_open", (0.10, 0.45, 0.15)),
                 POLE=("circle_open", (0.15, 0.15, 0.15)), SC=("triangle_filled", (0.85, 0.40, 0.0)),
                 DP=("circle_filled", (0.0, 0.35, 0.80))),
        routes=dict(UG=((0.10, 0.50, 0.15), "solid"), OH=((0.80, 0.10, 0.10), "dash")),
        labels=dict(CAB="Fiber distribution hub (FDH)", CH="Handhole (HH)", POLE="Utility pole", SC="Splice case",
                    DP="MST terminal", UG="Underground conduit (bore)", OH="Aerial fiber on strand"),
        ids=dict(CAB="FDH-{:02d}", CH="HH-{:04d}", POLE="P-{:03d}", SC="SC-{:02d}", DP="MST-{:03d}"),
        blocks=dict(CAB="FDH", CH="HANDHOLE_17X30", POLE="POLE_EX", SC="SPLICE_CASE", DP="MST_8PORT")),
    "libertyfiber": dict(
        us=True, operator="Liberty Fiber Networks", base_ink=(0.30, 0.30, 0.33), bld_fill=(0.9, 0.9, 0.9), bld_line=(0.6, 0.6, 0.6),
        sym=dict(CAB=("rect_diag", (0.35, 0.10, 0.55)), CH=("square_cross", (0.0, 0.45, 0.60)),
                 POLE=("circle_filled", (0.40, 0.25, 0.10)), SC=("diamond_filled", (0.80, 0.0, 0.30)),
                 DP=("circle_dot", (0.85, 0.45, 0.0))),
        routes=dict(UG=((0.0, 0.45, 0.60), "solid"), OH=((0.40, 0.25, 0.10), "dash")),
        labels=dict(CAB="Fiber hub cabinet", CH="Vault", POLE="Pole (existing)", SC="Splice closure (FOSC)",
                    DP="Pedestal", UG="Directional bore (HDD)", OH="Aerial strand"),
        ids=dict(CAB="HUB{:02d}", CH="V{:04d}", POLE="PL{:04d}", SC="FOSC{:02d}", DP="PED{:03d}"),
        blocks=dict(CAB="HUB_CAB", CH="VAULT_24X36", POLE="POLE", SC="FOSC", DP="PEDESTAL")),
    "gardenstate": dict(
        us=True, operator="Garden State Broadband Co.", base_ink=(0.0, 0.0, 0.0), bld_fill=(0.9, 0.9, 0.9), bld_line=(0.6, 0.6, 0.6),
        sym=dict(CAB=("rect_filled", (0.0, 0.30, 0.65)), CH=("square_open", (0.60, 0.10, 0.60)),
                 POLE=("circle_open", (0.0, 0.30, 0.65)), SC=("triangle_open", (0.60, 0.10, 0.60)),
                 DP=("diamond_open", (0.0, 0.50, 0.45))),
        routes=dict(UG=((0.60, 0.10, 0.60), "solid"), OH=((0.0, 0.30, 0.65), "dash")),
        labels=dict(CAB="FDH cabinet", CH="HH / pull box", POLE="Pole", SC="Splice", DP="Multiport terminal",
                    UG="UG fiber in conduit", OH="Aerial fiber"),
        ids=dict(CAB="FDH{:02d}", CH="HH{:03d}", POLE="P{:04d}", SC="S{:02d}", DP="T{:03d}"),
        blocks=dict(CAB="FDH_CAB", CH="HH_PULLBOX", POLE="UTIL_POLE", SC="SPLICE", DP="TERMINAL")),
})
SYM_MM = dict(CAB=(4.0, 2.4), CH=(2.6, 2.6), POLE=(2.3, 2.3), SC=(2.9, 2.9), DP=(2.0, 2.0))
US_NET_FUNCS = ["Local Road", "Secondary Road"]


def cable_spec(route, us):
    """What the designer writes on a cable run: fibre count by depth in the tree, duct for underground."""
    dep = route.get("depth", 3)
    fibres = 144 if dep == 0 else (48 if dep <= 2 else (24 if dep <= 4 else 12))
    duct = None
    if route["type"] == "UG":
        n = 2 if dep == 0 else 1
        duct = f'{n}-1.25" HDPE' if us else f"{n}x 50mm duct"
    return fibres, duct


def compute_spans(routes, us, rng):
    """Spans between consecutive drawn kit along each cable run, with the quantities a designer writes."""
    from shapely.ops import substring
    spans = []
    for ri, r in enumerate(routes):
        line = LineString(r["coords"])
        if line.length < 1:
            continue
        kept = [e for e in r.get("elems", []) if "id" in e]
        pos = []
        for e in kept:
            d = line.project(Point(*e["xy"]))
            if not pos or e is not pos[-1][1]:
                pos.append((d, e))
        pos.sort(key=lambda t: t[0])
        fibres, duct = cable_spec(r, us)
        rs = []
        for (d0, a), (d1, b) in zip(pos[:-1], pos[1:]):
            if d1 - d0 < 3.0 or a is b:
                continue
            g = substring(line, d0, d1)
            L = float(g.length)
            written = f"{int(round(L / 0.3048))}'" if us else f"{int(round(L))}m"
            rs.append(dict(route=ri, type=r["type"], from_id=a["id"], to_id=b["id"], from_type=a["type"], to_type=b["type"],
                           length_m=round(L, 2), written=written, fibres=fibres, duct=duct, coords=np.asarray(g.coords)[:, :2],
                           labelled=bool(rng.random() > 0.1), callout=False))
        if rs:
            longest = max(rs, key=lambda q: q["length_m"])
            longest["callout"] = True
            longest["labelled"] = True
        spans += rs
    return spans


def span_label(sp, us):
    if not sp["labelled"]:
        return None
    t = sp["written"]
    if sp["callout"]:
        t += f" {sp['fibres']}F" + (f" {sp['duct']}" if sp["duct"] else "")
    return t


def draw_span_labels(c, case, xf, boxes, size_pt=5.0):
    """Quantity labels along spans, rotated with the span, on whichever side is free."""
    us = case.get("us")
    fb = box(*FRAME).buffer(-3)
    size_mm = size_pt * 0.3528
    out = []
    for sp in case["_spans"]:
        t = span_label(sp, us)
        if not t:
            continue
        P = xf(sp["coords"])
        ls = LineString(P)
        if ls.length < 4:
            continue
        tl = 0.5 * size_mm * len(t)
        done = False
        for f in (0.5, 0.35, 0.65, 0.25, 0.75):
            p = ls.interpolate(f, normalized=True)
            q1 = ls.interpolate(max(0, f * ls.length - 1.5))
            q2 = ls.interpolate(min(ls.length, f * ls.length + 1.5))
            ang = upright(math.degrees(math.atan2(q2.y - q1.y, q2.x - q1.x)))
            a = math.radians(ang)
            u = np.array([math.cos(a), math.sin(a)])
            v = np.array([-u[1], u[0]])
            for side in (1, -1):
                c0 = np.array([p.x, p.y]) + v * side * (size_mm * 0.9 + 0.6)
                corners = [c0 + u * tl / 2 * sx + v * size_mm * 0.6 * sy for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
                bx = Polygon(corners)
                if not fb.contains(bx) or any(bx.intersects(b) for b in boxes):
                    continue
                boxes.append(bx)
                text_rot(c, c0[0], c0[1], t, size_pt, ang, rgb=(0.12, 0.12, 0.12))
                out.append(dict(span=sp, text=t, sheet=c0.tolist()))
                done = True
                break
            if done:
                break
        sp["drawn"] = done
    return out


def us_clutter(c, case, R, xf, rng, roads, boxes):
    """What real US construction prints carry besides the network: parcel (lot) lines off the right-of-way,
    house numbers, a general-notes box over the map and a match line to the next sheet. None of it is in the
    reference map, so it tests that the fit and the readers ignore it."""
    wscale = case["width_scale"]
    poly = case["_poly"]
    cl = [g for g, f in zip(roads.geometry.values, roads["function"].values) if f in ("Local Road", "Secondary Road")]
    allc = shapely.union_all(list(roads.geometry.values)) if len(roads) else None
    c.setStrokeColorRGB(0.62, 0.62, 0.62)
    c.setLineWidth(0.12 * MM)
    nums = []
    for g, f in zip(roads.geometry.values, roads["function"].values):
        if f not in ("Local Road", "Secondary Road") or g.length < 40:
            continue
        row = R.half_width.get(f, 4.5) * wscale + 3.5
        base_no = int(rng.integers(1, 9)) * 100
        k = 0
        for d in np.arange(rng.uniform(5, 15), g.length - 5, rng.uniform(16, 24)):
            p = g.interpolate(d)
            q = g.interpolate(min(g.length, d + 1))
            v = np.array([q.x - p.x, q.y - p.y])
            if np.hypot(*v) < 1e-6:
                continue
            v /= np.hypot(*v)
            nrm = np.array([-v[1], v[0]])
            for sgn in (1, -1):
                a = np.array([p.x, p.y]) + sgn * nrm * row
                b = a + sgn * nrm * rng.uniform(28, 40)
                seg = LineString([a, b])
                if allc is not None and seg.distance(allc) < row * 0.8:
                    continue
                if not poly.buffer(-5).contains(Point(*a)):
                    continue
                _polyline(c, xf(np.array([a, b])))
                if rng.random() < 0.5:
                    mid = a + sgn * nrm * 9 + v * 8
                    nums.append((xf(mid)[0], str(base_no + 2 * k + (1 if sgn > 0 else 0))))
            k += 1
    for (x, y), t in nums:
        bx = box(x - 2.2, y - 1.0, x + 2.2, y + 1.0)
        if any(bx.intersects(b) for b in boxes):
            continue
        boxes.append(bx)
        text_rot(c, x, y, t, 4.2, 0, rgb=(0.45, 0.45, 0.45))
    # match line to the next sheet, near one frame edge
    fx0, fy0, fx1, fy1 = FRAME
    if rng.random() < 0.8:
        xm = fx1 - rng.uniform(14, 30)
        c.setStrokeColorRGB(0.1, 0.1, 0.1)
        c.setLineWidth(0.6 * MM)
        c.setDash([6 * MM, 1.5 * MM, 1 * MM, 1.5 * MM])
        c.line(xm * MM, (fy0 + 3) * MM, xm * MM, (fy1 - 3) * MM)
        c.setDash()
        ym = (fy0 + fy1) / 2 + rng.uniform(-60, 60)
        text_rot(c, xm - 2.5, ym, f"MATCH LINE - SEE SHEET {int(rng.integers(2, 14))}", 6.5, 90, rgb=(0.1, 0.1, 0.1))
    # general notes box over the map
    w, h = 92, 30
    corner = rng.integers(0, 2)
    x0 = fx0 + 3 if corner == 0 else fx1 - 3 - w - 32
    y0 = fy0 + 3
    c.setFillColorRGB(1, 1, 1)
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.3 * MM)
    c.rect(x0 * MM, y0 * MM, w * MM, h * MM, fill=1, stroke=1)
    notes = ["GENERAL NOTES:", '1. ALL UG FIBER IN 1-1.25" HDPE UNLESS NOTED OTHERWISE.',
             "2. CONTRACTOR TO CALL 811 BEFORE ANY EXCAVATION.", "3. VERIFY POLE ATTACHMENT HEIGHTS IN FIELD.",
             '4. MINIMUM COVER 36" IN RIGHT OF WAY.', "5. RESTORE ALL DISTURBED AREAS TO ORIGINAL CONDITION."]
    c.setFillColorRGB(0, 0, 0)
    for i, t in enumerate(notes):
        c.setFont("Helvetica-Bold" if i == 0 else "Helvetica", 5.2)
        c.drawString((x0 + 2) * MM, (y0 + h - 4.5 - i * 4.4) * MM, t)
    boxes.append(box(x0, y0, x0 + w, y0 + h))


def place_key(R, town):
    return norm_place_us(place_queries_us(town)[-1].title()) if R.region == "us" else norm_name(town)


def us_label(name, rng):
    """How a US drafter writes a TIGER name: upper case, routes in local shorthand."""
    if not isinstance(name, str):
        return name
    import re as _re
    u = name.upper()
    m = _re.match(r"^STATE RTE (\d+[A-Z]?)(.*)$", u)
    if m:
        return rng.choice([f"RT {m.group(1)}", f"ROUTE {m.group(1)}", f"NJ-{m.group(1)}", f"STATE RTE {m.group(1)}"]) + m.group(2)
    m = _re.match(r"^US HWY (\d+[A-Z]?)(.*)$", u)
    if m:
        return rng.choice([f"US {m.group(1)}", f"ROUTE {m.group(1)}", f"US RT {m.group(1)}", f"US HWY {m.group(1)}"]) + m.group(2)
    m = _re.match(r"^CO(?:UNTY)? (?:RD|HWY|ROUTE)? ?(\d+[A-Z]?)(.*)$", u)
    if m:
        return rng.choice([f"CR {m.group(1)}", f"COUNTY RD {m.group(1)}", f"CO RD {m.group(1)}"]) + m.group(2)
    return u


def site_roads(R, poly):
    """US roads around a site, split at every intersection, as a graph-ready frame (TIGER features run
    through junctions; Open Roads links stop at them)."""
    import geopandas as gpd
    from shapely.strtree import STRtree
    src = R.roads_in(poly.buffer(80).bounds)
    src = src[shapely.intersects(src.geometry.values, poly.buffer(80))].reset_index(drop=True)
    noded = shapely.node(shapely.MultiLineString(list(src.geometry.values)))
    segs = [g for g in noded.geoms if g.length > 0.5]
    tree = STRtree(src.geometry.values)
    mids = shapely.line_interpolate_point(segs, 0.5, normalized=True)
    idx = tree.query_nearest(mids, all_matches=False)[1]
    def nid(xy):
        return int(round(xy[0] * 2)) * 10_000_000_000 + int(round(xy[1] * 2))
    rows = []
    for g, j in zip(segs, idx):
        c = np.asarray(g.coords)
        rows.append(dict(name1=src.at[j, "name1"], name=src.at[j, "name"], function=src.at[j, "function"],
                         startNode=nid(c[0]), endNode=nid(c[-1]), geometry=g))
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=R.crs)


# ==========================================================================
# geometry helpers
# ==========================================================================
def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class SheetXf:
    """world (BNG m) -> drawing world (warped) -> sheet mm: X = Cs + k R(phi) (w - Cw)."""

    def __init__(self, cw, cs, scale, phi, warp):
        self.cw, self.cs, self.k, self.phi, self.warp = np.array(cw), np.array(cs), 1000.0 / scale, phi, warp
        self.R = rot(phi)

    def __call__(self, pts, warped=True):
        p = np.atleast_2d(np.asarray(pts, float))
        if warped:
            p = self.warp(p)
        return self.cs + self.k * (p - self.cw) @ self.R.T

    def matrix_sheet_to_world(self):
        """3x3 homogeneous (ideal, unwarped) sheet mm -> world."""
        Ri = rot(-self.phi) / self.k
        t = self.cw - Ri @ self.cs
        return np.array([[Ri[0, 0], Ri[0, 1], t[0]], [Ri[1, 0], Ri[1, 1], t[1]], [0, 0, 1.0]])


def make_warp(rng, amp=1.6):
    """Smooth, low-frequency displacement field (drafting / base-map mismatch)."""
    ks = []
    for _ in range(3):
        L = rng.uniform(250, 700)
        th = rng.uniform(0, 2 * math.pi)
        ks.append((np.array([math.cos(th), math.sin(th)]) * 2 * math.pi / L, rng.uniform(0, 2 * math.pi),
                   rng.normal(0, amp / 2, 2)))

    def warp(p):
        p = np.atleast_2d(p).astype(float)
        out = p.copy()
        for kv, ph, a in ks:
            s = np.sin(p @ kv + ph)
            out += s[:, None] * a[None, :]
        return out
    return warp


def frame_poly_world(cx, cy, w_m, h_m, phi):
    # sheet rotated by phi relative to world: world vectors = R(-phi) sheet vectors
    Ri = rot(-phi)
    hw, hh = w_m / 2, h_m / 2
    corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]) @ Ri.T + [cx, cy]
    return Polygon(corners)


def offset_point(line: LineString, d, off):
    d = min(max(d, 0.01), line.length - 0.01)
    p = line.interpolate(d)
    q = line.interpolate(min(d + 1.0, line.length))
    r = line.interpolate(max(d - 1.0, 0))
    v = np.array([q.x - r.x, q.y - r.y])
    v /= (np.linalg.norm(v) + 1e-9)
    n = np.array([-v[1], v[0]])
    return np.array([p.x, p.y]) + n * off, v


def offset_path(line: LineString, d0, d1, off, step=3.0):
    ds = np.arange(d0, d1, step).tolist() + [d1]
    return np.array([offset_point(line, d, off)[0] for d in ds])


# ==========================================================================
# site + network
# ==========================================================================
def pick_site(R: RefMap, town: str, rng, w_m, h_m, phi, min_len, max_len, min_names=5):
    pp = R.place_points(place_key(R, town))
    c = np.array([pp.geometry.iloc[0].x, pp.geometry.iloc[0].y])
    us = R.region == "us"
    for _ in range(400):
        cx, cy = c + rng.normal(0, 700, 2)
        poly = frame_poly_world(cx, cy, w_m, h_m, phi)
        roads = R.roads_in(poly.bounds)
        roads = roads[roads.intersects(poly)]
        loc = roads[roads["function"].isin(["Local Road", "Secondary Road"] if us else ["Local Road", "Minor Road"])]
        L = shapely.intersection(loc.geometry.values, poly)
        tot = float(np.sum(shapely.length(L)))
        names = set(roads["name1"].dropna())
        if min_len <= tot <= max_len and len(names) >= min_names and (us or len(R.buildings_in(poly.bounds)) > 8):
            return cx, cy, poly
    raise RuntimeError(f"no site found for {town}")


def build_network(R, poly, rng, style_name, kind="lld"):
    inner = poly.buffer(-max(poly.length / 4 * 0.06, 12))
    us = R.region == "us"
    roads = site_roads(R, poly) if us else R.roads_in(poly.bounds)
    roads = roads[roads["function"].isin(US_NET_FUNCS if us else NET_FUNCS)]
    roads = roads[shapely.intersects(roads.geometry.values, inner)]
    G = nx.Graph()
    for idx, row in roads.iterrows():
        g = row.geometry
        G.add_edge(row.startNode, row.endNode, idx=idx, length=g.length, geom=g,
                   name=row.name1 if isinstance(row.name1, str) else None, func=row.function)
        G.nodes[row.startNode]["xy"] = np.array(g.coords[0][:2])
        G.nodes[row.endNode]["xy"] = np.array(g.coords[-1][:2])
    if G.number_of_nodes() == 0:
        raise RuntimeError("empty graph")
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    ctr = np.array([poly.centroid.x, poly.centroid.y])
    cand = [n for n in G.nodes if G.degree[n] >= 3]
    cand.sort(key=lambda n: np.linalg.norm(G.nodes[n]["xy"] - ctr))
    root = cand[min(len(cand) - 1, int(rng.integers(0, 3)))]
    dist, paths = nx.single_source_dijkstra(G, root, weight="length")
    T = nx.DiGraph()
    for n, p in paths.items():
        for a, b in zip(p[:-1], p[1:]):
            T.add_edge(a, b)
    # prune ~15% of leaf edges so not every street is built
    leaves = [n for n in T.nodes if T.out_degree[n] == 0]
    for n in leaves:
        if rng.random() < 0.15 and T.in_degree[n] == 1:
            T.remove_node(n)

    names = sorted({G.edges[e].get("name") or f"_e{i}" for i, e in enumerate(G.edges)})
    p_oh = (0.45 if kind == "lld" else 0.35) if us else (0.28 if kind == "lld" else 0.2)   # US builds are often aerial
    method = {nm: ("OH" if rng.random() < p_oh else "UG") for nm in names}
    side = {nm: (1 if rng.random() < 0.5 else -1) for nm in names}
    ch_spacing = ((85, 130) if kind == "lld" else (150, 220)) if us else ((55, 85) if kind == "lld" else (120, 180))
    off_ug, off_oh, pole_gap = ((7.0, 6.2, (44, 56)) if us else (4.5, 3.8, (34, 44)))

    elems, routes = [], []
    node_elem = {}

    def add_elem(t, xy, ang=0.0, meta=None):
        for e in elems:
            if np.hypot(*(e["xy"] - xy)) < 7.0:
                return e
        e = dict(type=t, xy=np.asarray(xy, float), ang=ang, meta=meta or {})
        elems.append(e)
        return e

    def edge_line(a, b):
        d = G.edges[a, b]
        g = d["geom"]
        c = np.asarray(g.coords)[:, :2]
        if np.linalg.norm(c[0] - G.nodes[a]["xy"]) > np.linalg.norm(c[-1] - G.nodes[a]["xy"]):
            c = c[::-1]
        return LineString(c), d

    # cabinet at root, along first child edge
    kids = list(T.successors(root))
    ln0, d0 = edge_line(root, kids[0])
    nm0 = d0.get("name") or "_"
    s0 = side.get(nm0, 1)
    cab_xy, v0 = offset_point(ln0, min(12.0, ln0.length / 3), 6.0 * s0)
    cab = add_elem("CAB", cab_xy, ang=math.atan2(v0[1], v0[0]), meta=dict(street=d0.get("name"), node=root))
    node_elem[root] = cab

    depth_of = nx.single_source_shortest_path_length(T, root)
    for a, b in nx.bfs_edges(T, root):
        ln, d = edge_line(a, b)
        nm = d.get("name") or f"_{a}"
        meth = method.get(d.get("name") or "_", "UG") if d.get("name") else ("UG" if rng.random() < 0.8 else "OH")
        sd = side.get(nm, 1)
        L = ln.length
        start_e = node_elem.get(a, cab)
        pts_chain = [start_e["xy"]]
        chain = [start_e]
        if meth == "UG":
            off = off_ug * sd
            ds = []
            dd = rng.uniform(*ch_spacing) * 0.6
            while dd < L - 25:
                ds.append(dd)
                dd += rng.uniform(*ch_spacing)
            for dk in ds:
                xy, v = offset_point(ln, dk, off)
                e = add_elem("CH", xy, meta=dict(street=d.get("name"), node=None))
                pts_chain.append(e["xy"])
                chain.append(e)
            end_d = max(L - 7.0, L * 0.6)
            xy, v = offset_point(ln, end_d, off)
            e = add_elem("CH", xy, meta=dict(street=d.get("name"), node=b, junction=T.out_degree[b] >= 1))
            node_elem[b] = e
            chain.append(e)
            path = offset_path(ln, min(6.0, L * 0.2), end_d, off)
            route = np.vstack([start_e["xy"], path, e["xy"]])
            routes.append(dict(type="UG", coords=route, elems=chain, depth=depth_of.get(a, 0)))
        else:
            off = off_oh * sd
            ds = list(np.arange(rng.uniform(15, 30), L - 10, rng.uniform(*pole_gap)))
            for dk in ds:
                xy, v = offset_point(ln, dk, off)
                e = add_elem("POLE", xy, meta=dict(street=d.get("name"), node=None))
                pts_chain.append(e["xy"])
                chain.append(e)
            xy, v = offset_point(ln, max(L - 6.0, L * 0.6), off)
            e = add_elem("POLE", xy, meta=dict(street=d.get("name"), node=b, junction=T.out_degree[b] >= 1))
            node_elem[b] = e
            pts_chain.append(e["xy"])
            chain.append(e)
            routes.append(dict(type="OH", coords=np.array(pts_chain), elems=chain, depth=depth_of.get(a, 0)))

    # specialise some nodes into splice closures / DPs
    for e in elems:
        if e["type"] == "CH" and e["meta"].get("junction") and rng.random() < 0.25:
            e["type"] = "SC"
        elif e["type"] == "POLE" and rng.random() < 0.35:
            e["type"] = "DP"
        elif e["type"] == "CH" and not e["meta"].get("junction") and rng.random() < 0.12 and kind == "lld":
            e["type"] = "DP"
    # keep only elements inside the inner frame
    keep = [e for e in elems if inner.contains(Point(*e["xy"]))]
    st = STYLES[style_name]
    start = {"CAB": int(rng.integers(1, 40)), "CH": int(rng.integers(1000, 1400)), "POLE": int(rng.integers(100, 300)),
             "SC": int(rng.integers(1, 20)), "DP": int(rng.integers(100, 300))}
    used = set()
    for e in keep:
        n = start[e["type"]]
        while st["ids"][e["type"]].format(n) in used:
            n += 1
        start[e["type"]] = n + 1
        e["id"] = st["ids"][e["type"]].format(n)
        used.add(e["id"])
    return keep, routes, G, T, roads


# ==========================================================================
# PDF rendering
# ==========================================================================
def _col(c, rgb):
    c.setStrokeColorRGB(*rgb)
    c.setFillColorRGB(*rgb)


def draw_symbol(c, shape, rgb, x, y, w, h, ang_deg=0.0, lw=0.30):
    c.saveState()
    c.translate(x * MM, y * MM)
    c.rotate(ang_deg)
    c.setLineWidth(lw * MM)
    c.setStrokeColorRGB(*rgb)
    W, H = w * MM, h * MM
    if shape in ("rect_filled",):
        c.setFillColorRGB(*rgb)
        c.rect(-W / 2, -H / 2, W, H, fill=1, stroke=1)
    elif shape in ("square_open", "rect_diag", "square_cross"):
        c.setFillColorRGB(1, 1, 1)
        c.rect(-W / 2, -H / 2, W, H, fill=1, stroke=1)
        if shape == "rect_diag":
            c.line(-W / 2, -H / 2, W / 2, H / 2)
        if shape == "square_cross":
            c.line(-W / 2, -H / 2, W / 2, H / 2)
            c.line(-W / 2, H / 2, W / 2, -H / 2)
    elif shape in ("circle_open", "circle_dot"):
        c.setFillColorRGB(1, 1, 1)
        c.circle(0, 0, W / 2, fill=1, stroke=1)
        if shape == "circle_dot":
            c.setFillColorRGB(*rgb)
            c.circle(0, 0, W / 5, fill=1, stroke=0)
    elif shape == "circle_filled":
        c.setFillColorRGB(*rgb)
        c.circle(0, 0, W / 2, fill=1, stroke=1)
    elif shape in ("triangle_filled", "triangle_open"):
        p = c.beginPath()
        p.moveTo(0, H * 0.55)
        p.lineTo(-W / 2, -H * 0.42)
        p.lineTo(W / 2, -H * 0.42)
        p.close()
        if shape == "triangle_filled":
            c.setFillColorRGB(*rgb)
        else:
            c.setFillColorRGB(1, 1, 1)
        c.drawPath(p, fill=1, stroke=1)
    elif shape in ("diamond_filled", "diamond_open"):
        p = c.beginPath()
        p.moveTo(0, H / 2)
        p.lineTo(W / 2, 0)
        p.lineTo(0, -H / 2)
        p.lineTo(-W / 2, 0)
        p.close()
        c.setFillColorRGB(*(rgb if shape == "diamond_filled" else (1, 1, 1)))
        c.drawPath(p, fill=1, stroke=1)
    c.restoreState()


def _polyline(c, pts):
    if len(pts) < 2:
        return
    p = c.beginPath()
    p.moveTo(pts[0][0] * MM, pts[0][1] * MM)
    for q in pts[1:]:
        p.lineTo(q[0] * MM, q[1] * MM)
    c.drawPath(p, stroke=1, fill=0)


def _polygon(c, pts, fill=True, stroke=True):
    if len(pts) < 3:
        return
    p = c.beginPath()
    p.moveTo(pts[0][0] * MM, pts[0][1] * MM)
    for q in pts[1:]:
        p.lineTo(q[0] * MM, q[1] * MM)
    p.close()
    c.drawPath(p, stroke=1 if stroke else 0, fill=1 if fill else 0)


def upright(a_deg):
    a = (a_deg + 180) % 360 - 180
    if a > 90:
        a -= 180
    if a <= -90:
        a += 180
    return a


def text_rot(c, x, y, s, size_pt, ang_deg, rgb=(0, 0, 0), font="Helvetica", center=True):
    c.saveState()
    c.translate(x * MM, y * MM)
    c.rotate(ang_deg)
    c.setFillColorRGB(*rgb)
    c.setFont(font, size_pt)
    if center:
        c.drawCentredString(0, -size_pt * 0.35, s)
    else:
        c.drawString(0, -size_pt * 0.35, s)
    c.restoreState()


def place_street_labels(roads_drawn, xf, frame_box, rng, size_mm=2.5, frac=1.0, min_len=45.0):
    """Return list of (text, x_mm, y_mm, angle_deg) for street labels along roads."""
    byname = {}
    for g, nm in zip(roads_drawn.geometry.values, roads_drawn["name1"].values):
        if isinstance(nm, str):
            byname.setdefault(nm, []).append(g)
    placed, boxes = [], []
    fb = box(*frame_box).buffer(-4)
    for nm in sorted(byname):
        if rng.random() > frac:
            continue
        segs = []
        for g in byname[nm]:
            sc = xf(np.asarray(g.coords)[:, :2])
            ls = LineString(sc).intersection(fb)
            for part in getattr(ls, "geoms", [ls]):
                if part.geom_type == "LineString" and part.length > 0:
                    segs.append(part)
        if not segs:
            continue
        tot_world = sum(s.length for s in segs) / xf.k
        if tot_world < min_len:
            continue
        segs.sort(key=lambda s: -s.length)
        nlab = 2 if tot_world > 320 and len(segs[0].coords) > 1 else 1
        done = 0
        for s in segs[:3]:
            text_len = 0.52 * size_mm * len(nm)
            if s.length < text_len * 0.9:
                continue
            for f in ([0.5, 0.3, 0.7] if done == 0 else [0.25, 0.75]):
                p = s.interpolate(f, normalized=True)
                q1 = s.interpolate(max(0, f * s.length - text_len / 2))
                q2 = s.interpolate(min(s.length, f * s.length + text_len / 2))
                ang = math.degrees(math.atan2(q2.y - q1.y, q2.x - q1.x))
                ang = upright(ang)
                a = math.radians(ang)
                u = np.array([math.cos(a), math.sin(a)])
                v = np.array([-u[1], u[0]])
                c0 = np.array([p.x, p.y])
                corners = [c0 + u * text_len / 2 * sx + v * size_mm * 0.6 * sy for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
                bx = Polygon(corners)
                if not fb.contains(bx) or any(bx.intersects(b) for b in boxes):
                    continue
                boxes.append(bx)
                placed.append((nm, p.x, p.y, ang))
                done += 1
                break
            if done >= nlab:
                break
    return placed, boxes


def render_pdf(path, case, R, rng):
    st = STYLES[case["style"]]
    xf: SheetXf = case["_xf"]
    kind = case["kind"]
    c = canvas.Canvas(path, pagesize=(A3W * MM, A3H * MM), pageCompression=1)
    c.setTitle(case["drawing_no"])
    c.setLineCap(1)
    c.setLineJoin(1)
    fx0, fy0, fx1, fy1 = FRAME
    poly = case["_poly"]
    big = poly.buffer(40)
    # ---------------- base map ----------------
    c.saveState()
    clip = c.beginPath()
    clip.rect(fx0 * MM, fy0 * MM, (fx1 - fx0) * MM, (fy1 - fy0) * MM)
    c.clipPath(clip, stroke=0, fill=0)
    roads = R.roads_in(big.bounds)
    roads = roads[roads.intersects(big)].copy()
    # base map edits: omit a couple of minor non-network links; jitter vertices
    us = R.region == "us"
    if us:                         # leave out a couple of driveways / private lanes the network doesn't use
        net = shapely.union_all([LineString(r["coords"]) for r in case["_routes"]]).buffer(25)
        omit = [i for i in roads.index if roads.loc[i, "function"] in ("Private Road", "Alley")
                and not roads.loc[i, "geometry"].intersects(net)]
    else:
        net_idx = set(case["_net_link_idx"])
        omit = [i for i in roads.index if i not in net_idx and roads.loc[i, "function"] in ("Local Access Road", "Restricted Local Access Road", "Local Road")]
    rng.shuffle(omit)
    roads = roads.drop(index=omit[:2])
    jit = lambda pts: pts + rng.normal(0, 0.35, pts.shape)
    wscale = case["width_scale"]
    if kind in ("lld",):
        blds = R.buildings_in(big.bounds)
        blds = blds[blds.intersects(big)]
        if us:                     # US base maps: right-of-way lines either side of the street
            c.setStrokeColorRGB(0.55, 0.55, 0.55)
            c.setLineWidth(0.15 * MM)
            c.setDash(3 * MM, 1.2 * MM)
            for g, f in zip(roads.geometry.values, roads["function"].values):
                if f in ("Private Road", "Alley", "Ramp", "Primary Road"):
                    continue
                off = R.half_width.get(f, 4.0) * wscale + 3.5
                for sgn in (1, -1):
                    try:
                        o = g.offset_curve(sgn * off)
                    except Exception:
                        continue
                    for part in getattr(o, "geoms", [o]):
                        if part.length > 5:
                            _polyline(c, xf(jit(np.asarray(part.coords)[:, :2])))
            c.setDash()
        c.setLineWidth(0.12 * MM)
        c.setFillColorRGB(*st["bld_fill"])
        c.setStrokeColorRGB(*st["bld_line"])
        for g in blds.geometry.values:
            if rng.random() < 0.08:
                continue                      # buildings missing from the drawing's base map
            ext = jit(np.asarray(g.exterior.coords)[:, :2])
            _polygon(c, xf(ext))
        # a few "new build" plots not in the reference map
        for _ in range(int(rng.integers(2, 6))):
            q = poly.representative_point()
            cx, cy = np.array([q.x, q.y]) + rng.normal(0, 90, 2)
            sq = np.array([[-5, -4], [5, -4], [5, 4], [-5, 4]]) @ rot(rng.uniform(0, 3)).T + [cx, cy]
            _polygon(c, xf(sq))
        # road casings: black wide, then white
        hw = roads["function"].map(R.half_width).fillna(3.0).values * wscale
        road_pts = [xf(jit(np.asarray(g.coords)[:, :2])) for g in roads.geometry.values]
        for pass_ in (0, 1):
            for pts, h in zip(road_pts, hw):
                if pass_ == 0:
                    c.setStrokeColorRGB(*st["base_ink"])
                    c.setLineWidth((2 * h * xf.k + 0.30) * MM)
                else:
                    c.setStrokeColorRGB(1, 1, 1)
                    c.setLineWidth((2 * h * xf.k) * MM)
                _polyline(c, pts)
        # an extra cul-de-sac not in the reference
        nodes = list(case["_G"].nodes)
        n0 = case["_G"].nodes[nodes[int(rng.integers(0, len(nodes)))]]["xy"]
        th = rng.uniform(0, 2 * math.pi)
        cul = np.array([n0, n0 + 70 * np.array([math.cos(th), math.sin(th)])])
        for pass_ in (0, 1):
            c.setStrokeColorRGB(*(st["base_ink"] if pass_ == 0 else (1, 1, 1)))
            c.setLineWidth(((2 * 3.0 * wscale * xf.k) + (0.30 if pass_ == 0 else 0)) * MM)
            _polyline(c, xf(cul))
        lab_size = 2.5
        lab_frac = 1.0
    else:  # hld: centrelines only, no buildings
        for g, f in zip(roads.geometry.values, roads["function"].values):
            c.setStrokeColorRGB(*st["base_ink"])
            c.setLineWidth({"A Road": 0.7, "B Road": 0.55, "Minor Road": 0.45, "Primary Road": 0.8,
                            "Secondary Road": 0.6}.get(f, 0.32) * MM)
            _polyline(c, xf(jit(np.asarray(g.coords)[:, :2])))
        lab_size = 2.1
        lab_frac = 0.65
    labels, label_boxes = place_street_labels(roads, xf, FRAME, rng, size_mm=lab_size, frac=lab_frac)
    case["_label_boxes"] = label_boxes
    sub = case.get("_label_sub")
    if sub:
        labels = [(sub.get(nm, nm), x, y, a) for nm, x, y, a in labels]
    if us:
        labels = [(us_label(nm, rng), x, y, a) for nm, x, y, a in labels]
    for nm, x, y, a in labels:
        text_rot(c, x, y, nm, lab_size / 0.3528, a, rgb=st["base_ink"])
    if us and kind == "lld" and case.get("clutter", True):
        us_clutter(c, case, R, xf, rng, roads, label_boxes)
    # ---------------- network ----------------
    for r in case["_routes"]:
        rgb, dash = st["routes"][r["type"]]
        c.setStrokeColorRGB(*rgb)
        c.setLineWidth(0.45 * MM)
        if dash == "dash":
            c.setDash(2.2 * MM, 1.4 * MM)
        else:
            c.setDash()
        _polyline(c, xf(r["coords"]))
    c.setDash()
    placed_id_boxes = list(label_boxes)
    for e in case["_elems"]:
        shape, rgb = st["sym"][e["type"]]
        w, h = SYM_MM[e["type"]]
        X = xf(e["xy"])[0]
        ang = 0.0
        if e["type"] == "CAB":
            ang = math.degrees(e["ang"] + xf.phi)
        draw_symbol(c, shape, rgb, X[0], X[1], w, h, ang)
        e["_sheet"] = X
        # id label: try 4 positions
        tl = 0.5 * 1.6 * len(e["id"])
        for dx, dy in [(2.4, 1.8), (2.4, -2.4), (-2.4 - tl, 1.8), (-2.4 - tl, -2.4)]:
            bx = box(X[0] + dx, X[1] + dy - 0.9, X[0] + dx + tl, X[1] + dy + 0.9)
            if not any(bx.intersects(b) for b in placed_id_boxes):
                break
        placed_id_boxes.append(bx)
        text_rot(c, X[0] + dx, X[1] + dy, e["id"], 4.6, 0, rgb=(0.15, 0.15, 0.15), center=False)
    if case.get("_spans") is not None and kind != "hld":
        for e in case["_elems"]:                      # keep labels off the symbols themselves
            X = e["_sheet"]
            placed_id_boxes.append(box(X[0] - 1.8, X[1] - 1.8, X[0] + 1.8, X[1] + 1.8))
        draw_span_labels(c, case, xf, placed_id_boxes)
    c.restoreState()
    # ---------------- frame, legend, title ----------------
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.5 * MM)
    c.rect(fx0 * MM, fy0 * MM, (fx1 - fx0) * MM, (fy1 - fy0) * MM, fill=0, stroke=1)
    px0, py0, px1, py1 = PANEL
    c.rect(px0 * MM, py0 * MM, (px1 - px0) * MM, (py1 - py0) * MM, fill=0, stroke=1)
    draw_legend(c, st, px0, py1, kind, us=R.region == "us")
    draw_title(c, case, st, xf)
    c.showPage()
    c.save()


def draw_legend(c, st, px0, ptop, kind, us=False):
    y = ptop - 9
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 10)
    c.drawString((px0 + 5) * MM, y * MM, "LEGEND")
    y -= 9
    order = ["CAB", "CH", "SC", "POLE", "DP"]
    for t in order:
        shape, rgb = st["sym"][t]
        w, h = SYM_MM[t]
        draw_symbol(c, shape, rgb, px0 + 10, y, w, h)
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica", 7.5)
        c.drawString((px0 + 18) * MM, (y - 1.0) * MM, st["labels"][t])
        y -= 8
    for t in ["UG", "OH"]:
        rgb, dash = st["routes"][t]
        c.setStrokeColorRGB(*rgb)
        c.setLineWidth(0.45 * MM)
        if dash == "dash":
            c.setDash(2.2 * MM, 1.4 * MM)
        c.line((px0 + 4) * MM, y * MM, (px0 + 15) * MM, y * MM)
        c.setDash()
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica", 7.5)
        c.drawString((px0 + 18) * MM, (y - 1.0) * MM, st["labels"][t])
        y -= 8
    c.setFont("Helvetica", 6)
    if us:
        c.drawString((px0 + 5) * MM, (y - 2) * MM, "Base map: US Census TIGER/Line.")
        c.drawString((px0 + 5) * MM, (y - 5) * MM, "Call 811 before you dig.")
    else:
        c.drawString((px0 + 5) * MM, (y - 2) * MM, "Base mapping derived from OS OpenData.")
        c.drawString((px0 + 5) * MM, (y - 5) * MM, "Contains OS data (c) Crown copyright 2026.")


def draw_title(c, case, st, xf):
    px0, py0, px1, py1 = PANEL
    # north arrow
    ax, ay = px0 + 20, py0 + 112
    a = xf.phi
    tip = np.array([ax, ay]) + rot(a) @ np.array([0, 9])
    tail = np.array([ax, ay]) + rot(a) @ np.array([0, -7])
    left = np.array([ax, ay]) + rot(a) @ np.array([-3.5, -5])
    right = np.array([ax, ay]) + rot(a) @ np.array([3.5, -5])
    c.setFillColorRGB(0, 0, 0)
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.3 * MM)
    p = c.beginPath()
    p.moveTo(*(tip * MM))
    p.lineTo(*(left * MM))
    p.lineTo(*(np.array([ax, ay]) * MM))
    p.lineTo(*(right * MM))
    p.close()
    c.drawPath(p, fill=1, stroke=1)
    c.line(ax * MM, ay * MM, tail[0] * MM, tail[1] * MM)
    nlab = np.array([ax, ay]) + rot(a) @ np.array([0, 12.5])
    c.setFont("Helvetica-Bold", 9)
    c.drawCentredString(nlab[0] * MM, (nlab[1] - 1.2) * MM, "N")
    # scale bar (only if scale is meaningful)
    if case["kind"] != "schematic" and case.get("us"):
        sx, sy = px0 + 40, py0 + 108
        step_ft = 50 if case["scale"] <= 1200 else 100
        seg = step_ft * 0.3048 * xf.k
        for i in range(2):
            c.setFillColorRGB(*((0, 0, 0) if i == 0 else (1, 1, 1)))
            c.rect((sx + i * seg) * MM, sy * MM, seg * MM, 1.6 * MM, fill=1, stroke=1)
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica", 6.5)
        for i in range(3):
            c.drawCentredString((sx + i * seg) * MM, (sy + 2.6) * MM, f"{i * step_ft}")
        c.drawString((sx + 2 * seg + 2) * MM, (sy + 0.2) * MM, "FEET")
    elif case["kind"] != "schematic":
        sx, sy = px0 + 40, py0 + 108
        step_m = 25 if case["scale"] <= 1250 else 50
        seg = step_m * xf.k
        for i in range(2):
            c.setFillColorRGB(*((0, 0, 0) if i == 0 else (1, 1, 1)))
            c.rect((sx + i * seg) * MM, sy * MM, seg * MM, 1.6 * MM, fill=1, stroke=1)
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica", 6.5)
        for i in range(3):
            c.drawCentredString((sx + i * seg) * MM, (sy + 2.6) * MM, f"{i * step_m}")
        c.drawString((sx + 2 * seg + 2) * MM, (sy + 0.2) * MM, "m")
    # title block rows
    rows = [("PREPARED FOR" if case.get("us") else "CLIENT", st["operator"]), ("PROJECT", case["project"])]
    if case["town_on_sheet"]:
        rows.append(("LOCATION", case["town_display"]))
    else:
        rows.append(("AREA", case["area_code"]))
    if case.get("postcode"):
        rows.append(("SITE", ("NJ " if case.get("us") else "") + case["postcode"]))
    rows += [("TITLE", case["title"]), ("SHEET No" if case.get("us") else "DRAWING No", case["drawing_no"])]
    if case["scale_on_sheet"] and case["kind"] != "schematic":
        rows.append(("SCALE", f"1\" = {round(case['scale'] / 12)}'" if case.get("us") else f"1:{case['scale']} @ A3"))
    rows += [("DATE", case["date"]), ("REV", case["rev"])]
    y = py0 + 90
    c.setLineWidth(0.25 * MM)
    for k, v in rows:
        c.line(px0 * MM, (y + 4.2) * MM, px1 * MM, (y + 4.2) * MM)
        c.setFont("Helvetica", 5.5)
        c.drawString((px0 + 2) * MM, (y + 1.6) * MM, k)
        c.setFont("Helvetica-Bold", 8)
        c.drawString((px0 + 22) * MM, (y + 0.6) * MM, v[:34])
        y -= 9.5


# ==========================================================================
# schematic rendering
# ==========================================================================
def house_number(street_geom_world, xy, side):
    ln = street_geom_world
    d = ln.project(Point(*xy))
    n = 2 * int(round(d / 11.0)) + (1 if side > 0 else 2)
    return max(n, 1)


def render_schematic(path, case, R, rng):
    st = STYLES[case["style"]]
    elems = case["_elems"]
    T = case["_T"]
    c = canvas.Canvas(path, pagesize=(A3W * MM, A3H * MM), pageCompression=1)
    c.setLineCap(1)
    c.setLineJoin(1)
    # order nodes: tree order by chain along routes (use element order which follows BFS of edges)
    nodes = elems
    n = len(nodes)
    cols = 6
    fx0, fy0, fx1, fy1 = FRAME
    xs = np.linspace(fx0 + 22, fx1 - 30, cols)
    rows = int(math.ceil(n / cols))
    ys = np.linspace(fy1 - 22, fy0 + 22, max(rows, 2))
    pos = []
    for i, e in enumerate(nodes):
        r, k = divmod(i, cols)
        if r % 2 == 1:
            k = cols - 1 - k                    # boustrophedon (snake) layout, typical spine schematic
        pos.append((xs[k], ys[r]))
    c.setStrokeColorRGB(*st["routes"]["UG"][0])
    c.setLineWidth(0.5 * MM)
    for i in range(n - 1):
        (x0, y0), (x1, y1) = pos[i], pos[i + 1]
        c.line(x0 * MM, y0 * MM, x1 * MM, y1 * MM)
    for (x, y), e in zip(pos, nodes):
        shape, rgb = st["sym"][e["type"]]
        w, h = SYM_MM[e["type"]]
        draw_symbol(c, shape, [*rgb], x, y, w * 1.6, h * 1.6)
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica-Bold", 7)
        c.drawString((x + 4) * MM, (y + 2.2) * MM, e["id"])
        c.setFont("Helvetica", 6.5)
        c.drawString((x + 4) * MM, (y - 1.4) * MM, e["loc_text"][:40])
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.5 * MM)
    c.rect(fx0 * MM, fy0 * MM, (fx1 - fx0) * MM, (fy1 - fy0) * MM, fill=0, stroke=1)
    px0, py0, px1, py1 = PANEL
    c.rect(px0 * MM, py0 * MM, (px1 - px0) * MM, (py1 - py0) * MM, fill=0, stroke=1)
    draw_legend(c, st, px0, py1, "schematic")
    c.setFont("Helvetica-Bold", 9)
    c.drawString((fx0 + 4) * MM, (fy1 + 3.5) * MM, "SCHEMATIC - NOT TO SCALE")
    draw_title(c, case, st, case["_xf"])
    c.showPage()
    c.save()


def schematic_locations(case, R):
    """Location text for each element: 'o/s 23 Church Street' or 'Jct A / B'."""
    elems = case["_elems"]
    G = case["_G"]
    poly = case["_poly"]
    streets = R.roads_in(poly.buffer(60).bounds)
    streets = streets[streets["name1"].notna()]
    geoms_by_name = {}
    for g, nm in zip(streets.geometry.values, streets["name1"].values):
        geoms_by_name.setdefault(nm, []).append(g)
    merged = {nm: shapely.line_merge(MultiLineString(gs)) if len(gs) > 1 else gs[0] for nm, gs in geoms_by_name.items()}
    for e in elems:
        nm = e["meta"].get("street")
        node = e["meta"].get("node")
        if node is not None and e["meta"].get("junction") and G.degree[node] >= 3:
            nms = sorted({G.edges[node, nb].get("name") for nb in G.neighbors(node) if G.edges[node, nb].get("name")})
            if len(nms) >= 2:
                other = [x for x in nms if x != nm] or nms
                e["loc_text"] = f"Jct {nm or nms[0]} / {other[0]}"
                continue
        if nm and nm in merged:
            g = merged[nm]
            if g.geom_type == "MultiLineString":
                g = min(g.geoms, key=lambda q: q.distance(Point(*e["xy"])))
            # side of street
            d = g.project(Point(*e["xy"]))
            p0, p1 = g.interpolate(max(d - 1, 0)), g.interpolate(min(d + 1, g.length))
            v = np.array([p1.x - p0.x, p1.y - p0.y])
            w = e["xy"] - np.array([p0.x, p0.y])
            side = 1 if v[0] * w[1] - v[1] * w[0] > 0 else -1
            e["loc_text"] = f"o/s {house_number(g, e['xy'], side)} {nm}"
        else:
            e["loc_text"] = "Unadopted road"


# ==========================================================================
# DXF (CAD in a local site grid)
# ==========================================================================
def render_dxf(path, case, R, rng):
    import ezdxf
    st = STYLES[case["style"]]
    alpha = case["dxf_rot"]
    poly = case["_poly"]
    origin = np.array(poly.bounds[:2]) + rng.uniform(-150, 150, 2)
    Rm = rot(alpha)
    warp = case["_warp"]

    us = R.region == "us"
    u = 1 / 0.3048 if us else 1.0                 # drawing units per metre (US CAD in feet)

    def L(pts, warped=True):
        p = np.atleast_2d(np.asarray(pts, float))
        if warped:
            p = warp(p)
        return (p - origin) @ Rm.T * u

    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = 2 if us else 6
    msp = doc.modelspace()
    for ln, colr in [("OS_KERB", 8), ("OS_BUILDING", 9), ("OS_ROADNAME", 7), ("FTTP_DUCT", 1), ("FTTP_OH", 5),
                     ("FTTP_NODES", 1), ("FTTP_LABEL", 7), ("TITLE", 7)]:
        doc.layers.add(ln, color=colr)
    # blocks: symbol geometry in metres (prints ~2.5 mm at 1:1250)
    for t, bname in st["blocks"].items():
        blk = doc.blocks.new(name=bname)
        w, h = [v * 1.25 * u for v in SYM_MM[t]]
        shape = st["sym"][t][0]
        if shape.startswith("circle"):
            blk.add_circle((0, 0), w / 2)
        elif shape.startswith("triangle"):
            blk.add_lwpolyline([(0, h * 0.55), (-w / 2, -h * 0.42), (w / 2, -h * 0.42)], close=True)
        elif shape.startswith("diamond"):
            blk.add_lwpolyline([(0, h / 2), (w / 2, 0), (0, -h / 2), (-w / 2, 0)], close=True)
        else:
            blk.add_lwpolyline([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], close=True)
    big = poly.buffer(30)
    roads = R.roads_in(big.bounds)
    roads = roads[roads.intersects(big)]
    hw = roads["function"].map(R.half_width).fillna(3.0).values * case["width_scale"]
    jit = lambda pts: pts + rng.normal(0, 0.3, pts.shape)
    warped = [LineString(warp(jit(np.asarray(g.coords)[:, :2]))) for g in roads.geometry.values]
    kerb = shapely.union_all(shapely.buffer(warped, hw, quad_segs=4, cap_style="flat")).intersection(big)
    for b in getattr(shapely.boundary(kerb), "geoms", [shapely.boundary(kerb)]):
        cc = L(np.asarray(b.coords)[:, :2], warped=False)
        msp.add_lwpolyline(cc.tolist(), dxfattribs={"layer": "OS_KERB"})
    blds = R.buildings_in(big.bounds)
    blds = blds[blds.intersects(big)]
    for g in blds.geometry.values:
        if rng.random() < 0.08:
            continue
        cc = L(jit(np.asarray(g.exterior.coords)[:, :2]))
        msp.add_lwpolyline(cc.tolist(), close=True, dxfattribs={"layer": "OS_BUILDING"})
    # street names as TEXT along roads (reuse sheet label placement at 1:1000-ish)
    xf_local = SheetXf(cw=poly.centroid.coords[0], cs=(0, 0), scale=1000, phi=alpha, warp=warp)
    fb = (-1e5, -1e5, 1e5, 1e5)
    lab_roads = roads[roads.intersects(poly)].copy()
    if us:                         # TIGER pieces run far past the site: label only what is inside it
        lab_roads["geometry"] = shapely.intersection(lab_roads.geometry.values, poly.buffer(-8))
        lab_roads = lab_roads[~lab_roads.geometry.is_empty].explode(index_parts=False)
        lab_roads = lab_roads[lab_roads.geom_type == "LineString"]
    labels, _ = place_street_labels(lab_roads, xf_local, (-1e5, -1e5, 1e5, 1e5), rng, size_mm=2.5)
    for nm, x, y, a in labels:
        wpt = np.array(poly.centroid.coords[0]) + rot(-alpha) @ np.array([x, y])  # in warped-world metres
        lp = (wpt - origin) @ Rm.T * u
        if not poly.buffer(10).contains(Point(*wpt)):
            continue
        t = msp.add_text(us_label(nm, rng) if us else nm, height=2.4 * u, rotation=a, dxfattribs={"layer": "OS_ROADNAME"})
        t.set_placement(tuple(lp), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
    for r in case["_routes"]:
        msp.add_lwpolyline(L(r["coords"]).tolist(), dxfattribs={"layer": "FTTP_DUCT" if r["type"] == "UG" else "FTTP_OH"})
    for e in case["_elems"]:
        lp = L(e["xy"])[0]
        ang = math.degrees(e["ang"] + alpha) if e["type"] == "CAB" else 0.0
        msp.add_blockref(st["blocks"][e["type"]], tuple(lp), dxfattribs={"layer": "FTTP_NODES", "rotation": ang})
        msp.add_text(e["id"], height=1.6 * u, dxfattribs={"layer": "FTTP_LABEL", "insert": (lp[0] + 2.5 * u, lp[1] + 2.0 * u)})
    if case.get("_spans"):
        doc.layers.add("FTTP_QTY", color=7)
        for sp in case["_spans"]:
            t = span_label(sp, us)
            if not t:
                continue
            g = LineString(sp["coords"])
            mid = g.interpolate(0.5, normalized=True)
            q1, q2 = g.interpolate(max(0, g.length / 2 - 1)), g.interpolate(min(g.length, g.length / 2 + 1))
            lp = L([[mid.x, mid.y]])[0]
            l1, l2 = L([[q1.x, q1.y]])[0], L([[q2.x, q2.y]])[0]
            ang = upright(math.degrees(math.atan2(l2[1] - l1[1], l2[0] - l1[0])))
            nv = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
            tp = lp + nv * 2.2 * u
            tt = msp.add_text(t, height=1.4 * u, rotation=ang, dxfattribs={"layer": "FTTP_QTY"})
            tt.set_placement(tuple(tp), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
            sp["drawn"] = True
    # title block off to the right of the site
    ext = L(np.array(poly.exterior.coords), warped=False)
    tx, ty = ext[:, 0].max() + 30 * u, ext[:, 1].max()
    rows = [f"CLIENT: {st['operator']}", f"PROJECT: {case['project']}"]
    rows.append(f"LOCATION: {case['town_display']}" if case["town_on_sheet"] else f"AREA: {case['area_code']}")
    rows += [f"TITLE: {case['title']}", f"DRAWING No: {case['drawing_no']}",
             "UNITS: FEET (LOCAL SITE GRID)" if us else "UNITS: METRES (LOCAL SITE GRID)", f"DATE: {case['date']}"]
    for i, s in enumerate(rows):
        msp.add_text(s, height=3.0 * u, dxfattribs={"layer": "TITLE", "insert": (tx, ty - 6 * u * i)})
    doc.saveas(path)
    # ideal local -> world: w = origin + R(-alpha) L / u
    Ri = rot(-alpha) / u
    return np.array([[Ri[0, 0], Ri[0, 1], origin[0]], [Ri[1, 0], Ri[1, 1], origin[1]], [0, 0, 1.0]])


# ==========================================================================
# scan simulation
# ==========================================================================
def scan(pdf_path, out_path, rng, dpi=250, gray=False):
    import fitz
    import cv2
    doc = fitz.open(pdf_path)
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].copy()
    h, w = img.shape[:2]
    sx_mm = pix.w / A3W                      # px per mm
    sy_mm = pix.h / A3H
    ang = math.radians(rng.choice([-1, 1]) * rng.uniform(1.2, 3.5))
    s = rng.uniform(0.985, 1.012)
    an = rng.uniform(0.996, 1.004)
    cxy = np.array([w / 2, h / 2])
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = rot(ang) @ np.diag([s * an, s / an])
    dst = ((src - cxy) @ M.T + cxy + rng.uniform(-0.004, 0.004, (4, 2)) * [w, h] + rng.uniform(-0.01, 0.01, 2) * [w, h]).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=(246, 244, 238))
    out = out.astype(np.float32)
    tint = np.array([rng.uniform(0.95, 1.0), rng.uniform(0.94, 0.99), rng.uniform(0.88, 0.96)])
    out = out * tint + rng.normal(0, 5.5, out.shape)
    # uneven illumination
    yy, xx = np.mgrid[0:h, 0:w]
    out *= (1.0 - 0.06 * ((xx / w - rng.uniform(0, 1)) ** 2 + (yy / h - rng.uniform(0, 1)) ** 2))[:, :, None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 0.9))
    if gray:
        out = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 62])
    else:
        cv2.imwrite(out_path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(58, 72))])
    # sheet mm -> page px (y down)
    A = np.array([[sx_mm, 0, 0], [0, -sy_mm, A3H * sy_mm], [0, 0, 1.0]])
    return H @ A                                  # sheet mm -> scan px


# ==========================================================================
# case assembly
# ==========================================================================
PLAN = [
    # id, kind, render, style, town, town_on_sheet, extra
    (1, "lld", "pdf", "northfield", "RUGBY", True, {}),
    (2, "lld", "pdf", "altus", "BANBURY", False, {}),
    (3, "lld", "pdf", "brightwire", "KETTERING", True, {}),
    (4, "lld", "pdf", "fibrewave", "ROYAL LEAMINGTON SPA", False, {}),
    (5, "lld", "pdf", "northfield", "BICESTER", True, {"no_scale": True}),
    (6, "lld", "scan", "altus", "DAVENTRY", True, {}),
    (7, "lld", "scan", "brightwire", "WITNEY", False, {}),
    (8, "lld", "scan", "northfield", "NORTHAMPTON", True, {}),
    (9, "lld", "scan", "fibrewave", "MARKET HARBOROUGH", True, {"gray": True}),
    (10, "lld", "pdf", "northfield", "KENILWORTH", True, {"rot": 35}),
    (11, "lld", "pdf", "altus", "WARWICK", False, {"rot": -55}),
    (12, "lld", "pdf", "brightwire", "STRATFORD-UPON-AVON", True, {"rot": 68}),
    (13, "hld", "pdf", "fibrewave", "CORBY", True, {}),
    (14, "hld", "pdf", "northfield", "WELLINGBOROUGH", False, {}),
    (15, "hld", "pdf", "altus", "BRACKLEY", True, {}),
    (16, "lld", "dxf", "brightwire", "TOWCESTER", True, {"dxf_rot": 0}),
    (17, "lld", "dxf", "altus", "LUTTERWORTH", False, {"dxf_rot": 22}),
    (18, "lld", "dxf", "northfield", "BUCKINGHAM", True, {"dxf_rot": -31}),
    (19, "schematic", "pdf", "fibrewave", "SOUTHAM", True, {}),
    (20, "schematic", "pdf", "northfield", "NEWPORT PAGNELL", False, {}),
]

TYPE_LABEL = {("lld", "pdf"): "Vector PDF design", ("lld", "scan"): "Scanned as-built", ("lld", "dxf"): "CAD file (local grid)",
              ("hld", "pdf"): "High-level design", ("schematic", "pdf"): "Schematic"}


def make_case(R, spec, out_dir, seed=0):
    cid, kind, render, style, town, town_on, extra = spec
    rng = np.random.default_rng(1000 + cid * 17 + seed)
    us = R.region == "us"
    scale = (2400 if kind == "hld" else 1200) if us else (2500 if kind == "hld" else 1250)
    phi = math.radians(extra.get("rot", 0))
    fw_m = (FRAME[2] - FRAME[0]) * scale / 1000
    fh_m = (FRAME[3] - FRAME[1]) * scale / 1000
    if kind == "schematic":
        lens = (1200, 2600)
    elif kind == "hld":
        lens = (4500, 11000)
    else:
        lens = (1700, 4200)
    if us:                         # US suburbs have fewer, longer streets per sheet
        lens = (lens[0] * 0.65, lens[1])
    cx, cy, poly = pick_site(R, town, rng, fw_m, fh_m, phi, *lens)
    elems, routes, G, T, roads = build_network(R, poly, rng, style, kind="hld" if kind == "hld" else "lld")
    warp = make_warp(rng, amp=1.6 if kind != "hld" else 2.5)
    cs = ((FRAME[0] + FRAME[2]) / 2, (FRAME[1] + FRAME[3]) / 2)
    xf = SheetXf((cx, cy), cs, scale, phi, warp)
    if us:
        town_disp = R.place_points(place_key(R, town))["display"].iloc[0] + ", NJ"
        title = {"lld": "FTTH construction - OSP" if render != "scan" else "As-built - OSP", "hld": "Feeder route plan",
                 "schematic": "Splice schematic"}[kind]
    else:
        town_disp = R.place_points(norm_name(town))["display"].iloc[0].title().replace("-Upon-", "-upon-")
        title = {"lld": "Low level design - duct & cable" if render != "scan" else "As-built record", "hld": "High level design - spine",
                 "schematic": "Spine schematic"}[kind]
    case = dict(id=cid, kind=kind, render=render, style=style, town=town, town_display=town_disp,
                town_on_sheet=town_on, scale=scale, scale_on_sheet=not extra.get("no_scale", False),
                rotation_deg=extra.get("rot", 0), us=us,
                project=(f"FTTH build - phase {int(rng.integers(1, 5))}" if us else f"FTTP build phase {int(rng.integers(1, 5))}"),
                area_code=f"{chr(65 + int(rng.integers(0, 6)))}{int(rng.integers(1, 9))}-{int(rng.integers(10, 99))}",
                drawing_no=f"{['LLD', 'HLD', 'SCH'][['lld', 'hld', 'schematic'].index(kind)]}-{int(rng.integers(1000, 9999))}-{cid:02d}",
                date=(f"{int(rng.integers(1, 12)):02d}/{int(rng.integers(1, 28)):02d}/2026" if us else
                      f"{int(rng.integers(1, 28)):02d}/{int(rng.integers(1, 12)):02d}/2026"), rev=chr(65 + int(rng.integers(0, 4))),
                title=title, width_scale=float(rng.uniform(0.92, 1.22)),
                type_label=("Trap: " + ("fictional street names" if extra["trap"] == "fictional" else "names from another town"))
                if extra.get("trap") else ("Rotated sheet (vector PDF)" if extra.get("rot") else TYPE_LABEL[(kind, render)]),
                dxf_rot=math.radians(extra.get("dxf_rot", 0)))
    case.update(_xf=xf, _poly=poly, _elems=elems, _routes=routes, _G=G, _T=T, _warp=warp,
                _net_link_idx=[G.edges[e]["idx"] for e in G.edges])
    case["_spans"] = compute_spans(routes, us, rng) if kind != "schematic" else []
    if us:
        case["type_label"] = case["type_label"].replace("CAD file (local grid)", "CAD file (feet, local grid)")
    if extra.get("postcode"):
        pk, pxy = R._pc_keys, R._pc_xy
        j = int(np.argmin(np.hypot(pxy[:, 0] - cx, pxy[:, 1] - cy)))
        case["postcode"] = str(R._pc_disp[j])
    if extra.get("trap"):
        names = sorted(set(R.roads_in(poly.buffer(40).bounds)["name1"].dropna()))
        if extra["trap"] == "fictional":
            fake = ["Larkspur Way", "Quillon Road", "Brindlemoor Lane", "Vexley Close", "Ormsgill Street",
                    "Tavistrand Avenue", "Fenwhistle Drive", "Calderhythe Road", "Mosswick Grove", "Pellandine Rise",
                    "Hartlebury Mews", "Swanmere Crescent", "Gorsefield Walk", "Thistleby Court", "Wrenhallow Lane"]
            case["_label_sub"] = {n: fake[i % len(fake)] for i, n in enumerate(names)}
        else:                          # real street names, but from another town: geometry will disagree
            other = R.streets_in(R.place_points(norm_name(extra["trap"])).geometry.iloc[0].buffer(900).bounds)
            pool = sorted(set(other["display"]))
            rng.shuffle(pool)
            case["_label_sub"] = {n: pool[i % len(pool)] for i, n in enumerate(names)}
    base = os.path.join(out_dir, f"case{cid:02d}")
    if kind == "schematic":
        elems_s = elems[:24]
        case["_elems"] = elems_s
        schematic_locations(case, R)
        fname = base + ".pdf"
        render_schematic(fname, case, R, rng)
        H = None
        dcs = None
    elif render == "dxf":
        fname = base + ".dxf"
        H = render_dxf(fname, case, R, rng)
        dcs = "dxf_units"
    else:
        pdf = base + (".pdf" if render == "pdf" else "_src.pdf")
        render_pdf(pdf, case, R, rng)
        if render == "scan":
            fname = base + ".jpg"
            S2P = scan(pdf, fname, rng, gray=extra.get("gray", False))
            H = xf.matrix_sheet_to_world() @ np.linalg.inv(S2P)
            dcs = "pixel"
            os.remove(pdf)
        else:
            fname = pdf
            H = xf.matrix_sheet_to_world()
            dcs = "sheet_mm"
    gt = {k: v for k, v in case.items() if not k.startswith("_")}
    gt["file"] = os.path.basename(fname)
    gt["dcs"] = dcs
    gt["H_dcs_to_world"] = None if H is None else np.asarray(H).tolist()
    gt["frame_world"] = list(map(list, np.asarray(poly.exterior.coords)[:4]))
    gt["elements"] = [dict(id=e["id"], type=e["type"], x=float(e["xy"][0]), y=float(e["xy"][1]),
                           loc_text=e.get("loc_text")) for e in case["_elems"]]
    gt["routes"] = [dict(type=r["type"], coords=np.asarray(r["coords"]).round(2).tolist()) for r in routes] if kind != "schematic" else []
    gt["spans"] = [dict({k: v for k, v in sp.items() if k != "coords"}, coords=np.asarray(sp["coords"]).round(2).tolist(),
                        drawn=bool(sp.get("drawn"))) for sp in case.get("_spans", [])]
    gt["frame_dcs"] = None
    if dcs == "sheet_mm":
        gt["frame_dcs"] = [[FRAME[0], FRAME[1]], [FRAME[2], FRAME[1]], [FRAME[2], FRAME[3]], [FRAME[0], FRAME[3]]]
    elif dcs == "pixel":
        fr = np.array([[FRAME[0], FRAME[1], 1], [FRAME[2], FRAME[1], 1], [FRAME[2], FRAME[3], 1], [FRAME[0], FRAME[3], 1]]).T
        Hinv = np.linalg.inv(np.asarray(H))
        wc = xf.matrix_sheet_to_world() @ fr
        pc = Hinv @ wc
        gt["frame_dcs"] = (pc[:2] / pc[2]).T.tolist()
    elif dcs == "dxf_units":
        Hinv = np.linalg.inv(np.asarray(H))
        wc = np.c_[np.asarray(poly.exterior.coords)[:4], np.ones(4)].T
        pc = Hinv @ wc
        gt["frame_dcs"] = (pc[:2] / pc[2]).T.tolist()
    return gt


NEWREGION = [
    (23, "lld", "pdf", "brightwire", "LEICESTER", True, {}),
    (24, "lld", "scan", "northfield", "CAMBRIDGE", False, {"postcode": True}),
]

TRAPS = [
    (21, "lld", "pdf", "northfield", "RUGBY", False, {"trap": "fictional"}),
    (22, "lld", "pdf", "altus", "BANBURY", False, {"trap": "OXFORD"}),
]


# New Jersey: US conventions (feet scales, aerial strand, handholes and vaults, MST terminals, State Plane)
PLAN_US = [
    (31, "lld", "pdf", "keystone", "MORRISTOWN", True, {}),
    (32, "lld", "pdf", "libertyfiber", "PRINCETON", False, {}),
    (33, "lld", "pdf", "gardenstate", "MONTCLAIR", True, {"rot": 30}),
    (34, "lld", "scan", "keystone", "RED BANK", True, {}),
    (35, "lld", "scan", "gardenstate", "NEW BRUNSWICK", False, {"postcode": True}),
    (36, "hld", "pdf", "libertyfiber", "TOMS RIVER", True, {}),
    (37, "lld", "dxf", "keystone", "WESTFIELD", True, {"dxf_rot": 18}),
    (38, "lld", "pdf", "gardenstate", "HOBOKEN", True, {}),
]


def main(out_dir="testset", only=None, us=False):
    os.makedirs(out_dir, exist_ok=True)
    gt_dir = os.path.join(out_dir, "_groundtruth")
    os.makedirs(gt_dir, exist_ok=True)
    R = RefMap(os.path.join(os.path.dirname(__file__), "..", "data", "ref_us_nj" if us else "ref_gb"))
    for spec in (PLAN_US if us else PLAN + TRAPS + NEWREGION):
        if only and spec[0] not in only:
            continue
        gt = make_case(R, spec, out_dir)
        with open(os.path.join(gt_dir, f"case{spec[0]:02d}.json"), "w") as f:
            json.dump(gt, f, indent=1)
        print(f"case {spec[0]:02d} {gt['type_label']:<24} {gt['town_display']:<22} elements={len(gt['elements'])} file={gt['file']}")


if __name__ == "__main__":
    us = "--us" in sys.argv
    only = [int(a) for a in sys.argv[1:] if a.isdigit()] or None
    main(out_dir="testset_us" if us else "testset", only=only, us=us)
