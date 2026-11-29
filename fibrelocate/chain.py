"""Placing a run of strip-map sheets from each other.

Long rural routes are drawn as a chain of strip sheets, each showing a few hundred feet of one road and joined
to its neighbours at match lines ("MATCHLINE - SEE SHEET 17"). Most carry one or two road names, too few to
place on their own. But a match line is the same line on the ground for both sheets it joins: once one sheet
is placed, its neighbour's position along the road and its rotation follow, and only the offset along the
match line has to be found, by fitting the neighbour's linework to the road.

    states = [sheet_state(ir, result) for each sheet in order]
    chain(R, states)            # fills in H / status for sheets reachable from a placed one
"""
from __future__ import annotations

import math
import re

import numpy as np
from scipy.spatial import cKDTree

from . import locate
from .geom import apply, similarity, decompose_similarity

MATCH = re.compile(r"MATCH\s*-?\s*LINE", re.I)


def matchlines(ir):
    """Match lines on a sheet: [dict(p=(x, y) W, ang=direction of the line (W radians), n=unit normal into the sheet)]."""
    if ir.frame_w is not None:
        c = np.mean(ir.frame_w, 0)
    elif len(ir.base_pts):
        c = ir.base_pts.mean(0)
    else:
        return []
    if not any(MATCH.search(t.text) for t in ir.map_texts) and getattr(ir, "ocr_map", None):
        try:
            ir.ocr_map()                                # match-line lettering is often drawn, not typed
        except Exception:
            pass
    out = []
    for t in ir.map_texts:
        if not MATCH.search(t.text):
            continue
        p = np.array([t.cx, t.cy])
        d = np.array([math.cos(t.angle), math.sin(t.angle)])
        n = np.array([-d[1], d[0]])
        if np.dot(c - p, n) < 0:
            n = -n
        if abs(np.dot(c - p, n)) < 0.15 * np.ptp(ir.frame_w if ir.frame_w is not None else ir.base_pts, axis=0).max():
            continue                                    # a note in the middle of the sheet, not an edge match line
        side = ("L" if n[0] > 0 else "R") if abs(n[0]) >= abs(n[1]) else ("B" if n[1] > 0 else "T")
        if all(np.hypot(*(p - o["p"])) > 40 for o in out):
            out.append(dict(p=p, ang=float(t.angle), n=n, side=side))
    return out


OPPOSITE = {"L": "R", "R": "L", "T": "B", "B": "T"}


def is_grid(side_sets):
    """A set laid out as a grid of map tiles rather than a strip along a route: its sheets join on edges at right
    angles (match lines left or right AND top or bottom). A strip only ever joins on opposite edges.
    side_sets: per sheet, the edges its match lines are on."""
    with_ml = [set(x) for x in side_sets if x]
    if len(with_ml) < 2:
        return False
    perp = sum(1 for x in with_ml if (x & {"L", "R"}) and (x & {"T", "B"}))
    return perp >= max(2, 0.3 * len(with_ml))


def prepare(states):
    """Set-wide facts: fill in match lines a sheet's OCR missed (they sit at the same place on every sheet of a
    set), and work out which side of the paper leads to the next sheet. Returns that side ('R', 'L', 'T', 'B')."""
    by_side = {}
    for st in states:
        for m in st["matchlines"]:
            if "side" not in m:
                n = m["n"]
                m["side"] = ("L" if n[0] > 0 else "R") if abs(n[0]) >= abs(n[1]) else ("B" if n[1] > 0 else "T")
            by_side.setdefault(m["side"], []).append(m)
    typical = {}
    for side, ms in by_side.items():
        # a short set has few chances to read a label: there one or two readings are enough
        need = 1 if len(states) <= 4 else 2 if len(states) <= 12 else max(3, 0.25 * len(states))
        if len(ms) >= need:
            P = np.array([m["p"] for m in ms])
            med = np.median(P, 0)
            if np.median(np.hypot(*(P - med).T)) < 220:          # really a fixed place on the paper
                typical[side] = dict(p=med, ang=float(np.median([m["ang"] for m in ms])), n=np.median([m["n"] for m in ms], 0),
                                     side=side)
    for st in states:
        if st.get("non_plan") or st.get("frame_w") is None or not len(st.get("base_pts", [])):
            continue
        have = {m["side"] for m in st["matchlines"]}
        for side, m in typical.items():
            if side not in have:
                st["matchlines"].append(dict(m, imputed=True))
    # which side is "next": the one that brings placed neighbours' shared points together
    best, best_d = None, None
    for side in typical:
        opp = OPPOSITE[side]
        if opp not in typical:
            continue
        ds = []
        for a, b in zip(states[:-1], states[1:]):
            if a["H"] is None or b["H"] is None or a["status"] != "located" or b["status"] != "located":
                continue
            ma = [m for m in a["matchlines"] if m["side"] == side]
            mb = [m for m in b["matchlines"] if m["side"] == opp]
            if ma and mb:
                ds.append(float(np.hypot(*(apply(a["H"], [ma[0]["p"]])[0] - apply(b["H"], [mb[0]["p"]])[0]))))
        if ds and (best_d is None or np.median(ds) < best_d):
            best, best_d = side, float(np.median(ds))
    if best is None and typical:
        best = "R" if "R" in typical else next(iter(typical))
    # the match-line labels are not exactly on the cut between sheets: measure the gap (or overlap) along the
    # road between a sheet's label and its neighbour's, from neighbours that both placed themselves
    gap = 0.0
    if best is not None:
        gs = []
        for a, b in zip(states[:-1], states[1:]):
            if a["H"] is None or b["H"] is None or a["status"] != "located" or b["status"] != "located":
                continue
            ma = [m for m in a["matchlines"] if m["side"] == best]
            mb = [m for m in b["matchlines"] if m["side"] == OPPOSITE[best]]
            if ma and mb:
                psi = decompose_similarity(a["H"])[1]
                n_w = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]]) @ ma[0]["n"]
                v = apply(b["H"], [mb[0]["p"]])[0] - apply(a["H"], [ma[0]["p"]])[0]
                if np.hypot(*v) < 150:
                    gs.append(float(np.dot(v, -n_w)))
        if len(gs) >= 2:
            gap = float(np.median(gs))
    for st in states:
        st["_gap"] = gap
    return best


def sheet_state(ir, result):
    H = np.array(result["H_w_to_world"]) if result.get("H_w_to_world") is not None else None
    bp = ir.base_pts
    if len(bp) > 6000:
        bp = bp[:: len(bp) // 6000]
    return dict(page=ir.page, status=result.get("status"), H=H, base_pts=bp, frame_w=ir.frame_w, unit_m=ir.unit_m,
                scale_hint=ir.scale_hint, matchlines=matchlines(ir), texts=ir.map_texts, kind=ir.kind,
                is_schematic=ir.is_schematic, non_plan=bool(getattr(ir, "non_plan", "")), placed_by="own street names"
                if result.get("status") == "located" else None)


class _Lite:                                              # what locate's helpers read from a sheet
    def __init__(self, st):
        self.base_pts, self.frame_w = st["base_pts"], st["frame_w"]


def _inliers(X, tree, tol=3.0):
    d, _ = tree.query(X, distance_upper_bound=tol)
    return float(np.isfinite(d).mean())


def place_from(R, placed, st, log=None, side_placed=None, fixed_along=False):
    """Try to place sheet `st` from its placed neighbour. Returns dict(H, inl, cov, lc, ...) or None.

    The match-line labels sit at fixed places on the paper, while each sheet's view is turned to follow the road,
    so the two sheets share a point (where the road meets the match line) but not a direction. The search is over
    rotation about that point and a sideways offset; the fit to the road decides."""
    s = decompose_similarity(placed["H"])[0]
    psi_i = decompose_similarity(placed["H"])[1]
    best = None
    if len(st["base_pts"]) < 50:
        return None
    bp = st["base_pts"][:: max(1, len(st["base_pts"]) // 2500)]
    ci, si = math.cos(psi_i), math.sin(psi_i)
    Ri = np.array([[ci, -si], [si, ci]])
    for mi in placed["matchlines"]:
        if side_placed and mi["side"] != side_placed:
            continue                                     # only the match line that faces the sheet being placed
        n_w = Ri @ mi["n"]                               # into the placed sheet
        Pw = apply(placed["H"], [mi["p"]])[0] - placed.get("_gap", 0.0) * n_w
        for mj in st["matchlines"]:
            if side_placed and mj["side"] != OPPOSITE[side_placed]:
                continue
            psi0 = math.atan2(-n_w[1], -n_w[0]) - math.atan2(mj["n"][1], mj["n"][0])
            H0 = similarity(s, psi0, Pw - s * (np.array([[math.cos(psi0), -math.sin(psi0)], [math.sin(psi0), math.cos(psi0)]]) @ mj["p"]))
            bnds = locate.frame_bounds(H0, st["frame_w"], st["base_pts"], margin=260.0)
            for mode in ("casing", "centre"):
                Q = locate.reference_points(R, bnds, mode)
                if len(Q) < 50:
                    continue
                tree = cKDTree(Q)
                grid = []
                for dpsi in np.radians(np.arange(-44.0, 44.1, 2.0)):
                    psi = psi0 + dpsi
                    c, sn = math.cos(psi), math.sin(psi)
                    Rj = np.array([[c, -sn], [sn, c]])
                    X0 = (s * (Rj @ (bp - mj["p"]).T)).T + Pw          # pivot on the shared point
                    d_w = Rj @ np.array([math.cos(mj["ang"]), math.sin(mj["ang"])])   # along the new sheet's match line
                    for o in np.arange(-48.0, 48.1, 4.0):
                        grid.append((_inliers(X0 + o * d_w, tree), psi, o, d_w))
                sc = np.array([g[0] for g in grid])
                k = int(np.argmax(sc))
                _, psi, o, d_w = grid[k]
                c, sn = math.cos(psi), math.sin(psi)
                Rj = np.array([[c, -sn], [sn, c]])
                H1 = similarity(s, psi, Pw + o * d_w - s * (Rj @ mj["p"]))
                # the shared point is only roughly shared (sheets overlap a little): slide along the road as far as
                # side streets and driveways can pin it; a flat score leaves it where the match line put it
                X1 = apply(H1, bp)
                n_j = Rj @ mj["n"]
                sl = np.arange(-54.0, 54.1, 6.0)
                ss = [_inliers(X1 + a * n_j, tree) for a in sl]
                ka = int(np.argmax(ss))
                if not fixed_along and ss[ka] > ss[len(sl) // 2] + 0.04:
                    H1 = similarity(s, psi, H1[:2, 2] + sl[ka] * n_j)
                H2, inl, med, d = locate.icp(st["base_pts"], H1, Q, tree, iters=12, schedule=(5, 4, 3, 2.5), scale=s)
                slide = float(np.hypot(*(apply(H2, [mj["p"]])[0] - apply(H1, [mj["p"]])[0])))
                turn = abs(math.degrees(math.remainder(decompose_similarity(H2)[1] - psi, 2 * math.pi)))
                if slide > (3 if fixed_along else 12) or turn > 5:
                    H2, inl = H1, float(sc[k])
                cov = locate.reference_coverage(Q, H2, _Lite(st))
                score = inl + 0.5 * cov
                peak = float(sc[k] - np.median(sc))       # a flat score means nothing pinned the pose
                cand = dict(H=H2, inl=inl, cov=cov, score=score, peak=peak, mode=mode)
                if best is None or score > best["score"]:
                    best = cand
    if best is None:
        return None
    obs = locate.street_observations(R, st["texts"])
    # side streets pin the position along the road: move each side-street name onto its street
    try:
        from .refmap import has_name
        from shapely.geometry import Point
        import shapely
        H = best["H"]
        psi = decompose_similarity(H)[1]
        P = apply(H, [[o["text"].cx, o["text"].cy] for o in obs]) if obs else []
        shifts = []
        for o, pw in zip(obs, P):
            roads = R.roads_in((pw[0] - 90, pw[1] - 90, pw[0] + 90, pw[1] + 90), margin=0)
            sel = roads[has_name(roads, locate.match_names(o, 1))]
            if not len(sel):
                continue
            g = shapely.union_all(sel.geometry.values)
            q = shapely.ops.nearest_points(g, Point(*pw))[0]
            v = np.array([q.x - pw[0], q.y - pw[1]])
            if 4 < np.hypot(*v) < 80:
                # direction of the street at that point against the label's own direction: a label lying along
                # the street it names
                shifts.append(v)
        if shifts and not fixed_along:
            v = np.median(np.array(shifts), 0)
            H2 = H.copy()
            H2[:2, 2] += v
            lc0 = locate.label_consistency(R, obs, H, tol=14.0)
            lc1 = locate.label_consistency(R, obs, H2, tol=14.0)
            if lc1 > lc0:
                best["H"], best["snapped_m"] = H2, float(np.hypot(*v))
    except Exception:
        pass
    best["lc"] = locate.label_consistency(R, obs, best["H"], tol=60.0) if obs else None   # loose: refined afterwards
    best["n_obs"] = len(obs)
    return best


def accept(c, stationing_agrees=False):
    if c is None:
        return False
    if max(c["inl"], c["cov"]) < 0.35 or c["cov"] < 0.3 or c["peak"] < 0.08:
        return False
    if c["lc"] is not None and c["n_obs"] >= 2 and c["lc"] < 0.5:
        # its own street names contradict the placement - unless the stationing written across the join agrees
        # with it and at least one name is on its street (the others are then misreads: "Highway 1" for 16)
        return bool(stationing_agrees and c["lc"] >= 0.25)
    return True


def station_gap_agrees(a, b, Hb, tol=40.0):
    """Does placing sheet b at Hb beside placed sheet a agree with the stationing? The two station marks nearest
    each other in station, one on each sheet: straight-line ground distance against the written one."""
    ma, mb = station_marks(a.get("texts")), station_marks(b.get("texts"))
    if not ma or not mb or a.get("H") is None:
        return False
    pairs = sorted(((p, q) for p in ma for q in mb), key=lambda pq: abs(pq[0][2] - pq[1][2]))[:4]
    n_ok = 0
    for p, q in pairs:                                   # one of a sheet's marks may be a misread: two must agree
        D = abs(p[2] - q[2]) * 0.3048
        if 15 <= D <= 300:
            d = float(np.hypot(*(apply(a["H"], [p[:2]])[0] - apply(Hb, [q[:2]])[0])))
            n_ok += abs(d - D) <= tol
    return n_ok >= min(2, len(pairs))


def chain(R, states, log=None, max_run=60):
    """Place unplaced sheets from placed neighbours, outward in both directions. Returns the number placed."""
    log = log if log is not None else []
    n = 0
    nxt = prepare(states)
    if nxt is None:
        return 0
    for direction in (1, -1):
        idx = range(len(states)) if direction == 1 else range(len(states) - 1, -1, -1)
        run = 0
        for i in idx:
            j = i + direction
            if not (0 <= j < len(states)):
                continue
            a, b = states[i], states[j]
            if a["H"] is None or a["status"] != "located":
                continue
            run = run + 1 if a.get("placed_by") == "adjoining sheet" else 0
            if b["status"] == "located" or b["non_plan"] or b["is_schematic"] or not b["matchlines"] or run >= max_run:
                continue
            c = place_from(R, a, b, side_placed=nxt if direction == 1 else OPPOSITE[nxt])
            if accept(c, c is not None and station_gap_agrees(a, b, c["H"])):
                b.update(H=c["H"], status="located", placed_by="adjoining sheet", snapped_m=c.get("snapped_m"), chain_fit=dict(
                    inliers=round(c["inl"], 2), coverage=round(c["cov"], 2), labels_on_street=c["lc"], from_page=a["page"]))
                n += 1
                log.append(f"sheet {b['page'] + 1}: placed from sheet {a['page'] + 1} at its match line "
                           f"(fit {c['inl']:.0%} / {c['cov']:.0%})")
            else:
                log.append(f"sheet {b['page'] + 1}: could not be placed from sheet {a['page'] + 1}"
                           + ("" if c is None else f" (fit {c['inl']:.0%} / {c['cov']:.0%}, peak {c['peak']:.2f}, labels {c['lc']})"))
    return n


def consensus_scale(states):
    """The scale the set is really drawn at (metres per W unit), from the sheets that placed themselves: the
    title block is sometimes wrong (a half-size plot still saying 1" = 100'). None if there is nothing to go on."""
    S = [(decompose_similarity(st["H"])[0], st.get("inl", 0.3)) for st in states if st["H"] is not None and st["status"] == "located"]
    if len(S) < 3:
        return None
    best = None
    for s0, _ in S:
        w = sum(q for s, q in S if abs(s / s0 - 1) < 0.04)
        if best is None or w > best[1]:
            best = (float(np.median([s for s, _ in S if abs(s / s0 - 1) < 0.04])), w)
    tot = sum(q for _, q in S)
    return best[0] if best[1] >= 0.45 * tot else None


def station_marks(texts):
    """Station labels on a sheet as (x, y, feet). Marks read from the drawing's own outlines are exact and are of
    the base map's stationing; where a sheet has them, typed or OCR'd look-alikes (redline cable footages, misreads)
    are left out."""
    C, G = [], []
    for t in texts or []:
        m = STA.match(t.text) or STA_OCR.match(t.text)
        if m:
            c = (float(t.cx), float(t.cy), float(int(m.group(1)) * 100 + int(m.group(2))))
            (G if getattr(t, "source", "") == "glyph" else C).append(c)
    return G or C


def _station_slider(states, nxt):
    """slide(j, i) -> (metres sheet j must move along its road for its stationing to meet sheet i's, road direction)
    or None; and each sheet's station marks. None when the set has too little stationing."""
    n = len(states)
    marks = [station_marks(st.get("texts")) if st["H"] is not None and st["status"] == "located" else [] for st in states]
    # one series along the set: drop marks far from the run of the others (a misread, another alignment)
    med = [(i, float(np.median([m[2] for m in ms]))) for i, ms in enumerate(marks) if ms]
    if len(med) < 3:
        return None
    I, S = np.array([a for a, _ in med], float), np.array([b for _, b in med])
    slopes = [(S[b] - S[a]) / (I[b] - I[a]) for a in range(len(I)) for b in range(a + 1, len(I))]
    k = float(np.median(slopes))
    b0 = float(np.median(S - k * I))
    if abs(k) < 50:
        return None
    marks = [[m for m in ms if abs(m[2] - (k * i + b0)) < 1.5 * abs(k)] for i, ms in enumerate(marks)]

    def slide(j, i):
        """How far (m) sheet j must move along its road for its stationing to meet sheet i's; None if unknown."""
        if not marks[i] or not marks[j]:
            return None
        Hi, Hj = states[i]["H"], states[j]["H"]
        side = nxt if i > j else OPPOSITE[nxt]
        ms = [m for m in states[j]["matchlines"] if m.get("side") == side] or states[j]["matchlines"]
        if not ms:
            return None
        psi = decompose_similarity(Hj)[1]
        if abs(math.remainder(psi - decompose_similarity(Hi)[1], 2 * math.pi)) > math.radians(50):
            return None                                  # the route turns a corner at this join: no straight line across it
        nw = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]]) @ np.asarray(ms[0]["n"], float)
        nw = nw / np.hypot(*nw)
        near = lambda M, ref: sorted(M, key=lambda m: abs(m[2] - ref))[:2]
        A = near(marks[i], np.median([m[2] for m in marks[j]]))
        B = near(marks[j], np.median([m[2] for m in marks[i]]))
        out = []
        for a in A:
            for b in B:
                D = abs(a[2] - b[2]) * 0.3048
                d0 = apply(Hj, [b[:2]])[0] - apply(Hi, [a[:2]])[0]
                al = float(d0 @ nw)
                perp2 = float(d0 @ d0) - al * al
                if D < 10 or D > 400 or perp2 > (D / 3) ** 2:
                    continue
                want = math.sqrt(D * D - perp2)
                out.append(min((want - al, -want - al), key=abs))
        return (float(np.median(out)), nw) if out else None

    return slide, marks


def station_outliers(states, nxt, tol=25.0):
    """Sheets whose placement contradicts the stationing: across a join between two placed sheets the ground
    distance between station marks is tens of metres from what the marks say. Of the two, the one without another
    join that agrees is blamed, else the one whose street-name fit was weaker. Returns indices."""
    ctx = _station_slider(states, nxt)
    if ctx is None:
        return []
    _, marks = ctx
    ok = lambda i: 0 <= i < len(states) and states[i]["H"] is not None and states[i]["status"] == "located"
    res = {}
    for i in range(len(states) - 1):
        if ok(i) and ok(i + 1) and marks[i] and marks[i + 1] and abs(math.remainder(
                decompose_similarity(states[i]["H"])[1] - decompose_similarity(states[i + 1]["H"])[1], 2 * math.pi)) \
                <= math.radians(50):
            # the two marks nearest each other in station: straight-line distance against the written one
            a, b = min(((a, b) for a in marks[i] for b in marks[i + 1]), key=lambda ab: abs(ab[0][2] - ab[1][2]))
            D = abs(a[2] - b[2]) * 0.3048
            if D <= 300:
                d = float(np.hypot(*(apply(states[i]["H"], [a[:2]])[0] - apply(states[i + 1]["H"], [b[:2]])[0])))
                res[i] = abs(d - D) if d > D else max(0.0, (D - d) - 0.15 * D)     # a bend shortens the straight line
    good = lambda i: any(res.get(k, 1e9) <= tol for k in (i - 1, i))
    bad = set()
    # a sheet turned end for end: its stations rise towards the sheets before it and fall towards those after
    G, C = {}, {}
    for i in range(len(states)):
        if ok(i) and marks[i]:
            W = apply(states[i]["H"], [m[:2] for m in marks[i]])
            C[i] = W.mean(0)
            lo, hi = int(np.argmin([m[2] for m in marks[i]])), int(np.argmax([m[2] for m in marks[i]]))
            if marks[i][hi][2] - marks[i][lo][2] >= 100 and np.hypot(*(W[hi] - W[lo])) > 5:
                G[i] = (W[hi] - W[lo]) / np.hypot(*(W[hi] - W[lo]))
    for i, g in G.items():
        votes = []
        for step in (-1, 1):
            n = next((i + step * k for k in (1, 2, 3) if i + step * k in C), None)
            if n is not None and np.hypot(*(C[n] - C[i])) > 30:
                votes.append((float((C[n] - C[i]) @ g) > 0) == (n > i))
        if votes and not any(votes):
            bad.add(i)
    for i, d in res.items():
        if d <= tol:
            continue
        a, b = i, i + 1
        if good(a) and not good(b):
            bad.add(b)
        elif good(b) and not good(a):
            bad.add(a)
        else:
            bad.add(a if states[a].get("inl", 0) < states[b].get("inl", 0) else b)
    return sorted(bad)


def station_adjust(states, nxt, log):
    """Slide sheets that were placed only from a neighbour along their road until the distance across each join
    equals the distance the stationing writes for it. Sheets that placed themselves from their own street names
    are left where they are, and the same sum is done across their joins as a check. Returns that check: the
    disagreements in metres between stationing and placement at joins between self-placed sheets."""
    ctx = _station_slider(states, nxt)
    if ctx is None:
        return []
    slide, marks = ctx
    own = [i for i, st in enumerate(states) if st["H"] is not None and st["status"] == "located" and not st.get("chain_only")]
    check = []
    for i in own:
        if i + 1 in own:
            r = slide(i + 1, i)
            if r:
                check.append(abs(r[0]))
                if abs(r[0]) > 15:
                    log.append(f"sheets {states[i]['page'] + 1} and {states[i + 1]['page'] + 1}: the stationing puts them "
                               f"{abs(r[0]):.0f} m nearer or further apart than they were placed")
    fixed = set(own)
    todo = [j for j, st in enumerate(states) if st.get("chain_only") and st["H"] is not None and st["status"] == "located"]
    todo.sort(key=lambda j: min([abs(j - i) for i in own] or [0]))
    for j in todo:
        rs = [r for r in (slide(j, i) for i in (j - 1, j + 1) if i in fixed) if r]
        if rs:
            d = float(np.mean([r[0] for r in rs]))
            if abs(d) < 80:
                H2 = states[j]["H"].copy()
                H2[:2, 2] += d * rs[0][1]
                states[j].update(H=H2, station_moved_m=round(abs(d), 1), placed_by="adjoining sheet and the stationing")
                if abs(d) >= 1:
                    log.append(f"sheet {states[j]['page'] + 1}: moved {abs(d):.0f} m along the road to agree with the "
                               f"stationing written across the join")
        fixed.add(j)
    if check:
        log.append(f"stationing against placement at {len(check)} joins between sheets that placed themselves: "
                   f"median {np.median(check):.1f} m, worst {max(check):.1f} m")
    return check


def station_scale(text_sets):
    """The set's scale (metres of ground per W unit) from the stationing written along the route. Two station
    labels on one sheet are a known number of feet apart on the ground and a measurable distance apart on the
    paper, whatever the title block says. text_sets: each sheet's texts. Returns (scale, pairs agreeing, pairs)
    or None when the labels are too few or do not agree."""
    r = []
    for texts in text_sets:
        C = station_marks(texts)
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                d = math.hypot(C[i][0] - C[j][0], C[i][1] - C[j][1])
                ds = abs(C[i][2] - C[j][2])
                if d > 150 and 20 < ds < 1500:
                    r.append(ds / d)                      # feet per W unit
    if len(r) < 6:
        return None
    r = np.array(r)
    best = max(r, key=lambda v: int((np.abs(r / v - 1) < 0.05).sum()))
    agree = np.abs(r / best - 1) < 0.05
    if agree.sum() < 5 or agree.sum() < 0.5 * len(r):
        return None
    return float(np.median(r[agree]) * 0.3048), int(agree.sum()), int(len(r))


def sequence_outliers(states, s):
    """Self-placed sheets that sit in the wrong place for their position in the run. A sheet a few numbers away
    must be a few sheet-lengths away. Returns indices to demote."""
    L = None
    for st in states:
        ms = {m["side"]: m for m in st["matchlines"]}
        for a, b in (("L", "R"), ("T", "B")):
            if a in ms and b in ms:
                L = s * float(np.hypot(*(np.asarray(ms[a]["p"]) - np.asarray(ms[b]["p"]))))
                break
        if L:
            break
    if not L:
        return [], None
    ctr = {}
    for i, st in enumerate(states):
        if st["H"] is not None and st["status"] == "located" and st["frame_w"] is not None:
            ctr[i] = apply(st["H"], [np.mean(st["frame_w"], 0)])[0]
    bad = []
    for i, c in ctr.items():
        sup = con = 0
        for j, d in ctr.items():
            if j == i or abs(j - i) > 5:
                continue
            dist = float(np.hypot(*(c - d)))
            k = abs(j - i)
            if 0.45 * k * L - 0.3 * L <= dist <= 1.25 * k * L + 0.4 * L:
                sup += 1
            else:
                con += 1
        if con > sup:
            bad.append(i)
    return bad, L


def join_outliers(states, nxt, L):
    """Placed sheets that do not meet either neighbour: two adjoining sheets share a match line, so their two
    match-line labels land close together on the map (within a fraction of a sheet length; the labels sit a little
    inside the cut). A sheet with a placed sheet on both sides and far from both is in the wrong place, or turned
    round. A sheet with only one placed neighbour is left alone: one bad join does not say which sheet is wrong."""
    if nxt is None or not L:
        return []
    gap = {}
    for i, (a, b) in enumerate(zip(states[:-1], states[1:])):
        if a["H"] is None or b["H"] is None or a["status"] != "located" or b["status"] != "located":
            continue
        ma = [m for m in a["matchlines"] if m["side"] == nxt]
        mb = [m for m in b["matchlines"] if m["side"] == OPPOSITE[nxt]]
        if ma and mb:
            gap[i] = float(np.hypot(*(apply(a["H"], [ma[0]["p"]])[0] - apply(b["H"], [mb[0]["p"]])[0])))
    thr = max(90.0, 0.5 * L)
    return [i for i in range(1, len(states) - 1) if gap.get(i - 1, 0.0) > thr and gap.get(i, 0.0) > thr]


def solve_set(R, irs, results, rerun, log=None):
    """Whole-set pass over a run of sheets already tried one by one.
    irs / results: per sheet, in order. rerun(ir) -> result places one sheet again (after its scale or prior changed).
    Returns the states; results are updated in place for sheets whose outcome changed."""
    log = log if log is not None else []
    states = [sheet_state(ir, res) for ir, res in zip(irs, results)]
    for st, res in zip(states, results):
        st["inl"] = res.get("inlier_frac") or 0.3
    # 1. one scale for the set
    s = consensus_scale(states)
    s_from = "the sheets that placed themselves"
    st_sc = station_scale([ir.map_texts for ir in irs if getattr(ir, "map_texts", None) is not None])
    if st_sc is not None:                                 # the drawing's own measurements outrank a fitted scale
        s, s_from = st_sc[0], f"the stationing written along the route ({st_sc[1]} of {st_sc[2]} label pairs agree)"
    if s is not None:
        n = 0
        for i, (ir, res, st) in enumerate(zip(irs, results, states)):
            if st["non_plan"] or st["is_schematic"] or not ir.unit_m:
                continue
            ok = st["H"] is not None and st["status"] == "located" and abs(decompose_similarity(st["H"])[0] / s - 1) < 0.04
            ir.scale_hint, ir.scale_locked = int(round(s / ir.unit_m)), True
            if not ok:
                res2 = rerun(ir)
                results[i] = res2
                states[i] = sheet_state(ir, res2)
                states[i]["inl"] = res2.get("inlier_frac") or 0.3
                n += 1
        log.append(f"set scale 1:{s / irs[0].unit_m:.0f} taken from {s_from}; {n} sheets tried again at it")
    else:
        located = [st for st in states if st["H"] is not None and st["status"] == "located"]
        if not located:
            return states
        s = float(np.median([decompose_similarity(st["H"])[0] for st in located]))
    # 2. sheets out of sequence are not trusted; 3. the gaps are filled from placed neighbours.
    # Done twice: a wrong sheet near the end of a run has too few placed neighbours to be caught until the gaps
    # beside it are filled, and by then the sheets placed from it are wrong with it.
    L = None
    for rnd in range(2):
        nxt = prepare(states)
        bad, L_ = sequence_outliers(states, s)
        L = L or L_
        bad = sorted(set(bad) | set(join_outliers(states, nxt, L)))
        if nxt and not rnd:
            try:                                           # a sheet the stationing contradicts (a strip turned end
                more = [i for i in station_outliers(states, nxt) if i not in bad]      # for end reads the same)
                for i in more:
                    log.append(f"sheet {states[i]['page'] + 1}: its position contradicts the stationing across the join")
                bad = sorted(set(bad) | set(more))
            except Exception:
                pass
        if rnd and not bad:
            break
        for i in bad:
            st = states[i]
            if st.get("placed_by") == "adjoining sheet":       # second look: placed from a neighbour that was itself wrong
                H0 = results[i].get("H_w_to_world")
                st.update(status=results[i].get("status"), H=np.array(H0) if H0 is not None else None, placed_by=None)
                st.pop("chain_fit", None)
                log.append(f"sheet {st['page'] + 1}: placed from its neighbour but out of sequence, withdrawn")
                continue
            st.update(status="uncertain", placed_by=None)
            results[i]["status"] = "uncertain"
            results[i].setdefault("notes", []).append("Placed away from the sheets either side of it in the set: not trusted.")
            log.append(f"sheet {st['page'] + 1}: out of sequence with its neighbours, set aside")
        chain(R, states, log)
    # then each filled sheet's own street names pin it
    for i, st in enumerate(states):
        if st["status"] != "located" or st.get("placed_by") != "adjoining sheet":
            continue
        ir = irs[i]
        c = apply(st["H"], [np.mean(ir.frame_w, 0) if ir.frame_w is not None else ir.base_pts.mean(0)])[0]
        ir.prior_xy = (float(c[0]), float(c[1]), 0.6 * (L or 200.0))
        res2 = rerun(ir)
        turn = None
        if res2.get("status") == "located":
            # a strip of straight road reads the same turned end for end: the street names cannot tell, the match
            # line can. Its own names may refine the position, not turn the sheet round.
            turn = abs(math.degrees(math.remainder(decompose_similarity(np.array(res2["H_w_to_world"]))[1]
                                                   - decompose_similarity(st["H"])[1], 2 * math.pi)))
        crosses = False
        if turn is not None and turn <= 30.0:
            # names along one road only cannot say where along it the sheet is: the neighbour and stationing do
            try:
                crosses = locate.names_cross(R, locate.street_observations(R, ir.map_texts), np.array(res2["H_w_to_world"]))
            except Exception:
                crosses = True
        if turn is not None and turn <= 30.0 and crosses:
            results[i] = res2
            st.update(H=np.array(res2["H_w_to_world"]), placed_by="adjoining sheet, then its own street names")
        else:
            st["chain_only"] = True
            if turn is not None and turn > 30.0:
                log.append(f"sheet {st['page'] + 1}: its own street names would turn it {turn:.0f} degrees from where the "
                           f"match line puts it; kept as placed from its neighbour")
            elif turn is not None:
                log.append(f"sheet {st['page'] + 1}: its street names all run along one road, so they do not fix it "
                           f"along that road; kept as placed from its neighbour")
    # 4. coordinates printed beside a handhole pin a strip sheet along its road better than anything else on it
    nxt = prepare(states)
    for st, ir in zip(states, irs):
        if st["H"] is None or st["status"] != "located":
            continue
        anchors = locate.geo_anchors(R, ir)
        ms = [m for m in st["matchlines"] if m["side"] == nxt]
        if not anchors or not ms:
            continue
        H = st["H"]
        psi = decompose_similarity(H)[1]
        n_w = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]]) @ ms[0]["n"]
        v = np.median([b - apply(H, [a])[0] for a, b in anchors], axis=0)
        along = float(np.dot(v, n_w))
        # the label sits an inch from its handhole and such coordinates are often only good to 15-25 m (they
        # disagree with the drawing's own written distances by that much): use them to catch a gross slip only
        if 40 < abs(along) < 150:
            H2 = H.copy()
            H2[:2, 2] += along * n_w
            st.update(H=H2, snapped_to_coords_m=round(abs(along), 1))
            log.append(f"sheet {st['page'] + 1}: moved {abs(along):.0f} m along the road onto the coordinates printed on it")
    # 5. the stationing written along the route fixes the gap across each join
    if nxt:
        try:
            station_adjust(states, nxt, log)
        except Exception as ex:
            log.append(f"stationing check skipped ({ex})")
    return states


# ---------------------------------------------------------------------------
# stationing: the distance in feet written along the route ("238+55" = 23,855 ft)
# ---------------------------------------------------------------------------
STA = re.compile(r"^\s*(\d{1,4})\s*\+\s*(\d{2})(?:\.\d+)?\s*$")
STA_OCR = re.compile(r"^\s*(\d{3,4})(\d{2})\s*$")          # OCR often drops the plus sign: "11940"


def station_fit(st, s, units_per_ft=0.3048):
    """Stationing along a strip sheet as a line: station_ft = sigma * k * x + b (x = W coordinate along the strip).
    The slope's size is known from the scale, so two agreeing labels are enough. Returns dict or None."""
    k = s / units_per_ft                                   # feet per W unit
    C = [(x, ft) for x, _, ft in station_marks(st["texts"])]
    if len(C) < 2:
        return None
    X = np.array([c[0] for c in C])
    S = np.array([c[1] for c in C])
    best = None
    for sigma in (1.0, -1.0):
        B = S - sigma * k * X
        for b in B:
            inl = np.abs(B - b) < 15.0
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), sigma, float(np.median(B[inl])))
    if best[0] < 2:
        return None
    return dict(n=best[0], sigma=best[1], b=best[2], k=k)


def station_at(fit, x):
    return fit["sigma"] * fit["k"] * x + fit["b"]


def rechain_by_station(R, states, s, start, nxt, anchors=None, log=None):
    """Place a run of strip sheets outward from `start` (already placed), stepping by the stationing written on
    the sheets: the gap between two sheets is the difference between the stations at their match lines, so each
    step is as good as the drawing's own measurements. `anchors`: {index: [(W point, world point)]} printed
    coordinates to snap to, along the road only. Returns indices placed."""
    log = log if log is not None else []
    fits = [station_fit(st, s) if st.get("texts") is not None and len(st.get("base_pts", [])) else None for st in states]
    placed = [start]

    def snap(i):
        if not anchors or i not in anchors or states[i]["H"] is None:
            return
        H = states[i]["H"]
        psi = decompose_similarity(H)[1]
        ms = [m for m in states[i]["matchlines"] if m["side"] == nxt]
        if not ms:
            return
        n_w = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]]) @ ms[0]["n"]
        v = np.median([b - apply(H, [a])[0] for a, b in anchors[i]], axis=0)
        H2 = H.copy()
        H2[:2, 2] += np.dot(v, n_w) * n_w                  # along the road only: the label sits beside its handhole
        states[i]["H"] = H2
        states[i]["snapped_to_coords"] = True

    snap(start)
    for direction in (1, -1):
        i = start
        while 0 <= i + direction < len(states):
            j = i + direction
            a, b = states[i], states[j]
            if b.get("non_plan") or not b["matchlines"] or not len(b.get("base_pts", [])):
                break
            side = nxt if direction == 1 else OPPOSITE[nxt]
            gap = None
            if fits[i] and fits[j]:
                ma = [m for m in a["matchlines"] if m["side"] == side]
                mb = [m for m in b["matchlines"] if m["side"] == OPPOSITE[side]]
                if ma and mb:
                    d_ft = station_at(fits[j], mb[0]["p"][0]) - station_at(fits[i], ma[0]["p"][0])
                    # stations rise or fall along the paper; the ground between the sheets is the unsigned sense
                    # that points away from sheet a
                    sense = fits[i]["sigma"] * (1.0 if side == "R" else -1.0)
                    gap = sense * d_ft * 0.3048
                    if abs(gap) > 120:                     # a station equation or a misread: fall back
                        gap = None
            a2 = dict(a, _gap=gap if gap is not None else a.get("_gap", 0.0))
            c = place_from(R, a2, b, side_placed=side, fixed_along=gap is not None)
            if c is None or max(c["inl"], c["cov"]) < 0.3:
                log.append(f"sheet {b['page'] + 1}: stationing step from sheet {a['page'] + 1} did not fit the road")
                break
            b.update(H=c["H"], status="located", placed_by="adjoining sheet and stationing" if gap is not None
                     else "adjoining sheet", station_gap_m=gap)
            snap(j)
            placed.append(j)
            i = j
    return placed
