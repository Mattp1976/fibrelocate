"""Locating a drawing on the map, in three steps.

1. Coarse  - which town/street cluster? Street labels are matched against the
             gazetteer; ambiguous names ("High Street": 288 in this square) are resolved
             by co-occurrence (the streets on one sheet must be near each other), with a
             bonus near any place name in the title block.
2. Anchor  - a generalised Hough transform: every street label must lie on its street
             and run along it. Each label votes for rotations and translations; the
             pose where most labels agree wins.
3. Refine  - robust ICP between the drawing's base-map linework and the reference
             (kerb-line model + buildings, or centrelines), similarity transform, then a
             projective fit for scans.
"""
from __future__ import annotations

import math
import re

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter, gaussian_filter1d
import shapely
from shapely.geometry import box, Point

from .geom import apply, similarity, fit_similarity, fit_homography, angdiff_pi, decompose_similarity
from .refmap import sample_lines, norm_name, has_name

NON_STREET = re.compile(r"^(?:NORTH|N)\.?$|^(LEGEND|KEY|SCALE|DATE|REV|CLIENT|PROJECT|TITLE|DRAWING|AREA|LOCATION|SITE|MATCH ?LINE|"
                        r"STA|STATION|SHEET|PERMIT|PROPOSED|EXISTING|GRAPHIC SCALE|HORIZONTAL|VERTICAL)\b"
                        r"|^[A-Z .'-]+,\s*[A-Z]{2}\.?$", re.I)          # "DENVER, CO": a city and state, not a street
# drawing vocabulary that must never be read as a place (CLIENT ~ Clent, SCALE ~ Scales, TITLE ~ Titley, Chamber ~ Camber)
SHEET_WORDS = {"CLIENT", "PROJECT", "TITLE", "SCALE", "DATE", "REV", "REVISION", "DRAWING", "DRAWING NO", "DRAWN", "CHECKED",
               "APPROVED", "AREA", "LOCATION", "SITE", "LEGEND", "KEY", "NORTH", "SHEET", "STATUS", "NOTES", "PHASE",
               "DESIGN", "LOW LEVEL DESIGN", "HIGH LEVEL DESIGN", "AS BUILT", "AS BUILT RECORD", "SCHEMATIC", "CABINET",
               "CHAMBER", "POLE", "JOINT", "CLOSURE", "DUCT", "CABLE", "ROUTE", "OVERHEAD", "UNDERGROUND", "SPLICE",
               "DISTRIBUTION", "BASE MAPPING", "COPYRIGHT", "CROWN", "CONTAINS", "UNITS", "METRES", "MILES",
               # US drawing vocabulary
               "MATCH LINE", "MATCHLINE", "STATION", "PERMIT", "ENGINEER", "CONTRACTOR", "PREPARED", "PREPARED FOR",
               "PREPARED BY", "OWNER", "JOB", "JOB NO", "WORK ORDER", "PROPOSED", "EXISTING", "AERIAL", "STRAND",
               "CONDUIT", "BORE", "DIRECTIONAL BORE", "HANDHOLE", "VAULT", "PEDESTAL", "TERMINAL", "FIBER", "FIBRE",
               "FEET", "FOOT", "INCH", "GRAPHIC SCALE", "UTILITY", "RIGHT OF WAY", "EDGE OF PAVEMENT", "CURB",
               "CALL BEFORE YOU DIG", "ONE CALL", "SHEET INDEX", "CONSTRUCTION", "PLAN", "PLAN VIEW", "DETAIL"}


def _is_sheet_word(text):
    from .vision import classify_label
    n = norm_name(text) or ""
    if n in SHEET_WORDS or any(w in n.split() for w in ("COPYRIGHT", "OPENDATA", "CROWN")):
        return True
    return classify_label(text, "point") is not None or classify_label(text, "line") is not None
from .regions import US_STATES as _USS
_US_STATE_NAMES = {v[1].upper(): k for k, v in _USS.items()}
ID_LIKE = re.compile(r"^[A-Z]{1,4}[- ]?\d{2,5}$|^[A-Z]{1,4}\d{0,3}-[A-Z]{0,2}\d{2,5}[A-Z]?$|^[A-Z]{1,4}\d{1,3}-\w{2,6}$", re.I)     # "MH-204", "SC1-H011A"
# construction notes on telecom drawings: never a street ("SPLICE POINT" ~ Price Point, "TEST STATION" ~ West Station)
ANNOTATION = re.compile(r"\b(SPLICE|TEST STATION|PULL|REEL|COIL|SLACK|HAND ?HOLE|HH|CONDUIT|INNERDUCTS?|BORE|EXCAVATE|"
                        r"INTERCEPT|FOC|MARKER|PEDESTAL|RISER|LASH|DOWN GUY|HDPE|PVC)\b|\b\d{1,4}F\b", re.I)


def street_observations(R, texts):
    obs, seen = [], {}
    # the title of a detail drawn beside the map ("KNOB OAK LN." over "NOT TO SCALE") names a street but is not on it
    nts = [t for t in texts if re.search(r"NOT\s+TO\s+SCALE|\bN\.?T\.?S\.?\b", t.text, re.I)]
    # a house number written on the line above a street name ("20415" over "E 55TH PL") makes the pair an address:
    # it sits on its parcel, not on the street
    house = [t for t in texts if re.fullmatch(r"\s*\d{2,6}\s*", t.text) and abs(math.sin(t.angle)) < 0.2]
    for t in texts:
        if any(n is not t and math.hypot(n.cx - t.cx, n.cy - t.cy) < 2.5 * max(t.size, n.size) + 0.15 * t.length for n in nts):
            continue
        if getattr(t, "source", "") == "route-ocr":     # quantities read along cables are not street names
            continue
        s = t.text.strip()
        s = re.sub(r"\s*\(\s*\d{1,3}\s*(?:'|FT\.?)?\s*(?:R\.?/?O\.?/?W\.?|WIDE)?\s*\)\s*$", "", s, flags=re.I)   # "DELAWARE ST(50')": its width
        s2 = re.sub(r"\s*\([^()]{2,40}\)\s*$", "", s)           # "MAXWELL PL(CITY OF DENVER)", "N PICADILLY RD (ASPHALT)"
        if s2 != s and sum(c.isalpha() for c in s2) >= 4:
            s = s2
        addr = re.match(r"^\d{1,6}\s+((?:\d+(?:ST|ND|RD|TH)\b|[A-Z])[A-Z0-9 .']{3,})$", s, re.I)
        if addr and re.search(r"\b(ST|STREET|AVE|AVENUE|RD|ROAD|DR|DRIVE|LN|LANE|CT|COURT|BLVD|WAY|PL|PLACE|CIR|TRL|PKWY|HWY)\b",
                              addr.group(1), re.I):
            s = addr.group(1)                            # "10957 BUCHANAN RD NE": a parcel's address names its street
        else:
            addr = None
        if addr is None and house and abs(math.sin(t.angle)) < 0.2 and any(
                abs(n.cx - t.cx) < 0.5 * max(t.length, n.length) + t.size and 0.6 * t.size < (n.cy - t.cy) < 2.4 * t.size
                and abs(n.size - t.size) < 0.3 * t.size for n in house):
            addr = True
        letters = sum(c.isalpha() for c in s)
        nn = (norm_name(s.strip("()[]. ")) or "")
        if s.strip().startswith("(") and s.strip().endswith(")"):
            continue                                     # "(CONCRETE)", "(ASPHALT)": a note under a street name
        if letters < 4 or ID_LIKE.match(s) or NON_STREET.match(s) or ANNOTATION.search(s) or nn in SHEET_WORDS \
                or nn in GENERIC_WORDS or (R.region == "us" and (R.norm(s) or "") in GENERIC_WORDS):
            continue
        if R.region == "us" and (_US_STATE_NAMES.get(s.upper().strip(" .,")) or re.search(r"\b(COUNTY|PARISH|BOROUGH)\s*$", s, re.I)):
            continue                                   # title-block geography, not a street label
        m = R.match_street(s, limit=3, cutoff=84)
        # a near-miss match is only trusted for a wordy name with no numbers in it ("(2-LANE)" is not "2ND LANE",
        # "MEDIAN" is not "MERIDIAN")
        if any(c.isdigit() for c in s) or letters < 9:
            # (the direction-prefixed forms of a name that matched outright stay: "LISBON ST" is "N LISBON ST" here)
            sure = [x[0] for x in m if x[1] >= 97]
            m = [x for x in m if x[1] >= 97 or (x[1] == 96.0 and any(x[0].endswith(" " + b) for b in sure))]
        else:
            m = [x for x in m if x[1] >= 97 or not any(c.isdigit() for c in x[0])]
        if not m:
            continue
        # an exact name match makes the near-miss alternatives noise; otherwise keep close runners-up
        # (the direction-prefixed forms of an exact match, scored 96, are the same street name and stay)
        m = [x for x in m if x[1] >= (100 if m[0][1] >= 99.5 else m[0][1] - 4) or (x[1] == 96.0 and x[0].endswith(m[0][0]))]
        top = m[0][0]
        if top in seen:                        # same street labelled twice: keep both positions but one vote
            seen[top].append(t)
            obs.append(dict(text=t, matches=m, dup=True, address=bool(addr)))
            continue
        seen[top] = [t]
        obs.append(dict(text=t, matches=m, dup=False, address=bool(addr)))
    return obs


def place_observations(R, lines, hints=None):
    """Town / village names and postcodes from the title block (and any user hint)."""
    out = []
    for h in (hints or []):
        for p in R.match_postcodes(h, hint=True):
            out.append(dict(name=p["pc"], score=100.0, x=p["x"], y=p["y"], kind="postcode", weight=3.0))
        for name, sc in R.match_place(h, limit=2, cutoff=88):
            for _, p in R.place_points(name).head(6).iterrows():
                out.append(dict(name=name, score=sc, x=p["x"], y=p["y"], kind="hint", weight=2.0))
    for line in lines:
        for p in R.match_postcodes(line):
            out.append(dict(name=p["pc"], score=100.0, x=p["x"], y=p["y"], kind="postcode", weight=2.0))
        if _is_sheet_word(line):
            continue
        s = re.sub(r"^[A-Z ]{3,12}:\s*", "", line.strip(), flags=re.I)
        frags = [s] + re.split(r"[-,/|()]+", s)
        for f in frags:
            f = f.strip()
            if len(f) < 4 or _is_sheet_word(f):
                continue
            for name, sc in R.match_place(f, limit=2, cutoff=95 if len(f) < 9 else 90):
                for _, p in R.place_points(name).head(12).iterrows():
                    out.append(dict(name=name, score=sc, x=p["x"], y=p["y"], kind="place", weight=1.2))
    return out


def coarse_candidates(R, obs, places, max_cands=4):
    """Return candidate areas [(x, y, support, n_labels)] ranked by support."""
    lab_inst = []
    for o in obs:
        if o["dup"]:
            continue
        iids, scs = [], []
        for name, sc in o["matches"]:
            for iid in R.name_to_iids.get(name, []):
                iids.append(iid)
                scs.append(sc / 100.0)
        if iids:
            b = R.S_b[iids]
            w = 1.0 / (1.0 + math.log(1 + len(set(iids))))
            lab_inst.append(dict(b=b, sc=np.array(scs), w=w, iids=iids))
    centres = []
    for li in lab_inst:
        centres.append(np.c_[(li["b"][:, 0] + li["b"][:, 2]) / 2, (li["b"][:, 1] + li["b"][:, 3]) / 2])
    for p in places:
        centres.append(np.array([[p["x"], p["y"]]]))
    if not centres:
        return []
    C = np.unique(np.round(np.vstack(centres), 0), axis=0)
    support = np.zeros(len(C))
    nlab = np.zeros(len(C))
    for li in lab_inst:
        b = li["b"]
        dx = np.maximum(0, np.maximum(b[None, :, 0] - C[:, None, 0], C[:, None, 0] - b[None, :, 2]))
        dy = np.maximum(0, np.maximum(b[None, :, 1] - C[:, None, 1], C[:, None, 1] - b[None, :, 3]))
        d = np.hypot(dx, dy)
        near = (d < 650) * li["sc"][None, :]
        best = near.max(1)
        support += li["w"] * best
        nlab += best > 0
    # places / postcodes boost areas the sheet's own streets agree with; they only stand alone if no street matched
    gate = np.minimum(1.0, nlab / 2.0) if lab_inst else np.ones(len(C))
    for p in places:
        d = np.hypot(C[:, 0] - p["x"], C[:, 1] - p["y"])
        rad = 400.0 if p.get("kind") == "geo" else (R.postcode_radius if p.get("kind") == "postcode" else R.place_radius)
        g = np.ones(len(C)) if p.get("kind") in ("hint", "geo") else gate
        support += g * p.get("weight", 1.2) * np.exp(-(d / rad) ** 2) * (p["score"] / 100)
    order = np.argsort(-support)
    out = []
    for i in order:
        if support[i] <= 0:
            break
        if all(np.hypot(*(C[i] - np.array(o[:2]))) > 1200 for o in out):
            out.append((float(C[i, 0]), float(C[i, 1]), float(support[i]), int(nlab[i])))
        if len(out) >= max_cands:
            break
    return out


def _label_samples(roads, o):
    names = [n for n, _ in o["matches"]]
    sel = roads[has_name(roads, names)]
    if len(sel) == 0:
        return None
    pts, dirs = sample_lines(sel.geometry.values, step=2.5)
    if len(pts) == 0:
        return None
    return pts, np.mod(np.arctan2(dirs[:, 1], dirs[:, 0]), math.pi)


def address_anchor(R, obs, centre, scales, radius=1100.0, cell=20.0):
    """Hypotheses for a map whose labels are parcel addresses ("10957 BUCHANAN RD NE"): each sits a lot's depth
    from its street and is written level whatever way the street runs, so the label-on-street vote does not apply.
    Such maps are GIS exports drawn north up: vote the offset only, coarsely, one vote per street name per cell."""
    A = [o for o in obs if o.get("address")]
    if len(A) < 8 or len({o["matches"][0][0] for o in A}) < 3:
        return []
    roads = R.roads_in((centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius), margin=300)
    L = []
    for o in A:
        smp = _label_samples(roads, o)
        if smp is not None:
            L.append((np.array([o["text"].cx, o["text"].cy]), smp[0][::4], o["matches"][0][0]))
    if len({n for _, _, n in L}) < 3:
        return []
    ext = radius + 1500
    nb = int(2 * ext / cell)
    hyps = []
    for sc in scales:
        per_name = {}
        for p_, pts, nm in L:
            t = pts - sc * p_
            ij = np.floor((t - (np.array(centre) - ext)) / cell).astype(int)
            ij = np.unique(ij[(ij >= 0).all(1) & (ij < nb).all(1)], axis=0)
            g = per_name.setdefault(nm, np.zeros((nb, nb), np.float32))
            if len(ij):
                np.add.at(g, (ij[:, 1], ij[:, 0]), 1.0)
        # a name counts by the share of its labels that agree (max 1), smoothed over the lot depth either side
        tot = np.zeros((nb, nb), np.float32)
        cnt = {nm: sum(1 for _, _, n in L if n == nm) for nm in per_name}
        for nm, g in per_name.items():
            tot += np.minimum(uniform_filter(g, size=7, mode="constant") * 49 / cnt[nm], 1.0)
        k = int(np.argmax(tot))
        iy, ix = divmod(k, nb)
        if tot[iy, ix] < 3:
            continue
        t = np.array(centre) - ext + (np.array([ix, iy]) + 0.5) * cell
        hyps.append(dict(s=sc, psi=0.0, t=t, support=float(tot[iy, ix]) * 2, nlab=int(round(float(tot[iy, ix]))),
                         H=similarity(sc, 0.0, t), geo=True))
    return hyps


def hough_anchor(R, obs, centre, scales, radius=1100.0, cell=6.0, ang_tol_deg=12.0):
    """Vote for (scale, rotation, translation) mapping W -> world. Returns ranked hypotheses."""
    L = []
    area_roads = R.roads_in((centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius), margin=300)
    for o in obs:
        smp = _label_samples(area_roads, o)
        if smp is None:
            continue
        nm = o["matches"][0][0]
        n_inst = len(R.name_to_iids.get(nm, []))
        w = 1.0 / (1.0 + 0.5 * math.log(1 + n_inst))
        L.append(dict(p=np.array([o["text"].cx, o["text"].cy]), th=o["text"].angle % math.pi, pts=smp[0], ang=smp[1],
                      w=w * (0.5 if o["dup"] else 1.0), name=nm))
    if len(L) < 2:
        return []
    # rotation histogram (1-degree bins over [0, pi))
    hist = np.zeros(180)
    for l in L:
        a = np.mod(l["ang"] - l["th"], math.pi)
        h, _ = np.histogram(a, bins=180, range=(0, math.pi))
        if h.sum():
            hist += l["w"] * np.minimum(h / h.sum() * 12, 1.0)
    hs = gaussian_filter1d(hist, 2.0, mode="wrap")
    peaks = []
    for _ in range(4):
        k = int(np.argmax(hs))
        if hs[k] <= 0:
            break
        peaks.append(math.radians(k + 0.5))
        for d in range(-8, 9):
            hs[(k + d) % 180] = 0
    hyps = []
    tol = math.radians(ang_tol_deg)
    for s in scales:
        for pk in peaks:
            for psi in (pk, pk + math.pi):
                c, n = math.cos(psi), math.sin(psi)
                Rm = np.array([[c, -n], [n, c]])
                ext = radius + 1500
                nb = int(2 * ext / cell)
                grid = np.zeros((nb, nb), np.float32)
                cand_lists = []
                for li, l in enumerate(L):
                    ok = angdiff_pi(l["ang"], l["th"] + psi) < tol
                    if not ok.any():
                        cand_lists.append(None)
                        continue
                    t = l["pts"][ok] - s * (Rm @ l["p"])
                    ij = np.floor((t - (np.array(centre) - ext)) / cell).astype(int)
                    good = (ij >= 0).all(1) & (ij < nb).all(1)
                    ij = np.unique(ij[good], axis=0)
                    if len(ij):
                        np.add.at(grid, (ij[:, 1], ij[:, 0]), l["w"])
                    cand_lists.append(t[good])
                g2 = uniform_filter(grid, size=3, mode="constant") * 9
                k = int(np.argmax(g2))
                iy, ix = divmod(k, nb)
                peak = np.array(centre) - ext + (np.array([ix, iy]) + 0.5) * cell
                # refine translation with supporting candidates; count supporting labels
                sup_pts, nsup, wsum = [], 0, 0.0
                for l, tl in zip(L, cand_lists):
                    if tl is None or len(tl) == 0:
                        continue
                    d = np.hypot(*(tl - peak).T)
                    j = np.argmin(d)
                    if d[j] < 2 * cell:
                        sup_pts.append(tl[j])
                        nsup += 1
                        wsum += l["w"]
                if nsup == 0:
                    continue
                tt = np.mean(sup_pts, 0)
                hyps.append(dict(s=s, psi=psi % (2 * math.pi), t=tt, support=wsum, nlab=nsup, H=similarity(s, psi, tt)))
    hyps.sort(key=lambda h: (-h["support"], -h["nlab"]))
    # dedupe near-identical hypotheses
    out = []
    for h in hyps:
        if all(not (abs(h["s"] / o["s"] - 1) < 0.03 and abs(math.remainder(h["psi"] - o["psi"], 2 * math.pi)) < 0.05
                    and np.hypot(*(h["t"] - o["t"])) < 25) for o in out):
            out.append(h)
        if len(out) >= 6:
            break
    return out


# ---------------------------------------------------------------------------
def reference_points(R, bounds, mode, step=1.0):
    if mode == "casing":
        lines = R.casing_lines(bounds) + R.building_lines(bounds)
    else:
        r = R.roads_in(bounds)
        lines = list(r.geometry.values)
    pts, _ = sample_lines(lines, step=step)
    return pts


def paired_fraction(X, lo=3.0, hi=22.0, n=1200):
    """Share of base-map points with a parallel partner line 3-22 m away. Kerb-line base maps come in pairs
    (both sides of the road, 6-20 m apart); centreline base maps (high-level designs) do not. Fitting centrelines to the kerb
    model can lock onto one kerb, half a road-width out, so centreline drawings use the centreline model only."""
    if len(X) < 60:
        return 1.0
    sel = X[np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)]
    tree = cKDTree(X)
    paired = 0
    for p in sel:
        near = X[tree.query_ball_point(p, 2.5)]
        if len(near) < 3:
            continue
        c = near - near.mean(0)
        u = np.linalg.svd(c, full_matrices=False)[2][0]           # local direction
        cand = X[tree.query_ball_point(p, hi)]
        v = cand - p
        dist = np.hypot(v[:, 0], v[:, 1])
        perp = np.abs(v @ np.array([-u[1], u[0]]))
        along = np.abs(v @ u)
        if np.any((dist >= lo) & (perp >= 0.8 * dist) & (along < 0.6 * dist)):
            paired += 1
    return paired / len(sel)


def _rotate_about(H, c, deg):
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    T1 = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1.0]])
    T2 = np.array([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1.0]])
    return T2 @ R @ T1 @ H


def icp(P, H0, Q, tree, model="similarity", iters=45, schedule=(16, 12, 9, 7, 5, 4, 3.5, 3, 2.5), scale=None):
    H = H0.copy()
    probe = P[np.linspace(0, len(P) - 1, min(len(P), 50)).astype(int)]
    for k in range(iters):
        dmax = schedule[min(k // 4, len(schedule) - 1)]
        X = apply(H, P)
        d, j = tree.query(X, distance_upper_bound=dmax)
        ok = np.isfinite(d)
        if ok.sum() < 25:
            break
        r = d[ok] / dmax
        w = (1 - r ** 2) ** 2
        if model == "similarity":
            Hn = fit_similarity(P[ok], Q[j[ok]], w, scale=scale)
        else:
            Hn = fit_homography(P[ok], Q[j[ok]], w)
        move = np.hypot(*(apply(Hn, probe) - apply(H, probe)).T).max()
        H = Hn
        if k > 12 and move < 0.02:
            break
    X = apply(H, P)
    d, _ = tree.query(X, distance_upper_bound=6.0)
    fin = np.isfinite(d)
    inl3 = float((d < 3.0).mean()) if len(d) else 0.0
    med = float(np.median(d[fin])) if fin.any() else 99.0
    return H, inl3, med, d


def frame_bounds(H, frame_w, base_pts, margin=90.0):
    if frame_w is not None:
        X = apply(H, frame_w)
    elif len(base_pts):
        X = apply(H, base_pts[:: max(1, len(base_pts) // 500)])
    else:
        X = apply(H, [[0.0, 0.0]])
    x0, y0 = X.min(0) - margin
    x1, y1 = X.max(0) + margin
    return (x0, y0, x1, y1)


STD_SCALES = {"gb": (1250, 1000, 500, 2500, 2000, 5000),
              # US engineering scales: 1" = 100', 50', 200', 40', 30' (1:1200, 1:600, ...)
              "us": (1200, 600, 2400, 480, 360, 1000)}


def scale_candidates(ir, region="gb"):
    """Metres per W unit."""
    if ir.kind == "dxf":
        if ir.unit_m:
            return [ir.unit_m]
        return [1.0, 0.001, 0.01, 0.0254]
    base = ir.unit_m                                   # paper metres per W unit
    std = STD_SCALES.get(region, STD_SCALES["gb"])
    if ir.scale_hint and getattr(ir, "scale_locked", False):
        return [base * ir.scale_hint]                # scale settled across the drawing set
    if ir.scale_hint:
        c = [base * ir.scale_hint]
        if ir.kind == "raster":                      # paper size assumed: allow other A-sizes
            c += [base * ir.scale_hint * f for f in (0.707, 1.414, 0.5, 2.0)]
        # (A vector PDF is not tried at half or double its stated scale: dimensions written on real sheets showed
        # the two Denver sets that "fitted" at half scale were drawn at the stated one, and wrongly placed.)
        if ir.scale_hint not in std:                 # unusual value: keep the standard set as fallback
            c += [base * N for N in std]
        return c
    return [base * N for N in std]


def label_consistency(R, obs, H, tol=14.0, ang_tol_deg=30.0, directional=False):
    """Fraction of matched street labels that land on (a road carrying) their street name AND run along it.
    The direction test matters on street grids: a pose turned 90 degrees about a junction still puts each label
    within a few metres of its street, but now across it."""
    if not obs:
        return 0.0
    P = apply(H, [[o["text"].cx, o["text"].cy] for o in obs])
    psi = decompose_similarity(H)[1]
    x0, y0 = P.min(0) - 60
    x1, y1 = P.max(0) + 60
    roads = R.roads_in((x0, y0, x1, y1), margin=200)
    ok, on, along = 0, 0, 0
    tol_a = math.radians(ang_tol_deg)
    for o, p in zip(obs, P):
        names = match_names(o)
        sel = roads[has_name(roads, names)]
        if not len(sel):
            continue
        # an address label sits on its parcel, a lot's depth from the street it names, and is written level
        near = sel[shapely.distance(sel.geometry.values, Point(*p)) < (max(tol, 70.0) if o.get("address") else tol)]
        if not len(near):
            continue
        on += 1
        if o.get("address"):
            along += 1
            continue
        pts, dirs = sample_lines(near.geometry.values, step=2.0)
        if not len(pts):
            continue
        k = int(np.argmin(np.hypot(*(pts - p).T)))
        a_road = math.atan2(dirs[k, 1], dirs[k, 0])
        if o["text"].length < 2.5 * o["text"].size or angdiff_pi(np.array([a_road]), o["text"].angle + psi)[0] < tol_a:
            along += 1
    if directional:                     # of the labels on their street, the share that also run along it
        return along / on if on else 0.0
    return on / len(obs)


def geo_anchors(R, ir):
    """Latitude / longitude written on the sheet, in the reference grid: [(W point, world point)]."""
    out = []
    x0, y0, x1, y1 = R.extent
    for g in getattr(ir, "geo_points", []) or []:
        lat, lon = g["lat"], g["lon"]
        if R.region == "us" and lon > 0:
            lon = -lon                                  # the minus sign is often dropped on US sheets
        if R.region == "us" and not (17 < lat < 72):
            continue
        X, Y = R.from_wgs84.transform(lon, lat)
        if x0 - 5000 <= X <= x1 + 5000 and y0 - 5000 <= Y <= y1 + 5000:
            out.append((np.array([g["x"], g["y"]]), np.array([X, Y])))
    return out


def geo_error(H, anchors):
    """Distance (m) between where the pose puts each lat/long callout and the coordinate written in it."""
    if not anchors:
        return None
    P = apply(H, [a for a, _ in anchors])
    return float(np.median([np.hypot(*(p - b)) for p, (_, b) in zip(P, anchors)]))


def stated_scale_ok(ir, H, tol=0.12):
    """None if the sheet states no scale; else whether the fitted scale agrees with it (half- or double-size
    prints of a D-size sheet allowed)."""
    if not (ir.scale_hint and ir.unit_m) or ir.is_schematic or ir.kind == "dxf":
        return None
    r = decompose_similarity(H)[0] / (ir.unit_m * ir.scale_hint)
    fs = (1.0,) if (getattr(ir, "scale_locked", False) or ir.kind == "pdf") else (1.0, 2.0, 0.5, 0.707, 1.414)
    return min(abs(r / f - 1) for f in fs) < tol


def georeference(R, ir, log=None, hints=None, progress=None):
    log = log if log is not None else []
    progress = progress or (lambda *a: None)
    if R.region == "us" and ir.kind != "dxf" and ir.scale_hint in (100, 200, 300, 400) and not getattr(ir, "scale_locked", False):
        # "Scale: 1:100" on a US street plan is 1 inch = 100 feet; a true 1:100 sheet would span one house
        log.append(f"stated scale 1:{ir.scale_hint:.0f} read as 1 inch = {ir.scale_hint:.0f} feet (1:{ir.scale_hint * 12:.0f})")
        ir.scale_hint = ir.scale_hint * 12
    obs = street_observations(R, ir.map_texts)
    if len([o for o in obs if not o["dup"]]) < 3 and getattr(ir, "ocr_map", None):
        try:
            if ir.ocr_map():
                obs = street_observations(R, ir.map_texts)
                log.append("few street names in the PDF's text: the map's drawn lettering was read by OCR")
        except Exception:
            pass
    places = place_observations(R, ir.title_lines, hints)
    anchors = geo_anchors(R, ir)
    for _, wpt in anchors:
        places.append(dict(name="lat/long on sheet", score=100.0, x=float(wpt[0]), y=float(wpt[1]), kind="geo", weight=4.0))
    if anchors:
        log.append(f"latitude / longitude written on the sheet: {len(anchors)}")
    # A street address written on the sheet, looked up in the census address ranges: good to a block, so it seeds
    # the search and the starting poses but is never used to confirm a result.
    addr_anchors = []
    if not anchors and R.region == "us":
        try:
            from . import addresses
            found = addresses.sheet_addresses(R, ir.map_texts, log=lambda m: log.append(str(m)))
            addr_anchors = [(a, b) for a, b, _ in found]
            for a, b, txt in found:
                places.append(dict(name="address on sheet", score=100.0, x=float(b[0]), y=float(b[1]), kind="geo", weight=3.0))
                log.append(f"address on the sheet looked up: {txt}")
        except Exception as ex:
            log.append(f"address look-up skipped ({ex})")
    seed_anchors = anchors or addr_anchors
    log.append(f"street labels read: {len(ir.map_texts)}; matched to gazetteer: {len(obs)}; place names / postcodes: "
               f"{sorted(set(p['name'] for p in places))}")
    progress("Finding the area from street names")
    prior = getattr(ir, "prior_xy", None)               # (x, y, radius): where the adjoining sheets say this one is
    if prior is not None:
        places.append(dict(name="adjoining sheets", score=100.0, x=float(prior[0]), y=float(prior[1]), kind="geo", weight=4.0))
    cands = coarse_candidates(R, obs, places)
    if prior is not None:
        cands = [c for c in cands if math.hypot(c[0] - prior[0], c[1] - prior[1]) < prior[2] + 700]
    if not cands:
        return dict(status="failed", reason="no street or place names matched", log=log, obs=obs)
    scales = scale_candidates(ir, R.region)
    best = None
    tried = 0
    modes = ("casing", "centre")
    pf = None
    geo_tried = False
    geo_scale_tried = False
    for (cx, cy, sup, nl) in cands[:3]:
        progress("Locking the drawing to the roads")
        hyps = address_anchor(R, obs, (cx, cy), scales) + hough_anchor(R, obs, (cx, cy), scales)
        if len(anchors) >= 2 and not geo_tried:      # two written coordinates fix scale, rotation and position
            geo_tried = True
            A = np.array([a for a, _ in anchors]); B = np.array([b for _, b in anchors])
            if np.ptp(A, axis=0).max() > 200 and np.ptp(B, axis=0).max() > 40:     # too close together says nothing of scale
                Hg = fit_similarity(A, B)
                Hg = Hg[0] if isinstance(Hg, tuple) else Hg
                sg, pg, tg = decompose_similarity(Hg)
                hyps = [dict(s=sg, psi=pg % (2 * math.pi), t=tg, support=9.0, nlab=len(anchors), H=Hg)] + hyps
                log.append(f"pose hypothesis from the written coordinates (1:{sg / ir.unit_m:.0f})" if ir.unit_m else
                           "pose hypothesis from the written coordinates")
        if seed_anchors and not geo_scale_tried and ir.scale_hint and ir.unit_m and not ir.is_schematic:
            # written coordinates + the stated scale: with two or more, the turn comes from them too (their labels
            # sit an inch from the kit they describe, so the stated scale is steadier than one fitted to them);
            # with one, try the sheet north-up and at each quarter turn. The roads and street names then decide.
            geo_scale_tried = True
            sg = float(ir.scale_hint * ir.unit_m)
            A = np.array([a for a, _ in seed_anchors], float); B = np.array([b for _, b in seed_anchors], float)
            turns = []
            try:                                         # turn the drawing's main line direction onto the roads here
                from .kerbfit import directions
                X = ir.base_pts[:: max(1, len(ir.base_pts) // 4000)]
                tx, _lin = directions(X, radius=12.0)
                hd, _ = np.histogram(np.mod(np.arctan2(tx[:, 1], tx[:, 0]), math.pi), bins=90, range=(0, math.pi))
                th_d = (int(np.argmax(gaussian_filter1d(hd.astype(float), 1.5, mode="wrap"))) + 0.5) * math.pi / 90
                c0 = B.mean(0)
                rd = R.roads_in((c0[0] - 150, c0[1] - 150, c0[0] + 150, c0[1] + 150), margin=50)
                if len(rd):
                    _, dd = sample_lines(rd.geometry.values, step=3.0)
                    hr, _ = np.histogram(np.mod(np.arctan2(dd[:, 1], dd[:, 0]), math.pi), bins=90, range=(0, math.pi))
                    hr = gaussian_filter1d(hr.astype(float), 1.5, mode="wrap")
                    for _ in range(2):
                        k = int(np.argmax(hr))
                        if hr[k] <= 0:
                            break
                        th_r = (k + 0.5) * math.pi / 90
                        turns += [th_r - th_d, th_r - th_d + math.pi]
                        for dk in range(-6, 7):
                            hr[(k + dk) % 90] = 0
            except Exception:
                pass
            if len(anchors) >= 2 and np.ptp(A, axis=0).max() > 200:
                a0, b0 = A - A.mean(0), B - B.mean(0)
                turns.append(math.atan2(float(np.sum(a0[:, 0] * b0[:, 1] - a0[:, 1] * b0[:, 0])),
                                        float(np.sum(a0[:, 0] * b0[:, 0] + a0[:, 1] * b0[:, 1]))))
            turns += [0.0, math.pi / 2, math.pi, -math.pi / 2]
            extra = []
            for pg in turns:
                Rm = np.array([[math.cos(pg), -math.sin(pg)], [math.sin(pg), math.cos(pg)]])
                tg = B.mean(0) - sg * (Rm @ A.mean(0))
                extra.append(dict(s=sg, psi=pg % (2 * math.pi), t=tg, support=6.0, nlab=max(2, len(seed_anchors)),
                                  H=similarity(sg, pg, tg), geo=True))
            hyps = extra + hyps
            log.append(f"pose hypotheses from the written coordinates at the stated 1:{ir.scale_hint:.0f}")
        log.append(f"candidate area ({cx:.0f},{cy:.0f}) support={sup:.2f} labels={nl}: {len(hyps)} pose hypotheses")
        if hyps and pf is None and len(ir.base_pts) >= 60:
            pf = paired_fraction(apply(hyps[0]["H"], ir.base_pts))
            if pf < 0.3:
                modes = ("centre",)
                log.append(f"base map drawn as centrelines (paired lines {pf:.0%}): fitting to road centrelines")
        for h in [h for h in hyps if h.get("geo")] + [h for h in hyps if not h.get("geo")][:6]:
            tried += 1
            bnds = frame_bounds(h["H"], ir.frame_w, ir.base_pts)
            res_modes = []
            for mode in modes:
                Q = reference_points(R, bnds, mode)
                if len(Q) < 50 or len(ir.base_pts) < 50:
                    continue
                tree = cKDTree(Q)
                H, inl, med, d = icp(ir.base_pts, h["H"], Q, tree)
                if ir.kind == "pdf" and ir.scale_hint and not ir.is_schematic and \
                        abs(decompose_similarity(H)[0] / h["s"] - 1) > (0.01 if getattr(ir, "scale_locked", False) else 0.05):
                    # a vector sheet states its scale: a free fit that wandered off it is held to it instead
                    H, inl, med, d = icp(ir.base_pts, h["H"], Q, tree, scale=h["s"])
                res_modes.append((inl, med, mode, H, Q, tree, d))
            if not res_modes:
                continue
            inl, med, mode, H, Q, tree, d = max(res_modes, key=lambda r: r[0])
            # pose sanity: ICP should not wander far from the anchor
            drift = np.hypot(*(apply(H, ir.base_pts[::97]) - apply(h["H"], ir.base_pts[::97])).T).mean()
            lc = label_consistency(R, obs, H)
            ac = label_consistency(R, obs, H, directional=True)
            score = inl * (1.0 if drift < 60 else 0.5) + 0.6 * lc + 0.3 * ac + 0.04 * min(h["nlab"], 6)
            if ir.kind == "pdf" and ir.scale_hint and ir.unit_m and not ir.is_schematic:
                # the stated scale is the prior; half- / double-size prints are the exception
                if abs(decompose_similarity(H)[0] / (ir.unit_m * ir.scale_hint) - 1) > 0.05:
                    score -= 0.2
            if anchors:                                # how much of the reference the drawing covers resists clutter
                score += 0.3 * reference_coverage(Q, H, ir)
            ge = geo_error(H, anchors)
            if ge is not None:                         # a written coordinate is strong evidence when it agrees closely
                score += 0.6 * math.exp(-ge / 25.0) - (0.6 if ge > 200 else 0.0)
            cand = dict(H=H, H_anchor=h["H"], inl=inl, med=med, mode=mode, hyp=h, score=score, Q=Q, tree=tree, d=d,
                        area=(cx, cy), drift=drift, lc=lc, ac=ac)
            if best is None or cand["score"] > best["score"]:
                best = cand
        if best is not None and best["inl"] > 0.55 and best["lc"] >= 0.7 and best["hyp"]["nlab"] >= 3:
            break
    if best is None and seed_anchors and ir.unit_m and len(ir.base_pts) >= 20:
        anchors_fb, what = seed_anchors, ("coordinates" if anchors else "street address")
        # Last resort: the sheet states where it is in latitude and longitude. Put it there, north up, at its stated
        # scale (or a typical 1"=50'); nothing confirms the turn or the scale, so it is reported as unconfirmed.
        A = np.array([a for a, _ in anchors_fb], float); B = np.array([b for _, b in anchors_fb], float)
        sg = float((ir.scale_hint or 600) * ir.unit_m)
        Hf = similarity(sg, 0.0, B.mean(0) - sg * A.mean(0))
        log.append("no pose could be confirmed from street names or roads: placed at the coordinates written on the "
                   "sheet, north up" + ("" if ir.scale_hint else ", at an assumed 1:600") + "; position good to roughly "
                   "20 to 50 m, turn and scale unconfirmed")
        return dict(status="uncertain", H=Hf, H_sim=Hf, model="similarity", inlier_frac=0.0, median_resid=float("nan"),
                    coverage=0.0, fit_quality=0.0, labels_agreeing=0, labels_matched=len(obs), mode="coords",
                    label_consistency=0.0, metres_per_unit=sg, rotation_deg=0.0, log=log, obs=obs,
                    resid=np.zeros(0), area=(float(B[:, 0].mean()), float(B[:, 1].mean())), places=places,
                    coords_only=True)
    if best is None:
        return dict(status="failed", reason="no consistent pose found", log=log, obs=obs)
    # a vector PDF states its scale exactly: if the fit agrees to within 2.5 %, hold the stated scale
    # (the drafted base map's own distortions otherwise leak into the scale)
    held = False
    if ir.kind == "pdf" and ir.scale_hint and ir.unit_m and not ir.is_schematic:
        s_st = ir.unit_m * ir.scale_hint
        s_fit = decompose_similarity(best["H"])[0]
        if abs(s_fit / s_st - 1) < 0.025:
            Hf, inl_f, med_f, d_f = icp(ir.base_pts, best["H"], best["Q"], best["tree"], iters=30,
                                        schedule=(6, 5, 4, 3.5, 3, 2.5), scale=s_st)
            if inl_f >= best["inl"] - 0.02:
                best.update(H=Hf, inl=inl_f, med=med_f, d=d_f, lc=label_consistency(R, obs, Hf))
                held = True
    # ICP can settle a degree or two off on sparse sheets: restart from small rotations and keep a clear winner
    s_hold = held and ir.unit_m * ir.scale_hint
    cpt = apply(best["H"], [np.mean(ir.frame_w, 0) if ir.frame_w is not None else ir.base_pts.mean(0)])[0]
    import os as _os
    for dpsi in (() if _os.environ.get("FL_NO_RESTART") else (-4, -2, 2, 4)):
        Hm, inl_m, med_m, d_m = icp(ir.base_pts, _rotate_about(best["H"], cpt, dpsi), best["Q"], best["tree"],
                                    scale=s_hold or None)
        if inl_m > best["inl"] + 0.06:               # a clear winner only: sparse sheets have near-ties
            lc_m = label_consistency(R, obs, Hm)
            if lc_m >= best["lc"] - 0.1:
                best.update(H=Hm, inl=inl_m, med=med_m, d=d_m, lc=lc_m)
    # projective refinement for scans (paper distortion, skewed scanning)
    model = "similarity"
    H_sim = best["H"].copy()
    if ir.kind == "raster":
        Hh, inl_h, med_h, d_h = icp(ir.base_pts, best["H"], best["Q"], best["tree"], model="homography", iters=25,
                                   schedule=(4, 3.5, 3, 2.5))
        if inl_h > best["inl"] + 0.01:
            best.update(H=Hh, inl=inl_h, med=med_h, d=d_h)
            model = "homography"
    s, psi, t = decompose_similarity(H_sim)
    log.append(f"pose: matched {best['hyp']['nlab']} labels; ICP ({best['mode']}) inliers@3m={best['inl']:.2f}, "
               f"median residual={best['med']:.2f} m; model={model}; tried {tried} hypotheses")
    if held:
        log.append(f"scale held at the stated 1:{ir.scale_hint}")
    names_only = False
    weak = best["lc"] < 0.75 or max(best["inl"], reference_coverage(best["Q"], best["H"], ir)) < 0.35
    if weak and prior is None and ir.unit_m and not ir.is_schematic:
        # the drawing may show no roads to lock to (plots and cable only): try the street names alone
        try:
            nf = names_fit(R, obs, best["area"], ir.unit_m)
        except Exception:
            nf = None
        hint = getattr(ir, "pose_hint", None)          # (scale ratio, turn) that the set's other sheets agree on
        if not (nf and nf["on"] >= max(5, int(math.ceil(0.75 * nf["n"]))) and nf["streets"] >= 4) and hint:
            try:
                nf = names_fit(R, obs, best["area"], ir.unit_m, fixed=hint)
            except Exception:
                nf = None
            if nf and not (nf["on"] >= 3 and nf["on"] >= int(math.ceil(0.75 * nf["n"])) and nf["streets"] >= 2):
                nf = None
            if nf:
                nf["borrowed"] = True
                log.append(f"scale 1:{hint[0]:.0f} and turn taken from the other sheets of this set")
        if nf and (nf.get("borrowed") or (nf["on"] >= max(5, int(math.ceil(0.75 * nf["n"]))) and nf["streets"] >= 4)) \
                and names_cross(R, obs, nf["H"]):
            lc_n = label_consistency(R, obs, nf["H"])
            if lc_n >= best["lc"]:
                best.update(H=nf["H"], lc=lc_n)
                best["hyp"] = dict(best["hyp"], nlab=nf["on"])
                H_sim = nf["H"].copy()
                s, psi, t = decompose_similarity(H_sim)
                names_only = True
                log.append(f"placed by street names alone: {nf['on']} of {nf['n']} labels on {nf['streets']} streets lie on "
                           f"their street and run along it (typically {nf['med']:.0f} m off the centreline); the drawing "
                           f"shows too few roads to lock to (1:{s / ir.unit_m:.0f})")
    log.append(f"self-check: {best['lc']:.0%} of matched street labels sit on their street under the final pose")
    lc_ok = best["lc"] >= 0.75                         # real sheets: 60% of labels on their streets is a wrong pose
    n_addr = sum(1 for o in obs if o.get("address"))
    if not lc_ok and n_addr >= 20 and best["lc"] >= 0.6 and len({o["matches"][0][0] for o in obs if o.get("address")}) >= 4:
        # a parcel map: dozens of addresses on four or more streets agree; the rest are streets the reference
        # names differently ("Buchanan Rd" / "Buchanan St")
        lc_ok = True
        log.append(f"address check: {n_addr} parcel addresses, {best['lc'] * 100:.0f}% beside the street they name")
    ge0 = geo_error(best["H"], anchors)
    if ge0 is not None and ge0 < 25 and best["lc"] >= 0.5:
        lc_ok = True                                   # a written coordinate agrees closely: that outranks stray labels
    # Inliers measure how much of the DRAWING fits the reference; base maps full of parcel lines, notes and other
    # linework the reference doesn't have score low even when the fit is right. Coverage measures how much of the
    # REFERENCE inside the sheet is matched by the drawing: clutter doesn't lower it, a wrong pose does.
    cov = reference_coverage(best["Q"], best["H"], ir)
    fit = max(best["inl"], cov)
    log.append(f"fit: {best['inl']:.0%} of the drawing's linework and {cov:.0%} of the reference roads inside the sheet agree")
    status = "located" if ((fit >= 0.35 or names_only) and best["hyp"]["nlab"] >= 2 and lc_ok) else "uncertain"
    if prior is not None:
        fw = np.mean(ir.frame_w, 0) if ir.frame_w is not None else ir.base_pts.mean(0)
        dp = float(np.hypot(*(apply(best["H"], [fw])[0] - np.array(prior[:2]))))
        log.append(f"adjoining sheets put this one {dp:.0f} m from where it was placed")
        if dp > prior[2]:
            status = "uncertain"
    ac = label_consistency(R, obs, best["H"], directional=True)
    if len(obs) >= 2 and ac < 0.5:
        status = "uncertain"
        log.append(f"direction check: only {ac:.0%} of the street labels run along their street")
    if cov < 0.25 and best["hyp"]["nlab"] <= 3 and not names_only:
        status = "uncertain"                           # two or three names and almost none of the map's roads drawn: a
        log.append("coverage check: too few of the map's roads appear on the sheet for so few street names")  # vicinity sketch
    sc_ok = stated_scale_ok(ir, best["H"])
    if sc_ok is False and names_only:
        log.append(f"scale: the sheet states 1:{ir.scale_hint} but its street names fit 1:"
                   f"{decompose_similarity(best['H'])[0] / ir.unit_m:.0f}; the names are followed")
    elif sc_ok is False:
        status = "uncertain"
        log.append(f"scale check: the fit gives 1:{decompose_similarity(best['H'])[0] / ir.unit_m:.0f}, but the sheet "
                   f"states 1:{ir.scale_hint}")
    ge = geo_error(best["H"], anchors)
    if ge is not None:
        log.append(f"lat/long check: the written coordinates sit {ge:.0f} m from where the pose puts them")
        if ge > 150:
            status = "uncertain"
    if best["hyp"]["nlab"] < 3 and (ge is None or ge > 80) and status == "located" and best["lc"] < 0.99:
        if held and cov >= 0.5 and unique_junction(R, obs, best["H"]):
            log.append("junction check: the two streets named on the sheet meet at only one place nearby, and the "
                       "sheet's roads fit there at its stated scale")
        else:
            status = "uncertain"
    if status == "located" and prior is None and (ge is None or ge > 80) and not names_cross(R, obs, best["H"]):
        # every street name on the sheet runs the same way (one road, perhaps under two names): the names say which
        # road, not where along it. Charlotte strip sheets naming only "Providence Rd / Highway 16" were "located"
        # kilometres from their place this way.
        status = "uncertain"
        log.append("one-road check: all the street names on the sheet run along one road, so the position along it "
                   "is not confirmed")
    return dict(status=status, H=best["H"], H_sim=H_sim, model=model, inlier_frac=best["inl"], median_resid=best["med"],
                coverage=cov, fit_quality=fit,
                labels_agreeing=best["hyp"]["nlab"], labels_matched=len(obs), mode=best["mode"], label_consistency=best["lc"],
                metres_per_unit=s, rotation_deg=math.degrees(psi) % 360, log=log, obs=obs,
                resid=best["d"], area=best["area"], places=places, names_only=names_only)


# words that label what a line or surface IS on a drawing or in its legend; real streets carry these names somewhere
# ("Concrete St", "Road", "Driveway E"), so they must not vote
GENERIC_WORDS = {"CONCRETE", "ASPHALT", "GRAVEL", "DIRT", "GRASS", "SIDEWALK", "DRIVEWAY", "DRIVE WAY", "ROAD", "STREET",
                 "AVENUE", "LANE", "EASEMENT", "MEDIAN", "SHOULDER", "DITCH", "PAVEMENT", "CURB", "GUTTER", "ALLEY",
                 "RAMP", "BRIDGE", "HIGHWAY", "STATE HIGHWAY", "STATE ROUTE", "BOULEVARD", "RAILROAD", "WATER", "WATER WAY",
                 "WATERWAY", "CREEK", "RIVER", "PIKE", "CENTER LINE OF ROAD", "CENTERLINE", "TELEPHONE POLE", "STEEL",
                 "SURFACE", "WALL", "NONE", "COVER SHEET", "BOROUGH STREETS", "LIFTING BOLT", "FENCE", "TREE", "TREES",
                 "PARKING", "BUILDING", "RESIDENCE", "TRAIL", "PATH", "TRACK", "TRACKS", "FIELD", "POND", "LAKE"}


def names_fit(R, obs, centre, unit_m, radius=900.0, tol=10.0, fixed=None):
    """Place a sheet from its street names alone: the turn, scale and position at which the most street labels lie
    on the street they name and run along it. For drawings whose base map shows plots or nothing at all rather than
    roads (many GIS exports), where there is no linework to lock to the road map.

    Returns dict(H, on, streets, med) or None. on: labels within `tol` metres of their street and parallel to it;
    streets: how many different streets those are.

    fixed=(scale ratio, turn in radians): the scale and turn are known (the other sheets of the set agree on them),
    so only the position is sought, and three labels on two streets are enough to try."""
    lab = [o for o in obs if not o.get("address")]
    need_l, need_s = (3, 2) if fixed else (5, 4)
    if len(lab) < need_l or not unit_m:
        return None
    roads = R.roads_in((centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius), margin=50)
    if not len(roads):
        return None
    A, ang, trees, dirs_, keys = [], [], [], [], []
    for o in lab:
        sel = roads[has_name(roads, match_names(o))]
        if not len(sel):
            continue
        pts, dd = sample_lines(sel.geometry.values, step=3.0)
        if len(pts) < 2:
            continue
        A.append([o["text"].cx, o["text"].cy]); ang.append(o["text"].angle)
        trees.append((cKDTree(pts), pts)); dirs_.append(np.arctan2(dd[:, 1], dd[:, 0])); keys.append(o["matches"][0][0])
    if len(A) < need_l or len(set(keys)) < need_s:
        return None
    A = np.asarray(A, float); ang = np.asarray(ang, float)
    c0 = A.mean(0)

    def score(H):
        P = apply(H, A)
        psi = decompose_similarity(H)[1]
        d = np.empty(len(A)); par = np.zeros(len(A), bool); N = np.empty((len(A), 2))
        for i, (tr, pts) in enumerate(trees):
            d[i], k = tr.query(P[i])
            N[i] = pts[k]
            da = (ang[i] + psi - dirs_[i][k]) % math.pi
            par[i] = min(da, math.pi - da) < math.radians(25)
        return d, par, N

    # Every (scale, turn): each label votes for the shifts that would put it on a stretch of its street running its
    # way; the shift most labels agree on is a candidate. The best few are then refined on the labels themselves.
    BIN = 12.0
    allp = [pts for _, pts in trees]
    cands = []
    grid = [(450.0 * 1.07 ** ks * unit_m, kpsi * math.pi / 60) for ks in range(36) for kpsi in range(120)] if not fixed \
        else [(fixed[0] * unit_m, fixed[1] + math.radians(dq)) for dq in (-1.5, 0.0, 1.5)]
    min_votes = 3 if fixed else 4
    for s0, psi in grid:
        if True:
            cs, sn_ = math.cos(psi), math.sin(psi)
            votes = {}
            for i in range(len(A)):
                da = (ang[i] + psi - dirs_[i]) % math.pi
                m = np.minimum(da, math.pi - da) < math.radians(15)
                if not m.any():
                    continue
                q = allp[i][m]
                tx = q[:, 0] - s0 * (cs * A[i, 0] - sn_ * A[i, 1])
                ty = q[:, 1] - s0 * (sn_ * A[i, 0] + cs * A[i, 1])
                cells = set(zip(np.floor(tx / BIN).astype(int).tolist(), np.floor(ty / BIN).astype(int).tolist()))
                for c in cells:
                    votes.setdefault(c, set()).add(keys[i] + "#" + str(i))
            if not votes:
                continue
            c, v = max(votes.items(), key=lambda kv: len(kv[1]))
            if len(v) >= min_votes:
                cands.append((len(v), s0, psi, (c[0] + 0.5) * BIN, (c[1] + 0.5) * BIN))
    cands.sort(reverse=True)
    best = None
    for nv, s0, psi, tx, ty in cands[:12]:
        H = similarity(s0, psi, np.array([tx, ty]))
        for it in range(10):
            d, par, N = score(H)
            w = (d < (40 if it < 4 else 20)) & par
            if w.sum() < min_votes:
                break
            Hn = fit_similarity(A[w], N[w], scale=(s0 if fixed else None))
            Hn = Hn[0] if isinstance(Hn, tuple) else Hn
            sn = decompose_similarity(Hn)[0]
            if not (0.6 * s0 < sn < 1.6 * s0):
                break
            H = Hn
        d, par, N = score(H)
        ok = (d < tol) & par
        cand = (int(ok.sum()), -float(np.median(d)))
        if best is None or cand > best[0]:
            best = (cand, H, ok, d)
    if best is None:
        return None
    (on, negmed), H, ok, d = best
    return dict(H=H, on=on, n=len(A), streets=len({k for k, g in zip(keys, ok) if g}), med=-negmed)


def unique_junction(R, obs, H, radius=3000.0):
    """Two street names on a sheet fix it if their streets meet only once in the area: True when the streets named
    by the labels that land on their street cross at exactly one place within `radius` metres, and the pose puts the
    labels beside that place."""
    P = apply(H, [[o["text"].cx, o["text"].cy] for o in obs])
    c = P.mean(0)
    roads = R.roads_in((c[0] - radius, c[1] - radius, c[0] + radius, c[1] + radius), margin=50)
    groups = {}
    for o, p in zip(obs, P):
        if o.get("address"):
            continue
        sel = roads[has_name(roads, match_names(o))]
        if len(sel) and float(shapely.distance(sel.geometry.values, Point(*p)).min()) < 14:
            groups.setdefault(o["matches"][0][0], sel)
    if len(groups) != 2:
        return False
    a, b = [shapely.union_all(g.geometry.values) for g in groups.values()]
    x = shapely.intersection(a, b)
    if x.is_empty:
        return False
    pts = np.array([[q.x, q.y] for q in getattr(x, "geoms", [x]) if q.geom_type == "Point"])
    if not len(pts):
        return False
    # meeting points more than 60 m apart are separate junctions
    far = np.hypot(*(pts - pts[0]).T).max()
    return bool(far < 60 and np.hypot(*(pts[0] - c)) < 400)


def match_names(o, k=2):
    """The reference names an observation may be: its best k matches, plus every near-certain one (the
    direction-prefixed forms of the same street name)."""
    ms = o["matches"]
    return list(dict.fromkeys([n for n, _ in ms[:k]] + [n for n, sc in ms if sc >= 95.5]))


def names_cross(R, obs, H, tol=14.0, min_deg=25.0):
    """True when street labels that land on their streets name roads running in at least two directions."""
    if not obs:
        return False
    P = apply(H, [[o["text"].cx, o["text"].cy] for o in obs])
    roads = R.roads_in((*(P.min(0) - 60), *(P.max(0) + 60)), margin=200)
    dirs = []
    for o, p in zip(obs, P):
        sel = roads[has_name(roads, match_names(o))]
        if not len(sel):
            continue
        near = sel[shapely.distance(sel.geometry.values, Point(*p)) < (max(tol, 70.0) if o.get("address") else tol)]
        if not len(near):
            continue
        pts, dd = sample_lines(near.geometry.values, step=2.0)
        if len(pts):
            d = dd[int(np.argmin(np.hypot(*(pts - p).T)))]
            dirs.append(math.atan2(d[1], d[0]) % math.pi)
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            a = abs(dirs[i] - dirs[j])
            if min(a, math.pi - a) > math.radians(min_deg):
                return True
    return False


def reference_coverage(Q, H, ir, tol=4.0):
    """Share of reference linework inside the sheet that has drawing linework within `tol` metres."""
    X = apply(H, ir.base_pts)
    if ir.frame_w is not None:
        fr = shapely.Polygon(apply(H, ir.frame_w)).buffer(-15)
        if fr.is_empty or not fr.is_valid:
            return 0.0
        inside = shapely.contains_xy(fr, Q[:, 0], Q[:, 1])
        Q = Q[inside]
    if len(Q) < 30 or len(X) < 30:
        return 0.0
    d, _ = cKDTree(X).query(Q, distance_upper_bound=tol)
    return float(np.isfinite(d).mean())


def element_confidence(ir, geo, xy_world, radius=45.0):
    """Per-element confidence from local fit quality of the base map around it."""
    X = apply(geo["H"], ir.base_pts)
    d = geo["resid"]
    tree = cKDTree(X)
    out = []
    g_inl = geo.get("fit_quality", geo["inlier_frac"])
    glob = min(1.0, max(0.0, (g_inl - 0.2) / 0.45)) * min(1.0, 0.4 + 0.15 * geo["labels_agreeing"])
    for p in xy_world:
        idx = tree.query_ball_point(p, radius)
        if len(idx) < 8:
            loc_q, med = 0.35, 6.0
        else:
            dd = d[idx]
            fin = np.isfinite(dd)
            med = float(np.median(np.where(fin, dd, 6.0)))
            loc_q = float(fin.mean() * math.exp(-med / 2.5))
        c = glob * (0.35 + 0.65 * loc_q)
        band = "High" if c >= 0.55 else ("Medium" if c >= 0.3 else "Low")
        out.append((round(c, 3), band, round(med, 2)))
    return out
