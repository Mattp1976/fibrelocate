"""Scoring: compare pipeline output with ground truth (never visible to the pipeline)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Polygon


def apply(H, pts):
    p = np.atleast_2d(np.asarray(pts, float))
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H).T
    return q[:, :2] / q[:, 2:3]


def frame_error(gt, res, n=7):
    """Georeferencing error of the whole sheet: GT vs predicted transform over the map frame."""
    if gt.get("H_dcs_to_world") is None or res.get("H_dcs_to_world") is None or gt.get("frame_dcs") is None:
        return None
    fr = np.array(gt["frame_dcs"], float)
    # bilinear grid over the frame quad
    a, b, c, d = fr
    pts = []
    for s in np.linspace(0, 1, n):
        for t in np.linspace(0, 1, n):
            pts.append((1 - s) * (1 - t) * a + s * (1 - t) * b + s * t * c + (1 - s) * t * d)
    pts = np.array(pts)
    e = np.hypot(*(apply(gt["H_dcs_to_world"], pts) - apply(res["H_dcs_to_world"], pts)).T)
    return dict(mean=float(e.mean()), max=float(e.max()), median=float(np.median(e)))


def match_elements(gt, res, max_d):
    G = gt["elements"]
    P = res.get("elements", [])
    out = dict(gt=len(G), pred=len(P), matched=0, errors=[], by_type={}, pairs=[])
    if not G:
        return out
    types = sorted(set(e["type"] for e in G) | set(e["type"] for e in P))
    for t in types:
        g = [e for e in G if e["type"] == t]
        p = [e for e in P if e["type"] == t]
        bt = dict(gt=len(g), pred=len(p), matched=0)
        if g and p:
            D = np.hypot(np.subtract.outer([e["x"] for e in g], [e["x"] for e in p]),
                         np.subtract.outer([e["y"] for e in g], [e["y"] for e in p]))
            C = np.where(D <= max_d, D, 1e6)
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if D[i, j] <= max_d:
                    bt["matched"] += 1
                    out["errors"].append(float(D[i, j]))
                    out["pairs"].append(dict(type=t, gt=[g[i]["x"], g[i]["y"]], pred=[p[j]["x"], p[j]["y"]], err=float(D[i, j]),
                                             band=p[j].get("band"), conf=p[j].get("confidence")))
        out["by_type"][t] = bt
        out["matched"] += bt["matched"]
    return out


def route_scores(gt, res, tol=5.0, frame_world=None):
    if not gt.get("routes"):
        return None
    fp = Polygon(frame_world) if frame_world else None
    gl = []
    for r in gt["routes"]:
        ls = LineString(r["coords"])
        if fp is not None:
            ls = ls.intersection(fp.buffer(-5))
        if not ls.is_empty:
            gl.append(ls)
    if not gl:
        return None
    from shapely.ops import unary_union
    G = unary_union(gl)
    preds = []
    for r in res.get("routes", []):
        if len(r["coords"]) < 2:
            continue
        ls = LineString(r["coords"])
        if fp is not None:
            ls = ls.intersection(fp.buffer(-5))
        if not ls.is_empty:
            preds.append(ls)
    if not preds:
        return dict(coverage=0.0, precision=None, gt_len=float(G.length), pred_len=0.0)
    Pu = unary_union(preds)
    cov = G.intersection(Pu.buffer(tol)).length / max(G.length, 1e-9)
    prec = Pu.intersection(G.buffer(tol)).length / max(Pu.length, 1e-9)
    return dict(coverage=float(cov), precision=float(prec), gt_len=float(G.length), pred_len=float(Pu.length))


def _num(written):
    import re
    m = re.match(r"\s*(\d+(?:\.\d+)?)", str(written or ""))
    return float(m.group(1)) if m else None


def span_scores(gt, res, tol=8.0):
    """Spans kit-to-kit: matched by both end positions and type; then length, written length and fibre count."""
    G = [g for g in gt.get("spans", [])]
    P = [p for p in res.get("spans", []) if p.get("a") is not None and p.get("b") is not None]
    if not G:
        return None
    us = gt.get("us")
    out = dict(gt=len(G), pred=len(P), matched=0, len_err=[], written_ok=0, written_n=0, fibre_ok=0, fibre_n=0,
               fibre_cov=0, duct_ok=0, duct_n=0)
    if P:
        C = np.full((len(G), len(P)), 1e6)
        for i, g in enumerate(G):
            ga, gb = np.array(g["coords"][0]), np.array(g["coords"][-1])
            for j, p in enumerate(P):
                if p["type"] != g["type"]:
                    continue
                pa, pb = np.array(p["coords"][0]), np.array(p["coords"][-1])
                d = min(max(np.hypot(*(ga - pa)), np.hypot(*(gb - pb))), max(np.hypot(*(ga - pb)), np.hypot(*(gb - pa))))
                if d <= tol:
                    C[i, j] = d
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            if C[i, j] > tol:
                continue
            g, p = G[i], P[j]
            out["matched"] += 1
            out["len_err"].append(abs(p["length_m"] - g["length_m"]))
            if g.get("labelled") and g.get("drawn"):
                out["written_n"] += 1
                if p.get("written_m") is not None:
                    v = p["written_m"] / 0.3048 if us else p["written_m"]
                    out["written_ok"] += int(abs(v - _num(g["written"])) < 0.6)
            if p.get("fibres"):
                out["fibre_cov"] += 1
                out["fibre_n"] += 1
                out["fibre_ok"] += int(p["fibres"] == g.get("fibres"))
            if g.get("duct") and p.get("duct"):
                out["duct_n"] += 1
                out["duct_ok"] += int(_num(p["duct"]) == _num(g["duct"]))
    le = np.array(out["len_err"]) if out["len_err"] else np.array([])
    out.update(recall=out["matched"] / len(G), precision=(out["matched"] / len(P)) if P else None,
               len_err_median=float(np.median(le)) if len(le) else None,
               written_acc=(out["written_ok"] / out["written_n"]) if out["written_n"] else None,
               fibre_acc=(out["fibre_ok"] / out["fibre_n"]) if out["fibre_n"] else None,
               fibre_coverage=(out["fibre_cov"] / out["matched"]) if out["matched"] else None)
    gt_len = {t: sum(g["length_m"] for g in G if g["type"] == t) for t in ("UG", "OH")}
    pr_len = {t: sum(p["length_m"] for p in P if p["type"] == t) for t in ("UG", "OH")}
    out["boq_len_ratio"] = {t: (pr_len[t] / gt_len[t]) if gt_len[t] else None for t in ("UG", "OH")}
    del out["len_err"]
    return out


def score_case(gt, res):
    schem = gt["kind"] == "schematic"
    max_d = 400.0 if schem else 25.0
    m = match_elements(gt, res, max_d)
    errs = np.array(m["errors"]) if m["errors"] else np.array([])
    fe = frame_error(gt, res)
    rs = route_scores(gt, res, frame_world=gt.get("frame_world"))
    located = res.get("status") == "located" and (
        (fe is not None and fe["median"] < 15) or (fe is None and len(errs) and np.median(errs) < (150 if schem else 15)))
    return dict(
        id=gt["id"], type=gt["type_label"], town=gt["town_display"], file=gt["file"], status=res.get("status"),
        located=bool(located), frame_err=fe,
        recall=m["matched"] / m["gt"] if m["gt"] else None,
        precision=m["matched"] / m["pred"] if m["pred"] else None,
        n_gt=m["gt"], n_pred=m["pred"], n_matched=m["matched"],
        err_median=float(np.median(errs)) if len(errs) else None,
        err_p90=float(np.percentile(errs, 90)) if len(errs) else None,
        within_3m=float((errs < 3).mean()) if len(errs) else None,
        within_5m=float((errs < 5).mean()) if len(errs) else None,
        by_type=m["by_type"], routes=rs, time_s=res.get("timings_s", {}).get("total"),
        spans=span_scores(gt, res) if not schem else None,
        pairs=m["pairs"],
    )
