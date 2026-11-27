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
        pairs=m["pairs"],
    )
