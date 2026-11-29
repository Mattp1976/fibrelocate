"""Scoreboard: run every real plan sheet and count how many place, and how many place in the right spot.

usage: python bench/scoreboard.py out_dir [--record set:page,set:page ...] [--only set,set] [--workers 2]

  FL_REAL   folder holding the drawings (default /tmp/realdl)
  --record  write the current centre of these located sheets into real_sets.json as truth (after checking them by
            eye or against other evidence), with a 30 m tolerance

A located sheet is 'right' when its centre is within the tolerance of a recorded truth, 'wrong' when it is not, and
'unchecked' when no truth is recorded for it. Results are cached per sheet in out_dir; delete it to re-run.
"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("FL_KERB", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.environ.get("FL_REAL", "/tmp/realdl")
MAN = os.path.join(HERE, "real_sets.json")


def work(a):
    name, f, state, pg, out = a
    fn = os.path.join(out, f"{name}_{pg}.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    from fibrelocate import readers
    from fibrelocate.refmap import RefMap
    from fibrelocate.pipeline import run_sheet
    from fibrelocate.geom import apply
    d = dict(set=name, page=pg)
    t0 = time.time()
    try:
        R = RefMap(os.path.join(HERE, "..", "data", f"ref_us_{state}"))
        ir = readers.read_pdf(os.path.join(REAL, f), page_no=pg - 1)
        res = run_sheet(ir, R)
        d["status"] = res.get("status")
        H = res.get("H_w_to_world")
        if H is not None:
            c = apply(np.array(H), [np.mean(ir.frame_w, 0) if ir.frame_w is not None else ir.base_pts.mean(0)])[0]
            lon, lat = R.to_wgs84.transform(float(c[0]), float(c[1]))
            d.update(lat=round(lat, 6), lon=round(lon, 6))
        d["elements"] = len(res.get("elements") or [])
        d["why"] = [l[:160] for l in (res.get("log") or []) if any(k in l for k in ("check", "written", "one-road"))][-3:]
    except Exception as e:
        d["status"] = "error"
        d["why"] = [repr(e)[:160]]
    d["t"] = round(time.time() - t0)
    json.dump(d, open(fn, "w"))
    return d


def dist_m(a, b):
    k = math.cos(math.radians(a[0]))
    return math.hypot((a[0] - b[0]) * 111320, (a[1] - b[1]) * 111320 * k)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    arg = lambda k, dflt=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else dflt
    man = json.load(open(MAN))
    only = set((arg("--only") or "").split(",")) - {""}
    jobs = [(s["name"], s["file"], s["state"], p, out) for s in man["sets"] if not only or s["name"] in only
            for p in s["plan_pages"]]
    with Pool(int(arg("--workers", 2))) as P:
        rows = P.map(work, jobs, chunksize=1)
    by = {(r["set"], r["page"]): r for r in rows}
    rec = arg("--record")
    if rec:
        for it in rec.split(","):
            n, p = it.split(":")
            r = by.get((n, int(p)))
            if r and r.get("status") == "located" and "lat" in r:
                man["truth"][f"{n}:{p}"] = dict(lat=r["lat"], lon=r["lon"], tol_m=30, source="checked by eye against the street map")
        json.dump(man, open(MAN, "w"), indent=2)
    tot = dict(plan=0, located=0, right=0, wrong=0, unchecked=0, uncertain=0, failed=0)
    lines = []
    for s in man["sets"]:
        if only and s["name"] not in only:
            continue
        c = dict(plan=0, located=0, right=0, wrong=0, unchecked=0, uncertain=0, failed=0)
        for p in s["plan_pages"]:
            r = by[(s["name"], p)]
            c["plan"] += 1
            st = r.get("status")
            if st == "located":
                c["located"] += 1
                t = man["truth"].get(f"{s['name']}:{p}")
                if t is None:
                    c["unchecked"] += 1
                elif "lat" in r and dist_m((r["lat"], r["lon"]), (t["lat"], t["lon"])) <= t["tol_m"]:
                    c["right"] += 1
                else:
                    c["wrong"] += 1
            elif st == "uncertain":
                c["uncertain"] += 1
            else:
                c["failed"] += 1
        for k in tot:
            tot[k] += c[k]
        kit = sum(by[(s["name"], p)].get("elements", 0) for p in s["plan_pages"] if by[(s["name"], p)].get("status") == "located")
        lines.append(f"{s['name']:18} plan {c['plan']:3}  located {c['located']:3} (right {c['right']}, wrong {c['wrong']}, "
                     f"unchecked {c['unchecked']})  uncertain {c['uncertain']:2}  failed {c['failed']:2}  kit found {kit:3}   {s['kind']}")
    lines.append(f"{'TOTAL':18} plan {tot['plan']:3}  located {tot['located']:3} (right {tot['right']}, wrong {tot['wrong']}, "
                 f"unchecked {tot['unchecked']})  uncertain {tot['uncertain']:2}  failed {tot['failed']:2}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(out, "scoreboard.txt"), "w").write(txt + "\n")
    json.dump(dict(total=tot, rows=rows), open(os.path.join(out, "scoreboard.json"), "w"))
