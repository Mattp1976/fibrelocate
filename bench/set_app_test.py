"""Whole-set pass, driven through the web app's own job functions (no HTTP server, no browser).

usage: python bench/set_app_test.py drawing.pdf first_page last_page [--state NC] [--work /tmp/fl_set_test] [--set-only]

Extracts the page range to a temporary PDF, "uploads" it with the app's create_jobs(), then does what the app's
worker does: each sheet on its own (process), then the whole-set pass (process_set). Prints, per sheet, status and
how it was placed, before and after the set pass, and the memory the process used.
--set-only: reuse the jobs already in the work directory and run only the set pass again (quick).

The jobs live under <work>/data/jobs, never in the repo's data directory.
"""
import argparse
import asyncio
import io
import json
import os
import resource
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def rss_mb():
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS"):
                return int(ln.split()[1]) / 1024
    return 0.0


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def row(main, jid, first, which="result.json"):
    d = os.path.join(main.JOBS, jid)
    m = main.read_json(os.path.join(d, "meta.json"), {})
    r = main.read_json(os.path.join(d, which)) or main.read_json(os.path.join(d, "result.json")) or {}
    pl = r.get("placement") or {}
    pos = ""
    if r.get("H_w_to_world") is not None and r.get("metres_per_unit"):
        import pickle
        import numpy as np
        from fibrelocate.geom import apply
        with open(os.path.join(d, "ir.pkl"), "rb") as f:
            ir = pickle.load(f)
        c = apply(np.array(r["H_w_to_world"]), [np.mean(ir.frame_w, 0) if ir.frame_w is not None else ir.base_pts.mean(0)])[0]
        R = main.STATE["R"][main.store_key(m.get("region", "gb"), m.get("state"))]
        lon, lat = R.to_wgs84.transform(c[0], c[1])
        pos = f"{lat:.5f}, {lon:.5f}  1:{r.get('implied_scale')}"
    return dict(sheet=m.get("page", 0) + 1, orig=first + m.get("page", 0), status=r.get("status", m.get("status")), how=pl.get("short") or "-",
                low=bool(pl.get("low_conf")), pos=pos, items=len(r.get("elements", [])), text=pl.get("text", ""),
                overlay=os.path.exists(os.path.join(d, "overlay.png")), finished=m.get("finished"))


def joins(main, jids, which="result.json"):
    """A check that needs no ground truth: two adjoining sheets share a match line, so once both are placed the
    two match-line labels should land close together on the map. Returns 'a-b: N m' for each placed pair.
    (A sheet placed from its neighbour agrees with that neighbour by construction; the check means most between
    two sheets that were each placed from their own street names.)"""
    import pickle
    import numpy as np
    from fibrelocate import chain
    from fibrelocate.geom import apply
    states = []
    for j in jids:
        d = os.path.join(main.JOBS, j)
        r = main.read_json(os.path.join(d, which)) or main.read_json(os.path.join(d, "result.json")) or {}
        with open(os.path.join(d, "ir.pkl"), "rb") as f:
            ir = pickle.load(f)
        states.append(chain.sheet_state(ir, r))
    nxt = chain.prepare(states)
    out = []
    if nxt is None:
        return ["no match lines found in this set"]
    for a, b in zip(states[:-1], states[1:]):
        ma = [m for m in a["matchlines"] if m["side"] == nxt]
        mb = [m for m in b["matchlines"] if m["side"] == chain.OPPOSITE[nxt]]
        if a["status"] == "located" and b["status"] == "located" and ma and mb:
            g = float(np.hypot(*(apply(a["H"], [ma[0]["p"]])[0] - apply(b["H"], [mb[0]["p"]])[0])))
            out.append(f"{a['page'] + 1}-{b['page'] + 1}: {g:.0f} m")
    return out


def table(title, rows):
    print("\n" + title)
    print(f"  {'sheet':>5} {'(page)':>6}  {'status':<10} {'position (centre of sheet), scale':<36} how it was placed")
    for r in rows:
        print(f"  {r['sheet']:>5} {'(' + str(r['orig']) + ')':>6}  {r['status']:<10} {r['pos']:<36} {r['how']}")
    print(f"  placed: {sum(r['status'] == 'located' for r in rows)} of {len(rows)}"
          f" | lower confidence (neighbour only): {sum(r['low'] for r in rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--state", default="NC")
    ap.add_argument("--work", default="/tmp/fl_set_test")
    ap.add_argument("--set-only", action="store_true")
    a = ap.parse_args()

    data = os.path.join(a.work, "data")
    os.makedirs(os.path.join(data, "jobs"), exist_ok=True)
    ref = f"ref_us_{a.state.lower()}"
    if not os.path.exists(os.path.join(data, ref)):                  # the reference map is read-only: link it in
        os.symlink(os.path.abspath(os.path.join(ROOT, "data", ref)), os.path.join(data, ref))
    os.environ["FL_DATA"] = data
    sys.path.insert(0, ROOT)
    from app import main as M                                        # no server started: no worker thread, no bootstrap

    t0 = time.time()
    print(f"memory at start: {rss_mb():.0f} MB")
    if not a.set_only:
        import pymupdf
        sub = os.path.join(a.work, f"pages_{a.first}_{a.last}.pdf")
        src = pymupdf.open(a.pdf)
        out = pymupdf.open()
        out.insert_pdf(src, from_page=a.first - 1, to_page=a.last - 1)
        out.save(sub)
        from starlette.datastructures import UploadFile
        with open(sub, "rb") as f:
            up = UploadFile(file=io.BytesIO(f.read()), filename=os.path.basename(sub))
        created = asyncio.run(M.create_jobs(files=[up], hint="", region="us", state=a.state))
        sid = created[0]["set"]
        print(f"uploaded {len(created)} sheets as set {sid}; reference map loaded: {rss_mb():.0f} MB")
        jids = [c["id"] for c in created]
        # the worker's loop, one job at a time
        while not M.Q.empty():
            jid, kind, payload = M.Q.get()
            if kind == "set":
                break
            t = time.time()
            M.process(jid, kind, payload)
            m = M.read_json(os.path.join(M.JOBS, jid, "meta.json"), {})
            print(f"  sheet {m['page'] + 1}: {m['status']:<10} {time.time() - t:5.0f} s   memory now {rss_mb():.0f} MB, peak {peak_mb():.0f} MB"
                  + (f"   ERROR {m.get('error')}" if m.get("status") == "error" else ""), flush=True)
        print(f"sheets one by one: {time.time() - t0:.0f} s")
    else:
        sets = [f for f in os.listdir(M.JOBS) if f.startswith("_set_")]
        rec = M.read_json(os.path.join(M.JOBS, sorted(sets, key=lambda f: os.path.getmtime(os.path.join(M.JOBS, f)))[-1]))
        sid, jids = rec["id"], rec["jobs"]
        M.ensure_store(M.store_key(rec["region"], rec["state"]))
        print(f"re-running the set pass for set {sid} ({len(jids)} sheets); reference map loaded: {rss_mb():.0f} MB")

    before = [row(M, j, a.first, "result_own.json") for j in jids]
    table("BEFORE the set pass (each sheet on its own)", before)
    print("  distance between the two match-line labels at each join of two placed sheets:", "; ".join(joins(M, jids, "result_own.json")) or "none")

    t = time.time()
    m0 = rss_mb()
    out = M.process_set(sid)
    rec = M.read_json(M.set_path(sid))
    print(f"\nset pass: {out}, {time.time() - t:.0f} s; memory before {m0:.0f} MB, after {rss_mb():.0f} MB, peak of the whole run {peak_mb():.0f} MB")
    if rec.get("error"):
        print("SET PASS ERROR:", rec["error"])
    print("what the set pass did:")
    for ln in rec.get("log", []):
        print("  " + ln)
    after = [row(M, j, a.first) for j in jids]
    table("AFTER the set pass", after)
    print("  distance between the two match-line labels at each join of two placed sheets:", "; ".join(joins(M, jids)) or "none")
    print("\nper sheet, as the job's notes say it:")
    for b, r in zip(before, after):
        print(f"  sheet {r['sheet']}: {b['status']} -> {r['status']}. {r['text']}")
    print("\nsummary line shown on each job:", rec.get("note"))

    # the stored outputs follow the new placement
    print("\nstored outputs for the sheets the set pass changed:", rec.get("changed"))
    for j, b, r in zip(jids, before, after):
        if r["sheet"] not in (rec.get("changed") or []):
            continue
        d = os.path.join(M.JOBS, j)
        fc = M.read_json(os.path.join(d, "features.json")) or {}
        res = M.read_json(os.path.join(d, "result.json")) or {}
        gj = json.loads(M.export_job(j, "geojson").body)
        img = len(M.export_job(j, "image").body) if res.get("H_w_to_world") else 0
        print(f"  sheet {r['sheet']}: result.json status={res.get('status')}; features.json status={fc.get('properties', {}).get('status')}, "
              f"placement='{(fc.get('properties', {}).get('placement') or '')[:40]}...'; overlay.png {'yes' if r['overlay'] else 'no'}; "
              f"GeoJSON export {len(gj['features'])} features, low-confidence flag {gj.get('properties', {}).get('placement_low_confidence')}; "
              f"georeferenced image export {img // 1024} kB")
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
