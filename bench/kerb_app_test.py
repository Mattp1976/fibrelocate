"""Check the kerb fit as wired into the pipeline and the web app.

    python bench/kerb_app_test.py pages   [drawing.pdf ref_dir page ...]   real sheets through pipeline.run, kerb fit on
    python bench/kerb_app_test.py same                                     sheets with no kerb data: same pose on as off
    python bench/kerb_app_test.py app     [drawing.pdf page state]         upload one sheet to a local copy of the app
    python bench/kerb_app_test.py appset  [drawing.pdf state]              upload a whole file: sheets, then the set pass
    python bench/kerb_app_test.py offline                                  a dead kerb server must not fail a sheet

Defaults: /tmp/realdl/madison.pdf pages 6-11 against data/ref_us_wi (Madison, Wisconsin publishes kerb lines).
`pages` and `app` make read-only requests to the city's public map server. Nothing is written under data/jobs: the
app test runs on a spare port with FL_DATA in a temporary directory that links to the reference store it needs.
Run one of these at a time: each sheet takes about a minute.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
MADISON = "/tmp/realdl/madison.pdf"


def _H(res):
    return None if res.get("H_w_to_world") is None else np.array(res["H_w_to_world"], float)


def pages(path=MADISON, ref=os.path.join(ROOT, "data", "ref_us_wi"), pgs=(6, 7, 8, 9, 10, 11), out="/tmp/kerbapp"):
    """Each page through pipeline.run with the kerb fit on. Compared with bench/kerb_real.py's rows when they exist."""
    from fibrelocate.pipeline import run
    from fibrelocate.refmap import RefMap
    from fibrelocate.geom import apply
    R = RefMap(ref)
    bench = {}
    bp = os.environ.get("KERB_ROWS", "/tmp/kerbwork/out/kerb_rows.json")
    if os.path.exists(bp):
        bench = {r["page"]: r for r in json.load(open(bp))}
    os.makedirs(out, exist_ok=True)
    rows = []
    for pg in pgs:
        t = time.time()
        res, ir = run(path, R, page=pg - 1, kerb=True)
        k = res.get("kerb_fit") or {}
        acc = res.get("placement_accuracy") or {}
        moved = None
        if k.get("used"):                                   # how far the sheet centre actually moved, measured here
            c = np.mean(ir.frame_w, 0)
            moved = float(np.hypot(*(apply(_H(res), [c])[0] - apply(np.array(k["H_street"]), [c])[0])))
        b = bench.get(pg, {})
        row = dict(page=pg, status=res["status"], kerb_used=bool(k.get("used")), moved_m=k.get("moved_m"),
                   centre_moved_m=None if moved is None else round(moved, 2), median_m=k.get("median_m"),
                   split_half_m=k.get("split_half_m"), reasons=k.get("reasons"), why=k.get("why"),
                   source=k.get("source"), method=acc.get("method_text"), accuracy=acc.get("accuracy_text"),
                   detail=acc.get("detail"), items=len(res.get("elements", [])), seconds=round(time.time() - t, 1),
                   bench_accepted=b.get("accepted"), bench_moved_m=b.get("moved_m"), bench_split_half_m=b.get("split_half_m"),
                   bench_median_m=b.get("kerb_median_m"))
        rows.append(row)
        print(json.dumps(row), flush=True)
        json.dump(rows, open(os.path.join(out, "pages.json"), "w"), indent=1)
    print("\npage  status     kerb fit   moved  median  split-half | kerb_real.py: ok  moved  split-half")
    for r in rows:
        f = lambda v: "   -  " if v is None else f"{v:6.2f}"
        print(f"{r['page']:>4}  {r['status']:<9}  {'accepted' if r['kerb_used'] else 'not used':<9} {f(r['moved_m'])}  {f(r['median_m'])}  "
              f"{f(r['split_half_m'])}     |               {'yes' if r['bench_accepted'] else ('no ' if r['bench_accepted'] is not None else ' - ')} "
              f"{f(r['bench_moved_m'])}  {f(r['bench_split_half_m'])}")
    return rows


def same(cases=(("testset_us/case31.pdf", "data/ref_us_nj"), ("testset/case01.pdf", "data/ref_gb"))):
    """Where no kerb layer exists the result with the kerb fit on must be the result with it off."""
    from fibrelocate.pipeline import run
    from fibrelocate.refmap import RefMap
    ok = True
    for path, ref in cases:
        R = RefMap(os.path.join(ROOT, ref))
        off, _ = run(os.path.join(ROOT, path), R, kerb=False)
        on, _ = run(os.path.join(ROOT, path), R, kerb=True)
        extra = sorted(set(on) - set(off))
        strip = lambda r: {k: v for k, v in r.items() if k not in ("timings_s", "kerb_fit", "placement_accuracy")}
        a, b = json.dumps(strip(off), sort_keys=True, default=float), json.dumps(strip(on), sort_keys=True, default=float)
        pose = (_H(off) is None and _H(on) is None) or (_H(off) is not None and np.array_equal(_H(off), _H(on)))
        ok &= pose and a == b and "kerb_fit" not in off and "placement_accuracy" not in off
        print(json.dumps(dict(case=path, status_off=off["status"], status_on=on["status"], pose_identical=bool(pose),
                              everything_else_identical=a == b, keys_only_with_kerb_on=extra,
                              kerb_record=on.get("kerb_fit"), accuracy=(on.get("placement_accuracy") or {}).get("accuracy_text"),
                              method=(on.get("placement_accuracy") or {}).get("method_text"))), flush=True)
        del R
    print("PASS" if ok else "FAIL")
    return ok


def offline(path=MADISON, ref=os.path.join(ROOT, "data", "ref_us_wi"), pg=9):
    """Kerb server unreachable: the sheet must still be placed, from the street map, with a note saying why."""
    from fibrelocate import sources, pipeline
    from fibrelocate.refmap import RefMap

    def dead(*a, **k):
        raise OSError("network is unreachable (simulated)")
    sources._get = dead
    res, _ = pipeline.run(path, RefMap(ref), page=pg - 1, kerb=True)
    k, acc = res.get("kerb_fit") or {}, res.get("placement_accuracy") or {}
    ok = res["status"] in ("located", "uncertain") and not k.get("used") and acc.get("method") == "street"
    print(json.dumps(dict(page=pg, status=res["status"], kerb_record=k, method=acc.get("method_text"),
                          accuracy=acc.get("accuracy_text"), detail=acc.get("detail"))))
    print("PASS" if ok else "FAIL")
    return ok


def _post_file(url, path, fields):
    bd = "----fl" + uuid.uuid4().hex
    body = io.BytesIO()
    for k, v in fields.items():
        body.write(f'--{bd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.write(f'--{bd}\r\nContent-Disposition: form-data; name="files"; filename="{os.path.basename(path)}"\r\n'
               f'Content-Type: application/pdf\r\n\r\n'.encode())
    body.write(open(path, "rb").read())
    body.write(f"\r\n--{bd}--\r\n".encode())
    rq = urllib.request.Request(url, data=body.getvalue(), headers={"Content-Type": f"multipart/form-data; boundary={bd}"})
    return json.load(urllib.request.urlopen(rq, timeout=120))


def _get(url, timeout=120):
    return urllib.request.urlopen(url, timeout=timeout).read()


SERVER = """
import os, sys
sys.path.insert(0, {root!r})
import uvicorn
import app.main as m
m.bootstrap = lambda: None          # test only: no reference map is loaded (or downloaded) until a job asks for it
uvicorn.run(m.app, host="127.0.0.1", port={port}, log_level="warning")
"""


def app_test(path=MADISON, pg=9, state="WI", port=8765):
    """Start the app on a spare port, upload one sheet, wait, and check what a user would see and download."""
    import fitz
    work = tempfile.mkdtemp(prefix="fl_apptest_", dir="/tmp")
    data = os.path.join(work, "data")
    os.makedirs(os.path.join(data, "jobs"))
    ref = f"ref_us_{state.lower()}"
    os.symlink(os.path.join(ROOT, "data", ref), os.path.join(data, ref))
    one = os.path.join(work, f"sheet_p{pg}.pdf")
    src = fitz.open(path)
    dst = fitz.open()
    dst.insert_pdf(src, from_page=pg - 1, to_page=pg - 1)
    dst.save(one)
    env = dict(os.environ, FL_DATA=data, FL_KERB="1")
    for k in ("APP_PASSWORD", "FL_REQUIRE_PASSWORD"):
        env.pop(k, None)
    srv = subprocess.Popen([sys.executable, "-c", SERVER.format(root=ROOT, port=port)], env=env, cwd=ROOT,
                           stdout=open(os.path.join(work, "server.log"), "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    ok, report = True, dict(work=work)
    try:
        for _ in range(60):
            try:
                _get(base + "/api/health", 5)
                break
            except Exception:
                time.sleep(1)
        jid = _post_file(base + "/api/jobs", one, dict(region="us", state=state))[0]["id"]
        t = time.time()
        while time.time() - t < 600:
            meta = [m for m in json.loads(_get(base + "/api/jobs")) if m["id"] == jid][0]      # what the job list shows
            if meta.get("status") not in ("queued", "running"):
                break
            time.sleep(3)
        job = json.loads(_get(f"{base}/api/jobs/{jid}"))                                    # what the detail panel shows
        acc, res = meta.get("accuracy") or {}, job["result"] or {}
        hp = (job["features"] or {}).get("properties") or {}
        report.update(seconds=round(time.time() - t, 1), status=meta.get("status"), error=meta.get("error"),
                      job_list=dict(placed=(meta.get("placed") or {}).get("short"), method=acc.get("method_text"),
                                    accuracy=acc.get("accuracy_text")),
                      detail_panel=dict(how=(meta.get("placed") or {}).get("text"), method=acc.get("method_text"),
                                        accuracy=acc.get("accuracy_text"), detail=acc.get("detail"),
                                        attribution=acc.get("licence_note"), fit=res.get("model")),
                      kerb_fit={k: v for k, v in (res.get("kerb_fit") or {}).items() if not k.startswith("H_")},
                      geojson_header={k: hp.get(k) for k in ("placement", "placement_method", "expected_accuracy",
                                                             "placement_detail", "kerb_source", "kerb_attribution",
                                                             "attribution")})
        ok &= meta.get("status") == "located" and acc.get("method") == "kerb" and "kerb lines" in (acc.get("method_text") or "")
        ok &= bool(hp.get("kerb_attribution")) and bool(hp.get("expected_accuracy"))
        ex = {}
        for fmt in ("geojson", "gpkg", "kml", "csv", "shp", "dxf", "spans", "boq", "package", "image"):
            try:
                b = _get(f"{base}/api/jobs/{jid}/export/{fmt}")
                ex[fmt] = len(b)
                if fmt == "package":
                    readme = zipfile.ZipFile(io.BytesIO(b)).read("README.txt").decode()
                    report["package_readme_tail"] = readme.splitlines()[-5:]
                    ok &= "kerb" in readme.lower()
                if fmt == "geojson":
                    ok &= "kerb_attribution" in json.loads(b)["properties"]
            except Exception as e:
                ex[fmt] = f"FAILED {type(e).__name__}: {e}"
                if not (fmt == "gpkg" and not meta.get("n_elements")):   # a sheet with no kit on it has never exported
                    ok = False                                           # as GeoPackage; not counted against the kerb wiring
        report["exports_bytes"] = ex
        report["items_on_sheet"] = meta.get("n_elements")
        page = _get(base + "/").decode()
        report["page_has_accuracy_code"] = "accBox" in page and "accLine" in page
        ok &= report["page_has_accuracy_code"]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except Exception:
            srv.kill()
    print(json.dumps(report, indent=1))
    print("PASS" if ok else "FAIL")
    return ok


def app_set_test(path=MADISON, state="WI", port=8766, wait_s=3000):
    """Upload a whole multi-sheet file: every sheet is placed (kerb fit on), then the whole-set pass runs. Reports
    each sheet before and after the set pass, and fails if any sheet claims a kerb fit its final pose does not have."""
    work = tempfile.mkdtemp(prefix="fl_apptest_", dir="/tmp")
    data = os.path.join(work, "data")
    os.makedirs(os.path.join(data, "jobs"))
    ref = f"ref_us_{state.lower()}"
    os.symlink(os.path.join(ROOT, "data", ref), os.path.join(data, ref))
    env = dict(os.environ, FL_DATA=data, FL_KERB="1")
    for k in ("APP_PASSWORD", "FL_REQUIRE_PASSWORD"):
        env.pop(k, None)
    srv = subprocess.Popen([sys.executable, "-c", SERVER.format(root=ROOT, port=port)], env=env, cwd=ROOT,
                           stdout=open(os.path.join(work, "server.log"), "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    ok = True
    try:
        for _ in range(60):
            try:
                _get(base + "/api/health", 5)
                break
            except Exception:
                time.sleep(1)
        created = _post_file(base + "/api/jobs", path, dict(region="us", state=state))
        ids = [c["id"] for c in created]
        t, before, sid = time.time(), {}, None
        while time.time() - t < wait_s:
            metas = {m["id"]: m for m in json.loads(_get(base + "/api/jobs")) if m["id"] in ids}
            sid = sid or next((m.get("set") for m in metas.values() if m.get("set")), None)
            for j, m in metas.items():                      # each sheet as first placed, before the set pass touches it
                if j not in before and m.get("status") not in ("queued", "running"):
                    before[j] = dict(status=m.get("status"), method=(m.get("accuracy") or {}).get("method"))
            st = json.loads(_get(f"{base}/api/sets/{sid}")) if sid else {}
            if len(before) == len(ids) and (not sid or st.get("status") in ("done", "error")):
                break
            time.sleep(5)
        print(json.dumps(dict(work=work, seconds=round(time.time() - t), set_status=st.get("status"), set_note=st.get("note"),
                              changed_by_set=st.get("changed"), set_error=st.get("error"))))
        print("sheet  status(before->after)  method(before->after)   how placed / accuracy / detail")
        first_ok = None
        for j in ids:
            job = json.loads(_get(f"{base}/api/jobs/{j}"))
            m, r = job["meta"], job["result"] or {}
            acc, k = m.get("accuracy") or {}, r.get("kerb_fit") or {}
            hp = (job["features"] or {}).get("properties") or {}
            claim = acc.get("method") == "kerb"
            holds = bool(k.get("used")) and r.get("H_w_to_world") is not None and \
                np.allclose(np.array(k["H_w_to_world"]), np.array(r["H_w_to_world"]), atol=1e-3)
            good = (not claim or holds) and hp.get("placement_method") == acc.get("method_text") and \
                (r.get("placement_accuracy") or {}).get("method_text") == acc.get("method_text")
            ok &= good
            if claim and m.get("n_elements") and first_ok is None:
                first_ok = j
            print(f"{m.get('page', 0) + 1:>5}  {before.get(j, {}).get('status')}->{m.get('status')}  "
                  f"{before.get(j, {}).get('method')}->{acc.get('method')}  items={m.get('n_elements')}  "
                  f"{'OK ' if good else 'STALE CLAIM '}| {(m.get('placed') or {}).get('short')} | {acc.get('accuracy_text')} | "
                  f"{acc.get('detail')} | {m.get('reason') or ''}")
        if first_ok:                                        # exports of a sheet that has kit on it
            ex = {}
            for fmt in ("geojson", "gpkg", "kml", "csv", "shp", "dxf", "spans", "boq", "package", "image"):
                try:
                    b = _get(f"{base}/api/jobs/{first_ok}/export/{fmt}")
                    ex[fmt] = len(b)
                    if fmt == "package":
                        print("package README tail:", zipfile.ZipFile(io.BytesIO(b)).read("README.txt").decode().splitlines()[-4:])
                except Exception as e:
                    ex[fmt] = f"FAILED {type(e).__name__}: {e}"
                    ok = False
            print("exports (bytes):", json.dumps(ex))
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except Exception:
            srv.kill()
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "pages"
    if cmd == "pages":
        pages(*a[1:3], pgs=[int(p) for p in a[3:]]) if len(a) > 3 else pages()
    elif cmd == "same":
        sys.exit(0 if same() else 1)
    elif cmd == "offline":
        sys.exit(0 if offline() else 1)
    elif cmd == "app":
        sys.exit(0 if (app_test(a[1], int(a[2]), a[3]) if len(a) > 3 else app_test()) else 1)
    elif cmd == "appset":
        sys.exit(0 if (app_set_test(a[1], a[2]) if len(a) > 2 else app_set_test()) else 1)
    else:
        print(__doc__)
