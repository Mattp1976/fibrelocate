"""FibreLocate web app: upload drawings, review them on the map, correct, export.

Run locally:   uvicorn app.main:app --port 8000        (FL_DATA defaults to ./data)
Environment:   FL_DATA        data directory (reference store, jobs); on a host, a persistent volume
               APP_PASSWORD   if set, the whole app asks for this password (HTTP basic auth, any username).
                              On a host (Railway, or FL_REQUIRE_PASSWORD=1) the app stays locked until it is set.
               MAX_UPLOAD_MB  per-file upload limit (default 80)
Regions: "gb" (Great Britain, OS open data) and "us" (New Jersey, Census TIGER/Line). On first start
each missing reference store is downloaded and built (UK about 10 minutes, New Jersey about 1 minute).
"""
from __future__ import annotations

import base64
import io
import json
import os
import pickle
import queue
import secrets
import shutil
import sys
import threading
import time
import traceback
import uuid
import zipfile

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fibrelocate import __version__  # noqa: E402
from fibrelocate import export as EX  # noqa: E402
from fibrelocate.geom import apply  # noqa: E402
from fibrelocate.pipeline import run_sheet, solve_manual, assemble, to_geojson, sheets, region_info  # noqa: E402
from fibrelocate.regions import PROFILES, TYPE_NAMES  # noqa: E402
from fibrelocate.readers import read_any  # noqa: E402

DATA = os.path.abspath(os.environ.get("FL_DATA", os.path.join(ROOT, "data")))
JOBS = os.path.join(DATA, "jobs")


def _build_gb(raw, out, log):
    from fibrelocate.build_reference import build_all
    build_all(raw, out, log)


def _build_us_nj(raw, out, log):
    from fibrelocate.build_us import build_state
    build_state("NJ", raw, out, log)


# region key -> reference store; the UI shows one tab per region
REGIONS = {
    "gb": dict(label="UK", coverage="Great Britain", ref=os.path.join(DATA, "ref_gb"), raw=os.path.join(DATA, "raw"),
               build=_build_gb, source="Ordnance Survey open data"),
    "us": dict(label="US", coverage="New Jersey", ref=os.path.join(DATA, "ref_us_nj"), raw=os.path.join(DATA, "raw_us"),
               build=_build_us_nj, source="US Census TIGER/Line"),
}
PASSWORD = os.environ.get("APP_PASSWORD") or None
# Fail closed when hosted: network records are sensitive infrastructure data, so a hosted
# instance without a password serves nothing but the health check.
HOSTED = os.environ.get("FL_REQUIRE_PASSWORD") == "1" or any(
    os.environ.get(k) for k in ("RAILWAY_PROJECT_ID", "RAILWAY_ENVIRONMENT_NAME", "RAILWAY_ENVIRONMENT"))
LOCKED = HOSTED and not PASSWORD and os.environ.get("FL_ALLOW_OPEN") != "1"
MAX_MB = int(os.environ.get("MAX_UPLOAD_MB", "80"))
ALLOWED = {".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dxf"}
os.makedirs(JOBS, exist_ok=True)

app = FastAPI(title="FibreLocate", version=__version__)
STATE = dict(R={}, ready={k: False for k in REGIONS}, errors={}, boot=[], error=None, started=time.time())
Q: "queue.Queue[tuple]" = queue.Queue()
LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# auth (optional)
# ---------------------------------------------------------------------------
@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if LOCKED and request.url.path != "/api/health":
        return Response("FibreLocate is locked. Set the APP_PASSWORD variable on the host; "
                        "the app restarts and then asks for that password.\n",
                        status_code=503, media_type="text/plain")
    if PASSWORD and request.url.path not in ("/api/health",):
        h = request.headers.get("authorization", "")
        ok = False
        if h.lower().startswith("basic "):
            try:
                _, pw = base64.b64decode(h[6:]).decode().split(":", 1)
                ok = secrets.compare_digest(pw, PASSWORD)
            except Exception:
                ok = False
        if not ok:
            return Response("Password required", status_code=401, headers={"WWW-Authenticate": 'Basic realm="FibreLocate"'})
    return await call_next(request)


# ---------------------------------------------------------------------------
# reference map bootstrap
# ---------------------------------------------------------------------------
def _boot_log(m):
    STATE["boot"].append(f"{time.strftime('%H:%M:%S')} {m}")
    STATE["boot"] = STATE["boot"][-200:]
    print(m, flush=True)


def _load(key):
    from fibrelocate.refmap import RefMap
    cfg = REGIONS[key]
    _boot_log(f"Loading the {cfg['coverage']} reference map")
    STATE["R"][key] = RefMap(cfg["ref"], log=_boot_log)
    STATE["ready"][key] = True
    _boot_log(f"{cfg['label']} ready")


def bootstrap():
    """Load the stores that exist first, so one region is usable while another is still being built."""
    have = [k for k, c in REGIONS.items() if os.path.exists(os.path.join(c["ref"], "READY"))]
    for key in have + [k for k in REGIONS if k not in have]:
        cfg = REGIONS[key]
        try:
            if key not in have:
                _boot_log(f"{cfg['coverage']} reference map not found: downloading {cfg['source']} (one-off)")
                cfg["build"](cfg["raw"], cfg["ref"], _boot_log)
                shutil.rmtree(cfg["raw"], ignore_errors=True)    # raw downloads no longer needed
            _load(key)
        except Exception as ex:
            traceback.print_exc()
            STATE["errors"][key] = f"{type(ex).__name__}: {ex}"
            _boot_log(f"{cfg['label']} startup failed: " + STATE["errors"][key])
    if not any(STATE["ready"].values()):
        STATE["error"] = "; ".join(STATE["errors"].values()) or "no reference map"


# ---------------------------------------------------------------------------
# job store
# ---------------------------------------------------------------------------
def jdir(jid):
    if not jid or any(c not in "0123456789abcdef-" for c in jid):
        raise HTTPException(404, "no such job")
    d = os.path.join(JOBS, jid)
    if not os.path.isdir(d):
        raise HTTPException(404, "no such job")
    return d


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=float)
    os.replace(tmp, path)


def update_meta(jid, **kw):
    with LOCK:
        p = os.path.join(JOBS, jid, "meta.json")
        m = read_json(p, {})
        m.update(kw)
        write_json(p, m)
        return m


def near_place(R, xy):
    P = R.places
    d = np.hypot(P["x"].values - xy[0], P["y"].values - xy[1])
    big = P["kind"].isin(R.prof["main_place_kinds"]).values
    d = np.where(big, d, d + 1500)                    # prefer named settlements over hamlets
    i = int(np.argmin(d))
    return dict(name=str(P["display"].iloc[i]), kind=str(P["kind"].iloc[i]), km=round(float(np.hypot(P['x'].iloc[i] - xy[0], P['y'].iloc[i] - xy[1])) / 1000, 1))


def finish(jid, ir, result, R):
    """Persist outputs: result, editable features, preview, overlay, summary."""
    d = os.path.join(JOBS, jid)
    Ai = np.linalg.inv(ir.A_prev2w) if ir.A_prev2w is not None else None
    # sheet positions of detected kit (preview pixels) for the sheet view
    if Ai is not None and result.get("drawing_type") == "map-based":
        for e, s in zip(result.get("elements", []), ir.symbols):
            e["px"] = apply(Ai, [[s["x"], s["y"]]])[0].round(1).tolist()
    overlay = None
    if result.get("H_w_to_world") is not None and ir.preview is not None:
        H = np.array(result["H_w_to_world"]) @ ir.A_prev2w
        quad = apply(Ai, ir.frame_w) if ir.frame_w is not None else None
        png, bounds = EX.map_overlay(ir.preview, H, quad, crs=R.crs)
        with open(os.path.join(d, "overlay.png"), "wb") as f:
            f.write(png)
        overlay = dict(bounds=bounds)
    write_json(os.path.join(d, "result.json"), result)
    fc = to_geojson(result)
    write_json(os.path.join(d, "features.json"), fc)
    els = result.get("elements", [])
    bands = {}
    for e in els:
        bands[e["band"]] = bands.get(e["band"], 0) + 1
    near = near_place(R, np.median([[e["x"], e["y"]] for e in els], 0)) if els else None
    update_meta(jid, status=result["status"], step="done", n_elements=len(els), bands=bands, near=near,
                overlay=overlay, model=result.get("model"), drawing_type=result.get("drawing_type"),
                finished=time.time(), edited=False, reason=result.get("reason"))


def process(jid, kind, payload):
    d = os.path.join(JOBS, jid)
    meta = read_json(os.path.join(d, "meta.json"), {})
    R = STATE["R"][meta.get("region", "gb")]
    t0 = time.time()
    try:
        if kind == "new":
            update_meta(jid, status="running", step="Reading the sheet", started=t0)
            ir = read_any(os.path.join(d, meta["stored"]), page_no=meta.get("page", 0))
            if ir.preview is not None:
                cv2.imwrite(os.path.join(d, "preview.jpg"), cv2.cvtColor(ir.preview, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                update_meta(jid, preview=[int(ir.preview.shape[1]), int(ir.preview.shape[0])])
            ir.image = None
            with open(os.path.join(d, "ir.pkl"), "wb") as f:
                pickle.dump(ir, f)
            result = run_sheet(ir, R, meta.get("hints") or None,
                               progress=lambda s: update_meta(jid, step=s))
        else:
            with open(os.path.join(d, "ir.pkl"), "rb") as f:
                ir = pickle.load(f)
            if kind == "rerun":
                update_meta(jid, status="running", step="Re-running with your hint", hints=payload.get("hints"), started=t0)
                result = run_sheet(ir, R, payload.get("hints") or None, progress=lambda s: update_meta(jid, step=s))
            else:  # manual control points
                update_meta(jid, status="running", step="Applying your control points", started=t0)
                log = []
                geo = solve_manual(R, ir, payload["pairs"], log)
                result = dict(reader=ir.kind, page=ir.page, n_pages=ir.n_pages, notes=list(ir.notes) +
                              ["Position set from your control points, then fitted to the roads."],
                              drawing_type="map-based", hints=meta.get("hints", []), **region_info(R))
                assemble(ir, geo, result)
                result["status"] = "located"
                result["log"] = log
                result["legend_learned"] = [dict(label=e.label, kind=e.kind, type=e.type, dashed=e.dashed) for e in ir.legend]
        result["input"] = meta.get("file")
        result["timings_s"] = dict(result.get("timings_s", {}), total=round(time.time() - t0, 2))
        finish(jid, ir, result, R)
    except Exception as ex:
        traceback.print_exc()
        update_meta(jid, status="error", step="error", error=f"{type(ex).__name__}: {ex}")


def worker():
    while True:
        jid, kind, payload = Q.get()
        reg = read_json(os.path.join(JOBS, jid, "meta.json"), {}).get("region", "gb")
        if not STATE["ready"].get(reg):
            Q.task_done()
            if reg in STATE["errors"]:
                update_meta(jid, status="error", step="error", error="Reference map unavailable: " + STATE["errors"][reg])
            else:                              # that region's map is still being built: other jobs go first
                time.sleep(2)
                Q.put((jid, kind, payload))
            continue
        try:
            process(jid, kind, payload)
        finally:
            Q.task_done()


@app.on_event("startup")
def _startup():
    threading.Thread(target=bootstrap, daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    # re-queue anything interrupted by a restart
    for jid in os.listdir(JOBS):
        m = read_json(os.path.join(JOBS, jid, "meta.json"), {})
        if m.get("status") in ("queued", "running") and m.get("stored"):
            update_meta(jid, status="queued", step="Waiting")
            Q.put((jid, "new", {}))


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
def _ref_info(key):
    R = STATE["R"].get(key)
    return None if R is None else dict(streets=int(len(R.streets)), places=int(len(R.places)), postcodes=int(len(R._pc_keys)))


@app.get("/api/health")
def health():
    return dict(ready=any(STATE["ready"].values()), regions={k: dict(ready=STATE["ready"][k], error=STATE["errors"].get(k),
                                                                      reference=_ref_info(k)) for k in REGIONS},
                error=STATE["error"], version=__version__, queued=Q.qsize(), boot=STATE["boot"][-8:],
                password=bool(PASSWORD), locked=LOCKED)


@app.get("/api/regions")
def regions():
    out = []
    for k, c in REGIONS.items():
        p = PROFILES[k]
        R = STATE["R"].get(k)
        if R is not None:
            p = R.prof
        out.append(dict(key=k, label=c["label"], coverage=c["coverage"], source=c["source"], ready=STATE["ready"][k],
                        error=STATE["errors"].get(k), reference=_ref_info(k), view=p["view"], hint_example=p["hint_example"],
                        postcode_name=p["postcode_name"], export_name=p["export_name"], export_units=p["export_units"],
                        attribution=p["attribution"], type_names=TYPE_NAMES[k]))
    return out


@app.post("/api/jobs")
async def create_jobs(files: list[UploadFile] = File(...), hint: str = Form(""), region: str = Form("gb")):
    if region not in REGIONS:
        raise HTTPException(400, "region must be one of " + ", ".join(REGIONS))
    created = []
    hints = [h.strip() for h in hint.split(";") if h.strip()]
    batch = uuid.uuid4().hex[:8]
    for uf in files:
        ext = os.path.splitext(uf.filename or "")[1].lower()
        if ext not in ALLOWED:
            raise HTTPException(400, f"{uf.filename}: unsupported file type (use PDF, JPG, PNG, TIF or DXF)")
        data = await uf.read()
        if len(data) > MAX_MB * 1024 * 1024:
            raise HTTPException(400, f"{uf.filename}: larger than {MAX_MB} MB")
        tmpdir = os.path.join(JOBS, "_upload_" + uuid.uuid4().hex)
        os.makedirs(tmpdir)
        src = os.path.join(tmpdir, "input" + ext)
        with open(src, "wb") as f:
            f.write(data)
        try:
            pages = sheets(src)
        except Exception:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise HTTPException(400, f"{uf.filename}: could not be read")
        for pg in pages:
            jid = str(uuid.uuid4())
            d = os.path.join(JOBS, jid)
            os.makedirs(d)
            shutil.copy(src, os.path.join(d, "input" + ext))
            meta = dict(id=jid, file=uf.filename, page=pg, n_pages=len(pages), stored="input" + ext, created=time.time(),
                        status="queued", step="Waiting", hints=hints, batch=batch, region=region)
            write_json(os.path.join(d, "meta.json"), meta)
            Q.put((jid, "new", {}))
            created.append(meta)
        shutil.rmtree(tmpdir, ignore_errors=True)
    return created


@app.get("/api/jobs")
def list_jobs():
    out = []
    for jid in os.listdir(JOBS):
        if jid.startswith("_"):
            continue
        m = read_json(os.path.join(JOBS, jid, "meta.json"))
        if m:
            m.setdefault("region", "gb")
            out.append(m)
    out.sort(key=lambda m: (-m.get("created", 0), m.get("page", 0)))
    return out


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    d = jdir(jid)
    meta = read_json(os.path.join(d, "meta.json"), {})
    res = read_json(os.path.join(d, "result.json"))
    fc = read_json(os.path.join(d, "features.json"))
    return dict(meta=meta, result=res, features=fc)


@app.get("/api/jobs/{jid}/preview.jpg")
def preview(jid: str):
    p = os.path.join(jdir(jid), "preview.jpg")
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/jobs/{jid}/overlay.png")
def overlay(jid: str):
    p = os.path.join(jdir(jid), "overlay.png")
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png")


@app.put("/api/jobs/{jid}/features")
async def save_features(jid: str, request: Request):
    d = jdir(jid)
    fc = await request.json()
    if fc.get("type") != "FeatureCollection":
        raise HTTPException(400, "expected a GeoJSON FeatureCollection")
    write_json(os.path.join(d, "features.json"), fc)
    update_meta(jid, edited=True, edited_at=time.time())
    return dict(ok=True)


@app.post("/api/jobs/{jid}/rerun")
async def rerun(jid: str, request: Request):
    jdir(jid)
    body = await request.json()
    hints = [h.strip() for h in str(body.get("hint", "")).split(";") if h.strip()]
    update_meta(jid, status="queued", step="Waiting", hints=hints)
    Q.put((jid, "rerun", dict(hints=hints)))
    return dict(ok=True)


@app.post("/api/jobs/{jid}/manual")
async def manual(jid: str, request: Request):
    jdir(jid)
    body = await request.json()
    pairs = body.get("pairs", [])
    if len(pairs) < 2:
        raise HTTPException(400, "need at least two control points")
    update_meta(jid, status="queued", step="Waiting")
    Q.put((jid, "manual", dict(pairs=pairs)))
    return dict(ok=True)


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    shutil.rmtree(jdir(jid), ignore_errors=True)
    return dict(ok=True)


def _stem(meta):
    base = os.path.splitext(meta.get("file") or "drawing")[0]
    base = "".join(c if c.isalnum() or c in "-_" else "_" for c in base)[:60]
    return base + (f"_p{meta['page'] + 1}" if meta.get("n_pages", 1) > 1 else "")


def _respond(data, mime, filename):
    return Response(data, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/jobs/{jid}/export/{fmt}")
def export_job(jid: str, fmt: str):
    d = jdir(jid)
    meta = read_json(os.path.join(d, "meta.json"), {})
    fc = read_json(os.path.join(d, "features.json"))
    if not fc:
        raise HTTPException(409, "no result yet")
    stem = _stem(meta)
    if fmt == "geojson":
        b, mime, ext = EX.to_geojson(fc)
    elif fmt == "gpkg":
        b, mime, ext = EX.to_gpkg({stem: fc})
    elif fmt == "kml":
        b, mime, ext = EX.to_kml(fc, title=stem)
    elif fmt == "csv":
        b, mime, ext = EX.to_csv(fc)
    elif fmt == "shp":
        b, mime, ext = EX.to_shp_zip(fc, stem)
    elif fmt == "dxf":
        b, mime, ext = EX.to_dxf(fc)
    elif fmt == "image":
        res = read_json(os.path.join(d, "result.json"), {})
        if not res.get("H_w_to_world"):
            raise HTTPException(409, "drawing not located")
        with open(os.path.join(d, "ir.pkl"), "rb") as f:
            ir = pickle.load(f)
        H = np.array(res["H_w_to_world"]) @ ir.A_prev2w
        quad = apply(np.linalg.inv(ir.A_prev2w), ir.frame_w) if ir.frame_w is not None else None
        b, mime, ext = EX.georef_image_zip(ir.preview, H, quad, stem, crs=res.get("crs", "EPSG:27700"),
                                           export_crs=res.get("export_crs"),
                                           export_name=res.get("export_name") or "British National Grid")
        return _respond(b, mime, f"{stem}_georeferenced.zip")
    else:
        raise HTTPException(400, "format must be geojson, gpkg, kml, csv, shp, dxf or image")
    return _respond(b, mime, f"{stem}.{ext}")


@app.get("/api/export/{fmt}")
def export_all(fmt: str, ids: str = "", region: str = ""):
    want = [i for i in ids.split(",") if i]
    fcs = {}
    for jid in (want or [j for j in os.listdir(JOBS) if not j.startswith("_")]):
        try:
            d = jdir(jid)
        except HTTPException:
            continue
        meta = read_json(os.path.join(d, "meta.json"), {})
        fc = read_json(os.path.join(d, "features.json"))
        if region and meta.get("region", "gb") != region:
            continue
        if fc and meta.get("status") in ("located", "uncertain"):
            fcs[_stem(meta) + "_" + jid[:4]] = fc
    if not fcs:
        raise HTTPException(409, "nothing located yet")
    if fmt == "gpkg":
        b, mime, ext = EX.to_gpkg(fcs)
    elif fmt == "geojson":
        feats = []
        for k, fc in fcs.items():
            for f in fc["features"]:
                f["properties"]["drawing"] = k
                feats.append(f)
        b, mime, ext = EX.to_geojson(dict(type="FeatureCollection", features=feats))
    elif fmt == "csv":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for k, fc in fcs.items():
                z.writestr(f"{k}.csv", EX.to_csv(fc)[0])
        b, mime, ext = buf.getvalue(), "application/zip", "zip"
    else:
        raise HTTPException(400, "format must be gpkg, geojson or csv")
    return _respond(b, mime, f"fibrelocate_all.{ext}")


STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(STATIC, "index.html")) as f:
        return f.read()
