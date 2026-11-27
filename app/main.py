"""FibreLocate web app: upload drawings, review them on the map, correct, export.

Run locally:   uvicorn app.main:app --port 8000        (FL_DATA defaults to ./data)
Environment:   FL_DATA        data directory (reference store, jobs); on a host, a persistent volume
               APP_PASSWORD   if set, the app shows a sign-in page (session cookie, 30 days); scripts may
                              send HTTP basic auth with any username. On a host (Railway, or
                              FL_REQUIRE_PASSWORD=1) the app stays locked until it is set.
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
from fibrelocate.regions import PROFILES, TYPE_NAMES, US_STATES  # noqa: E402
from fibrelocate.readers import read_any  # noqa: E402

DATA = os.path.abspath(os.environ.get("FL_DATA", os.path.join(ROOT, "data")))
JOBS = os.path.join(DATA, "jobs")


def _build_gb(raw, out, log):
    from fibrelocate.build_reference import build_all
    build_all(raw, out, log)


def _build_us(state):
    def b(raw, out, log):
        from fibrelocate.build_us import build_state
        build_state(state, raw, out, log)
    return b


# The UI shows one tab per region. The UK is one national store; the US is one store per state, built the
# first time a drawing from that state arrives (New Jersey is built at start-up).
REGIONS = {"gb": dict(label="UK", coverage="Great Britain", source="Ordnance Survey open data"),
           "us": dict(label="US", coverage="United States", source="US Census TIGER/Line")}
DEFAULT_STATE = "NJ"
MAX_US_LOADED = int(os.environ.get("FL_MAX_STATES_LOADED", "4"))


def store_key(region, state=None):
    return "gb" if region == "gb" else f"us:{(state or DEFAULT_STATE).upper()}"


def store_cfg(key):
    if key == "gb":
        return dict(label="UK", coverage="Great Britain", ref=os.path.join(DATA, "ref_gb"), raw=os.path.join(DATA, "raw"),
                    build=_build_gb, source="Ordnance Survey open data")
    st = key.split(":")[1]
    return dict(label="US", coverage=US_STATES[st][1], ref=os.path.join(DATA, f"ref_us_{st.lower()}"),
                raw=os.path.join(DATA, "raw_us", st), build=_build_us(st), source="US Census TIGER/Line")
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
STATE = dict(R={}, ready={}, building=set(), errors={}, boot=[], error=None, started=time.time())
BUILD_LOCK = threading.Lock()
Q: "queue.Queue[tuple]" = queue.Queue()
LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# auth (optional): a sign-in page that sets a signed session cookie. Scripts can still
# send HTTP basic auth (any username). No browser pop-up: some phone browsers and in-app
# web views never show one, they just print "Password required".
# ---------------------------------------------------------------------------
import hashlib  # noqa: E402
import hmac  # noqa: E402
from urllib.parse import quote, unquote  # noqa: E402

SESSION_COOKIE = "fl_session"
SESSION_DAYS = 30
OPEN_PATHS = ("/api/health", "/login", "/logout", "/favicon.ico")


def _session_key():
    # derived from the password, so changing APP_PASSWORD signs everyone out
    return hashlib.sha256(("fibrelocate-session:" + (PASSWORD or "")).encode()).digest()


def _make_session():
    exp = str(int(time.time()) + SESSION_DAYS * 86400)
    sig = hmac.new(_session_key(), exp.encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def _session_ok(tok):
    try:
        exp, sig = (tok or "").split(".", 1)
        good = hmac.new(_session_key(), exp.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, good) and int(exp) > time.time()
    except Exception:
        return False


def _basic_ok(request):
    h = request.headers.get("authorization", "")
    if not h.lower().startswith("basic "):
        return False
    try:
        _, pw = base64.b64decode(h[6:]).decode().split(":", 1)
        return secrets.compare_digest(pw, PASSWORD)
    except Exception:
        return False


def _safe_next(n):
    n = unquote(n or "/")
    return n if n.startswith("/") and not n.startswith("//") and "\\" not in n else "/"


def _login_page(msg="", nxt="/", status=200):
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Sign in · FibreLocate</title>
<style>
:root{{--ink:#14161a;--acc:#d9481f;--field:#f3f1ec;--rule:#dcdad3;--muted:#5a6067}}
*{{box-sizing:border-box}}html,body{{height:100%;margin:0}}
body{{background:var(--field);color:var(--ink);font:16px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;display:flex;flex-direction:column}}
header{{background:var(--ink);color:#fff;padding:14px 18px;font:700 22px/1.2 system-ui,sans-serif;letter-spacing:-.01em}}
main{{flex:1;display:flex;align-items:flex-start;justify-content:center;padding:48px 18px}}
form{{background:#fff;border:1px solid var(--rule);border-radius:10px;padding:24px;width:100%;max-width:380px}}
h1{{font-size:22px;margin:0 0 6px}}p{{margin:0 0 16px;color:var(--muted);font-size:15px}}
label{{display:block;font-weight:600;font-size:14px;margin-bottom:6px}}
input{{width:100%;height:48px;border:1px solid #b9b6ad;border-radius:7px;padding:0 12px;font-size:17px}}
input:focus-visible,button:focus-visible{{outline:3px solid #f59e0b;outline-offset:2px}}
button{{margin-top:14px;width:100%;height:48px;border:0;border-radius:7px;background:var(--acc);color:#fff;font-weight:700;font-size:17px;cursor:pointer}}
.err{{color:#b42318;font-weight:600;margin:12px 0 0}}
</style></head><body><header>FibreLocate</header><main>
<form method="post" action="/login"><h1>Sign in</h1><p>Enter the password you were given.</p>
<input type="hidden" name="next" value="{quote(nxt)}">
<label for="pw">Password</label><input id="pw" name="password" type="password" autocomplete="current-password" autofocus required>
<button type="submit">Sign in</button>{'<p class="err" role="alert">' + msg + '</p>' if msg else ''}
</form></main></body></html>"""
    return HTMLResponse(html, status_code=status, headers={"Cache-Control": "no-store"})


@app.middleware("http")
async def auth(request: Request, call_next):
    path = request.url.path
    if LOCKED and path != "/api/health":
        return Response("FibreLocate is locked. Set the APP_PASSWORD variable on the host; "
                        "the app restarts and then asks for that password.\n",
                        status_code=503, media_type="text/plain")
    if PASSWORD and path not in OPEN_PATHS:
        if not (_session_ok(request.cookies.get(SESSION_COOKIE)) or _basic_ok(request)):
            if request.method == "GET" and not path.startswith("/api/"):
                nxt = path + (("?" + request.url.query) if request.url.query else "")
                return Response(status_code=303, headers={"Location": "/login?next=" + quote(nxt, safe="")})
            return JSONResponse({"detail": "Sign in first"}, status_code=401)
    return await call_next(request)


@app.get("/login", response_class=HTMLResponse)
def login_form(next: str = "/"):
    if not PASSWORD:
        return Response(status_code=303, headers={"Location": "/"})
    return _login_page(nxt=_safe_next(next))


@app.post("/login")
def login(request: Request, password: str = Form(""), next: str = Form("/")):
    if PASSWORD and secrets.compare_digest(password.strip(), PASSWORD):
        r = Response(status_code=303, headers={"Location": _safe_next(next)})
        secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        r.set_cookie(SESSION_COOKIE, _make_session(), max_age=SESSION_DAYS * 86400, httponly=True, secure=secure,
                     samesite="lax", path="/")
        return r
    time.sleep(0.6)                               # slows password guessing
    return _login_page("That password didn't match. Try again.", _safe_next(next), status=401)


@app.get("/logout")
def logout():
    r = Response(status_code=303, headers={"Location": "/login"})
    r.delete_cookie(SESSION_COOKIE, path="/")
    return r


# ---------------------------------------------------------------------------
# reference map bootstrap
# ---------------------------------------------------------------------------
def _boot_log(m):
    STATE["boot"].append(f"{time.strftime('%H:%M:%S')} {m}")
    STATE["boot"] = STATE["boot"][-200:]
    print(m, flush=True)


def _built(key):
    return os.path.exists(os.path.join(store_cfg(key)["ref"], "READY"))


def _load(key):
    from fibrelocate.refmap import RefMap
    cfg = store_cfg(key)
    _boot_log(f"Loading the {cfg['coverage']} reference map")
    R = RefMap(cfg["ref"], log=_boot_log)
    with LOCK:
        STATE["R"][key] = R
        STATE["ready"][key] = True
        us = [k for k in STATE["R"] if k.startswith("us:")]
        while len(us) > MAX_US_LOADED:                 # keep memory bounded: drop the state used longest ago
            old = us.pop(0)
            if old != key:
                STATE["R"].pop(old, None)
                STATE["ready"][old] = False
    _boot_log(f"{cfg['coverage']} ready")
    return R


def _build(key):
    cfg = store_cfg(key)
    try:
        _boot_log(f"{cfg['coverage']} reference map not found: downloading {cfg['source']} (one-off)")
        cfg["build"](cfg["raw"], cfg["ref"], _boot_log)
        shutil.rmtree(cfg["raw"], ignore_errors=True)        # raw downloads no longer needed
        _load(key)
    except Exception as ex:
        traceback.print_exc()
        STATE["errors"][key] = f"{type(ex).__name__}: {ex}"
        _boot_log(f"{cfg['coverage']} map failed: " + STATE["errors"][key])
    finally:
        STATE["building"].discard(key)


def ensure_store(key):
    """The loaded reference map for a store key, loading it if built; otherwise start building it and return None."""
    R = STATE["R"].get(key)
    if R is not None:
        with LOCK:                                     # mark as recently used
            STATE["R"][key] = STATE["R"].pop(key)
        return R
    if key in STATE["errors"]:
        return None
    if _built(key):
        with BUILD_LOCK:
            if STATE["R"].get(key) is None:
                return _load(key)
            return STATE["R"][key]
    with BUILD_LOCK:
        if key not in STATE["building"]:
            STATE["building"].add(key)
            threading.Thread(target=_build, args=(key,), daemon=True).start()
    return None


def bootstrap():
    """UK and New Jersey at start-up (whichever exists loads first); other states on demand."""
    keys = ["gb", store_key("us", DEFAULT_STATE)]
    for key in sorted(keys, key=lambda k: not _built(k)):
        if _built(key):
            try:
                _load(key)
            except Exception as ex:
                traceback.print_exc()
                STATE["errors"][key] = f"{type(ex).__name__}: {ex}"
        else:
            STATE["building"].add(key)
            _build(key)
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
    R = ensure_store(store_key(meta.get("region", "gb"), meta.get("state")))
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
        m = read_json(os.path.join(JOBS, jid, "meta.json"), {})
        key = store_key(m.get("region", "gb"), m.get("state"))
        if ensure_store(key) is None:
            Q.task_done()
            if key in STATE["errors"]:
                update_meta(jid, status="error", step="error", error="Reference map unavailable: " + STATE["errors"][key])
            else:                              # that map is still being built: other jobs go first
                cov = store_cfg(key)["coverage"]
                if m.get("step") != f"Preparing the {cov} map (one-off, a few minutes)":
                    update_meta(jid, step=f"Preparing the {cov} map (one-off, a few minutes)")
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


def _state_info(st):
    key = store_key("us", st)
    fips, name, lat, lng, zoom = US_STATES[st]
    return dict(code=st, name=name, loaded=STATE["R"].get(key) is not None, built=_built(key),
                building=key in STATE["building"], error=STATE["errors"].get(key), reference=_ref_info(key),
                view=dict(lat=lat, lng=lng, zoom=zoom))


@app.get("/api/health")
def health():
    us = {st: _state_info(st) for st in US_STATES}
    regions = {"gb": dict(ready=bool(STATE["ready"].get("gb")), error=STATE["errors"].get("gb"), reference=_ref_info("gb")),
               "us": dict(ready=any(v["built"] for v in us.values()), states={k: v for k, v in us.items()
                                                                             if v["built"] or v["building"] or v["error"]})}
    return dict(ready=any(STATE["ready"].values()), regions=regions, error=STATE["error"], version=__version__,
                queued=Q.qsize(), boot=STATE["boot"][-8:], password=bool(PASSWORD), locked=LOCKED)


@app.get("/api/regions")
def regions():
    out = []
    for k, c in REGIONS.items():
        p = PROFILES[k]
        d = dict(key=k, label=c["label"], coverage=c["coverage"], source=c["source"], view=p["view"],
                 hint_example=p["hint_example"], postcode_name=p["postcode_name"], export_units=p["export_units"],
                 attribution=p["attribution"], type_names=TYPE_NAMES[k])
        if k == "gb":
            d.update(ready=bool(STATE["ready"].get("gb")), error=STATE["errors"].get("gb"), reference=_ref_info("gb"),
                     export_name=p["export_name"])
        else:
            d.update(states=[_state_info(st) for st in sorted(US_STATES, key=lambda s: US_STATES[s][1])],
                     default_state=DEFAULT_STATE, export_name="State Plane (US ft) for the drawing's zone")
        out.append(d)
    return out


@app.post("/api/jobs")
async def create_jobs(files: list[UploadFile] = File(...), hint: str = Form(""), region: str = Form("gb"),
                      state: str = Form(DEFAULT_STATE)):
    if region not in REGIONS:
        raise HTTPException(400, "region must be one of " + ", ".join(REGIONS))
    state = (state or DEFAULT_STATE).upper()
    if region == "us" and state not in US_STATES:
        raise HTTPException(400, "unknown US state: " + state)
    if region == "us":
        ensure_store(store_key("us", state))           # starts the one-off build now, while the upload is queued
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
                        status="queued", step="Waiting", hints=hints, batch=batch, region=region,
                        state=state if region == "us" else None)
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
    st = str(body.get("state") or "").upper()
    if st:
        if st not in US_STATES:
            raise HTTPException(400, "unknown US state: " + st)
        update_meta(jid, state=st)
        ensure_store(store_key("us", st))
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
def export_job(jid: str, fmt: str, schema: str = "fibrelocate"):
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
    elif fmt == "spans":
        b, mime, ext = EX.to_spans_csv(fc, EX.load_schema(schema))
        return _respond(b, mime, f"{stem}_spans.csv")
    elif fmt == "boq":
        b, mime, ext = EX.to_boq_csv(fc)
        return _respond(b, mime, f"{stem}_bill_of_quantities.csv")
    elif fmt == "package":
        b, mime, ext = EX.to_package(fc, stem, schema)
        return _respond(b, mime, f"{stem}_construction_package.zip")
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
        raise HTTPException(400, "format must be geojson, gpkg, kml, csv, shp, dxf, image, spans, boq or package")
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
