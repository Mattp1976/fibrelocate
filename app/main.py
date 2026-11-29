"""FibreLocate web app: upload drawings, review them on the map, correct, export.

Run locally:   uvicorn app.main:app --port 8000        (FL_DATA defaults to ./data)
Environment:   FL_DATA        data directory (reference store, jobs); on a host, a persistent volume
               APP_PASSWORD   if set, the app shows a sign-in page (session cookie, 30 days); scripts may
                              send HTTP basic auth with any username. On a host (Railway, or
                              FL_REQUIRE_PASSWORD=1) the app stays locked until it is set.
               MAX_UPLOAD_MB  per-file upload limit (default 80)
               FL_KERB        0 turns off the fine fit to surveyed kerb lines (default on; it makes one
                              read-only request to a city's public map server where one publishes kerbs);
                              FL_KERB_TIMEOUT seconds per request (default 20)
Regions: "gb" (Great Britain, OS open data) and "us" (New Jersey, Census TIGER/Line). On first start
each missing reference store is downloaded and built (UK about 10 minutes, New Jersey about 1 minute).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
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
from fibrelocate.pipeline import (run_sheet, solve_manual, assemble, to_geojson, sheets, region_info,  # noqa: E402
                                  result_from_pose, demote, shift_result, describe_accuracy, refit_kerbs, set_pose_hint,
                                  kerb_enabled, kerb_record_current)
from fibrelocate import chain  # noqa: E402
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


def own_placement(result):
    """How a sheet processed on its own was placed, in plain words (None if it was not placed)."""
    if result.get("status") != "located":
        return None
    if result.get("drawing_type") == "schematic":
        return dict(how="labels", short="from the place labels on it", text="Placed from the place labels on it (a schematic, not a scaled plan).")
    if str(result.get("model", "")).startswith("manual"):
        return dict(how="manual", short="from your control points", text="Placed from your control points.")
    return dict(how="own", short="from its own street names", text="Placed from its own street names.")


def accuracy_of(result, placed):
    """Placement method and expected accuracy in plain words (pipeline.describe_accuracy), for the job list, the
    detail panel and the exports. Worked out from the result as it stands, so a sheet moved after its kerb fit
    never keeps the kerb-fit wording."""
    acc = describe_accuracy(result, low_conf=bool(placed and placed.get("low_conf")))
    if acc and placed and placed.get("how") == "manual" and acc.get("method") == "street":
        acc["method_text"] = "Placed from your control points and the street map"
    return acc


def finish(jid, ir, result, R, placed=None, **extra):
    """Persist outputs: result, editable features, preview, overlay, summary.
    placed: how the sheet was placed (dict(how, short, text, low_conf, ...)); worked out here for a sheet on its own."""
    d = os.path.join(JOBS, jid)
    placed = placed or own_placement(result)
    result["placement"] = placed
    acc = accuracy_of(result, placed)
    result["placement_accuracy"] = acc
    extra.setdefault("accuracy", acc)
    if placed and placed["text"] not in result.setdefault("notes", []):
        result["notes"].append(placed["text"])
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
                finished=time.time(), edited=False, reason=result.get("reason"), placed=placed, **extra)


def save_ir(d, ir):
    """Keep the sheet's reading for re-runs, hand fixes and the whole-set pass. The OCR hook is a function tied to
    the full-size page image: it cannot be stored and is not kept."""
    hook, ir.ocr_map = ir.ocr_map, None
    try:
        tmp = os.path.join(d, "ir.pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(ir, f)
        os.replace(tmp, os.path.join(d, "ir.pkl"))
    finally:
        ir.ocr_map = hook


def process(jid, kind, payload):
    d = os.path.join(JOBS, jid)
    meta = read_json(os.path.join(d, "meta.json"), {})
    R = ensure_store(store_key(meta.get("region", "gb"), meta.get("state")))
    t0 = time.time()
    try:
        own = os.path.join(d, "result_own.json")   # a new result for the sheet on its own replaces the one the set pass kept
        if os.path.exists(own):
            os.remove(own)
        if kind == "new":
            update_meta(jid, status="running", step="Reading the sheet", started=t0)
            ir = read_any(os.path.join(d, meta["stored"]), page_no=meta.get("page", 0))
            if ir.preview is not None:
                cv2.imwrite(os.path.join(d, "preview.jpg"), cv2.cvtColor(ir.preview, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                update_meta(jid, preview=[int(ir.preview.shape[1]), int(ir.preview.shape[0])])
            page_img = ir.image if ir.image_vec is None else None   # only needed where there is no photo-free render
            ir.image = None
            save_ir(d, ir)
            result = run_sheet(ir, R, meta.get("hints") or None,
                               progress=lambda s: update_meta(jid, step=s), kerb_image=page_img)
            page_img = None
            save_ir(d, ir)                       # with anything the locate step read by OCR: the set pass needs it
        else:
            with open(os.path.join(d, "ir.pkl"), "rb") as f:
                ir = pickle.load(f)
            update_meta(jid, user_fixed=(kind == "manual"))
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


# ---------------------------------------------------------------------------
# whole-set pass: the sheets of one uploaded file, checked and placed against each other
# ---------------------------------------------------------------------------
def set_path(sid):
    if not sid or any(c not in "0123456789abcdef" for c in sid):
        raise HTTPException(404, "no such set")
    return os.path.join(JOBS, f"_set_{sid}.json")


def new_set(sid, jobs, filename, region, state):
    write_json(set_path(sid), dict(id=sid, jobs=jobs, file=filename, region=region, state=state, status="pending",
                                   created=time.time()))


def update_set(sid, **kw):
    with LOCK:
        rec = read_json(set_path(sid), {})
        rec.update(kw)
        write_json(set_path(sid), rec)
        return rec


def _same_pose(a, b):
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.allclose(a / a[2, 2], b / b[2, 2], rtol=0, atol=1e-3))


SET_ASIDE = "Set aside: its own street names put it out of sequence with the sheets either side of it, so this position is not trusted."


def set_placement(st, ir, result, title_scale):
    """How the whole-set pass left one sheet, in plain words: dict(how, short, text, low_conf, ...) or None."""
    by = st.get("placed_by") or ""
    frm = (st.get("chain_fit") or {}).get("from_page")
    frm_txt = f" (sheet {frm + 1})" if frm is not None else ""
    p = None
    if st["status"] == "located" and st["H"] is not None:
        if by.startswith("adjoining sheet, then"):
            p = dict(how="neighbour_confirmed", short="from the adjoining sheet, confirmed by its own street names",
                     text=f"Placed from the adjoining sheet{frm_txt} at the match line, then confirmed by its own street names.")
        elif by.startswith("adjoining sheet"):
            p = dict(how="neighbour", low_conf=True, short="from the adjoining sheet only: lower confidence",
                     text=f"Placed from the adjoining sheet{frm_txt} at the match line. Its own street names were not enough "
                          "to confirm the position: lower confidence, check it against the map.")
        else:
            p = own_placement(result) or dict(how="own", short="from its own street names", text="Placed from its own street names.")
        if frm is not None and p["how"].startswith("neighbour"):
            p["from_sheet"] = frm + 1
        if st.get("station_moved_m") is not None:
            p["station_moved_m"] = st["station_moved_m"]
            p["short"] += "; set along the road by the stationing"
            p["text"] += (f" Its position along the road is set by the stationing written across the join"
                          f" (moved {st['station_moved_m']:.0f} m). Along the road it may still be out by 10 m or more.")
        mv = st.get("snapped_to_coords_m")
        if mv is not None:
            p["moved_m"] = mv
            p["short"] += "; moved onto coordinates printed on it"
            p["text"] += f" Moved {mv:.0f} m along the road onto coordinates printed on it."
    elif st.get("set_aside"):
        p = dict(how="set_aside", short="set aside: out of sequence with its neighbours", text=SET_ASIDE)
    if p is not None and p["how"] not in ("manual", "labels", "set_aside") and getattr(ir, "scale_locked", False) \
            and ir.scale_hint and title_scale and abs(ir.scale_hint / title_scale - 1) > 0.04:
        p["set_scale"], p["title_scale"] = int(ir.scale_hint), int(title_scale)
        p["text"] += f" Set scale 1:{ir.scale_hint} used; the title block says 1:{title_scale}."
    return p


def _load_set_sheet(jid):
    """One sheet for the set pass: its reading without the page images (memory stays small however long the set),
    and the result it got on its own. None if it has neither."""
    d = os.path.join(JOBS, jid)
    meta = read_json(os.path.join(d, "meta.json"), {})
    cur = read_json(os.path.join(d, "result.json"))
    own_p = os.path.join(d, "result_own.json")
    if cur is None or not os.path.exists(os.path.join(d, "ir.pkl")):
        return None
    if not os.path.exists(own_p):                    # keep the sheet's own result: a later set pass starts from it again
        write_json(own_p, cur)
    own = read_json(own_p) or cur
    with open(os.path.join(d, "ir.pkl"), "rb") as f:
        ir = pickle.load(f)
    ir.preview = ir.image = ir.image_vec = ir.ocr_map = None
    own.pop("placement", None)
    try:
        mls = chain.matchlines(ir)                   # match lines read on this sheet itself
    except Exception:
        mls = []
    n_ml, sides = len(mls), sorted({m["side"] for m in mls})
    return dict(jid=jid, meta=meta, ir=ir, own=own, cur=cur, title_scale=ir.scale_hint, n_ml=n_ml, sides=sides,
                own_status=own.get("status"), own_H=own.get("H_w_to_world"))


def kit_check_for_set(jids, log):
    """The set's own bill of materials against the kit found on its sheets, counted once where sheets overlap.
    Returns dict(rows=[dict(desc, stated, found)], note) or None when the set states no counts the tool can read."""
    from fibrelocate import bom
    metas = {j: read_json(os.path.join(JOBS, j, "meta.json"), {}) for j in jids if os.path.isdir(os.path.join(JOBS, j))}
    if not metas:
        return None
    j0 = next(iter(metas))
    path = os.path.join(JOBS, j0, metas[j0].get("stored") or "")
    if not path.lower().endswith(".pdf") or not os.path.exists(path):
        return None
    rows = bom.read_bom(path)
    stated_ft, ft_rows = bom.path_footage(rows)
    if not any(r["unit"] == "each" for r in rows) and stated_ft is None:
        return None
    counts, placed = {}, []
    lengths = []                                     # (implied scale, measured route feet, located) per map sheet
    for j, m in metas.items():
        res = read_json(os.path.join(JOBS, j, "result.json")) or {}
        if res.get("drawing_type") not in (None, "map-based"):
            continue
        rb = (res.get("boq") or {}).get("routes") or {}
        cover = bool(rows) and m.get("page") == rows[0].get("page")     # the bill's own page is the cover
        if rb and res.get("implied_scale") and not cover:
            lengths.append((float(res["implied_scale"]), sum(v.get("measured") or 0 for v in rb.values()),
                            res.get("status") == "located"))
        fc = read_json(os.path.join(JOBS, j, "features.json")) or {}
        feats = [f for f in fc.get("features", []) if f.get("geometry", {}).get("type") == "Point"
                 and not f.get("properties", {}).get("deleted")] if fc else []
        items = ([(f["properties"].get("legend_label"), f["properties"].get("status"),
                   (float(res["elements"][i]["x"]), float(res["elements"][i]["y"])) if i < len(res.get("elements", [])) else None)
                  for i, f in enumerate(feats)] if feats else
                 [(e.get("legend_label"), e.get("status"), (float(e["x"]), float(e["y"]))) for e in res.get("elements", [])])
        for lab, st, xy in items:
            if not lab:
                continue
            if res.get("status") == "located" and xy is not None:
                # the same item drawn where two sheets overlap is one item
                if any(l2 == lab and abs(xy[0] - x2) < 1.5 and abs(xy[1] - y2) < 1.5 and j2 != j for l2, x2, y2, j2 in placed):
                    continue
                placed.append((lab, xy[0], xy[1], j))
            counts[lab] = counts.get(lab, 0) + 1
    out = bom.compare(rows, counts)
    footage = None
    if stated_ft and lengths:
        # the set's construction sheets share one scale; the cover and overview are drawn smaller and are left out
        ref = [sc for sc, _, ok in lengths if ok] or [sc for sc, _, _ in lengths]
        med = float(np.median(ref))
        meas = sum(ft for sc, ft, _ in lengths if abs(sc / med - 1) < 0.045)
        n_sh = sum(1 for sc, _, _ in lengths if abs(sc / med - 1) < 0.045)
        if meas > 0:
            footage = dict(stated=round(stated_ft), measured=round(meas), sheets=n_sh, rows=ft_rows,
                           pct=round(100 * meas / stated_ft))
    if not out and not footage:
        return None
    bits = []
    for r in out:
        name = re.sub(r"\s+", " ", r["desc"]).strip()
        bits.append(f"{name}: {r['found']} of {r['stated']}" if r["found"] is not None else f"{name}: {r['stated']} stated, not read")
    if footage:
        bits.append(f"route footage measured {footage['measured']:,} ft against {footage['stated']:,} ft of "
                    f"{' + '.join(footage['rows']).lower()} stated ({footage['pct']}%)")
    log.append("kit check: " + "; ".join(bits))
    return dict(rows=out, footage=footage, note="Kit found against the set's own bill of materials: " + "; ".join(bits) + ".")


def approx_from_key_map(sid, jids, R, log):
    """Give each sheet of a set that is still not located a rough position from the cover's key map, where the set
    has one and it can be found in public aerial imagery. The sheet stays "not located": this is a circle on the
    map to start from, not a placement. Returns how many sheets got one."""
    metas = {j: read_json(os.path.join(JOBS, j, "meta.json"), {}) for j in jids if os.path.isdir(os.path.join(JOBS, j))}
    for j, m in metas.items():                       # a sheet placed since the last pass no longer needs one
        if m.get("approx") and m.get("status") == "located":
            update_meta(j, approx=None)
    need = {m.get("page"): j for j, m in metas.items()
            if m.get("status") in ("failed", "uncertain") and not m.get("user_fixed")}
    if len(need) < 1 or R is None or not str(getattr(R, "crs", "")).upper().startswith("EPSG"):
        return 0
    j0 = next(iter(metas))
    path = os.path.join(JOBS, j0, metas[j0].get("stored") or "")
    if not path.lower().endswith(".pdf") or not os.path.exists(path):
        return 0
    if os.environ.get("FL_KEYMAP", "1") == "0":
        return 0
    update_set(sid, step="Looking for the cover's key map in aerial imagery")
    from fibrelocate import keymap
    got = keymap.approx_set(R, path, log)
    n = 0
    for pg, j in need.items():
        a = got.get(pg)
        if not a:
            if metas[j].get("approx"):
                update_meta(j, approx=None)
            continue
        lon, lat = R.to_wgs84.transform(a["x"], a["y"])
        r = int(a["radius_m"])
        approx = dict(lat=round(float(lat), 6), lon=round(float(lon), 6), radius_m=r, label=a["label"], how="key_map",
                      text=f"Approximate position only: within about {r} m of the point shown. It comes from the key "
                           f"map on the cover (sheet {a['label']}), found in public aerial imagery. The sheet itself "
                           "could not be placed, so nothing on it has a position yet.")
        update_meta(j, approx=approx)
        rp = os.path.join(JOBS, j, "result.json")
        res = read_json(rp)
        if res is not None:
            res["approx"] = approx
            write_json(rp, res)
        n += 1
    return n


def process_set(sid):
    """Run chain.solve_set over the sheets of one file and store what changed. Returns "wait" if sheets are still
    queued. Sheets fixed by hand are used as they stand and never altered."""
    rec = read_json(set_path(sid), {})
    jids = [j for j in rec.get("jobs", []) if os.path.isdir(os.path.join(JOBS, j))]
    metas = {j: read_json(os.path.join(JOBS, j, "meta.json"), {}) for j in jids}
    if any(m.get("status") in ("queued", "running") for m in metas.values()):
        return "wait"
    R = ensure_store(store_key(rec.get("region", "gb"), rec.get("state")))
    t0 = time.time()
    update_set(sid, status="running", started=t0, step="Checking the sheets against each other")
    for j in jids:
        update_meta(j, set_busy="Checking this sheet against the rest of the set")
    log, changed, err, no_ml = [], [], None, False
    before = after = low = aside = 0
    try:
        sheets_ = [s for s in (_load_set_sheet(j) for j in jids) if s is not None]
        sheets_.sort(key=lambda s: s["ir"].page)
        before = sum(1 for s in sheets_ if s["own"].get("status") == "located")
        # Only a set joined by match lines is solved as a set. A design pack of separate plans (an overview and
        # details at different scales, say) has nothing tying one sheet to the next: its sheets stay as placed.
        strip = sum(1 for s in sheets_ if s["n_ml"]) >= 2
        grid = strip and chain.is_grid([s["sides"] for s in sheets_])
        if grid:
            # a grid of map tiles: page order says nothing about which sheets adjoin, so the strip solver (which
            # assumes the next page joins at the far edge) would set good sheets aside. Each stands on its own.
            strip = False
            log.append("grid: the sheets join on edges at right angles, so each is placed on its own")
        no_ml = not strip
        runs, run = [], []                           # consecutive pages only: a missing sheet breaks the chain
        for s in sheets_:
            if run and s["ir"].page != run[-1]["ir"].page + 1:
                runs.append(run)
                run = []
            run.append(s)
        if run:
            runs.append(run)
        n_rerun = [0]
        for run in runs:
            if len(run) < 2 or not strip:
                for s in run:
                    s["state"], s["res"] = None, s["own"]
                continue
            irs = [s["ir"] for s in run]
            results = [s["own"] for s in run]
            hints = {id(s["ir"]): (s["meta"].get("hints") or None) for s in run}

            def rerun(ir):
                n_rerun[0] += 1
                update_set(sid, step=f"Sheet {ir.page + 1} tried again with what the set shows ({n_rerun[0]})")
                return run_sheet(ir, R, hints.get(id(ir)), kerb=False)   # kerbs are fitted once the set has settled

            states = chain.solve_set(R, irs, results, rerun, log)
            for s, st, res in zip(run, states, results):
                s["state"], s["res"] = st, res
                st["set_aside"] = st["status"] == "uncertain" and any("Placed away from the sheets" in n for n in res.get("notes", []))
        # Sheets placed by their street names alone agree on one scale and turn (a design is plotted alike): a sheet
        # with too few names to stand alone is tried again with them.
        hint = set_pose_hint([s.get("res") for s in sheets_])
        if hint:
            for s in sheets_:
                r0 = s.get("res") or {}
                if r0.get("status") == "located" or s["meta"].get("user_fixed") or r0.get("drawing_type") != "map-based":
                    continue
                update_set(sid, step=f"Sheet {s['ir'].page + 1} tried again at the scale the other sheets agree on")
                s["ir"].pose_hint = hint
                try:
                    r2 = run_sheet(s["ir"], R, s["meta"].get("hints") or None, kerb=False)
                except Exception:
                    traceback.print_exc()
                    continue
                if r2.get("status") == "located" and r2.get("names_only"):
                    s["res"], s["state"] = r2, None
                    log.append(f"sheet {s['ir'].page + 1}: placed at the set's scale 1:{hint[0]:.0f} from its street names")
        update_set(sid, step="Saving the sheets that changed")
        for s in sheets_:
            jid, ir, st, res = s["jid"], s["ir"], s["state"], s["res"]
            d = os.path.join(JOBS, jid)
            m = read_json(os.path.join(d, "meta.json"), {})
            if not m or m.get("status") in ("queued", "running") or m.get("user_fixed"):
                after += m.get("status") == "located"
                continue                             # being re-run, or fixed by hand: left exactly as it is
            if st is not None and s["own_status"] == "located" and not s["n_ml"]:
                st, res = None, read_json(os.path.join(d, "result_own.json")) or s["cur"]
                res.pop("placement", None)           # no match line on it and placed on its own (a cover or overview
                #                                      sheet among strip sheets): the set pass does not alter it
            placed = None
            if st is not None:
                placed = set_placement(st, ir, res, s["title_scale"])
                if st["status"] == "located" and st["H"] is not None and res.get("status") == "located" \
                        and res.get("H_w_to_world") is not None and not _same_pose(res["H_w_to_world"], st["H"]):
                    # its own placement, slid onto printed coordinates: move the kit, routes and spans with it
                    H0 = np.asarray(res["H_w_to_world"], float)
                    c = np.mean(ir.frame_w, 0) if ir.frame_w is not None else ir.base_pts.mean(0)
                    shift_result(res, apply(st["H"], [c])[0] - apply(H0, [c])[0])
                    res["model"] = str(res.get("model") or "fit to roads") + ", moved onto printed coordinates"
                elif st["status"] == "located" and st["H"] is not None and res.get("status") != "located":
                    # placed from its neighbour alone: build the kit, routes and spans from that position
                    res = result_from_pose(R, ir, st["H"], "placed from the adjoining sheet", hints=m.get("hints"),
                                           cap_band="Low", log=res.get("log"))
                elif st.get("set_aside"):
                    demote(res, None)
                    res["notes"] = [n for n in res.get("notes", []) if "Placed away from the sheets" not in n]
            if placed is None:
                placed = own_placement(res)
            # Kerb fit and the set pass: a kerb fit is a claim about one pose. If the set pass left this sheet at a
            # different pose from the one its kerb record is about (moved onto printed coordinates, placed again,
            # placed from its neighbour), the fit is run again from the new pose; where that is not possible or
            # not accepted the claim is dropped and the sheet reads "street map only".
            stale = bool(res.get("kerb_fit")) and not kerb_record_current(res)
            fresh = not res.get("kerb_fit") and kerb_enabled() and not _same_pose(res.get("H_w_to_world"), s["own_H"])
            if (stale or fresh) and res.get("drawing_type") == "map-based" and res.get("H_w_to_world") is not None:
                ok = bool(placed) and not placed.get("low_conf") and placed.get("how") != "set_aside"
                if ok and kerb_enabled():
                    update_set(sid, step=f"Sheet {ir.page + 1}: fitting to surveyed kerb lines again")
                    with open(os.path.join(d, "ir.pkl"), "rb") as f:
                        ir.image_vec = pickle.load(f).image_vec    # one sheet's linework at a time
                try:
                    res = refit_kerbs(R, ir, res, hints=m.get("hints"), allow=ok)
                finally:
                    ir.image_vec = None
            res["input"] = m.get("file")
            res.setdefault("timings_s", (s["cur"].get("timings_s") or {}))
            res["notes"] = [n for n in res.get("notes", []) if not n.startswith("Placed from") and n != SET_ASIDE]
            res["set_log"] = [ln for ln in log if ln.startswith("set scale") or ln.startswith(f"sheet {ir.page + 1}:")]
            after += res.get("status") == "located"
            low += bool(placed and placed.get("low_conf"))
            aside += bool(placed and placed["how"] == "set_aside")
            cur = s["cur"]
            if res.get("status") != cur.get("status") or not _same_pose(res.get("H_w_to_world"), cur.get("H_w_to_world")):
                with open(os.path.join(d, "ir.pkl"), "rb") as f:
                    ir.preview = pickle.load(f).preview        # one page image at a time, for the overlay
                finish(jid, ir, res, R, placed=placed)
                ir.preview = None
                changed.append(ir.page + 1)
            else:                                    # same position: keep the stored kit (and any edits), record how it was placed
                cur["placement"] = placed
                cur["notes"] = [n for n in cur.get("notes", []) if not n.startswith("Placed from") and n != SET_ASIDE]
                if placed:
                    cur["notes"].append(placed["text"])
                cur["set_log"] = res["set_log"]
                acc = accuracy_of(cur, placed)
                cur["placement_accuracy"] = acc
                write_json(os.path.join(d, "result.json"), cur)
                fc = read_json(os.path.join(d, "features.json"))
                if fc and isinstance(fc.get("properties"), dict) and acc:   # the export header says the same
                    fc["properties"].update(placement_method=acc.get("method_text"), expected_accuracy=acc.get("accuracy_text"),
                                            placement_detail=acc.get("detail"), kerb_source=acc.get("source"),
                                            kerb_attribution=acc.get("licence_note"))
                    write_json(os.path.join(d, "features.json"), fc)
                update_meta(jid, placed=placed, accuracy=acc)
    except Exception as ex:
        traceback.print_exc()
        err = f"{type(ex).__name__}: {ex}"
    n_approx = 0
    try:                                             # sheets still not placed: a rough position from the cover's key map
        n_approx = approx_from_key_map(sid, jids, R, log)
    except Exception:
        traceback.print_exc()
    n = len(jids)
    grid_note = any(ln.startswith("grid:") for ln in log)
    note = ("These sheets are tiles of one map grid, so each one is placed on its own." if grid_note else
            "No match lines join these sheets, so each one is placed on its own.") if no_ml and not err else \
        (f"Whole-set check: {after} of {n} sheets placed ({before} placed on their own before it)"
            + (f"; {low} from an adjoining sheet only (lower confidence)" if low else "")
            + (f"; {aside} set aside as out of sequence" if aside else "") + ".") if not err else \
        "The whole-set check did not finish; each sheet is shown as placed on its own."
    kc = None
    try:
        kc = kit_check_for_set(jids, log)
    except Exception:
        traceback.print_exc()
    n_shared = sum(1 for ln in log if "placed at the set's scale" in ln)
    if n_shared and not err:
        note += f" {n_shared} sheet(s) with too few street names were placed at the scale the other sheets agree on."
    if n_approx:
        note += f" {n_approx} sheet(s) not placed have an approximate position from the key map on the cover."
    for j in jids:
        if os.path.isdir(os.path.join(JOBS, j)):
            update_meta(j, set_busy=None, set_note=note, kit_check=kc)
    update_set(sid, approximate=n_approx, kit_check=kc, status="error" if err else "done", error=err, step="done", finished=time.time(), log=log,
               placed_before=before, placed_after=after, low_confidence=low, set_aside=aside, changed=changed,
               seconds=round(time.time() - t0, 1), note=note)
    return "done"


def worker():
    last_purge = 0.0
    while True:
        if time.time() - last_purge > 3600:
            last_purge = time.time()
            try:
                purge_old()
            except Exception:
                traceback.print_exc()
        jid, kind, payload = Q.get()
        is_set = kind == "set"                 # jid is then a set id: the whole-set pass over one uploaded file
        m = read_json(set_path(jid), {}) if is_set else read_json(os.path.join(JOBS, jid, "meta.json"), {})
        if is_set and not m:
            Q.task_done()
            continue
        key = store_key(m.get("region", "gb"), m.get("state"))
        if ensure_store(key) is None:
            Q.task_done()
            if key in STATE["errors"]:
                if is_set:
                    update_set(jid, status="error", error="Reference map unavailable: " + STATE["errors"][key])
                else:
                    update_meta(jid, status="error", step="error", error="Reference map unavailable: " + STATE["errors"][key])
            else:                              # that map is still being built: other jobs go first
                cov = store_cfg(key)["coverage"]
                if not is_set and m.get("step") != f"Preparing the {cov} map (one-off, a few minutes)":
                    update_meta(jid, step=f"Preparing the {cov} map (one-off, a few minutes)")
                time.sleep(2)
                Q.put((jid, kind, payload))
            continue
        try:
            if is_set:
                if process_set(jid) == "wait":         # some of its sheets are still queued: they go first
                    time.sleep(1)
                    Q.put((jid, kind, payload))
            else:
                process(jid, kind, payload)
        except Exception:
            traceback.print_exc()
        finally:
            Q.task_done()


@app.on_event("startup")
def _startup():
    threading.Thread(target=bootstrap, daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    # re-queue anything interrupted by a restart
    names = os.listdir(JOBS)
    for jid in names:
        if jid.startswith("_"):
            continue
        m = read_json(os.path.join(JOBS, jid, "meta.json"), {})
        if m.get("status") in ("queued", "running") and m.get("stored"):
            update_meta(jid, status="queued", step="Waiting")
            Q.put((jid, "new", {}))
    for fn in names:                           # whole-set passes that had not finished
        if fn.startswith("_set_") and fn.endswith(".json"):
            rec = read_json(os.path.join(JOBS, fn), {})
            if rec.get("status") in ("pending", "running") and rec.get("id"):
                Q.put((rec["id"], "set", {}))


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
        sid = uuid.uuid4().hex[:12] if len(pages) > 1 else None      # the sheets of one file are checked as a set
        set_jobs, first_copy = [], None
        for pg in pages:
            jid = str(uuid.uuid4())
            d = os.path.join(JOBS, jid)
            os.makedirs(d)
            dst = os.path.join(d, "input" + ext)
            try:                                 # one copy on disk shared by every sheet's job (a 240-page pack would
                os.link(first_copy, dst) if first_copy else shutil.copy(src, dst)   # otherwise be stored 240 times)
            except OSError:
                shutil.copy(src, dst)
            first_copy = first_copy or dst
            meta = dict(id=jid, file=uf.filename, page=pg, n_pages=len(pages), stored="input" + ext, created=time.time(),
                        status="queued", step="Waiting", hints=hints, batch=batch, region=region,
                        state=state if region == "us" else None)
            if sid:
                meta["set"] = sid
                set_jobs.append(jid)
            write_json(os.path.join(d, "meta.json"), meta)
            Q.put((jid, "new", {}))
            created.append(meta)
        if sid:
            new_set(sid, set_jobs, uf.filename, region, state if region == "us" else None)
            Q.put((sid, "set", {}))              # after its sheets in the queue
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


@app.get("/api/sets/{sid}")
def get_set(sid: str):
    rec = read_json(set_path(sid))
    if not rec:
        raise HTTPException(404, "no such set")
    return rec


@app.post("/api/sets/{sid}/run")
def run_set(sid: str):
    """Run the whole-set pass again (after a sheet was fixed by hand or re-run with a hint)."""
    rec = read_json(set_path(sid))
    if not rec:
        raise HTTPException(404, "no such set")
    if rec.get("status") not in ("pending", "running"):
        update_set(sid, status="pending", error=None)
        for jid in rec.get("jobs", []):
            if os.path.isdir(os.path.join(JOBS, jid)):
                update_meta(jid, set_busy="Waiting for the whole-set check")
        Q.put((sid, "set", {}))
    return dict(ok=True)


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    shutil.rmtree(jdir(jid), ignore_errors=True)
    return dict(ok=True)


@app.delete("/api/sets/{sid}")
def delete_set(sid: str):
    """Delete every sheet of one uploaded file, its stored drawing and the set's record."""
    rec = read_json(set_path(sid), {})
    n = 0
    for j in rec.get("jobs", []):
        d = os.path.join(JOBS, j)
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    try:
        os.remove(set_path(sid))
    except OSError:
        pass
    return dict(ok=True, deleted=n)


RETAIN_DAYS = float(os.environ.get("FL_RETAIN_DAYS", "0") or 0)


def purge_old():
    """With FL_RETAIN_DAYS set, drawings and results older than that are deleted (customer drawings are sensitive
    infrastructure data and should not be kept longer than needed). Off when unset."""
    if RETAIN_DAYS <= 0 or not os.path.isdir(JOBS):
        return 0
    cut, n = time.time() - RETAIN_DAYS * 86400, 0
    for name in os.listdir(JOBS):
        pth = os.path.join(JOBS, name)
        try:
            if os.path.isdir(pth) and not name.startswith("_upload_"):
                m = read_json(os.path.join(pth, "meta.json"), {})
                if m.get("created", time.time()) < cut and m.get("status") not in ("queued", "running"):
                    shutil.rmtree(pth, ignore_errors=True)
                    n += 1
            elif name.startswith("_set_") and os.path.getmtime(pth) < cut:
                os.remove(pth)
        except OSError:
            pass
    return n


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
