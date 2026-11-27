"""Build the results page (out/report/index.html) from benchmark outputs. Numbers are computed, not typed."""
import json
import os
import numpy as np

S = json.load(open("out/bench/scores.json"))
rows = S["rows"]
GROUPS = [("Vector PDF design", "Vector PDF"), ("Scanned as-built", "Scanned"), ("Rotated sheet (vector PDF)", "Rotated sheet"),
          ("High-level design", "High-level design"), ("CAD file (local grid)", "CAD file"), ("Schematic", "Schematic")]


def r1(x, n=1):
    return None if x is None else round(float(x), n)


cases = []
for r in rows:
    gt = json.load(open(f"testset/_groundtruth/case{r['id']:02d}.json"))
    res = json.load(open(f"out/bench/{os.path.splitext(gt['file'])[0]}.result.json"))
    rs = r.get("routes") or {}
    gray = any("Greyscale" in n for n in res.get("notes", []))
    if gray:
        rs = {}                                  # routes not attempted on greyscale scans
    cases.append(dict(
        id=r["id"], type=r["type"], town=r["town"], file=r["file"], status=r["status"], located=r["located"],
        sheet=r1(r["frame_err"]["median"]) if r["frame_err"] else None,
        sheetmax=r1(r["frame_err"]["max"]) if r["frame_err"] else None,
        med=r1(r["err_median"]), p90=r1(r["err_p90"]), w3=r1(r["within_3m"], 3),
        recall=r1(r["recall"], 3), prec=r1(r["precision"], 3), ngt=r["n_gt"], npred=r["n_pred"], nm=r["n_matched"],
        routes=r1(rs.get("coverage"), 3) if rs else None, rprec=r1(rs.get("precision"), 3) if rs and rs.get("precision") is not None else None,
        time=r1(r["time_s"]), lm=r.get("labels_matched"), la=r.get("labels_agreeing"), scale=r.get("implied_scale"),
        rot=r.get("rotation_deg"), inl=r1(r.get("inlier_frac"), 3), town_on=gt["town_on_sheet"], operator=gt["style"],
        notes=res.get("notes", []), legend=[e["label"] for e in res.get("legend_learned", [])],
        model=res.get("model"), lc=r1(res.get("label_consistency"), 3)))

# group table
groups = []
for key, short in GROUPS:
    rr = [r for r in rows if r["type"] == key]
    errs = np.array([p["err"] for r in rr for p in r["pairs"]])
    sheet = [r["frame_err"]["median"] for r in rr if r["frame_err"]]
    rc = [r["routes"]["coverage"] for r in rr if r.get("routes") and r["routes"].get("coverage") is not None
          and not any("Greyscale" in n for n in r.get("notes", []))]
    groups.append(dict(type=short, n=len(rr), located=sum(r["located"] for r in rr),
                       sheet=r1(np.median(sheet)) if sheet else None,
                       med=r1(np.median(errs)) if len(errs) else None,
                       w3=r1((errs < 3).mean(), 3) if len(errs) else None,
                       recall=r1(sum(r["n_matched"] for r in rr) / max(sum(r["n_gt"] for r in rr), 1), 3),
                       prec=r1(sum(r["n_matched"] for r in rr) / max(sum(r["n_pred"] for r in rr), 1), 3),
                       routes=r1(np.mean(rc), 3) if rc else None,
                       time=r1(np.mean([r["time_s"] for r in rr]))))

mp = [r for r in rows if r["type"] != "Schematic"]
errs = np.array([p["err"] for r in mp for p in r["pairs"]])
bands = {}
for b in ("High", "Medium", "Low"):
    e = np.array([p["err"] for r in mp for p in r["pairs"] if p["band"] == b])
    if len(e):
        bands[b] = dict(n=int(len(e)), med=r1(np.median(e), 2), p90=r1(np.percentile(e, 90), 2), max=r1(e.max(), 2))
times = np.array([r["time_s"] for r in rows])
summary = dict(
    n=len(rows), located=sum(r["located"] for r in rows), n_el=int(len(errs)), med=r1(np.median(errs), 2),
    w3=r1((errs < 3).mean() * 100, 1), w5=r1((errs < 5).mean() * 100, 1), p90=r1(np.percentile(errs, 90), 2),
    tmean=r1(times.mean()), tmax=r1(times.max()), ref_load=r1(S["reference_load_s"]),
    recall=r1(sum(r["n_matched"] for r in mp) / sum(r["n_gt"] for r in mp) * 100, 1),
    prec=r1(sum(r["n_matched"] for r in mp) / sum(r["n_pred"] for r in mp) * 100, 1),
    sheet_med=r1(np.median([r["frame_err"]["median"] for r in mp]), 2),
    sheet_max=r1(max(r["frame_err"]["max"] for r in mp), 1), bands=bands,
    towns=len(set(r["town"] for r in rows)), notown=sum(1 for c in cases if not c["town_on"]))

traps = []
for cid, label in ((21, "Fictional street names on a Rugby sheet"), (22, "Real street names from Oxford on a Banbury sheet")):
    res = json.load(open(f"out/traps/case{cid:02d}.result.json"))
    lc = None
    for l in res["log"]:
        if l.startswith("self-check"):
            lc = l
    traps.append(dict(label=label, status=res["status"], reason=res.get("reason"), selfcheck=lc,
                      n_el=len(res.get("elements", [])), bands=sorted(set(e["band"] for e in res.get("elements", [])))))

DATA = json.dumps(dict(cases=cases, groups=groups, summary=summary, traps=traps))
tpl = open(os.path.join(os.path.dirname(__file__), "report_template.html")).read()
html = tpl.replace("/*__DATA__*/{}", DATA)
for k, v in summary.items():
    if not isinstance(v, dict):
        html = html.replace("{{" + k + "}}", str(v))
os.makedirs("out/report", exist_ok=True)
open("out/report/index.html", "w").write(html)
print("written", len(html), "bytes;", summary)
