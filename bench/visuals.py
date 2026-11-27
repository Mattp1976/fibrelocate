"""Per-case visuals for the report: drawing thumbnail + result on the reference map."""
import json, os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibrelocate.refmap import RefMap

TYPE_COL = {"CAB": "#7b2cbf", "CH": "#d62828", "POLE": "#1d4ed8", "SC": "#c026d3", "DP": "#15803d"}
OUT = "out/report/img"


def thumb(gt, path, out, width=1100):
    ext = path.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        import pymupdf as fitz
        pix = fitz.open(path)[0].get_pixmap(dpi=80, alpha=False)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif ext in ("jpg", "png"):
        img = cv2.imread(path)
    else:
        import ezdxf
        from ezdxf.addons.drawing import RenderContext, Frontend
        from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
        from ezdxf.addons.drawing.config import Configuration, BackgroundPolicy, ColorPolicy
        doc = ezdxf.readfile(path)
        fig = plt.figure(figsize=(11, 7.8))
        ax = fig.add_axes([0, 0, 1, 1])
        cfg = Configuration(background_policy=BackgroundPolicy.WHITE, color_policy=ColorPolicy.COLOR)
        Frontend(RenderContext(doc), MatplotlibBackend(ax), config=cfg).draw_layout(doc.modelspace())
        tmp = out + ".tmp.png"
        fig.savefig(tmp, dpi=100, facecolor="white")
        plt.close(fig)
        img = cv2.imread(tmp)
        os.remove(tmp)
    f = width / img.shape[1]
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 82])


def result_map(R, gt, res, out):
    if gt["kind"] == "schematic":
        pts = np.array([[e["x"], e["y"]] for e in gt["elements"]] + [[e["x"], e["y"]] for e in res.get("elements", [])])
        pad = 60
    else:
        pts = np.array(gt["frame_world"])
        pad = 15
    x0, y0 = pts.min(0) - pad
    x1, y1 = pts.max(0) + pad
    w, h = x1 - x0, y1 - y0
    fig = plt.figure(figsize=(7.2, 7.2 * h / w))
    ax = fig.add_axes([0, 0, 1, 1])
    b = (x0, y0, x1, y1)
    bl = R.buildings_in(b)
    polys = [np.asarray(g.exterior.coords) for g in bl.geometry.values]
    ax.add_collection(PolyCollection(polys, facecolor="#e7e5df", edgecolor="#cfccc4", linewidth=0.4))
    rd = R.roads_in(b)
    wmap = {"A Road": 3.2, "B Road": 2.8, "Minor Road": 2.4, "Local Road": 2.0}
    segs = [np.asarray(g.coords)[:, :2] for g in rd.geometry.values]
    lw = [wmap.get(f, 1.4) for f in rd["function"].values]
    ax.add_collection(LineCollection(segs, colors="#ffffff", linewidths=[v + 1.6 for v in lw], zorder=2))
    ax.add_collection(LineCollection(segs, colors="#b9b4a8", linewidths=0.5, zorder=2.1))
    # predicted routes
    for r in res.get("routes", []):
        c = np.asarray(r["coords"])
        ax.plot(c[:, 0], c[:, 1], color="#ea580c" if r["type"] == "UG" else "#2563eb", lw=1.6,
                ls="-" if r["type"] == "UG" else (0, (3, 2)), zorder=3, alpha=0.9)
    if gt["kind"] != "schematic":
        fw = np.array(gt["frame_world"] + [gt["frame_world"][0]])
        ax.plot(fw[:, 0], fw[:, 1], color="#64748b", lw=0.8, ls=(0, (4, 3)), zorder=2.5)
    # truth (rings) vs predicted (dots), with error lines
    for p in res.get("_pairs", []):
        ax.plot([p["gt"][0], p["pred"][0]], [p["gt"][1], p["pred"][1]], color="#111827", lw=0.8, zorder=4)
    for e in gt["elements"]:
        ax.scatter(e["x"], e["y"], s=46, facecolors="none", edgecolors="#111827", linewidths=1.0, zorder=5)
    for e in res.get("elements", []):
        ax.scatter(e["x"], e["y"], s=18, color=TYPE_COL.get(e["type"], "#000"), zorder=6, edgecolors="white", linewidths=0.4)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(out, dpi=150, facecolor="#f7f6f2")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    R = RefMap(os.environ.get("FL_REF", "data/ref_gb"))
    sc = json.load(open("out/bench/scores.json"))["rows"]
    for row in sc:
        gt = json.load(open(f"testset/_groundtruth/case{row['id']:02d}.json"))
        res = json.load(open(f"out/bench/{os.path.splitext(gt['file'])[0]}.result.json"))
        res["_pairs"] = row["pairs"]
        thumb(gt, f"testset/{gt['file']}", f"{OUT}/case{row['id']:02d}_drawing.jpg")
        result_map(R, gt, res, f"{OUT}/case{row['id']:02d}_map.png")
        print("visuals", row["id"])


if __name__ == "__main__":
    main()
