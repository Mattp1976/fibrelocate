"""Cache the slow parts of the kerb benchmark in /tmp/kerbwork: the street-map placement of each sheet (30-60 s),
the public reference lines and the imagery.

usage: python bench/kerb_cache.py drawing.pdf ref_dir page [page ...]
"""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
WORK = os.environ.get("KERBWORK", "/tmp/kerbwork")


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def load(path, pg, ref=None):
    """dict(ir, H, res) for page `pg` (1-based) of a drawing; runs the pipeline only if it is not cached."""
    f = f"{WORK}/{stem(path)}_p{pg}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    from fibrelocate.pipeline import run
    from fibrelocate.refmap import RefMap
    res, ir = run(path, RefMap(ref), page=pg - 1)
    ir.ocr_map = None
    H = None if res.get("H_w_to_world") is None else np.array(res["H_w_to_world"])
    d = dict(ir=ir, H=H, res={k: v for k, v in res.items() if isinstance(v, (int, float, str, list, tuple, type(None)))})
    os.makedirs(WORK, exist_ok=True)
    pickle.dump(d, open(f, "wb"))
    return d


def cached_lines(tag, path, pg, url, b, fetch):
    """Reference lines for a box, fetched once."""
    f = f"{WORK}/{stem(path)}_{tag}_{pg}.npy"
    if os.path.exists(f):
        return np.load(f)
    Q = fetch(url, b)
    np.save(f, Q)
    return Q


def cached_ortho(path, pg, bounds, epsg, res, url):
    """Imagery for a box, fetched once. Returns (RGB image, x0, y1, res)."""
    import cv2
    f = f"{WORK}/{stem(path)}_ortho_{pg}"
    if os.path.exists(f + ".png") and os.path.exists(f + ".pkl"):
        m = pickle.load(open(f + ".pkl", "rb"))
        return cv2.cvtColor(cv2.imread(f + ".png"), cv2.COLOR_BGR2RGB), m["x0"], m["y1"], m["res"]
    from fibrelocate import ortho
    img, x0, y1, res = ortho.fetch_ortho(bounds, epsg, res, url=url)
    cv2.imwrite(f + ".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pickle.dump(dict(x0=x0, y1=y1, res=res, b=bounds), open(f + ".pkl", "wb"))
    return img, x0, y1, res


if __name__ == "__main__":
    for p in sys.argv[3:]:
        d = load(sys.argv[1], int(p), sys.argv[2])
        print(p, "placed" if d["H"] is not None else "not placed", flush=True)
