"""Place a photo-strip drawing set from its cover's key map, then each sheet by its own photo.

usage: python bench/keymap_real.py drawing.pdf ref_dir out_dir [label ...]
"""
import json, os, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pymupdf
from fibrelocate import keymap, gazetteer, ortho, readers
from fibrelocate.refmap import RefMap
from fibrelocate.geom import apply

pdf, ref, out = sys.argv[1:4]
only = sys.argv[4:]
os.makedirs(out, exist_ok=True)
R = RefMap(ref)
epsg = int(str(R.crs).split(":")[1])
log = []
km = keymap.find(pdf)
doc = pymupdf.open(pdf)
pages = keymap.pages_of(pdf, set(km["labels"]))
txt = doc[km["page"]].get_text() + doc[min(pages.values())].get_text()
seeds = []
for n, c in gazetteer.places_in_text(R, txt):
    seeds += [(x, y) for x, y, _ in gazetteer.lookup(R, n, c)]
fit = keymap.locate(R, km, seeds, log=log)
print(log)
pos, gap = keymap.sheet_positions(km, fit)
rows = []
for lab in sorted(pos, key=lambda t: int("".join(ch for ch in t if ch.isdigit()))):
    if only and lab not in only or lab not in pages:
        continue
    t0 = time.time()
    ir = readers.read_pdf(pdf, page_no=pages[lab])
    lg = []
    H, info = ortho.locate_photo(ir.image, ir.image_vec, pos[lab], gap, epsg, log=lg)
    r = dict(label=lab, page=pages[lab] + 1, t=round(time.time() - t0), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})
    if H is not None:
        c = apply(H, [[ir.image.shape[1] / 2, ir.image.shape[0] / 2]])[0]
        lon, lat = R.to_wgs84.transform(float(c[0]), float(c[1]))
        r.update(lat=round(lat, 6), lon=round(lon, 6), from_key_map_m=round(float(np.hypot(*(c - np.array(pos[lab])))), 0))
        # picture for checking by eye: the sheet photo beside the imagery it was matched to
        h, w = ir.image.shape[:2]
        corners = apply(H, [[0, 0], [w, 0], [w, h], [0, h]])
        x0, y0, x1, y1 = corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()
        res = 0.5
        O, _, _, _ = ortho.fetch_ortho((x0, y0, x1, y1), epsg, res)
        M = np.linalg.inv(np.array([[res, 0, x0], [0, -res, y1], [0, 0, 1.0]])) @ H
        warped = cv2.warpPerspective(ir.image, M, (O.shape[1], O.shape[0]), borderValue=(255, 255, 255))
        s = 900 / max(O.shape[:2])
        cv2.imwrite(os.path.join(out, f"{lab}.jpg"), cv2.cvtColor(np.hstack([cv2.resize(warped, None, fx=s, fy=s), cv2.resize(O, None, fx=s, fy=s)]), cv2.COLOR_RGB2BGR))
        np.save(os.path.join(out, f"{lab}_H.npy"), H)
    rows.append(r)
    print(r, lg)
json.dump(rows, open(os.path.join(out, "keymap.json"), "w"), indent=1)
