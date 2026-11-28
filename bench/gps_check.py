"""Honest check of a placed strip set against the coordinates printed on it: measured at the handhole each
coordinate belongs to (the label sits an inch away), and with each coordinate predicted from the others.

usage: python bench/gps_check.py out_dir ref_dir first last
"""
import os, pickle, re, sys
import numpy as np
import cv2, fitz
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibrelocate.refmap import RefMap
from fibrelocate import locate, readers
from fibrelocate.geom import apply

out, ref, p0, p1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
doc = fitz.open(sys.argv[5])


def slack_circles(page):
    """Centres (W) of the small red slack-loop circles drawn at each handhole."""
    pm = doc[page - 1].get_pixmap(dpi=200)
    im = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n)[:, :, :3].astype(int)
    red = ((im[:, :, 0] > 170) & (im[:, :, 1] < 110) & (im[:, :, 2] < 110)).astype(np.uint8) * 255
    cs = cv2.HoughCircles(cv2.GaussianBlur(red, (5, 5), 0), cv2.HOUGH_GRADIENT, 1, 40, param1=100, param2=18, minRadius=14, maxRadius=34)
    return [] if cs is None else [(float(x), -float(y)) for x, y, r in cs[0]]

fin = {s['page'] + 1: s for s in pickle.load(open(os.path.join(out, 'final.pkl'), 'rb'))}
R = RefMap(ref)
cor = {}
for p in range(p0, p1 + 1):
    ir = pickle.load(open(f'{out}/p{p}.pkl', 'rb'))['ir']
    if ir is None or p not in fin or fin[p]['H'] is None:
        continue
    ir.geo_points = readers.geo_points(ir.map_texts)
    anc = locate.geo_anchors(R, ir)
    hh = [('slack loop', x, y) for x, y in slack_circles(p)] if anc else []
    if anc and hh:
        a, b = anc[0]
        h = min(hh, key=lambda h: np.hypot(h[1] - a[0], h[2] - a[1]))
        v = b - apply(fin[p]['H'], [[h[1], h[2]]])[0]
        cor[p] = v
        print(f'sheet {p}: {h[0]} ({np.hypot(h[1]-a[0],h[2]-a[1]):.0f} px from its label) to printed GPS: E {v[0]:.1f} N {v[1]:.1f} = {np.hypot(*v):.1f} m')
ps = sorted(cor)
for p in ps:
    o = [q for q in ps if q != p]; lo = [q for q in o if q < p]; hi = [q for q in o if q > p]
    if lo and hi:
        a, b = lo[-1], hi[0]; w = (p - a) / (b - a); pred = cor[a] * (1 - w) + cor[b] * w
    else:
        pred = cor[lo[-1] if lo else hi[0]]
    print(f'sheet {p}: predicted from the other coordinates, off by {np.hypot(*(cor[p] - pred)):.1f} m')
