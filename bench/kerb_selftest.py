"""Checks that the kerb fit is not fooling itself, on cached Madison sheets (run bench/kerb_real.py first).

  1. start from a deliberately wrong pose (moved 8 m and turned 1 degree): does it come back to the same place?
  2. give it the wrong kerbs (the kerb map moved 60 m; and another sheet's kerbs laid here): does it refuse?

usage: python bench/kerb_selftest.py drawing.pdf page [page ...]
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from fibrelocate.geom import apply  # noqa: E402
from fibrelocate import kerbfit  # noqa: E402
from kerb_cache import load, WORK, stem  # noqa: E402

path = sys.argv[1]
pages = [int(a) for a in sys.argv[2:]]
for pg in pages:
    d = load(path, pg)
    ir, H = d["ir"], d["H"]
    Q = np.load(f"{WORK}/{stem(path)}_kerb25_{pg}.npy")
    P = kerbfit.kerb_points_from_render(ir.image_vec, ir.frame_w)
    sc = ir.unit_m * ir.scale_hint
    ref = kerbfit._Ref(Q)
    Hk, st = kerbfit.fit(P, H, Q, scale=sc, ref=ref)
    corners = np.asarray(ir.frame_w, float)
    c = apply(H, [corners.mean(0)])[0]
    for dx, dy, rot in ((8.0, -6.0, 1.0), (-7.0, 7.0, -1.2)):
        r = math.radians(rot)
        L = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        B = np.eye(3)
        B[:2, :2] = L
        B[:2, 2] = c - L @ c + [dx, dy]
        H2, st2 = kerbfit.fit(P, B @ H, Q, scale=sc, ref=ref)
        gap = np.hypot(*(apply(H2, corners) - apply(Hk, corners)).T).max()
        print(f"page {pg}: started {math.hypot(dx, dy):.1f} m off and {rot} deg turned -> ends {gap:.3f} m (worst sheet corner) "
              f"from the normal fit; accepted={st2['accepted']}", flush=True)
    H3, st3 = kerbfit.fit(P, H, Q + [60.0, 40.0], scale=sc)
    print(f"page {pg}: wrong kerbs (map moved 60 m) -> accepted={st3['accepted']} reasons={st3['reasons']} "
          f"median={st3.get('median_m')} covered={st3.get('kerb_covered')} split={st3.get('split_half_m')}", flush=True)
    other = pages[(pages.index(pg) + len(pages) // 2) % len(pages)]
    if other != pg:
        Qo = np.load(f"{WORK}/{stem(path)}_kerb25_{other}.npy")
        Qo = Qo - Qo.mean(0) + Q.mean(0)
        H4, st4 = kerbfit.fit(P, H, Qo, scale=sc)
        print(f"page {pg}: wrong kerbs (page {other}'s kerbs laid here) -> accepted={st4['accepted']} reasons={st4['reasons']} "
              f"median={st4.get('median_m')} covered={st4.get('kerb_covered')} split={st4.get('split_half_m')}", flush=True)
