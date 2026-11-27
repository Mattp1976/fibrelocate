"""Run the pipeline on every test drawing and score against ground truth."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from fibrelocate.refmap import RefMap  # noqa: E402
from fibrelocate.pipeline import run  # noqa: E402
from score import score_case  # noqa: E402


def main(ids=None, out=os.environ.get("FL_OUT", "out/bench")):
    os.makedirs(out, exist_ok=True)
    t = time.time()
    R = RefMap(os.environ.get("FL_REF", "data/ref_gb"))
    ts = os.environ.get("FL_TESTSET", "testset")
    load_s = time.time() - t
    rows = []
    for f in sorted(os.listdir(os.path.join(ts, "_groundtruth"))):
        gt = json.load(open(os.path.join(ts, "_groundtruth", f)))
        if ids and gt["id"] not in ids:
            continue
        res, ir = run(os.path.join(ts, gt["file"]), R, out)
        sc = score_case(gt, res)
        sc["log"] = res["log"]
        sc["notes"] = res.get("notes", [])
        sc["legend"] = res.get("legend_learned", [])
        sc["labels_matched"] = res.get("labels_matched")
        sc["labels_agreeing"] = res.get("labels_agreeing")
        sc["inlier_frac"] = res.get("inlier_frac")
        sc["implied_scale"] = res.get("implied_scale")
        sc["rotation_deg"] = res.get("rotation_deg")
        sc["timings"] = res.get("timings_s")
        rows.append(sc)
        fe = sc["frame_err"]["median"] if sc["frame_err"] else None
        print(f"{gt['id']:02d} {gt['type_label']:<27} {gt['town_display']:<21} {str(sc['status']):<9} located={sc['located']!s:<5} "
              f"sheet_err={('%.1f' % fe) if fe is not None else '  - '} el_med={('%.1f' % sc['err_median']) if sc['err_median'] is not None else '-'} "
              f"recall={('%.2f' % sc['recall']) if sc['recall'] is not None else '-'} prec={('%.2f' % sc['precision']) if sc['precision'] is not None else '-'} "
              f"t={sc['time_s']}s", flush=True)
        sp = sc.get("spans")
        if sp:
            f = lambda v: "-" if v is None else f"{v:.2f}"
            print(f"      spans: recall={f(sp['recall'])} prec={f(sp['precision'])} len_err_med={f(sp['len_err_median'])}m "
                  f"written={sp['written_ok']}/{sp['written_n']} fibres={sp['fibre_ok']}/{sp['fibre_n']} "
                  f"(coverage {f(sp['fibre_coverage'])}) duct={sp['duct_ok']}/{sp['duct_n']}", flush=True)
    json.dump(dict(rows=rows, reference_load_s=load_s), open(os.path.join(out, "scores.json"), "w"), indent=1, default=float)
    return rows


if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]] or None
    main(ids)
