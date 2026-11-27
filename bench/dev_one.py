import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from fibrelocate.refmap import RefMap
from fibrelocate.pipeline import run
from score import score_case
R = RefMap("data/ref")
for cid in [int(a) for a in sys.argv[1:]]:
    gt = json.load(open(f"testset/_groundtruth/case{cid:02d}.json"))
    res, ir = run(f"testset/{gt['file']}", R, "out/dev")
    sc = score_case(gt, res)
    print(f"--- case {cid:02d} {gt['type_label']} {gt['town_display']}")
    for l in res["log"]: print("   ", l)
    print("    legend:", [(e['label'], e['type'], e['kind']) for e in res['legend_learned']])
    print("    symbols:", len(ir.symbols), "texts:", len(ir.map_texts), "base pts:", len(ir.base_pts), "routes:", len(ir.routes))
    print("    status", res["status"], "frame_err", sc["frame_err"], "recall", sc["recall"], "precision", sc["precision"],
          "err_med", sc["err_median"], "p90", sc["err_p90"], "routes", sc["routes"], "time", sc["time_s"])
    print("    by_type", sc["by_type"])
    print("    timings", res["timings_s"])
