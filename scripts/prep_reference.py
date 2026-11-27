"""One-off: build the reference map (roads, street gazetteer, buildings, places) from raw OS downloads."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibrelocate.refmap import prepare
t = time.time()
prepare("data/raw", "data/ref", "SP")
print(f"done in {time.time()-t:.1f}s")
