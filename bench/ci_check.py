"""Fail the build if fewer test sheets were located than expected, or any error was raised.

usage: python bench/ci_check.py bench.log expected_located
"""
import re
import sys

log = open(sys.argv[1], errors="replace").read()
want = int(sys.argv[2])
rows = [l for l in log.splitlines() if "located=" in l]
got = sum("located=True" in l for l in rows)
for l in rows:
    if "located=False" in l:
        print("not located:", l[:120])
print(f"{got} of {len(rows)} located (expected at least {want})")
if got < want or re.search(r"Traceback \(most recent call last\)", log):
    sys.exit(1)
