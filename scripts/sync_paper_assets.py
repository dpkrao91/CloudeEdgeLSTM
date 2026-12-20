#!/usr/bin/env python
"""Copy generated tables (*.tex incl. macros.tex) and figures (*.pdf) into paper/.

    python scripts/sync_paper_assets.py --results results          # paper-mode results
    python scripts/sync_paper_assets.py --results /path/to/unzipped/results_bundle_paper
Refuses to copy results whose FINDINGS.md says the traces were not real.
"""
import argparse
import glob
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(ROOT, "results"))
ap.add_argument("--force", action="store_true", help="copy even stand-in results (layout testing only)")
a = ap.parse_args()
find = os.path.join(a.results, "FINDINGS.md")
if os.path.exists(find) and "NOT REAL TRACES" in open(find, encoding="utf-8").read() and not a.force:
    raise SystemExit("These results were produced with synthetic stand-in traces; refusing to copy into the paper.")
for sub, pat in (("tables", "*.tex"), ("figures", "*.pdf")):
    dst = os.path.join(ROOT, "paper", sub)
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(a.results, sub, pat)):
        shutil.copy(f, dst)
        n += 1
    print(f"copied {n} {sub} -> {dst}")
