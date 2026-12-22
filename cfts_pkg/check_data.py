#!/usr/bin/env python
"""Check that every loader finds its files and returns sensible series.

    python check_data.py --data-root ./dataset [--sodra-file ./dataset/dataset-sodra2.xlsx --sodra-target 412A1051_MV]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfts.data import CONFIG, load_series, make_splits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default="./dataset")
ap.add_argument("--sodra-file", default=None)
ap.add_argument("--sodra-target", default=None)
a = ap.parse_args()
ok = True
for name, cfg in CONFIG.items():
    try:
        s = load_series(name, a.data_root, sodra_file=a.sodra_file, sodra_target=a.sodra_target)
        L = [len(v) for v in s]
        nan = sum(int(np.isnan(v).any()) for v in s)
        d = make_splits(s, cfg["back"], cfg["horizon"], max_series=50)
        print(f"{name:12s} OK  {len(s):4d} series, length {min(L)}-{max(L)}, series with NaN: {nan}, "
              f"windows (50 series) train/val/test = {len(d['train']['X'])}/{len(d['val']['X'])}/{len(d['test']['X'])}")
    except Exception as e:  # report every dataset, do not stop at the first failure
        ok = False
        print(f"{name:12s} FAILED: {type(e).__name__}: {e}")
print("\nAll datasets load." if ok else "\nFix the FAILED datasets above (see README section 2 for file names).")
