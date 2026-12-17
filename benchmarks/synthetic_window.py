# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
import json
from pathlib import Path
import runpy
from statistics import median

if __name__=="__main__":
    run=runpy.run_path(str(Path(__file__).resolve().parents[1]/"examples"/"synthetic_paging.py"))["run"]
    trials=[run() for _ in range(5)]
    print(json.dumps({"trials":len(trials),"median_seconds":median(t["elapsed_seconds"] for t in trials),
                      "logical_bytes":trials[0]["logical_bytes"],"peak_explicit_page_bytes":trials[0]["peak_explicit_page_bytes"]}))
