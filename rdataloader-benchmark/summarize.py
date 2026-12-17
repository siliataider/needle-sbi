"""Turn the pytest-benchmark JSONs written by run.sh into results/latest.json for the dashboard.

    python summarize.py RESULTS_DIR

Reads every RESULTS_DIR/root_vs_parquet_<set>_batch<N>.json and keeps the full data loader pass
("iterate_dataloader") with all configured columns: one table row per run. The speedup of RDataLoader
over the uproot and Parquet arms comes from the whole-sample run ("full") if there is one, otherwise
from the fast set.
"""

import json
import pathlib
import re
import sys

import ROOT

ARMS = {"root": "uproot + dask", "parquet": "Parquet + dask", "rdataloader": "RDataLoader"}
SETS = {"fast": "1 file, 1000 events", "full": "21 files, all events", "slow": "slow set"}

runs = []
for path in sorted(pathlib.Path(sys.argv[1]).glob("root_vs_parquet_*_batch*.json")):
    set_name, batch = re.fullmatch(r"root_vs_parquet_(\w+)_batch(\d+)\.json", path.name).groups()
    data = json.loads(path.read_text())
    times = {}
    for bench in data["benchmarks"]:
        p = bench["params"]
        if p["test_method"] == "iterate_dataloader" and p["column_mode"] == "config":
            if set_name == "slow" and not (p["file_percentage"] == 100.0 and p["num_events"] == -1):
                continue  # of the slow set, keep only the whole sample
            times[p["file_type"]] = bench["stats"]["mean"]
    if times:
        runs.append({"set": set_name, "batch": int(batch), "times": times, "info": data})

if not runs:
    sys.exit("no iterate_dataloader results with all columns found")

rows, headline = [], None
for run in sorted(runs, key=lambda r: (r["set"] != "full", r["batch"])):
    t = run["times"]
    rows.append([SETS.get(run["set"], run["set"]), run["batch"]]
                + [round(t[a], 2) if a in t else "" for a in ARMS]
                + [f"{t[a] / t['rdataloader']:.1f}×" if a in t and "rdataloader" in t else "" for a in ("root", "parquet")])
    if headline is None and "rdataloader" in t and len(t) > 1:
        headline = run

ratios = [headline["times"][a] / headline["times"]["rdataloader"] for a in ("root", "parquet") if a in headline["times"]]
info = headline["info"]
out = {
    "date": info["datetime"][:10],
    "root_version": ROOT.__version__,
    "machine": info["machine_info"].get("cpu", {}).get("brand_raw", info["machine_info"]["machine"]),
    "summary": f"full data loader pass, 8 Track columns, {SETS.get(headline['set'], headline['set'])}, "
               f"batch size {headline['batch']}",
    "speedup": {"min": round(min(ratios), 1), "max": round(max(ratios), 1)},
    "table": {
        "columns": ["sample", "batch size"] + [f"{a} [s]" for a in ARMS.values()]
                   + ["RDataLoader vs uproot", "RDataLoader vs Parquet"],
        "rows": rows,
    },
}
json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
print()
