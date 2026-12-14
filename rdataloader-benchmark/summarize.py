"""Turn a pytest-benchmark JSON written by run.sh into results/latest.json for the dashboard.

    python summarize.py RESULTS.json SET BATCH_SIZE

Keeps the mean time of every test case, grouped by case, and the speedup of RDataLoader over the
uproot and Parquet arms for the full data loader pass ("iterate_dataloader").
"""

import json
import ROOT
import sys

results = json.load(open(sys.argv[1]))
cases = {}
for bench in results["benchmarks"]:
    params = dict(bench["params"])
    file_type = params.pop("file_type")
    case = "-".join(f"{k}={params[k]}" for k in sorted(params))
    cases.setdefault(case, {})[file_type] = round(bench["stats"]["mean"], 4)

speedups = []
for case, times in cases.items():
    if "test_method=iterate_dataloader" in case and "rdataloader" in times:
        for other in ("root", "parquet"):
            if other in times:
                speedups.append(times[other] / times["rdataloader"])

out = {
    "set": f"{sys.argv[2]}, batch size {sys.argv[3]}",
    "date": results["datetime"][:10],
    "machine": results["machine_info"].get("cpu", {}).get("brand_raw", results["machine_info"]["machine"]),
    "root_version": ROOT.__version__,
    "mean_time_s": cases,
    "speedup": {"min": round(min(speedups), 2), "max": round(max(speedups), 2)} if speedups else None,
}
json.dump(out, sys.stdout, indent=2)
print()
