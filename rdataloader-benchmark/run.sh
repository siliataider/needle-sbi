#!/usr/bin/env bash
# Run the NEEDLE RDataLoader benchmark. See README.md in this folder.
#
#   ./rdataloader-benchmark/run.sh [fast|full|slow] [BATCH_SIZE]
#
# Runs NEEDLE's own ROOT vs Parquet benchmark (tests/benchmarks/test_root_vs_parquet.py), which now
# has a third arm, "rdataloader".
#   fast: NEEDLE's "not slow" set, 1 file and 1000 events (a few minutes)
#   full: the whole sample (all files, all events), all configured columns, full data loader pass
#         only (tens of minutes)
#   slow: NEEDLE's "slow" set, every combination up to all files and all events (hours)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SET="${1:-fast}"
export BENCH_BATCH_SIZE="${2:-1}"  # 1 is the batch size of NEEDLE's own benchmark
export DELPHES_DATA_ROOT="${DELPHES_DATA_ROOT:-$HERE/data/root/*.root}"
export DELPHES_DATA_PARQUET="${DELPHES_DATA_PARQUET:-$HERE/data/parquet/*.parquet}"
cd "$HERE/.."

# Show which ROOT is used, so a wrong installation is noticed right away
python -c "import ROOT; print('ROOT', ROOT.__version__, 'from', ROOT.__file__)"

if ! compgen -G "$DELPHES_DATA_ROOT" > /dev/null; then
  echo "No files match $DELPHES_DATA_ROOT: see the Data section of rdataloader-benchmark/README.md" >&2
  exit 1
fi

select=()
case "$SET" in
  fast) select=(-m "not slow") ;;
  full) select=(-m slow -k "iterate_dataloader and files_100percent and events_all and columns_config"
                --benchmark-min-rounds=3) ;;
  slow) select=(-m slow) ;;
  *) echo "Usage: $0 [fast|full|slow] [BATCH_SIZE]" >&2; exit 1 ;;
esac

json="$HERE/results/root_vs_parquet_${SET}_batch${BENCH_BATCH_SIZE}.json"
python -m pytest tests/benchmarks/test_root_vs_parquet.py --benchmark-only "${select[@]}" \
  --benchmark-json="$json" -p no:cacheprovider -q
# Summarizes every results/root_vs_parquet_*.json, not only this run
python "$HERE/summarize.py" "$HERE/results" > "$HERE/results/latest.json"
cat "$HERE/results/latest.json"
