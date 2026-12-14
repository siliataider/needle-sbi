#!/usr/bin/env bash
# Run the NEEDLE RDataLoader benchmark. See README.md in this folder.
#
#   ./rdataloader-benchmark/run.sh [fast|slow] [BATCH_SIZE]
#
# Runs NEEDLE's own ROOT vs Parquet benchmark (tests/benchmarks/test_root_vs_parquet.py), which now
# has a third arm, "rdataloader". "fast" is NEEDLE's "not slow" set (1 file, 1000 events, a few
# minutes); "slow" is the full set, up to all files and all events (hours).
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

case "$SET" in
  fast) marks="not slow" ;;
  slow) marks="slow" ;;
  *) echo "Usage: $0 [fast|slow] [BATCH_SIZE]" >&2; exit 1 ;;
esac

json="$HERE/results/root_vs_parquet_${SET}_batch${BENCH_BATCH_SIZE}.json"
python -m pytest tests/benchmarks/test_root_vs_parquet.py --benchmark-only -m "$marks" \
  --benchmark-json="$json" -p no:cacheprovider -q
python "$HERE/summarize.py" "$json" "$SET" "$BENCH_BATCH_SIZE" > "$HERE/results/latest.json"
cat "$HERE/results/latest.json"
