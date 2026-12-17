# NEEDLE: RDataLoader benchmark

Fork of [needle-sbi/needle-sbi](https://github.com/needle-sbi/needle-sbi), the simulation-based
inference framework by Kylian Schmidt (KIT).

This `rdataloader` branch contains only the changes needed to load the training data with ROOT's
[`RDataLoader`](https://root.cern/doc/master/group__Py__ML.html), plus this folder. To see them:

```bash
git diff main...rdataloader
```

- `needle/ml/lightning/datamodules/root_padded_datamodule.py`: `ROOTPaddedDataModule`, a Lightning
  data module that serves NEEDLE's padded `(batch, particles, features)` tensors from ROOT files
  through `RDataLoader`, with the same padding rules as NEEDLE's own `PaddedDataModule`. Tested
  against it in `tests/ml/test_root_padded_datamodule.py`.
- `tests/benchmarks/test_root_vs_parquet.py`: NEEDLE's own benchmark, with a third arm,
  `rdataloader`, next to `root` (uproot + dask-awkward) and `parquet` (dask-awkward).

Part of [rdataloader-benchmarks](https://github.com/siliataider/rdataloader-benchmarks).

## What is compared

The three arms read the same Delphes events and the same `Track` columns, at three depths: building
the reader (`only_metadata`), reading the columns (`materialize_partitions`), and a full pass over a
PyTorch data loader of padded tensors (`iterate_dataloader`). Only the last one is a like-for-like
comparison: it is what a training loop gets.

`RDataLoader` takes the target columns out of the features, so it cannot read the same columns as
features and labels the way the upstream test did (`PaddedDaskDataset(ingestor, ingestor)`). The test
now holds the last configured column out as the label in all three arms, so each arm reads every column
exactly once. With a single column there is nothing to hold out: the dask arms still read it as both,
RDataLoader reads it once as the label. The batch size can be set with `BENCH_BATCH_SIZE` (default 1, as upstream).

## Data

The data is not distributed with this repository. It is the Delphes sample from KIT (21 files,
10k events each); ask the NEEDLE authors for it. Put it in `rdataloader-benchmark/data/`:

| Folder | Size | Content |
|---|---|---|
| `data/root/*.root` | 20 GB | Delphes output, tree `Delphes` |
| `data/parquet/*.parquet` | 19 GB | The same events as Parquet. If missing, the test converts the ROOT files itself |

Other locations can be given with `DELPHES_DATA_ROOT` and `DELPHES_DATA_PARQUET` (glob patterns).

## Run

```bash
git clone -b rdataloader https://github.com/siliataider/needle-sbi.git
cd needle-sbi
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r rdataloader-benchmark/requirements.txt
# put the data in rdataloader-benchmark/data/
./rdataloader-benchmark/run.sh fast 1     # NEEDLE's "not slow" set: 1 file, 1000 events, a few minutes
./rdataloader-benchmark/run.sh full 512   # whole sample, 8 columns, full data loader pass only: ~10 minutes
./rdataloader-benchmark/run.sh slow 512   # NEEDLE's "slow" set, every combination up to the whole sample: hours
```

The full pytest-benchmark JSON goes to `results/root_vs_parquet_<set>_batch<N>.json`. `results/latest.json`
summarizes every such file: the full data loader pass with all 8 columns, one row per run, and the
speedup from the whole-sample run if there is one.

## Results

Run on 2026-12-17 with ROOT 6.42.02 (`pip install root`), Python 3.13, CPU only, 11th Gen Intel Core
i5-11500 (12 cores, 31 GB RAM). Mean time of a full data loader pass:

| Sample | Columns | Batch size | uproot + dask | Parquet + dask | RDataLoader |
|---|---|---|---|---|---|
| Whole sample: 21 files, 210k events (`run.sh full 512`) | 8 `Track` | 512 | 52.1 s | 22.4 s | 7.93 s |
| 1 file, 1000 events (`run.sh fast 1`) | 1 (`Track.PID`) | 1 | 1.24 s | 0.13 s | 0.057 s |
| 1 file, 1000 events (`run.sh fast 1`) | 8 `Track` | 1 | 1.30 s | 0.26 s | 0.084 s |

On the whole sample, RDataLoader is 6.6× faster than uproot + dask and 2.8× faster than Parquet + dask,
reading the original Delphes ROOT files. The September 2026 measurement with a ROOT 6.41 nightly wheel
gave the same picture (50.8 s, 21.8 s and 8.35 s).
