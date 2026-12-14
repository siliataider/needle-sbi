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
./rdataloader-benchmark/run.sh slow 512   # up to all 21 files and all events: hours
```

The full pytest-benchmark JSON goes to `results/root_vs_parquet_<set>_batch<N>.json`, and a summary
to `results/latest.json`.

## Results

Fast set on 2026-12-14 (pip ROOT 6.42.00, Intel i5-11500, batch size 1), mean time of a full data
loader pass over 1000 events:

| Columns | uproot + dask | Parquet + dask | RDataLoader |
|---|---|---|---|
| 1 (`Track.PID`) | 1.19 s | 0.12 s | 0.056 s |
| 8 `Track` columns | 1.51 s | 0.25 s | 0.083 s |

On the whole sample (21 files, 210k events, 8 columns, measured in September 2026 with a ROOT 6.41
nightly wheel): 27.4 s for Parquet, 56.5 s for uproot and 13.5 s for RDataLoader at batch size 1;
21.8 s, 50.8 s and 8.35 s at batch size 512.
