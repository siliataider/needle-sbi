"""`ROOTPaddedDataModule` must hand a model the same tensors as NEEDLE's own padded datasets."""

from array import array

import pytest
import torch
from torch.utils.data import DataLoader

ROOT = pytest.importorskip("ROOT")

from needle.etl.dask_ingestor import Ingestor  # noqa: E402
from needle.ml.datasets import PaddedDaskDataset, PaddedDataset  # noqa: E402
from needle.ml.lightning.datamodules.root_padded_datamodule import ROOTPaddedDataModule  # noqa: E402

TREE = "Delphes"
# Tracks and photons per event, per file. File a's longest track list (3) is shorter than file b's
# (5), so NEEDLE's first-partition padding length has to clip file b. Some events have no photon,
# but never the first one, which NEEDLE's padded datasets cannot handle.
FILES = {"a.root": ([2, 3, 1], [1, 0, 1]), "b.root": ([4, 2, 5], [1, 1, 0])}
LAYOUTS = {
    "one collection, clipped": (["Track_PT"], ["Track_Eta"]),
    "scalars only": (["MET"], ["HT"]),
    "list then scalar": (["Track_PT", "MET"], ["HT"]),
    "scalar then list": (["MET", "Track_PT"], ["HT"]),
    "short collection first": (["Photon_PT", "Track_PT"], ["Track_Eta"]),
}


@pytest.fixture
def root_files(tmp_path) -> list[str]:
    """Two small TTrees: the scalars `MET`, `HT` and the lists `Track_PT`, `Track_Eta`, `Photon_PT`."""
    paths, event = [], 0
    for name, (tracks, photons) in FILES.items():
        path = str(tmp_path / name)
        file = ROOT.TFile(path, "RECREATE")
        tree = ROOT.TTree(TREE, TREE)
        scalars = {branch: array("f", [0.0]) for branch in ("MET", "HT")}
        for branch, value in scalars.items():
            tree.Branch(branch, value, f"{branch}/F")
        lists = {branch: ROOT.std.vector("float")() for branch in ("Track_PT", "Track_Eta", "Photon_PT")}
        for branch, values in lists.items():
            tree.Branch(branch, values)
        for n_tracks, n_photons in zip(tracks, photons):
            event += 1
            scalars["MET"][0], scalars["HT"][0] = 1.5 * event, 50.0 + event
            for branch, values in lists.items():
                values.clear()
                for i in range(n_photons if branch == "Photon_PT" else n_tracks):
                    values.push_back(event + i / 10 if branch == "Track_Eta" else 10.0 * event + i)
            tree.Fill()
        file.Write()
        file.Close()
        paths.append(path)
    return paths


def _ingestor(paths: list[str], columns: list[str]) -> Ingestor:
    return Ingestor(paths, format="root", columns=columns, reader_kwargs={"filter_name": columns})


def _concatenated(batches) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = zip(*batches)
    return torch.cat(xs), torch.cat(ys)


def _rdataloader(paths: list[str], features: list[str], labels: list[str], **kwargs):
    module = ROOTPaddedDataModule(
        dataset_config={
            "paths": paths,
            "features_columns": features,
            "labels_columns": labels,
            "format": "root",
            "max_number_events": -1,
        },
        tree_name=TREE,
        batch_size=2,
        test_size=0,
        shuffle=False,
        **kwargs,
    )
    module.setup()
    return _concatenated(module.train_dataloader())


@pytest.mark.parametrize("features, labels", LAYOUTS.values(), ids=LAYOUTS.keys())
def test_matches_lazy_dataset(root_files, features, labels):
    """Padding length, clipping, scalar handling, NaN padding and layout all match `PaddedDaskDataset`."""
    dataset = PaddedDaskDataset(
        _ingestor(root_files, features),
        _ingestor(root_files, labels),
        shuffle_partitions=False,
        shuffle_events=False,
    )
    expected_x, expected_y = _concatenated(DataLoader(dataset, batch_size=2))

    x, y = _rdataloader(root_files, features, labels)

    torch.testing.assert_close(x, expected_x, equal_nan=True)
    torch.testing.assert_close(y, expected_y, equal_nan=True)


def test_given_padding_length(root_files):
    """P = 5 is the longest list in either file, the length NEEDLE's eager `PaddedDataset` picks."""
    features, labels = ["Track_PT", "Track_Eta"], ["MET"]
    expected = PaddedDataset(_ingestor(root_files, features), _ingestor(root_files, labels))

    x, y = _rdataloader(root_files, features, labels, padding_length=5)

    torch.testing.assert_close(x, expected.feature_tensors, equal_nan=True)
    torch.testing.assert_close(y, expected.label_tensors, equal_nan=True)


def test_given_padding_value(root_files):
    x, _ = _rdataloader(root_files, ["Track_PT"], ["Track_Eta"], vec_padding=0.0)

    assert x.shape == (6, 3, 1)
    assert not x.isnan().any()
    assert x[0, :, 0].tolist() == [10.0, 11.0, 0.0]
