import re
from typing import Any

import lightning as L

from needle.etl.array import resolve_paths
from needle.utils.config_schema import DatasetConfig


def _particle_major(batch: Any, padding_length: int, contiguous: bool = True) -> Any:
    """Reshape RDataLoader's flat per-event rows into `PaddedDatasetBase`'s `(B, P, F)` layout.

    RDataLoader concatenates each padded column end to end, so an event arrives as
    `[col0 x P | col1 x P | ...]` (column-major, verified against the source branches). Splitting
    that into `(B, F, P)` and transposing the last two axes yields the same `(batch, particles,
    features)` layout `PaddedDatasetBase.convert_ak_to_tensor` produces, so both backends hand a
    model the identical thing. With only scalar columns P is 1, giving NEEDLE's `(B, 1, F)`.

    Args:
        batch: `(x, y)` as produced by `RDataLoader.as_torch()`, each `(B, n_columns * P)`.
        padding_length: The padding length `P` shared by every column.
        contiguous: Materialise the transpose. `transpose` alone returns a non-contiguous view,
            which would hide the cost of the layout change from any benchmark timing this.

    Returns:
        tuple: `(x, y)` shaped `(B, P, F)`.
    """

    def _reshape(tensor: Any) -> Any:
        out = tensor.reshape(tensor.shape[0], -1, padding_length).transpose(1, 2)
        return out.contiguous() if contiguous else out

    x, y = batch
    return _reshape(x), _reshape(y)


def make_rdataframe(tree_name: str, paths: Any, columns: list[str]) -> tuple[Any, Any]:
    """Build an RDataFrame over `paths` that only reads `columns` from disk.

    `ROOT.RDataFrame(tree_name, paths)` leaves every branch enabled. For split collections such as
    Delphes' `TClonesArray`s, reading one member (`Track.PT`) then deserialises every enabled member
    of that collection (all 52 for `Track`). Disabling everything and
    re-enabling the requested branches restores member-wise reading, and is a no-op for trees whose
    columns are independent top-level branches.

    Returns:
        tuple: `(rdf, chain)`. The RDataFrame does not own the TChain, so keep the chain alive for as
        long as the RDataFrame is used.
    """
    import ROOT

    chain = ROOT.TChain(tree_name)
    for path in [paths] if isinstance(paths, str) else paths:
        chain.Add(str(path))
    chain.SetBranchStatus("*", 0)
    for column in columns:
        chain.SetBranchStatus(column, 1)
    return ROOT.RDataFrame(chain), chain


def is_vector_column(rdf: Any, column: str) -> bool:
    """Whether `column` holds a list per event rather than a single value.

    RDataFrame reads every list-like branch (`std::vector`, C array, `TClonesArray` member) as an
    `RVec`. Lists of arrays, such as Delphes' `Tower.Edges[4]`, are rejected: RDataLoader cannot
    load them, and NEEDLE's padded datasets cannot either.
    """
    column_type = str(rdf.GetColumnType(column))
    if "std::array" in column_type:
        raise ValueError(
            f"Column '{column}' is of type {column_type}, an array per element. Split it into one "
            "column per array entry first."
        )
    return column_type.startswith("ROOT::VecOps::RVec")


def needle_padding_length(tree_name: str, paths: Any, column: str, max_number_events: int = -1) -> int:
    """Padding length `P`, chosen the way NEEDLE's lazy padded datasets choose it.

    `PaddedDatasetBase.get_padding_length` takes the longest list in the first feature column of the
    first partition it converts, then reuses it for every other partition, column and label; longer
    lists are clipped (`ak.pad_none(..., clip=True)`, and RDataLoader clips the same way).
    `uproot.dask` makes one partition per file, so that partition is the first file of
    `resolve_paths`, cut to `max_number_events`. A scalar column counts as a list of length 1.
    """
    files = resolve_paths(paths)
    if not files:
        raise FileNotFoundError(f"No files could be found with pattern {paths}")

    rdf, _chain = make_rdataframe(tree_name, files[0], [column])
    if not is_vector_column(rdf, column):
        return 1
    if max_number_events > 0:
        rdf = rdf.Range(max_number_events)
    longest = rdf.Define("needle_list_length", f"static_cast<int>({column}.size())").Max("needle_list_length")
    # At least one slot: a first partition of empty lists would otherwise give tensors with none.
    return max(1, int(longest.GetValue()))


def as_padded_columns(rdf: Any, columns: list[str], padding_length: int) -> tuple[Any, dict[str, str], list[str]]:
    """Prepare `columns` so that each one pads to `padding_length`, as `convert_ak_to_tensor` does.

    NEEDLE pads a scalar like a one-element list: its value in slot 0, padding after. RDataLoader
    only pads lists, so with `P > 1` every scalar column is redefined as a length-1 `RVec`.

    Returns:
        tuple: `(rdf, names, lists)`: the RDataFrame with any new columns, the column to read for each
        requested one, and which of those are lists (and so need a `max_vec_sizes` entry).
    """
    names: dict[str, str] = {}
    lists: list[str] = []
    for column in dict.fromkeys(columns):
        name = column
        if is_vector_column(rdf, column):
            lists.append(name)
        elif padding_length > 1:
            name = re.sub(r"\W", "_", column) + "_as_list"
            rdf = rdf.Define(name, f"ROOT::RVec<float>{{static_cast<float>({column})}}")
            lists.append(name)
        names[column] = name
    return rdf, names, lists


class ROOTPaddedDataModule(L.LightningDataModule):
    """Serve NEEDLE's padded `(B, P, F)` batches from ROOT files through ROOT's RDataLoader.

    Matches `PaddedDataModule` with its lazy datasets: one padding length `P` for every feature and
    label column, chosen from the data unless `padding_length` is given, lists clipped to it, scalars
    padded like one-element lists, and NaN padding unless `vec_padding` is given.
    """

    def __init__(
        self,
        dataset_config: dict,
        tree_name: str,
        batch_size: int = 256,
        batches_in_memory: int = 10,
        padding_length: int | None = None,
        vec_padding: float = float("nan"),
        test_size: float = 0.2,
        shuffle: bool = True,
        set_seed: int = 0,
        drop_remainder: bool = False,
    ) -> None:
        super().__init__()
        self.dataset_config = DatasetConfig(**dataset_config)
        self.tree_name = tree_name
        self.batch_size = batch_size
        self.batches_in_memory = batches_in_memory
        # P in (B, P, F). None: chosen in `setup` the way NEEDLE's lazy datasets do, see
        # `needle_padding_length`.
        self.padding_length = padding_length
        # NaN matches NEEDLE, whose `ak.pad_none` padding reaches torch as NaN.
        self.vec_padding = vec_padding
        self.test_size = test_size
        self.shuffle = shuffle
        self.set_seed = set_seed
        self.drop_remainder = drop_remainder
        # TChains backing the RDataFrames built in `_make_loader`; see `make_rdataframe`.
        self._chains: list[Any] = []

    def _make_loader(self) -> Any:
        from ROOT.Experimental.ML import RDataLoader

        features = self.dataset_config.features_columns
        labels = self.dataset_config.labels_columns
        columns = list(dict.fromkeys(features + labels))
        rdf, chain = make_rdataframe(self.tree_name, self.dataset_config.paths, columns)
        self._chains.append(chain)

        if self.dataset_config.max_number_events > 0:
            rdf = rdf.Filter(f"rdfentry_ < {self.dataset_config.max_number_events}")

        rdf, names, lists = as_padded_columns(rdf, columns, self._padding_length)
        return RDataLoader(
            rdf,
            batch_size=self.batch_size,
            batches_in_memory=self.batches_in_memory,
            columns=[names[c] for c in features],
            max_vec_sizes={c: self._padding_length for c in lists} or None,
            vec_padding=self.vec_padding,
            target=[names[c] for c in labels],
            shuffle=self.shuffle,
            set_seed=self.set_seed,
            drop_remainder=self.drop_remainder,
        )

    def setup(self, stage: str | None = None) -> None:
        print("Setting up ROOTPaddedDataModule...")

        assert self.dataset_config.features_columns
        assert self.dataset_config.labels_columns

        self._padding_length = (
            self.padding_length
            if self.padding_length is not None
            else needle_padding_length(
                self.tree_name,
                self.dataset_config.paths,
                self.dataset_config.features_columns[0],
                self.dataset_config.max_number_events,
            )
        )
        loader = self._make_loader()
        print("RDataLoader created.")

        if self.test_size > 0:
            self._train, self._val = loader.train_test_split(test_size=self.test_size)
        else:
            self._train = loader
            self._val = self._make_loader()

    def _shape_batches(self, loader: Any) -> Any:
        """Reshape every batch of `loader` to NEEDLE's `(B, P, F)`."""
        return map(lambda batch: _particle_major(batch, self._padding_length), loader.as_torch())

    def train_dataloader(self):
        print("Creating train dataloader...")
        return self._shape_batches(self._train)

    def val_dataloader(self):
        return self._shape_batches(self._val)
