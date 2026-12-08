#
# Tests for the test-suite loader frame factory (tests/util/frame.py).
#
# The critical property is the sync with the production loader machinery: the
# frames produced by `LoaderFrameFactory` must match, column for column and
# dtype for dtype, what `DatasetTask._prepare_standard_columns()` injects when
# a loader reads real files. The tests below round-trip the factory output
# through the machinery itself, so a change in the standard column set fails
# here first.
#
import itertools
from unittest.mock import MagicMock

import polars as pl
import pytest

from pycheribenchplot.core.artefact import (
    BenchmarkIterationTarget,
    DataFrameLoadTask,
)

from .util.frame import LoaderFrameFactory, one_row

#: Value columns for the test frames, in addition to the index columns.
COLUMNS = {"metric": pl.String, "value": pl.Float64}


@pytest.fixture
def benchmark(task_factory):
    return task_factory.build_benchmark()


@pytest.fixture
def make_loader(benchmark):
    """
    Instantiate a real DataFrameLoadTask over a mocked iteration target.

    Mirrors how feature tests construct loaders: each loader gets a distinct
    target identity because tasks are Borg objects keyed by task id.
    """
    ids = itertools.count()

    def _make() -> tuple[DataFrameLoadTask, MagicMock]:
        target = MagicMock(spec=BenchmarkIterationTarget)
        target.task.benchmark = benchmark
        target.borg_state_id = f"frame-test-{next(ids)}"
        return DataFrameLoadTask(target), target

    return _make


def _index_names(df: pl.DataFrame, value_columns) -> list[str]:
    return [column for column in df.columns if column not in value_columns]


# ---------------------------------------------------------------------------
# Sync with the loader machinery
# ---------------------------------------------------------------------------


def test_machinery_injected_columns_match_factory_frames(benchmark, make_loader):
    """
    The columns the machinery injects into a bare frame are exactly the index
    columns of the factory's loaded frames, with matching dtypes and values.

    Note the direction: the factory emulates loader *output*, i.e. the state
    after `_prepare_standard_columns` ran. Feeding one of its frames back
    through the machinery correctly rejects the parameterization columns as
    duplicates, so the sync is verified from the bare side.
    """
    loader, target = make_loader()
    bare = pl.DataFrame({"metric": ["used"], "value": [1.0]}, schema=COLUMNS)

    prepared = loader._prepare_standard_columns(target, bare, 2)

    frames = LoaderFrameFactory(benchmark, COLUMNS)
    expected = frames.as_loaded(2, [("used", 1.0)])
    index_names = _index_names(expected, COLUMNS)
    assert index_names[0] == "dataset_id"  # canonical column order prefix
    assert prepared.select(index_names).equals(expected.select(index_names))


def test_standard_columns_reflect_the_benchmark_parameters(task_factory):
    """
    Parameterization keys flow from the benchmark configuration into both the
    machinery and the factory.
    """
    task_factory.add_configuration("second", {"target": "other", "arch": "native"})
    # All configurations must share the parameterization axes.
    task_factory._unrolled_config["configurations"][0]["parameters"]["arch"] = "native"
    benchmark = task_factory.build().all_benchmarks()[1]
    target = MagicMock(spec=BenchmarkIterationTarget)
    target.task.benchmark = benchmark
    target.borg_state_id = "frame-test-multi"
    loader = DataFrameLoadTask(target)

    bare = pl.DataFrame({"value": [1.0]}, schema={"value": pl.Float64})
    prepared = loader._prepare_standard_columns(target, bare, 0)

    frames = LoaderFrameFactory(benchmark, {"x": pl.Float64})
    expected = frames.as_loaded(0, [(1.0,)])
    index_names = _index_names(expected, {"x": pl.Float64})
    assert set(index_names) == {"dataset_id", "iteration", "target", "arch"}
    assert prepared.select(index_names).equals(expected.select(index_names))


# ---------------------------------------------------------------------------
# Factory behaviour
# ---------------------------------------------------------------------------


def test_as_loaded_per_row_iterations(benchmark):
    frames = LoaderFrameFactory(benchmark, COLUMNS)

    df = frames.as_loaded([1, 2], [("a", 1.0), ("b", 2.0)])

    assert df["iteration"].to_list() == [1, 2]
    assert df["metric"].to_list() == ["a", "b"]
    assert df["value"].to_list() == [1.0, 2.0]


def test_as_loaded_from_iteration_first_rows(benchmark):
    """
    Per-iteration row streams carry the iteration in the first tuple slot.
    """
    frames = LoaderFrameFactory(benchmark, COLUMNS)

    df = frames.as_loaded_from([(1, "a", 1.0), (2, "b", 2.0), (2, "c", 3.0)])

    assert df["iteration"].to_list() == [1, 2, 2]
    assert df["metric"].to_list() == ["a", "b", "c"]
    assert df["value"].to_list() == [1.0, 2.0, 3.0]


def test_as_loaded_from_empty_rows(benchmark):
    frames = LoaderFrameFactory(benchmark, COLUMNS)

    df = frames.as_loaded_from([])

    assert df.height == 0
    assert set(df.columns) == set(COLUMNS) | {"dataset_id", "iteration", "target"}


def test_as_loaded_empty_rows(benchmark):
    frames = LoaderFrameFactory(benchmark, COLUMNS)

    df = frames.as_loaded(0, [])

    assert df.height == 0
    assert set(df.columns) == set(COLUMNS) | {"dataset_id", "iteration", "target"}


def test_as_loaded_rejects_index_column_overlap(benchmark):
    frames = LoaderFrameFactory(benchmark, {"target": pl.String, "value": pl.Float64})

    with pytest.raises(ValueError, match="overlap"):
        frames.as_loaded(0, [("default", 1.0)])


def test_as_loaded_rejects_row_width_mismatch(benchmark):
    frames = LoaderFrameFactory(benchmark, COLUMNS)

    with pytest.raises(ValueError, match="values"):
        frames.as_loaded(0, [("a", 1.0, "extra")])


def test_as_loaded_rejects_iteration_length_mismatch(benchmark):
    frames = LoaderFrameFactory(benchmark, COLUMNS)

    with pytest.raises(ValueError, match="iterations"):
        frames.as_loaded([1, 2, 3], [("a", 1.0)])


# ---------------------------------------------------------------------------
# one_row behaviour
# ---------------------------------------------------------------------------


def test_one_row_returns_the_matching_row(benchmark):
    frames = LoaderFrameFactory(benchmark, COLUMNS)
    df = frames.as_loaded([1, 2], [("a", 1.0), ("b", 2.0)])

    row = one_row(df, metric="b", iteration=2)

    assert row["value"] == 2.0


def test_one_row_rejects_ambiguous_and_missing_matches(benchmark):
    frames = LoaderFrameFactory(benchmark, COLUMNS)
    df = frames.as_loaded([1, 1], [("a", 1.0), ("a", 2.0)])

    with pytest.raises(AssertionError, match="expected one row"):
        one_row(df, metric="a")
    with pytest.raises(AssertionError, match="expected one row"):
        one_row(df, metric="missing")
