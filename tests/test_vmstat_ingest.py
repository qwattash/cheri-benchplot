#
# Unit tests for the libxo JSON vmstat snapshot loader (vmstat.ingest).
#
import itertools
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
import pytest

from pycheribenchplot.core.artefact import BenchmarkIterationTarget
from pycheribenchplot.vmstat.ingest import IngestVMStat, _normalise_metric
from .util.session import task_factory  # noqa: F401 (fixture, used by name)


@pytest.fixture
def snapshot_path() -> Path:
    """
    Path of the real libxo JSON snapshot recorded by the vmstat exec task.
    """
    return Path(__file__).parent / "assets" / "vmstat" / "vmstat.json"


@pytest.fixture
def snapshot(snapshot_path) -> dict:
    """
    The real snapshot document, parsed.
    """
    return json.loads(snapshot_path.read_text())


@pytest.fixture
def benchmark(task_factory):
    """
    The single benchmark of a one-configuration session.

    Supplies the dataset id and parameterization keys that the inherited loader
    machinery injects into the loaded frame.
    """
    return task_factory.build().all_benchmarks()[0]


@pytest.fixture
def make_loader(benchmark):
    """
    Factory for IngestVMStat instances reading the given snapshot files.

    The producing target is mocked out: the loader only uses it to resolve the
    file paths and to find the benchmark whose index columns it builds. Each
    loader gets a distinct target identity because tasks are Borg objects keyed
    by their task id, and sharing an id would share the loaded state.
    """
    target_ids = itertools.count()

    def _make(*paths) -> IngestVMStat:
        target = MagicMock(spec=BenchmarkIterationTarget)
        target.task.benchmark = benchmark
        target.borg_state_id = f"test-target-{next(target_ids)}"
        target.paths.return_value = [Path(path) for path in paths]
        return IngestVMStat(target)

    return _make


@pytest.fixture
def write_snapshot(tmp_path):
    """
    Write the given snapshot to a temporary file and return its path.

    Accepts a document object (serialised to JSON) or raw text, the latter for
    corrupt/truncated snapshots.
    """
    names = itertools.count()

    def _write(document) -> Path:
        path = tmp_path / f"vmstat-{next(names)}.json"
        if isinstance(document, (str, bytes)):
            path.write_text(document)
        else:
            path.write_text(json.dumps(document))
        return path

    return _write


@pytest.fixture
def load_snapshot(make_loader):
    """
    Load the given snapshot files through the loader's inherited machinery, which
    also injects the index columns.
    """

    def _load(*paths) -> pl.DataFrame:
        loader = make_loader(*paths)
        return loader._load_from(loader.target)

    return _load


@pytest.fixture
def metric_value():
    """
    Look up the single value of a (section, name, metric) entry of a loaded frame.
    """

    def _value(df, section, name, metric) -> float:
        rows = df.filter(
            (pl.col("vmstat_section") == section)
            & (pl.col("vmstat_name") == name)
            & (pl.col("vmstat_metric") == metric)
        )
        assert rows.height == 1, f"{section}.{name}.{metric}: {rows.height} rows"
        return rows["value"].item()

    return _value


def test_data_columns_and_task_identity(make_loader, snapshot_path):
    loader = make_loader(snapshot_path)
    assert loader.data_columns == ["value"]
    assert IngestVMStat.task_namespace == "vmstat"
    assert IngestVMStat.task_name == "ingest"
    assert not IngestVMStat.public


def test_schema_and_index_columns(benchmark, load_snapshot, snapshot_path):
    df = load_snapshot(snapshot_path)

    # The vmstat_* data columns plus the injected index columns.
    assert set(df.columns) == {
        "vmstat_section",
        "vmstat_name",
        "vmstat_metric",
        "value",
        "dataset_id",
        "iteration",
        "target",
    }
    assert df.schema["vmstat_section"] == pl.String
    assert df.schema["vmstat_name"] == pl.String
    assert df.schema["vmstat_metric"] == pl.String
    assert df.schema["value"] == pl.Float64

    assert df["dataset_id"].unique().to_list() == [benchmark.uuid]
    assert df["iteration"].unique().to_list() == [0]
    assert df["target"].unique().to_list() == ["default"]


def test_counts_and_metrics(load_snapshot, snapshot_path):
    df = load_snapshot(snapshot_path)

    assert df["vmstat_section"].unique().sort().to_list() == ["malloc", "uma"]
    malloc = df.filter(pl.col("vmstat_section") == "malloc")
    uma = df.filter(pl.col("vmstat_section") == "uma")

    # 189 malloc records collapse onto 187 types (coresight, solaris twice);
    # 303 zone records collapse onto 202 zones (e.g. `vm pgcache` three times).
    assert malloc["vmstat_name"].n_unique() == 187
    assert uma["vmstat_name"].n_unique() == 202
    assert malloc.height == 187 * 4
    assert uma.height == 202 * 8

    assert set(malloc["vmstat_metric"]) == {
        "in_use",
        "memory_use",
        "requests",
        "reservation_use",
    }
    assert set(uma["vmstat_metric"]) == {
        "size",
        "limit",
        "used",
        "free",
        "requests",
        "fail",
        "sleep",
        "xdomain",
    }
    # malloc `size` is a list of bucket sizes and is skipped entirely.
    assert "size" not in set(malloc["vmstat_metric"])

    # Aggregation collapses the duplicate records, the delta task relies on the
    # resulting uniqueness for its validate="1:1" join.
    keys = df.select("vmstat_section", "vmstat_name", "vmstat_metric")
    assert keys.n_unique() == df.height


def test_metric_names_normalised_and_entry_names_verbatim(load_snapshot, snapshot_path):
    df = load_snapshot(snapshot_path)

    # `in-use` and friends are normalised, `vmstat_name` is kept verbatim.
    assert "in_use" in set(df["vmstat_metric"])
    assert "in-use" not in set(df["vmstat_metric"])
    assert "CAM I/O Scheduler" in set(df["vmstat_name"])


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("in-use", "in_use"),
        ("memory-use", "memory_use"),
        ("reservation-use", "reservation_use"),
        ("used", "used"),
        ("Reservation Use", "reservation_use"),
    ],
)
def test_normalise_metric(raw, expected):
    assert _normalise_metric(raw) == expected


def test_iterations_are_vstacked(load_snapshot, snapshot_path):
    df = load_snapshot(snapshot_path, snapshot_path)

    # The loader treats every file of the target as one iteration.
    assert df["iteration"].unique().sort().to_list() == [0, 1]
    assert df.height == 2 * (187 * 4 + 202 * 8)
    keys = df.select("iteration", "vmstat_section", "vmstat_name", "vmstat_metric")
    assert keys.n_unique() == df.height


def test_duplicate_additive_metrics_are_summed(
    load_snapshot, snapshot_path, metric_value
):
    df = load_snapshot(snapshot_path)

    # malloc `solaris` x2 with different values, `coresight` x2 with equal ones.
    assert metric_value(df, "malloc", "solaris", "in_use") == 2835773 + 294252
    assert metric_value(df, "malloc", "solaris", "memory_use") == 1571048784 + 24215904
    assert metric_value(df, "malloc", "solaris", "requests") == 3651025202 + 300075
    assert (
        metric_value(df, "malloc", "solaris", "reservation_use")
        == 1571048784 + 24215904
    )
    assert metric_value(df, "malloc", "coresight", "in_use") == 30.0

    # UMA `vm pgcache` x3 and `malloc-16` x8.
    assert metric_value(df, "uma", "vm pgcache", "used") == 0 + 536226 + 3086494
    assert metric_value(df, "uma", "vm pgcache", "free") == 0 + 505 + 91
    assert metric_value(df, "uma", "vm pgcache", "requests") == 0 + 52088262 + 58415469
    assert metric_value(df, "uma", "vm pgcache", "fail") == 0 + 90 + 22
    assert metric_value(df, "uma", "malloc-16", "used") == 177987
    assert metric_value(df, "uma", "malloc-16", "free") == 9261
    assert metric_value(df, "uma", "malloc-16", "requests") == 45668855


def test_duplicate_non_additive_metrics_keep_first_value(
    load_snapshot, snapshot_path, metric_value
):
    df = load_snapshot(snapshot_path)

    # `size` and `limit` are non-additive: the first instance wins.
    assert metric_value(df, "uma", "vm pgcache", "size") == 176.0
    assert metric_value(df, "uma", "vm pgcache", "limit") == 0.0
    assert metric_value(df, "uma", "malloc-16", "size") == 16.0
    assert metric_value(df, "uma", "malloc-16", "limit") == 0.0


def test_duplicate_records_are_aggregated(write_snapshot, make_loader):
    document = {
        "__version": "2",
        "vmstat": {
            "memory-zone-statistics": {
                "zone": [
                    {"name": "z1", "size": 64, "used": 1},
                    {"name": "z1", "size": 128, "used": 2},
                    {"name": "z2", "used": 5},
                ]
            }
        },
    }
    path = write_snapshot(document)
    df = make_loader(path)._load_one(path)

    # `size` is non-additive (the first instance wins), `used` is additive (summed).
    values = {
        row["vmstat_metric"]: row["value"]
        for row in df.filter(pl.col("vmstat_name") == "z1").to_dicts()
    }
    assert values == {"size": 64.0, "used": 3.0}


def test_missing_section_is_skipped(write_snapshot, load_snapshot, snapshot):
    # A snapshot taken without `vmstat -z` has no UMA report at all.
    document = deepcopy(snapshot)
    del document["vmstat"]["memory-zone-statistics"]
    path = write_snapshot(document)

    df = load_snapshot(path)

    assert df["vmstat_section"].unique().to_list() == ["malloc"]
    assert df.height == 187 * 4


def test_unknown_report_is_ignored(write_snapshot, load_snapshot, snapshot):
    document = deepcopy(snapshot)
    document["vmstat"]["interrupts"] = [{"foo": "bar"}]
    path = write_snapshot(document)

    df = load_snapshot(path)

    assert df["vmstat_section"].unique().sort().to_list() == ["malloc", "uma"]


def test_truncated_json_raises(write_snapshot, make_loader, snapshot_path):
    raw = snapshot_path.read_text()
    path = write_snapshot(raw[: len(raw) // 2])
    loader = make_loader(path)

    with pytest.raises(RuntimeError):
        loader._load_one(path)


@pytest.mark.parametrize(
    "document",
    [
        {"__version": "2"},  # top level is an object but has no wrapper
        {"__version": "2", "vmstat": []},  # wrapper is not an object
        {"__version": "2", "vmstat": {}},  # no known report in the wrapper
        [],  # top level is not an object
    ],
)
def test_unexpected_structure_raises(document, write_snapshot, make_loader):
    path = write_snapshot(document)
    loader = make_loader(path)

    with pytest.raises(RuntimeError):
        loader._load_one(path)


@pytest.mark.parametrize(
    "document",
    [
        # Report present without a record list, e.g. no malloc type at all.
        {"__version": "2", "vmstat": {"malloc-statistics": {}}},
        # Report present with an empty record list.
        {"__version": "2", "vmstat": {"memory-zone-statistics": {"zone": []}}},
    ],
)
def test_empty_report_is_tolerated(document, write_snapshot, make_loader):
    path = write_snapshot(document)

    df = make_loader(path)._load_one(path)

    assert df.height == 0
    assert df.columns == list(IngestVMStat.VMSTAT_SCHEMA)
    assert df.schema == IngestVMStat.VMSTAT_SCHEMA


def test_non_numeric_values_are_dropped(write_snapshot, make_loader):
    document = {
        "__version": "2",
        "vmstat": {
            "memory-zone-statistics": {
                "zone": [
                    {
                        "name": "z1",
                        "used": 7,
                        "label": "string",
                        "buckets": [1, 2, 3],
                        "flag": True,
                    }
                ]
            }
        },
    }
    path = write_snapshot(document)
    df = make_loader(path)._load_one(path)

    assert set(df["vmstat_metric"]) == {"used"}
    assert df["value"].item() == 7.0


def test_record_without_identifier_is_skipped(write_snapshot, make_loader):
    document = {
        "__version": "2",
        "vmstat": {
            "memory-zone-statistics": {
                "zone": [
                    {"used": 5, "free": 1},
                    {"name": "z1", "used": 7},
                ]
            }
        },
    }
    path = write_snapshot(document)
    df = make_loader(path)._load_one(path)

    assert set(df["vmstat_name"]) == {"z1"}
