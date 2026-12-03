#
# Unit tests for the per-iteration vmstat delta task (vmstat.delta).
#
# These tests run VMStatDeltaTask.run() over injected fixture frames; they never
# touch the filesystem, the loaders' parsing or the scheduler.
#
import polars as pl
import pytest

from pycheribenchplot.core.task import MissingDependency
from pycheribenchplot.vmstat.delta import VMStatDeltaTask
from pycheribenchplot.vmstat.vmstat_exec import VMStatConfig, VMStatExec
from .util.session import task_factory  # noqa: F401 (fixture, used by name)


def frame_for(benchmark, iteration, rows) -> pl.DataFrame:
    """
    Build a long-form vmstat frame with the loader schema and index columns.

    :param benchmark: Benchmark supplying the dataset id and parameterization.
    :param iteration: Iteration index for every row.
    :param rows: Iterable of (vmstat_section, vmstat_name, vmstat_metric, value).
    """
    rows = list(rows)
    index = {
        "dataset_id": benchmark.uuid,
        "iteration": iteration,
        **benchmark.parameters,
    }
    data = {name: [value] * len(rows) for name, value in index.items()}
    data["vmstat_section"] = [section for section, _, _, _ in rows]
    data["vmstat_name"] = [name for _, name, _, _ in rows]
    data["vmstat_metric"] = [metric for _, _, metric, _ in rows]
    data["value"] = [value for _, _, _, value in rows]
    schema = {
        "dataset_id": pl.String,
        "iteration": pl.Int64,
        **{name: pl.String for name in benchmark.parameters},
        "vmstat_section": pl.String,
        "vmstat_name": pl.String,
        "vmstat_metric": pl.String,
        "value": pl.Float64,
    }
    return pl.DataFrame(data, schema=schema)


def delta_value(df: pl.DataFrame, section: str, name: str, metric: str):
    """
    Look up the value of a single (section, entry, metric) delta row.
    """
    rows = df.filter(
        (pl.col("vmstat_section") == section)
        & (pl.col("vmstat_name") == name)
        & (pl.col("vmstat_metric") == metric)
    )
    assert rows.height == 1, f"{section}.{name}.{metric}: {rows.height} rows"
    return rows["value"].item()


@pytest.fixture
def benchmark(task_factory):
    """
    The single benchmark of a session with the vmstat generator configured.
    """
    task_factory.add_gen_task(VMStatExec, VMStatConfig())
    return task_factory.build().all_benchmarks()[0]


@pytest.fixture
def loaders(benchmark):
    """
    The before/after loaders of the benchmark's vmstat generator.

    The delta task resolves the same Borg instances through
    `benchmark.find_exec_task`, so assigning fixture frames here fills the
    frames the task will read.
    """
    exec_task = benchmark.find_exec_task(VMStatExec)
    return exec_task.vmstat_before.get_loader(), exec_task.vmstat_after.get_loader()


@pytest.fixture
def run_delta(benchmark, loaders):
    """
    Run a VMStatDeltaTask over the given before/after rows and return its frame.
    """
    before, after = loaders

    def _run(before_rows, after_rows) -> pl.DataFrame:
        before.df.assign(frame_for(benchmark, 0, before_rows))
        after.df.assign(frame_for(benchmark, 0, after_rows))
        task = VMStatDeltaTask(benchmark)
        task.run()
        return task.df.get()

    return _run


def test_task_identity_and_data_columns(benchmark):
    assert VMStatDeltaTask.task_namespace == "vmstat"
    assert VMStatDeltaTask.task_name == "delta"
    assert not VMStatDeltaTask.public
    assert VMStatDeltaTask(benchmark).data_columns == ["value"]


def test_constant_metrics_are_the_loader_first_fields():
    assert VMStatDeltaTask.constant_metrics() == {"size", "limit"}


def test_loaders_are_discovered_as_dependencies(benchmark, loaders):
    before, after = loaders
    task = VMStatDeltaTask(benchmark)

    assert task.loaders == [before, after]
    assert set(task.dependencies()) == {before, after}


def test_missing_generator_surfaces_missing_dependency(task_factory):
    # No vmstat generator is configured, so find_exec_task() raises
    # TaskNotFound, which the @dependency descriptor converts.
    benchmark = task_factory.build().all_benchmarks()[0]
    task = VMStatDeltaTask(benchmark)

    with pytest.raises(MissingDependency):
        task.loaders


def test_overlapping_keys_produce_delta(run_delta):
    df = run_delta(
        before_rows=[
            ("uma", "zoneA", "used", 10.0),
            ("uma", "zoneA", "free", 4.0),
        ],
        after_rows=[
            ("uma", "zoneA", "used", 14.0),
            ("uma", "zoneA", "free", 1.0),
        ],
    )

    # Exactly one value column is produced.
    assert {col for col in df.columns if col.startswith("value")} == {"value"}

    assert delta_value(df, "uma", "zoneA", "used") == 4.0
    assert delta_value(df, "uma", "zoneA", "free") == -3.0


def test_one_side_entries_are_retained_with_null_delta(run_delta):
    df = run_delta(
        before_rows=[
            ("uma", "shared", "used", 10.0),
            ("uma", "beforeOnly", "used", 5.0),
        ],
        after_rows=[
            ("uma", "shared", "used", 12.0),
            ("uma", "afterOnly", "used", 7.0),
        ],
    )

    # Null rows are kept; dropping them is the plot task's responsibility.
    assert df.height == 3
    assert delta_value(df, "uma", "beforeOnly", "used") is None
    assert delta_value(df, "uma", "afterOnly", "used") is None
    assert delta_value(df, "uma", "shared", "used") == 2.0


def test_duplicate_keys_fail_validation(benchmark, loaders):
    before, after = loaders
    before.df.assign(frame_for(benchmark, 0, [("uma", "zoneA", "used", 10.0)]))
    after.df.assign(
        frame_for(
            benchmark,
            0,
            [("uma", "zoneA", "used", 14.0), ("uma", "zoneA", "used", 15.0)],
        )
    )
    task = VMStatDeltaTask(benchmark)

    with pytest.raises(pl.exceptions.ComputeError, match="1:1"):
        task.run()


def test_constant_metrics_carry_their_raw_value(run_delta):
    df = run_delta(
        before_rows=[
            ("uma", "zoneA", "size", 128.0),
            ("uma", "zoneA", "limit", 0.0),
        ],
        after_rows=[
            ("uma", "zoneA", "size", 128.0),
            ("uma", "zoneA", "limit", 0.0),
        ],
    )

    # Constant metrics are reported as their value, not as a zero difference,
    # and no before/after columns are produced.
    assert "value_before" not in df.columns
    assert "value_after" not in df.columns
    assert delta_value(df, "uma", "zoneA", "size") == 128.0
    assert delta_value(df, "uma", "zoneA", "limit") == 0.0


def test_one_side_constant_keeps_the_existing_value(run_delta):
    df = run_delta(
        before_rows=[("uma", "zoneB", "size", 256.0)],
        after_rows=[],
    )

    # A constant row present on one side only keeps that side's value.
    assert delta_value(df, "uma", "zoneB", "size") == 256.0


def test_differing_constant_across_snapshots_reports_current_value(run_delta):
    df = run_delta(
        before_rows=[
            ("uma", "zoneA", "size", 128.0),
            ("uma", "zoneA", "limit", 0.0),
        ],
        after_rows=[
            ("uma", "zoneA", "size", 256.0),
            ("uma", "zoneA", "limit", 0.0),
        ],
    )

    # A constant metric is not differenced even if the snapshots disagree.
    assert delta_value(df, "uma", "zoneA", "size") == 256.0
    assert delta_value(df, "uma", "zoneA", "limit") == 0.0
