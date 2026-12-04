#
# Tests for the vmstat slice plot task (vmstat.plot-slice).
#
# The plot machinery is mocked: the tests assert on the dataframe the task hands
# to PlotGrid, not on rendered artefacts. One non-mocked smoke test renders a
# small grid to tmp_path to catch ColRef / config-shape errors the mocks hide.
#
import copy
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
import pytest

from pycheribenchplot.core.analysis import (
    ParamFilterConfig,
    ParamFilterRule,
    ParamSliceInfo,
)
from pycheribenchplot.core.config import AnalysisConfig
from pycheribenchplot.core.plot_grid.plot_grid import (
    ColumnTransform,
    DerivedColumnConfig,
)
from pycheribenchplot.core.task import MissingDependency
from pycheribenchplot.vmstat import plots
from pycheribenchplot.vmstat.delta import VMStatDeltaTask
from pycheribenchplot.vmstat.plots import VMStatPlotConfig, VMStatSlicePlot
from pycheribenchplot.vmstat.vmstat_exec import VMStatConfig, VMStatExec

from .util.session import (
    helper_hook_output_location,
    helper_run_task,
    task_factory,
)

ITERATIONS = 3

# The delta task computes `after - before`; the before snapshot is all zeros so
# the per-iteration deltas equal the values below.
BASELINE_VALUES = {
    ("uma", "zoneA", "used"): [3.0, 4.0, 5.0],
    ("uma", "zoneA", "free"): [2.0, 2.0, 2.0],
    ("uma", "zoneA", "size"): [128.0, 128.0, 128.0],
    ("uma", "zoneA", "limit"): [0.0, 0.0, 0.0],
    ("malloc", "malloc-16", "used"): [5.0, 6.0, 7.0],
}
COMPARISON_VALUES = {
    ("uma", "zoneA", "used"): [6.0, 8.0, 10.0],
    ("uma", "zoneA", "free"): [2.0, 2.0, 2.0],
    ("uma", "zoneA", "size"): [128.0, 128.0, 128.0],
    ("uma", "zoneA", "limit"): [0.0, 0.0, 0.0],
    ("malloc", "malloc-16", "used"): [5.0, 6.0, 7.0],
}


def make_frame(benchmark, rows) -> pl.DataFrame:
    """
    Build a long-form snapshot frame with the loader schema and index columns.

    :param benchmark: Benchmark supplying the dataset id and parameterization.
    :param rows: Iterable of (iteration, section, name, metric, value).
    """
    rows = list(rows)
    data = {
        "dataset_id": [benchmark.uuid] * len(rows),
        "iteration": [row[0] for row in rows],
        **{name: [value] * len(rows) for name, value in benchmark.parameters.items()},
        "vmstat_section": [row[1] for row in rows],
        "vmstat_name": [row[2] for row in rows],
        "vmstat_metric": [row[3] for row in rows],
        "value": [row[4] for row in rows],
    }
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


def delta_snapshots(iterations, values):
    """
    Build the before/after snapshot rows for a set of per-iteration deltas.

    The before snapshot is all zeros, so the delta task emits the given values.

    :param iterations: Number of iterations to produce.
    :param values: Mapping of (section, name, metric) to a per-iteration value list.
    """
    before, after = [], []
    for it in range(iterations):
        for (section, name, metric), series in values.items():
            before.append((it, section, name, metric, 0.0))
            after.append((it, section, name, metric, series[it]))
    return before, after


def _benchmark(session, target):
    matches = [b for b in session.all_benchmarks() if b.parameters["target"] == target]
    assert len(matches) == 1, f"expected one '{target}' benchmark, got {len(matches)}"
    return matches[0]


def inject(session, target: str, before_rows, after_rows) -> VMStatDeltaTask:
    """
    Fill the generator loaders of a benchmark and run its delta task for real.
    """
    benchmark = _benchmark(session, target)
    exec_task = benchmark.find_exec_task(VMStatExec)
    exec_task.vmstat_before.get_loader().df.assign(make_frame(benchmark, before_rows))
    exec_task.vmstat_after.get_loader().df.assign(make_frame(benchmark, after_rows))
    delta = VMStatDeltaTask(benchmark)
    delta.run()
    return delta


def build_plot_task(session, config: VMStatPlotConfig) -> VMStatSlicePlot:
    slice_info = ParamSliceInfo(
        fixed_params={},
        descriptor_slice=session.parameterization_matrix,
        free_axes=["target"],
        rank=1,
    )
    analysis_config = AnalysisConfig(baseline={"target": "default"})
    return VMStatSlicePlot(session, slice_info, analysis_config, task_config=config)


def config_for(**overrides) -> VMStatPlotConfig:
    options = {"tile_xaxis": "<target>"}
    options.update(overrides)
    return VMStatPlotConfig(**options)


def filter_config(keep=None, drop=None) -> ParamFilterConfig:
    """
    Build a data_filter from lists of rule match mappings.

    Each mapping is one rule: its keys are the ColRefs to match and the values
    the accepted column values.
    """
    return ParamFilterConfig(
        keep=[ParamFilterRule(matches=matches) for matches in keep or []],
        drop=[ParamFilterRule(matches=matches) for matches in drop or []],
    )


@pytest.fixture
def vmstat_session(task_factory):
    """
    A two-configuration session (baseline + comparison) with the vmstat generator.
    """
    factory = task_factory
    factory.add_configuration(
        "comparison", {"target": "comparison"}, iterations=ITERATIONS
    )
    # The baseline configuration must run the same number of iterations as the
    # comparison for the baseline alignment to hold.
    factory._unrolled_config["configurations"][0]["iterations"] = ITERATIONS
    factory.add_gen_task(VMStatExec, VMStatConfig())
    # TaskFactory.add_gen_task only registers on the first configuration.
    generators = factory._unrolled_config["configurations"][0]["generators"]
    for config in factory._unrolled_config["configurations"][1:]:
        config["generators"] = copy.deepcopy(generators)
    return factory.build()


@pytest.fixture
def make_plot_task(vmstat_session):
    """
    Build a plot task over the default baseline/comparison fixture data.

    The caller may override the injected snapshots to exercise error paths.
    """

    def _make(config=None, baseline=None, comparison=None) -> VMStatSlicePlot:
        base_before, base_after = delta_snapshots(
            ITERATIONS, baseline or BASELINE_VALUES
        )
        comp_before, comp_after = delta_snapshots(
            ITERATIONS, comparison or COMPARISON_VALUES
        )
        inject(vmstat_session, "default", base_before, base_after)
        inject(vmstat_session, "comparison", comp_before, comp_after)
        return build_plot_task(vmstat_session, config or config_for())

    return _make


@pytest.fixture
def captured_grid(monkeypatch):
    """
    Mock PlotGrid/grid_barplot in vmstat.plots and expose the captured grids.

    Returns the list of PlotGrid stand-ins instantiated during the test; the
    list is empty when the task never reached the rendering step.
    """
    captured = []

    class CapturingPlotGrid:
        """Stand-in for PlotGrid that records the dataframe it is handed."""

        def __init__(self, target, data, config):
            self.data = data
            self.mapped = None
            self.legend = False
            captured.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, *args, **kwargs):
            self.mapped = (args, kwargs)

        def add_legend(self):
            self.legend = True

    monkeypatch.setattr(plots, "PlotGrid", CapturingPlotGrid)
    monkeypatch.setattr(plots, "grid_barplot", MagicMock())
    return captured


def run_and_capture(task, captured):
    task.run()
    assert len(captured) == 1, f"expected one PlotGrid invocation, got {len(captured)}"
    return captured[0].data


def metric_row(df: pl.DataFrame, metric: str, metric_type: str, **filters):
    rows = df.filter(
        (pl.col("vmstat_metric") == metric) & (pl.col("_metric_type") == metric_type)
    )
    for column, value in filters.items():
        rows = rows.filter(pl.col(column) == value)
    assert rows.height == 1, f"{metric}/{metric_type}: {rows.height} rows"
    return rows.row(0, named=True)


# ---------------------------------------------------------------------------
# Prepared frame shape
# ---------------------------------------------------------------------------


def test_prepared_frame_has_all_metric_types(make_plot_task, captured_grid):
    df = run_and_capture(make_plot_task(), captured_grid)

    assert set(df["_metric_type"].unique()) == {"absolute", "delta", "overhead"}
    for column in (
        "_metric_type",
        "value",
        "value_low",
        "value_high",
        "vmstat_section",
        "vmstat_name",
        "vmstat_metric",
    ):
        assert column in df.columns


def test_constant_metrics_are_regular_rows(make_plot_task, captured_grid):
    df = run_and_capture(make_plot_task(), captured_grid)

    size = metric_row(df, "size", "absolute", vmstat_section="uma", target="comparison")
    limit = metric_row(
        df, "limit", "absolute", vmstat_section="uma", target="comparison"
    )

    # Constant metrics carry their raw snapshot value, not a difference.
    assert size["value"] == 128.0
    assert limit["value"] == 0.0


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def test_data_filter_is_not_applied_by_task(make_plot_task, captured_grid):
    # `data_filter` is applied by `PlotGrid` at render time, so the task hands
    # over the unfiltered frame.
    config = config_for(
        data_filter=filter_config(drop=[{"<vmstat_section>": "malloc"}])
    )
    df = run_and_capture(make_plot_task(config), captured_grid)

    assert set(df["vmstat_section"].unique()) == {"uma", "malloc"}


# ---------------------------------------------------------------------------
# Baseline handling
# ---------------------------------------------------------------------------


def test_drop_relative_baseline(make_plot_task, captured_grid):
    df = run_and_capture(make_plot_task(), captured_grid)

    baseline = df.filter(pl.col("_is_baseline"))
    assert set(baseline["_metric_type"].unique()) == {"absolute"}


def test_keep_relative_baseline(make_plot_task, captured_grid):
    df = run_and_capture(
        make_plot_task(config_for(drop_relative_baseline=False)), captured_grid
    )

    baseline_types = set(df.filter(pl.col("_is_baseline"))["_metric_type"].unique())
    assert baseline_types == {"absolute", "delta", "overhead"}


# ---------------------------------------------------------------------------
# Numeric consistency
# ---------------------------------------------------------------------------


def test_overhead_statistics_match_compute_overhead(make_plot_task, captured_grid):
    df = run_and_capture(make_plot_task(), captured_grid)

    # Baseline "used" delta median is 4, comparison is 8.
    absolute = metric_row(
        df, "used", "absolute", vmstat_section="uma", target="comparison"
    )
    delta = metric_row(df, "used", "delta", vmstat_section="uma", target="comparison")
    overhead = metric_row(
        df, "used", "overhead", vmstat_section="uma", target="comparison"
    )

    assert absolute["value"] == 8.0
    assert delta["value"] == 4.0
    assert overhead["value"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Null handling and error paths
# ---------------------------------------------------------------------------


def test_one_side_null_rows_are_dropped(make_plot_task, captured_grid):
    task = make_plot_task()
    before, after = delta_snapshots(ITERATIONS, COMPARISON_VALUES)
    # A zone that only exists before the comparison iteration has a null delta.
    before.append((0, "uma", "gone", "used", 5.0))
    inject(task.session, "comparison", before, after)

    df = run_and_capture(task, captured_grid)

    assert "gone" not in df["vmstat_name"].unique().to_list()


def test_baseline_coverage_violation_raises(make_plot_task, captured_grid):
    before, after = delta_snapshots(ITERATIONS, COMPARISON_VALUES)
    before.extend((it, "uma", "newZone", "used", 1.0) for it in range(ITERATIONS))
    after.extend((it, "uma", "newZone", "used", 2.0) for it in range(ITERATIONS))

    # The check runs over the unfiltered frame, so a `data_filter` that does not
    # drop the offending key cannot suppress the error.
    config = config_for(data_filter=filter_config(drop=[{"<vmstat_metric>": "free"}]))
    task = make_plot_task(config)
    inject(task.session, "comparison", before, after)

    with pytest.raises(RuntimeError, match="Baseline coverage violation"):
        task.run()
    assert captured_grid == []


def test_empty_data_skips_plot(make_plot_task, captured_grid):
    # Snapshot frames with no rows leave the concatenated frame empty, so the
    # task must not reach PlotGrid.
    task = make_plot_task()
    inject(task.session, "default", [], [])
    inject(task.session, "comparison", [], [])

    task.run()

    assert task.stats is None
    assert captured_grid == []


def test_grid_size_cap(make_plot_task, captured_grid):
    # No row tiling is configured, so the cap bounds the distinct entries.
    task = make_plot_task(config_for(max_tile_rows=1))

    with pytest.raises(RuntimeError, match="Too many plot tiles"):
        task.run()
    assert captured_grid == []


def test_grid_size_cap_counts_tile_rows(make_plot_task, captured_grid):
    # Two zone / malloc names exceed the cap of one tile row.
    task = make_plot_task(config_for(tile_row="<vmstat_name>", max_tile_rows=1))

    with pytest.raises(RuntimeError, match="Too many plot tiles"):
        task.run()
    assert captured_grid == []


def test_missing_generator_surfaces_missing_dependency(task_factory):
    session = task_factory.build()
    task = build_plot_task(session, config_for())

    with pytest.raises(MissingDependency):
        helper_run_task(task)


# ---------------------------------------------------------------------------
# Non-mocked smoke test
# ---------------------------------------------------------------------------


def test_smoke_renders_grid_to_tmp_path(make_plot_task, tmp_path):
    task = make_plot_task()
    output = Path(tmp_path) / "vmstat-smoke.pdf"
    helper_hook_output_location(task, plot=output)

    task.run()

    assert output.exists()
    assert output.stat().st_size > 0


def test_smoke_renders_grid_with_data_filter(make_plot_task, tmp_path):
    """
    `data_filter` selects rows (metric types and entries) inside `PlotGrid`.
    """
    config = config_for(
        data_filter=filter_config(
            keep=[{"<_metric_type>": "delta"}],
            drop=[{"<vmstat_metric>": "free"}],
        )
    )
    task = make_plot_task(config)
    output = Path(tmp_path) / "vmstat-filtered.pdf"
    helper_hook_output_location(task, plot=output)

    task.run()

    assert output.exists()
    assert output.stat().st_size > 0


def test_smoke_renders_user_derived_item_tiles(make_plot_task, tmp_path):
    """
    The composite tile key is user-supplied through `derived_columns`.
    """
    item = DerivedColumnConfig(
        transform=ColumnTransform.StrCat,
        src=["<vmstat_section>", "<vmstat_name>", "<vmstat_metric>"],
        name="_item",
        args={"separator": " | "},
    )
    task = make_plot_task(
        config_for(derived_columns={"_item": item}, tile_row="<_item>")
    )
    output = Path(tmp_path) / "vmstat-derived.pdf"
    helper_hook_output_location(task, plot=output)

    task.run()

    assert output.exists()
    assert output.stat().st_size > 0
