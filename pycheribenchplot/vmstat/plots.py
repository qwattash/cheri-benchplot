from dataclasses import dataclass

import polars as pl

from ..core.config import config_field
from ..core.plot import PlotTarget, SlicePlotTask
from ..core.plot_grid import (
    BarPlotConfig,
    OptColRef,
    PlotGrid,
    PlotGridConfig,
    grid_barplot,
)
from ..core.task import dependency, output
from .delta import VMStatDeltaTask
from .ingest import IngestVMStat

#: How many dropped/missing names to spell out in error and warning logs.
_LOG_NAME_LIMIT = 20


@dataclass
class VMStatPlotConfig(PlotGridConfig, BarPlotConfig):
    """
    Configure the tiled vmstat summary plot.

    Row selection uses the inherited `data_filter` keep/drop rules, applied by
    `PlotGrid` at render time: `keep` rules select rows, `drop` rules remove
    them, drop wins over keep. The rules match the metric identifiers
    (`vmstat_section`, `vmstat_name`, `vmstat_metric`) and the derived
    `_metric_type` axis, so entry and metric-type selection are both expressed
    through `data_filter`.
    """

    drop_relative_baseline: bool = config_field(
        True, desc="Drop the baseline data point from the relative (non-absolute) plots"
    )
    max_tile_rows: int = config_field(
        100,
        desc="Fail early when the resolved grid exceeds this many tiles: the tile "
        "rows, or the distinct vmstat entries when the row tiling cannot be "
        "resolved before bootstrapping",
    )

    # PlotGrid tiling defaults, adapted from the pmc summary plot. No row tiling
    # is set by default: a composite `section | name | metric` key is not
    # materialised by the task, users derive one with `derived_columns` and set
    # `tile_row` to it.
    tile_sharex: str | bool = False
    tile_sharey: str | bool = False
    tile_row: OptColRef = None
    tile_col: OptColRef = "<_metric_type>"


class VMStatSlicePlot(SlicePlotTask):
    """
    Produce a tiled summary plot of the sampled vmstat state.

    The task consumes one :class:`VMStatDeltaTask` per benchmark in the slice and
    renders a single plot target with :class:`PlotGrid` / :func:`grid_barplot`.

    Generated columns of the prepared frame handed to the grid:
     - `value`: the statistic selected by `_metric_type`.
     - `value_low` / `value_high`: bootstrap confidence interval bounds.
     - `_metric_type`: one of `absolute`, `delta`, `overhead`.
     - `_is_baseline`: whether the row belongs to the baseline group.
     - `vmstat_section`, `vmstat_name`, `vmstat_metric`: the metric identifiers.
     - the parameterization axes (e.g. `target`).
    A composite tiling key is not added: derive one with `derived_columns` and
    point `tile_row` at it when tiling by entry is wanted.
    """

    task_namespace = "vmstat"
    task_name = "plot-slice"
    public = True
    task_config_class = VMStatPlotConfig

    @dependency
    def vmstat_delta_data(self):
        """
        One delta task per benchmark in the slice.

        The delta task resolves its own before/after loaders through the benchmark
        generator interface, so the plot task needs no `exec_task_class`.
        """
        for bench in self.slice_benchmarks:
            yield VMStatDeltaTask(bench)

    @output
    def plot(self):
        return PlotTarget(self, "plot")

    def setup_plot(self):
        """
        Prepare the frame `run_plot()` hands to `PlotGrid`.

        In order: concatenate the delta frames, drop null-valued rows with a
        warning, check the baseline coverage of the full frame (hard error),
        skip when there is no data, cap the grid size, compute the overhead
        statistics, then drop the relative baseline rows. `PlotGrid` applies
        `data_filter` later, at render time.
        """
        df = pl.concat(
            (task.df.get() for task in self.vmstat_delta_data), how="vertical"
        )
        df = self._drop_null_values(df)
        self._check_baseline_coverage(df)
        if df.is_empty():
            self.logger.info("No vmstat data to plot for slice %s", self.slice_info)
            self.stats = None
            return

        self._check_grid_size(df)
        self.stats = self.compute_overhead(
            df,
            "value",
            extra_groupby=list(IngestVMStat.VMSTAT_KEY_COLUMNS),
            how="median",
            overhead_scale=100,
        )

        if self.config.drop_relative_baseline:
            self.stats = self.stats.filter(
                (pl.col("_metric_type") == "absolute") | ~pl.col("_is_baseline")
            )

    def run_plot(self):
        if self.stats is None:
            self.logger.info(
                "Skipping vmstat plot for slice %s: no data", self.slice_info
            )
            return

        self.logger.info("Plot vmstat summary for slice %s", self.slice_info)
        with PlotGrid(self.plot, self.stats, self.config) as grid:
            grid.map(
                grid_barplot,
                x=self.config.tile_xaxis,
                y="value",
                err=["value_low", "value_high"],
                config=self.config,
            )
            grid.add_legend()

    def _drop_null_values(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Drop the one-side entries that the delta task retains with a null value.

        Such entries have no meaningful pre-iteration baseline: they exist in only
        one of the two snapshots.
        """
        dropped = df.filter(pl.col("value").is_null())
        if not dropped.is_empty():
            names = dropped["vmstat_name"].unique(maintain_order=True).to_list()
            self.logger.warning(
                "Dropping %d vmstat entries with a null delta"
                " (%d names shown of %d): %s",
                dropped.height,
                min(len(names), _LOG_NAME_LIMIT),
                len(names),
                names[:_LOG_NAME_LIMIT],
            )
        return df.filter(pl.col("value").is_not_null())

    def _check_baseline_coverage(self, df: pl.DataFrame):
        """
        Verify that every non-baseline entry exists in the baseline.

        `compute_overhead` aligns the comparison groups with the baseline on the
        entry key, so a key that only exists outside the baseline would be
        silently dropped. A mismatch is a hard error: it is resolved at the
        analysis-configuration level (e.g. the slice or baseline selection), not
        by filtering in the plot.
        """
        selector = self.baseline_selector()
        is_baseline = pl.all_horizontal(
            *[pl.col(key) == value for key, value in selector.items()]
        )
        key = ["iteration", *IngestVMStat.VMSTAT_KEY_COLUMNS]
        baseline_keys = df.filter(is_baseline).select(key)
        missing = (
            df.filter(~is_baseline)
            .select(key)
            .unique()
            .join(baseline_keys.unique(), on=key, how="anti")
        )
        if missing.is_empty():
            return

        offenders = (
            missing.group_by(IngestVMStat.VMSTAT_KEY_COLUMNS)
            .agg(pl.col("iteration").sort().alias("iterations"))
            .sort(IngestVMStat.VMSTAT_KEY_COLUMNS)
        )
        self.logger.error(
            "Baseline coverage violation for slice %s: %d keys are missing from the "
            "baseline: %s. Adjust the analysis configuration (e.g. the slice or "
            "baseline selection) so that every entry has a baseline.",
            self.slice_info,
            offenders.height,
            offenders.to_dicts()[:_LOG_NAME_LIMIT],
        )
        raise RuntimeError("Baseline coverage violation")

    def _check_grid_size(self, df: pl.DataFrame):
        """
        Fail early when the resolved grid is too large to render.

        The row tiling drives the figure size, so a configured `tile_row` is
        measured by its distinct values. Without one — or when `tile_row` names
        a column that only exists inside `PlotGrid` (a `derived_columns` entry)
        — the tiling is not resolvable here and the bootstrap cost is bounded
        instead: the number of distinct vmstat entries.
        """
        tile_row = self.config.tile_row
        column = tile_row[1:-1] if tile_row else None
        if column is not None and column in df.columns:
            columns = [column]
            description = f"'{column}' tile rows"
        else:
            columns = IngestVMStat.VMSTAT_KEY_COLUMNS
            description = "vmstat entries"
        n_rows = df.select(columns).n_unique()
        if n_rows > self.config.max_tile_rows:
            self.logger.error(
                "Resolved grid has %d %s, exceeding max_tile_rows=%d. "
                "Narrow the analysis slice, or raise max_tile_rows.",
                n_rows,
                description,
                self.config.max_tile_rows,
            )
            raise RuntimeError("Too many plot tiles")
