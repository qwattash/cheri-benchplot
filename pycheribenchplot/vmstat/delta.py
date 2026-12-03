import polars as pl

from ..core.artefact import ValueTarget
from ..core.task import DatasetTask, dependency, output
from .ingest import IngestVMStat
from .vmstat_exec import VMStatExec


class VMStatDeltaTask(DatasetTask):
    """
    Compute the per-iteration vmstat change for one benchmark.

    The before/after frames are the long-form output of the vmstat loader.
    Rows are matched on the snapshot index columns and the (section, entry, metric)
    key.
    Subtractable metrics are differenced (after - before).
    Metrics that are constant within a run (see :meth:`constant_metrics`) are
    reported unmodified.
    Entries present on one side only are kept with a null value.

    The output carries a single `value` column (see `data_columns`).
    """

    task_namespace = "vmstat"
    task_name = "delta"
    exec_task_class = VMStatExec

    @dependency
    def loaders(self):
        """
        The before/after loader prerequisites.

        The loaders are resolved through the benchmark generator interface: the
        exec task is a Borg object, so `get_loader()` returns the loader
        instances the scheduler runs for the snapshot targets. Declaring them as
        a dependency makes the scheduler discover and run the loaders first.
        """
        exec_task = self.benchmark.find_exec_task(self.exec_task_class)
        yield exec_task.vmstat_before.get_loader()
        yield exec_task.vmstat_after.get_loader()

    @output
    def df(self):
        return ValueTarget(self, output_id="vmstat-delta")

    @property
    def data_columns(self) -> list[str]:
        # Analysis introspection resolves the available columns from a task's
        # direct dependencies, and the plot task depends on this task rather
        # than on the loaders.
        return ["value"]

    @classmethod
    def constant_metrics(cls) -> set[str]:
        """
        The metrics that are constant within a benchmark run.

        Such metrics are not differenced: the task reports their raw value. The
        set is shared with the loader's duplicate aggregation, which keeps the
        first instance value for the same metrics.
        """
        return IngestVMStat.VMSTAT_FIRST_FIELDS

    @property
    def _join_key(self) -> list[str]:
        """
        The columns identifying one (iteration, section, entry, metric) row.

        The analysis-task key accessors do not exist on `DatasetTask`, so the
        key is built from the benchmark parameterization explicitly.
        """
        return [
            "dataset_id",
            *self.benchmark.parameters.keys(),
            "iteration",
            "vmstat_section",
            "vmstat_name",
            "vmstat_metric",
        ]

    def run(self):
        before_loader, after_loader = self.loaders
        self.df.assign(
            self._compute_delta(before_loader.df.get(), after_loader.df.get())
        )

    def _compute_delta(self, before: pl.DataFrame, after: pl.DataFrame) -> pl.DataFrame:
        """
        Join the before/after frames and reduce them to a single value column.

        The join is a full outer join so one-side entries survive with a null
        value. `validate="1:1"` enforces the row-key uniqueness that the ingest
        duplicate aggregation guarantees. Subtractable metrics hold the
        difference; constant metrics hold the raw snapshot value (from the after
        side, or the before side for a row that only exists before).
        """
        df = after.join(
            before,
            on=self._join_key,
            how="full",
            suffix="_before",
            coalesce=True,
            validate="1:1",
        )
        constant = pl.col("vmstat_metric").is_in(self.constant_metrics())
        difference = pl.col("value") - pl.col("value_before")
        # A constant metric has the same value on both sides; keep whichever
        # side exists for one-side entries.
        raw_value = pl.col("value").fill_null(pl.col("value_before"))
        return df.with_columns(
            pl.when(constant).then(raw_value).otherwise(difference).alias("value")
        ).drop("value_before")
