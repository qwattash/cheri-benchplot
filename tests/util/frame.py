"""
Helpers to build mock frames from the loader phases.

Task tests bypass the file-loading phase and inject frames directly into
loaders. The frames they inject must be indistinguishable from real loader
output: a loader pipeline parses raw files, injects the standard index columns
(``dataset_id``, ``iteration``, and the benchmark parameterization keys)
through ``DatasetTask._prepare_standard_columns``, and hands the result to the
consuming task. :class:`LoaderFrameFactory` is the single place that builds
those mock output frames.

Sync with the production machinery is enforced by ``tests/test_frame_util.py``,
which round-trips the factory output through ``_prepare_standard_columns``
itself.
"""

import collections.abc
import typing

import polars as pl


class LoaderFrameFactory:
    """
    Factory for frames as a benchmark's loaders would have loaded them.

    One factory is bound to one (benchmark, value schema) pair, mirroring one
    loader task instance: the benchmark supplies the standard index columns,
    the schema the value columns. The schema is the loader task's own
    definition of its output (e.g. ``IngestVMStat.VMSTAT_SCHEMA``).

    To emulate a schema variant, derive a new factory with a merged schema
    rather than mutating the calls::

        extended = LoaderFrameFactory(benchmark, {**SCHEMA, "_item": pl.String})
    """

    def __init__(self, benchmark, value_schema: dict[str, pl.DataType]):
        self._benchmark = benchmark
        self._value_schema = dict(value_schema)

    def as_loaded(
        self,
        iteration: int | collections.abc.Sequence[int],
        rows: typing.Iterable[tuple],
    ) -> pl.DataFrame:
        """
        Build a long-form frame as the loader would have produced it.

        :param iteration: Iteration index for every row; pass a sequence to
            give each row its own iteration (same length as ``rows``).
        :param rows: Iterable of value tuples, in the schema's column order.
        """
        rows = list(rows)
        n_rows = len(rows)

        if isinstance(iteration, int) or iteration is None:
            index_data, index_schema = self._index_columns(iteration, n_rows)
        else:
            if len(iteration) != n_rows:
                raise ValueError(f"Got {len(iteration)} iterations for {n_rows} rows")
            index_data, index_schema = self._index_columns(None, n_rows)
            index_data["iteration"] = list(iteration)
            index_schema["iteration"] = pl.Int64

        if rows:
            columns = [list(t) for t in zip(*rows)]
            if len(columns) != len(self._value_schema):
                raise ValueError(
                    f"Rows have {len(columns)} values, "
                    f"expected {len(self._value_schema)}"
                )
        else:
            columns = [[] for _ in self._value_schema]
        data = dict(zip(self._value_schema, columns))

        overlap = set(self._value_schema) & set(index_data)
        if overlap:
            raise ValueError(
                f"Value schema overlaps the loader index columns: {sorted(overlap)}"
            )
        data = {**index_data, **data}
        schema_overrides = {**index_schema, **self._value_schema}
        return pl.DataFrame(data, schema_overrides=schema_overrides)

    def as_loaded_from(self, rows: typing.Iterable[tuple[int, ...]]) -> pl.DataFrame:
        """
        Build a long-form frame from ``(iteration, *values)`` tuples.

        Convenience over :meth:`as_loaded` for per-iteration row streams: each
        tuple's first element is the iteration index, the remaining elements
        are the value columns in the schema's column order.
        """
        rows = list(rows)
        return self.as_loaded([row[0] for row in rows], [row[1:] for row in rows])

    def _index_columns(
        self, iteration: int | None, n_rows: int
    ) -> tuple[dict[str, list], dict[str, pl.DataType]]:
        """
        Data and schema overrides for the standard loader index columns.

        Mirrors the columns injected by
        :meth:`DataFrameLoadTaskMixin._prepare_standard_columns`: the benchmark
        identifier, the iteration index and the benchmark parameterization
        keys. Parameterization dtypes are inferred from the values, matching
        the ``pl.lit`` inference of the production machinery.

        :param iteration: Iteration index for the rows, or ``None`` to skip
            the column (the caller supplies it per-row).
        """
        data: dict[str, list] = {"dataset_id": [self._benchmark.uuid] * n_rows}
        schema: dict[str, pl.DataType] = {"dataset_id": pl.String}
        if iteration is not None:
            data["iteration"] = [iteration] * n_rows
            schema["iteration"] = pl.Int64
        for name, value in self._benchmark.config.parameters.items():
            data[name] = [value] * n_rows
            # Match the pl.lit() dtype inference of the production machinery.
            schema[name] = pl.Series([value]).dtype
        return data, schema


def one_row(df: pl.DataFrame, **filters: typing.Any) -> dict:
    """
    Look up a single row of a dataframe by column equality filters.

    Asserts that exactly one row matches; returns it as a named-row mapping.
    """
    rows = df
    for column, value in filters.items():
        rows = rows.filter(pl.col(column) == value)
    assert rows.height == 1, f"expected one row for {filters}, got {rows.height}"
    return rows.row(0, named=True)
