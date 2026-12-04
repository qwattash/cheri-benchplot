"""
Standard helpers to test plot tasks in isolation.

The goal is to remove the per-module boilerplate of mocking the rendering
machinery: plot tasks produce a dataframe and hand it over to
:class:`pycheribenchplot.core.plot_grid.PlotGrid`. The helpers below capture
that handover, so tests can assert on the prepared data instead of rendered
artefacts.

Typical usage::

    def test_frame_shape(make_plot_task, plot_capture):
        df = plot_capture.run(make_plot_task()).data
        assert "_metric_type" in df.columns

Plot tasks must import ``PlotGrid`` into their own module namespace for the
capture to intercept it (this is the convention across the codebase).
"""

import importlib
import typing
from unittest.mock import MagicMock

import polars as pl
import pytest


class CapturedGrid:
    """
    Stand-in for :class:`PlotGrid` that records the render arguments.

    The task under test only ever interacts with the grid through the context
    manager protocol, ``map()`` and ``add_legend()``, so the stand-in records
    these and otherwise does nothing.
    """

    def __init__(self, *args: typing.Any, **kwargs: typing.Any):
        #: Plot target the grid was constructed for
        self.target = args[0]
        #: Dataframe handed over by the task
        self.data = args[1]
        #: Plot configuration
        self.config = args[2]
        #: ``(args, kwargs)`` captured from the last ``map()`` call
        self.mapped: tuple | None = None
        #: Whether ``add_legend()`` was called
        self.legend = False

    def __enter__(self) -> "CapturedGrid":
        return self

    def __exit__(self, *exc: typing.Any) -> bool:
        return False

    def map(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        self.mapped = (args, kwargs)

    def add_legend(self, **kwargs: typing.Any) -> None:
        self.legend = True


class PlotGridCapture:
    """
    Run plot tasks with :class:`PlotGrid` mocked out and capture the grids.

    The ``PlotGrid`` (and, when present, ``grid_barplot``) symbols are patched
    in the module that defines the task class, which is where ``run_plot``
    resolves them. This works for any plot task without per-module wiring.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self._monkeypatch = monkeypatch
        self._grids: list[CapturedGrid] = []

    @property
    def grids(self) -> list[CapturedGrid]:
        """
        Grids instantiated by the tasks run through this capture.
        """
        return self._grids

    def install(self, task) -> None:
        """
        Patch the rendering symbols in the task class's module.
        """
        module = importlib.import_module(type(task).__module__)

        def _capture(*args, **kwargs):
            grid = CapturedGrid(*args, **kwargs)
            self._grids.append(grid)
            return grid

        self._monkeypatch.setattr(module, "PlotGrid", _capture)
        if hasattr(module, "grid_barplot"):
            self._monkeypatch.setattr(module, "grid_barplot", MagicMock())

    def run(self, task) -> CapturedGrid:
        """
        Run ``task`` and return the single grid it rendered.

        Asserts that exactly one grid was instantiated; use ``grids`` (with
        ``pytest.raises`` around this call) for error-path tests that must not
        reach the rendering step.
        """
        self.install(task)
        task.run()
        assert len(self._grids) == 1, (
            f"expected one PlotGrid invocation, got {len(self._grids)}"
        )
        return self._grids[0]


@pytest.fixture
def plot_capture(monkeypatch) -> PlotGridCapture:
    return PlotGridCapture(monkeypatch)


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
