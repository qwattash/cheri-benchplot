"""
Test fixtures shared across the whole test suite.

The fixtures are imported into the conftest namespace so that pytest exposes
them to every test module without requiring per-module imports.
"""

from .util.session import benchplot_user_config as benchplot_user_config
from .util.session import task_factory as task_factory
from .util.plot import plot_capture as plot_capture
