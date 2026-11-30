import pytest

from pycheribenchplot.core.util import setup_logging


def pytest_addoption(parser):
    parser.addoption(
        "--run-tools",
        action="store_true",
        default=False,
        help="run external tool integration tests (slow)",
    )
    parser.addoption(
        "--run-workloads",
        action="store_true",
        default=False,
        help="run workload integration tests (slow)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "tool_integration: mark tool integration test")
    config.addinivalue_line(
        "markers", "workload_integration: mark workload integration test"
    )
    if config.getoption("-v"):
        setup_logging(verbose=True, debug_config=True)


def pytest_collection_modifyitems(config, items):
    skip_tools = pytest.mark.skip(reason="need --run-tools option to run")
    skip_workloads = pytest.mark.skip(reason="need --run-workloads option to run")
    for item in items:
        if not config.getoption("--run-tools") and "tool_integration" in item.keywords:
            item.add_marker(skip_tools)
        if (
            not config.getoption("--run-workloads")
            and "workload_integration" in item.keywords
        ):
            item.add_marker(skip_workloads)
