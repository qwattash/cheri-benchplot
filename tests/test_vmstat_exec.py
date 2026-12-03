#
# Script-generation tests for the vmstat execution task (vmstat.exec).
#
# These tests inspect the runner script that the execution task configures; they
# never execute the benchmark, the vmstat tool or the ingest task.
#
import io

import pytest
from marshmallow import ValidationError

from pycheribenchplot.core.benchmark import ExecTaskConfig
from pycheribenchplot.generic.task import GenericExecTask, GenericTaskConfig
from pycheribenchplot.redis.exec import RedisExecTask
from pycheribenchplot.vmstat.ingest import IngestVMStat
from pycheribenchplot.vmstat.vmstat_exec import VMStatConfig, VMStatExec
from .util.session import task_factory  # noqa: F401 (fixture, used by name)


def render_runner_script(benchmark) -> tuple[str, dict]:
    """
    Render the runner script produced by the generators configured for a
    benchmark.

    Only the generator tasks are run, never the benchmark or its workload: the
    generators share the root benchmark exec task's script context, exactly as
    in the scheduled generation pipeline.
    """
    root = benchmark.build_exec_task(ExecTaskConfig())
    for generator in root.dependencies():
        generator.run()
    script = io.StringIO()
    root.script.render(script)
    return script.getvalue(), root.script.context


def snapshot_lines(script: str, prefix: str) -> list[str]:
    """
    Return the vmstat snapshot lines redirecting to the given before/after
    output of the vmstat exec task.
    """
    return [
        line.strip()
        for line in script.splitlines()
        if f"/{prefix}-vmstat-exec-" in line
    ]


@pytest.mark.parametrize(
    "flags",
    [
        pytest.param({"uma_stats": True, "kmalloc_stats": False}, id="uma-only"),
        pytest.param({"uma_stats": False, "kmalloc_stats": True}, id="kmalloc-only"),
        pytest.param({"uma_stats": True, "kmalloc_stats": True}, id="both"),
    ],
)
def test_snapshot_hooks_are_rendered_per_iteration(task_factory, flags):
    """
    A session with a vmstat.exec generator samples vmstat before and after the
    workload in every iteration, with the flags selecting the sampled reports.
    """
    task_factory.add_gen_task(GenericExecTask, GenericTaskConfig(command="true"))
    task_factory.add_gen_task(VMStatExec, VMStatConfig(**flags))
    benchmark = task_factory.build().all_benchmarks()[0]

    script, _ = render_runner_script(benchmark)

    expected_flags = []
    if flags["uma_stats"]:
        expected_flags.append("-z")
    if flags["kmalloc_stats"]:
        expected_flags.append("-m")
    expected_flags = " ".join(expected_flags)
    before = snapshot_lines(script, "before")
    after = snapshot_lines(script, "after")
    assert before == [
        f"vmstat --libxo=json {expected_flags} > "
        f"${{ITERATION}}/before-vmstat-exec-{benchmark.uuid}.json"
    ]
    assert after == [
        f"vmstat --libxo=json {expected_flags} > "
        f"${{ITERATION}}/after-vmstat-exec-{benchmark.uuid}.json"
    ]

    # The snapshot brackets the workload command within the iteration.
    assert script.index("/before-vmstat-exec-") < script.index(
        "Run command true iteration"
    )
    assert script.index("Run command true iteration") < script.index(
        "/after-vmstat-exec-"
    )


def test_no_generator_emits_no_vmstat(task_factory):
    """
    Without a vmstat.exec generator the runner script has no vmstat reference,
    and rendering requires no vmstat context keys.
    """
    task_factory.add_gen_task(GenericExecTask, GenericTaskConfig(command="true"))
    benchmark = task_factory.build().all_benchmarks()[0]

    script, context = render_runner_script(benchmark)

    assert "vmstat" not in script
    assert not any(key.startswith("vmstat") for key in context)


def test_disabling_every_report_fails_validation():
    """
    A configuration that disables every sampling report is rejected.
    """
    with pytest.raises(ValidationError) as exc:
        VMStatConfig.schema().load({"uma_stats": False, "kmalloc_stats": False})
    assert "sampling flag" in str(exc.value)


def test_default_config_is_valid():
    """
    The default configuration is valid: UMA zone sampling is enabled by default.
    """
    config = VMStatConfig.schema().load({})
    assert config.uma_stats is True
    assert config.kmalloc_stats is False


def test_template_bound_flag_skips_validation():
    """
    A late-bound template flag is not resolved at load time, so the
    at-least-one-flag check is deferred to configuration binding.
    """
    config = VMStatConfig.schema().load(
        {"uma_stats": "{uma_template}", "kmalloc_stats": False}
    )
    assert config.kmalloc_stats is False


def test_overriding_template_drops_the_hooks(task_factory):
    """
    A workload template that overrides the iteration setup and teardown blocks
    without calling the parent implementation does not emit the snapshot hooks.
    """
    task_factory.add_gen_task(RedisExecTask)
    task_factory.add_gen_task(VMStatExec, VMStatConfig())
    benchmark = task_factory.build().all_benchmarks()[0]

    script, _ = render_runner_script(benchmark)

    assert "vmstat" not in script
    assert "redis-benchmark" in script


def test_output_paths_resolve_per_iteration(task_factory):
    """
    The before/after targets resolve to the expected per-iteration paths, with
    the output id first in the file name and the task identity rewritten.
    """
    task_factory.add_gen_task(VMStatExec, VMStatConfig())
    benchmark = task_factory.build().all_benchmarks()[0]
    exec_task = benchmark.find_exec_task(VMStatExec)

    assert exec_task.vmstat_before.get_base_path() == (
        f"before-vmstat-exec-{benchmark.uuid}"
    )
    assert exec_task.vmstat_after.get_base_path() == (
        f"after-vmstat-exec-{benchmark.uuid}"
    )
    assert [path.name for path in exec_task.vmstat_before.paths()] == [
        f"before-vmstat-exec-{benchmark.uuid}.json"
    ]
    assert [path.name for path in exec_task.vmstat_after.paths()] == [
        f"after-vmstat-exec-{benchmark.uuid}.json"
    ]

    assert isinstance(exec_task.vmstat_before.get_loader(), IngestVMStat)
    assert isinstance(exec_task.vmstat_after.get_loader(), IngestVMStat)
