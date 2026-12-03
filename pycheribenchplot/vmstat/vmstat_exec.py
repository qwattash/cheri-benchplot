from dataclasses import dataclass

from marshmallow import ValidationError, validates_schema

from ..core.artefact import RemoteBenchmarkIterationTarget
from ..core.config import Config, ConfigTemplateSpec, config_field, config_logger
from ..core.task import ExecutionTask, output
from .ingest import IngestVMStat


@dataclass
class VMStatConfig(Config):
    """
    Configure the vmstat sampling performed around every benchmark iteration.
    """

    uma_stats: bool = config_field(
        True,
        desc="Capture UMA zone statistics (vmstat -z). The default samples UMA "
        "zones; sampling only kmalloc types requires setting this to False.",
    )
    kmalloc_stats: bool = config_field(
        False, desc="Capture kernel malloc statistics (vmstat -m)."
    )

    @validates_schema
    def validate_sampling_flags(self, data, **kwargs):
        """
        Require at least one sampling report.

        A configuration that disables every report would only capture the
        default vmstat output, which the analysis does not understand.
        """
        flags = [data.get(name) for name in ("uma_stats", "kmalloc_stats")]
        if any(isinstance(flag, ConfigTemplateSpec) for flag in flags):
            return
        if not any(flags):
            config_logger.error(
                "vmstat configuration disables every sampling flag: %s", data
            )
            raise ValidationError("At least one vmstat sampling flag must be enabled")


class VMStatExec(ExecutionTask):
    """
    Sample vmstat before and after every benchmark iteration.

    The snapshots are only emitted by workload templates that render the base
    iteration and hook blocks.
    """

    task_namespace = "vmstat"
    task_name = "exec"
    public = True
    task_config_class = VMStatConfig

    @output
    def vmstat_before(self):
        return RemoteBenchmarkIterationTarget(
            self, "before", loader=IngestVMStat, ext="json"
        )

    @output
    def vmstat_after(self):
        return RemoteBenchmarkIterationTarget(
            self, "after", loader=IngestVMStat, ext="json"
        )

    def run(self):
        super().run()
        self.script.setup_iteration("vmstat", template="vmstat.hook.jinja")
        self.script.teardown_iteration("vmstat", template="vmstat.hook.jinja")
        self.script.extend_context(
            {
                "vmstat_config": self.config,
                "vmstat_gen_out_before": self.vmstat_before.shell_path_builder(),
                "vmstat_gen_out_after": self.vmstat_after.shell_path_builder(),
            }
        )
