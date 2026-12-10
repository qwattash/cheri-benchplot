#
# Utility for standard session and benchmark fixtures
#
import copy
import typing
import uuid
from pathlib import Path

import pytest

from pycheribenchplot.core.analysis import ParamSliceInfo, SliceAnalysisTask
from pycheribenchplot.core.artefact import Target
from pycheribenchplot.core.config import (
    AnalysisConfig,
    BenchplotUserConfig,
    Config,
    SessionRunConfig,
)
from pycheribenchplot.core.benchmark import Benchmark
from pycheribenchplot.core.session import Session
from pycheribenchplot.core.shellgen import ScriptContext
from pycheribenchplot.core.task import DatasetTask, ExecutionTask, SessionTask, Task


class TaskFactory:
    """
    Helper that provides an interface to setup test task configurations.
    """

    def __init__(self, session_root: Path, session_id: uuid.UUID = None):
        if not session_id:
            session_id = uuid.uuid4()
        dataset_id = uuid.uuid3(session_id, "dataset")

        self._session_root = session_root
        self._unrolled_config = {
            "uuid": str(session_id),
            "name": "test-session",
            "configurations": [
                {
                    "name": "test-configuration",
                    "iterations": 1,
                    "parameters": {
                        "target": "default",
                    },
                    "generators": [],
                    "uuid": str(dataset_id),
                }
            ],
        }
        self._session = None

    def get_session(self) -> Session:
        assert self._session is not None
        return self._session

    def add_configuration(
        self, name: str, parameters: dict, iterations: int = 3
    ) -> "TaskFactory":
        """
        Add an additional benchmark configuration to the session.

        The new configuration inherits the generators registered so far.
        Must be called before build().
        """
        assert self._session is None, "Can not add configurations after build()"
        session_id = uuid.UUID(self._unrolled_config["uuid"])
        dataset_id = uuid.uuid3(session_id, name)
        self._unrolled_config["configurations"].append(
            {
                "name": name,
                "iterations": iterations,
                "parameters": parameters,
                "generators": copy.deepcopy(
                    self._unrolled_config["configurations"][0]["generators"]
                ),
                "uuid": str(dataset_id),
            }
        )
        return self

    def add_gen_task(self, task_type: typing.Type[Task], task_config: Config = None):
        """
        Register a generator task for every configuration of the session.

        Must be called before build().
        """
        handler = task_type.task_namespace + "." + task_type.task_name
        serialized_task_config = {}
        if task_config:
            # re-serialize task configuration to ensure that the session agrees
            serialized_task_config = task_config.schema().dump(task_config)

        entry = {"handler": handler, "task_options": serialized_task_config}
        for config in self._unrolled_config["configurations"]:
            config["generators"].append(copy.deepcopy(entry))

    def quick_with_session(
        self, task_type: typing.Type[Task], task_config: Config = None
    ) -> Session:
        self.add_gen_task(task_type, task_config)
        self.build()
        return self.build_task(task_type, task_config)

    def build(self) -> Session:
        assert self._session is None, "Session already built"
        sconfig = SessionRunConfig.schema().load(self._unrolled_config)
        user_config = BenchplotUserConfig()
        session = Session(user_config, sconfig, session_path=self._session_root)
        self._session = session
        return session

    def build_benchmark(self) -> Benchmark:
        """
        Build the session and return the first benchmark context.

        Tests typically exercise a single benchmark; this is the same context
        that :meth:`build_task` uses for dataset tasks.
        """
        self.build()
        return self._session.all_benchmarks()[0]

    def build_task(
        self,
        task_type: typing.Type[Task],
        config: Config = None,
        analysis_config: AnalysisConfig = None,
    ) -> Task:
        """
        Helper to build a generic task for this session.
        If this is a generator task, it should have been added to the session configuration
        before creating the session, for consistency.
        """
        if task_type.task_config_class:
            assert isinstance(config, task_type.task_config_class), (
                "Unexpected configuration in test"
            )
        assert self._session is not None, "Can not build a task without a session"
        if analysis_config is None:
            analysis_config = AnalysisConfig()

        if issubclass(task_type, SliceAnalysisTask):
            return task_type(
                self._session,
                ParamSliceInfo(
                    fixed_params={},
                    descriptor_slice=self._session.parameterization_matrix,
                    free_axes=["target"],
                    rank=1,
                ),
                analysis_config,
                task_config=config,
            )
        elif issubclass(task_type, SessionTask):
            # No such thing as a session execution task
            assert not issubclass(task_type, ExecutionTask), (
                "Session-wide exec tasks are not supported"
            )
            return task_type(self._session, analysis_config, task_config=config)
        elif issubclass(task_type, DatasetTask):
            context = self._session.all_benchmarks()[0]
            if issubclass(task_type, ExecutionTask):
                return task_type(
                    context, script=ScriptContext(context), task_config=config
                )
            else:
                return task_type(context, analysis_config, task_config=config)
        else:
            # Plain task
            return task_type(task_config=config)


@pytest.fixture
def task_factory(tmp_path) -> TaskFactory:
    f = TaskFactory(tmp_path)
    return f


@pytest.fixture
def benchplot_user_config(tmp_path: Path) -> BenchplotUserConfig:
    """
    Provide an isolated BenchplotUserConfig rooted under ``tmp_path``.

    Creates ``sessions``, ``sdk``, ``build``, and ``src`` subdirectories so
    schema directory-existence validation passes without touching host paths.
    ``deploy_shared_repo_path`` lives under ``tmp_path`` so worktree tests never
    touch the host ``~/.cache``.
    """
    sessions = tmp_path / "sessions"
    sdk = tmp_path / "sdk"
    build = tmp_path / "build"
    src = tmp_path / "src"
    for d in (sessions, sdk, build, src):
        d.mkdir(parents=True, exist_ok=True)
    return BenchplotUserConfig.schema().load(
        {
            "session_path": str(sessions),
            "sdk_path": str(sdk),
            "build_path": str(build),
            "src_path": str(src),
            "deploy_shared_repo_path": str(tmp_path / "shared-repos"),
        }
    )


def helper_run_task(task: Task):
    """
    Run a task and all its dependencies recursively
    """
    for dep in task.dependencies():
        helper_run_task(dep)
    task.run()


def helper_hook_output_location(task: Task, **kwargs):
    """
    Helper to hook a task @output decorated accessor and replace the
    target file with a test-controlled value.
    """
    for attr_name, mock_value in kwargs.items():
        output = getattr(task, attr_name)
        assert isinstance(output, Target)
        output.iter_paths = lambda: [Path(mock_value)]


def create_mock_session_scripts(session: Session, targets: list[str]):
    """
    Mock the result of a session generate() without actually running it.
    """
    session_data_dir = session.get_data_root_path()
    (session_data_dir / "rc.local").touch(mode=0o755)
    (session_data_dir / "auto-run.sh").touch(mode=0o755)
    (session_data_dir / "rc-autorun.sh").touch(mode=0o755)
    for tgt in targets:
        (session_data_dir / f"run-target-{tgt}.sh").touch(mode=0o755)

    for bench in session.all_benchmarks():
        run_script = bench.get_run_script_path()
        run_script.parent.mkdir(exist_ok=True, parents=True)
        run_script.touch(mode=0o755)
