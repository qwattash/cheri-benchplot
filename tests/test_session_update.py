"""
Tests for the shared generated-output cleanup introduced for `session update`:
`Session.clean_generated()` and the standalone `session clean --generated` CLI
mode.
"""

import uuid

import pytest

from pycheribenchplot.benchplot_cli import SessionSubCommand
from pycheribenchplot.core.session import SESSION_RUN_FILE, Session
from .util.cli import make_subcommand, parse_args
from .util.deploy import make_deploy_session
from .util.session import benchplot_user_config  # noqa: F401 (fixture)


@pytest.fixture
def session_cmd():
    return make_subcommand(SessionSubCommand())


#: Generated top-level scripts removed by the shared cleanup.
GENERATED_TOP_LEVEL_SCRIPTS = (
    "run-target-local.sh",
    "auto-run.sh",
    "rc-autorun.sh",
    "rc.local",
)


def _make_session(user_config, tmp_path, name) -> Session:
    return make_deploy_session(user_config, tmp_path, name, deploy=None)


# ==============================================================================
# Standalone generated cleanup exact semantics
# ==============================================================================


def test_clean_generated_mode_exact_semantics(tmp_path, benchplot_user_config):
    """
    ``clean_generated()`` removes exactly the generated scripts and
    dist/staging artefacts: top-level scripts, every one-level benchmark
    runner script (including an orphan directory) and ``deploy/dist`` /
    ``deploy/extra-files``.
    """
    session = _make_session(benchplot_user_config, tmp_path, "s-clean-generated")
    run_root = session.get_data_root_path()
    deploy_root = session.get_deploy_root_path()

    # Generate fake top-level scripts
    generated_top = [run_root / name for name in GENERATED_TOP_LEVEL_SCRIPTS]
    for path in generated_top:
        path.write_text("#!/bin/sh\n")

    # Matched benchmark run directory: generated runner script plus raw data
    matched_dir = run_root / f"{session.name}-{uuid.uuid4()}"
    matched_dir.mkdir()
    (matched_dir / session.workload_run_script).write_text("#!/bin/sh\n")
    matched_data = matched_dir / "iteration-0" / "results.txt"
    matched_data.parent.mkdir()
    matched_data.write_text("raw matched\n")

    # Orphan benchmark directory not represented by the current descriptors
    orphan_dir = run_root / f"orphan-{uuid.uuid4()}"
    orphan_dir.mkdir()
    (orphan_dir / session.workload_run_script).write_text("#!/bin/sh\n")
    orphan_data = orphan_dir / "iteration-0" / "results.txt"
    orphan_data.parent.mkdir()
    orphan_data.write_text("raw orphan\n")

    # Deployment generated artefacts and reusable state
    (deploy_root / "dist" / "img.tar.zst").parent.mkdir(parents=True)
    (deploy_root / "dist" / "img.tar.zst").write_text("image")
    (deploy_root / "extra-files" / "service.conf").parent.mkdir(parents=True)
    (deploy_root / "extra-files" / "service.conf").write_text("conf")
    retained_deploy = [
        deploy_root / "src" / "pkg" / "file.c",
        deploy_root / "downloads" / "pkg.tar.gz",
        deploy_root / "build" / "obj",
        deploy_root / "cherisdk" / "sdk",
        deploy_root / "cheribuild.json",
    ]
    for path in retained_deploy:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("state")

    # Retained session outputs
    plot = session.get_plot_root_path() / "plot.svg"
    plot.write_text("plot")
    asset = session.get_asset_root_path() / "kernel"
    asset.write_text("asset")
    metadata = session.get_metadata_root_path() / "meta.json"
    metadata.write_text("meta")

    manifest_path = session.session_root_path / SESSION_RUN_FILE
    manifest_before = manifest_path.read_bytes()

    session.clean_generated()

    for path in generated_top:
        assert not path.exists()
    assert not (matched_dir / session.workload_run_script).exists()
    assert not (orphan_dir / session.workload_run_script).exists()
    assert matched_data.read_text() == "raw matched\n"
    assert orphan_data.read_text() == "raw orphan\n"
    assert not (deploy_root / "dist").exists()
    assert not (deploy_root / "extra-files").exists()
    for path in retained_deploy:
        assert path.exists(), path
    for path in (plot, asset, metadata):
        assert path.exists(), path
    assert manifest_path.read_bytes() == manifest_before

    # Missing paths are tolerated: a second call converges and stays idempotent.
    session.clean_generated()
    assert manifest_path.read_bytes() == manifest_before


def test_clean_generated_ignores_missing_paths(tmp_path, benchplot_user_config):
    """
    Cleaning a session that has no generated artefacts is a no-op that neither
    creates directories nor rewrites the manifest.
    """
    session = _make_session(benchplot_user_config, tmp_path, "s-clean-empty")
    manifest_path = session.session_root_path / SESSION_RUN_FILE
    manifest_before = manifest_path.read_bytes()

    session.clean_generated()

    assert manifest_path.read_bytes() == manifest_before
    assert not (session.get_deploy_root_path() / "dist").exists()
    assert not (session.get_deploy_root_path() / "extra-files").exists()


def test_clean_generated_does_not_over_delete_similar_files(
    tmp_path, benchplot_user_config
):
    """
    Only the specified generated paths are removed: unrelated top-level scripts
    and runner scripts nested deeper than ``run/*/runner-script.sh`` survive.
    """
    session = _make_session(benchplot_user_config, tmp_path, "s-clean-precise")
    run_root = session.get_data_root_path()

    unrelated_top = run_root / "notes.sh"
    unrelated_top.write_text("keep\n")
    non_script = run_root / "run-target-local.txt"
    non_script.write_text("keep\n")
    nested_runner = run_root / "bench" / "sub" / session.workload_run_script
    nested_runner.parent.mkdir(parents=True)
    nested_runner.write_text("#!/bin/sh\n")
    # A one-level directory that is a file, not a benchmark run directory,
    # holds no runner script so nothing below it is targeted.
    shallow_dir = run_root / "configs"
    shallow_dir.mkdir()
    shallow_file = shallow_dir / "settings.json"
    shallow_file.write_text("{}\n")

    session.clean_generated()

    assert unrelated_top.exists()
    assert non_script.exists()
    assert nested_runner.exists()
    assert shallow_file.exists()


# ==============================================================================
# CLI mode exclusivity and handler wiring
# ==============================================================================


def test_clean_generated_rejects_deploy_flag(session_cmd):
    """
    ``session clean --generated --deploy`` mixes partial generated cleaning with
    a full deployment wipe and is rejected by the argument parser.
    """
    with pytest.raises(SystemExit):
        parse_args(session_cmd, ["clean", "--generated", "--deploy", "target-session"])


def test_clean_generated_handler_calls_clean_generated(
    session_cmd, mocker, benchplot_user_config
):
    """
    ``session clean --generated`` invokes only ``clean_generated()`` and never
    ``clean_all()``.
    """
    session = mocker.Mock()
    mocker.patch.object(SessionSubCommand, "_get_session", return_value=session)

    args = parse_args(session_cmd, ["clean", "--generated", "target-session"])
    session_cmd.handle(benchplot_user_config, args)

    session.clean_generated.assert_called_once_with()
    session.clean_all.assert_not_called()


def test_clean_plain_handler_calls_clean_all(
    session_cmd, mocker, benchplot_user_config
):
    """
    Plain ``session clean`` keeps the existing full-clean behavior and does not
    call ``clean_generated()``.
    """
    session = mocker.Mock()
    mocker.patch.object(SessionSubCommand, "_get_session", return_value=session)

    args = parse_args(session_cmd, ["clean", "target-session"])
    session_cmd.handle(benchplot_user_config, args)

    session.clean_all.assert_called_once_with(clean_deploy=False)
    session.clean_generated.assert_not_called()
