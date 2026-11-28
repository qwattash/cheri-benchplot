"""
Tests for `session update`: the shared generated-output cleanup
(`Session.clean_generated()` and the standalone `session clean --generated` CLI
mode), the fetch cleanup planning, the update resolution policy and the
filesystem mutation phase applied by `Session.update()`.
"""

import json
import shutil
import uuid
from pathlib import Path
from unittest.mock import sentinel

import pytest

from pycheribenchplot.benchplot_cli import SessionSubCommand
from pycheribenchplot.core.config import (
    DeployConfig,
    DeployManifest,
    PipelineConfig,
    SessionRunConfig,
)
from pycheribenchplot.core.deploy import DeploymentContext, DeploySourceFetcher
from pycheribenchplot.core.error import ConfigurationError
from pycheribenchplot.core.session import Session
from .util.cli import make_subcommand, parse_args
from .util.deploy import make_deploy_session
from .util.session import benchplot_user_config  # noqa: F401 (fixture)

SHA1 = "a" * 40
ZERO_DIGEST = "sha256:" + "0" * 64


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

    manifest_path = session.session_root_path / session.session_manifest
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
    manifest_path = session.session_root_path / session.session_manifest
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


# ==============================================================================
# `session update` CLI wiring
# ==============================================================================


def test_update_parses_positionals_and_force_flag(session_cmd):
    """
    ``session update <session> <pipeline>`` parses both positionals and leaves
    ``--force`` off by default; ``-f`` enables it.
    """
    args = parse_args(session_cmd, ["update", "target-session", "pipeline.json"])
    assert args.target == Path("target-session")
    assert args.pipeline_config == Path("pipeline.json")
    assert args.force is False

    args = parse_args(session_cmd, ["update", "-f", "target-session", "pipeline.json"])
    assert args.force is True


def test_update_handler_loads_non_mutating_and_calls_update(
    session_cmd, mocker, benchplot_user_config
):
    """
    ``session update`` loads the session without directory side-effects, parses
    the pipeline configuration and applies the update with the parsed force flag.
    """
    session = mocker.Mock()
    get_session = mocker.patch.object(
        SessionSubCommand, "_get_session", return_value=session
    )
    parse_config = mocker.patch.object(
        SessionSubCommand, "_parse_config", return_value=sentinel.pipeline
    )

    args = parse_args(session_cmd, ["update", "target-session", "pipeline.json"])
    session_cmd.handle(benchplot_user_config, args)

    get_session.assert_called_once_with(benchplot_user_config, args, ensure_dirs=False)
    parse_config.assert_called_once_with(Path("pipeline.json"), PipelineConfig)
    session.update.assert_called_once_with(sentinel.pipeline, force=False)


def test_update_handler_forwards_force(session_cmd, mocker, benchplot_user_config):
    """
    ``session update -f`` forwards ``force=True`` to the backend update.
    """
    session = mocker.Mock()
    mocker.patch.object(SessionSubCommand, "_get_session", return_value=session)
    mocker.patch.object(
        SessionSubCommand, "_parse_config", return_value=sentinel.pipeline
    )

    args = parse_args(session_cmd, ["update", "-f", "target-session", "pipeline.json"])
    session_cmd.handle(benchplot_user_config, args)

    session.update.assert_called_once_with(sentinel.pipeline, force=True)


def test_update_handler_missing_session_propagates(
    session_cmd, mocker, benchplot_user_config
):
    """
    A missing session path propagates the loader's ``FileNotFoundError`` before
    any configuration parsing or mutation.
    """
    mocker.patch.object(Session, "from_path", return_value=None)

    args = parse_args(session_cmd, ["update", "missing-session", "pipeline.json"])
    with pytest.raises(FileNotFoundError, match="Session not found"):
        session_cmd.handle(benchplot_user_config, args)


def test_get_session_default_loads_with_directory_creation(
    session_cmd, mocker, benchplot_user_config
):
    """
    The ``_get_session`` default keeps the existing directory-creating load for
    every command that does not opt out.
    """
    from_path = mocker.patch.object(Session, "from_path", return_value=sentinel.session)

    args = parse_args(session_cmd, ["generate", "target-session"])
    session = session_cmd._get_session(benchplot_user_config, args)

    assert session is sentinel.session
    from_path.assert_called_once_with(
        benchplot_user_config, Path("target-session"), ensure_dirs=True
    )


# ==============================================================================
# Deployment fetch cleanup
# ==============================================================================


def _manifest(deploy: dict) -> DeployManifest:
    """
    Build a resolved deploy manifest from a raw deploy configuration mapping.
    """
    return DeployManifest.from_deploy_config(DeployConfig.schema().load(deploy))


def _orphan_source_context(user_config, tmp_path, name) -> DeploymentContext:
    return DeploymentContext.from_session(_make_session(user_config, tmp_path, name))


def test_resolve_orphan_sources_removes_dropped_git_destination(
    tmp_path, benchplot_user_config
):
    """
    A git fetch entry absent from the new manifest leaves its default
    ``deploy/src/<key>`` destination orphaned.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-git-dropped"
    )
    old = _manifest(
        {"fetch": {"repo": {"url": "https://example.com/repo.git", "revision": SHA1}}}
    )
    new = _manifest({})

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == [(context.src_root / "repo").resolve()]


def test_resolve_orphan_sources_removes_changed_git_destination(
    tmp_path, benchplot_user_config
):
    """
    A retained fetch key whose destination changes orphans the old path and
    retains the new one.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-git-changed"
    )
    old = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "src/old-repo",
                }
            }
        }
    )
    new = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "src/new-repo",
                }
            }
        }
    )

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == [(context.deploy_root / "src" / "old-repo").resolve()]


def test_resolve_orphan_sources_retains_unchanged_destination(
    tmp_path, benchplot_user_config
):
    """
    An unchanged fetch destination is retained even when the fetch key is
    redefined identically.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-git-retained"
    )
    manifest = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "src/repo",
                }
            }
        }
    )

    orphaned = context.resolve_orphan_sources(manifest, manifest)

    assert orphaned == []


def test_resolve_orphan_sources_removes_url_changed_git_destination(
    tmp_path, benchplot_user_config
):
    """
    A retained fetch key whose URL changes orphans its destination even when the
    path is unchanged, so ``session update`` is the supported re-remote path.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-git-reurl"
    )
    old = _manifest(
        {"fetch": {"repo": {"url": "https://example.com/repo.git", "revision": SHA1}}}
    )
    new = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://other.example.com/repo.git",
                    "revision": SHA1,
                }
            }
        }
    )

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == [(context.src_root / "repo").resolve()]


def test_resolve_orphan_sources_retains_revision_changed_destination(
    tmp_path, benchplot_user_config
):
    """
    A revision-only change to a retained fetch key does not orphan its
    destination.
    """
    context = _orphan_source_context(benchplot_user_config, tmp_path, "s-plan-git-rev")
    old = _manifest(
        {"fetch": {"repo": {"url": "https://example.com/repo.git", "revision": SHA1}}}
    )
    new = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": "b" * 40,
                }
            }
        }
    )

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == []


def test_resolve_orphan_sources_default_archive_destination(
    tmp_path, benchplot_user_config
):
    """
    An archive fetch entry without an explicit destination resolves to
    ``deploy/downloads/<url filename>``.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-archive-default"
    )
    old = _manifest(
        {
            "fetch": {
                "weights": {
                    "url": "https://example.com/weights.bin",
                    "digest": ZERO_DIGEST,
                }
            }
        }
    )
    new = _manifest({})

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == [(context.downloads_dir / "weights.bin").resolve()]


def test_resolve_orphan_sources_explicit_archive_file_destination(
    tmp_path, benchplot_user_config
):
    """
    An archive with an explicit destination that is not an existing directory
    names the downloaded file, matching the fetcher.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-archive-file"
    )
    old = _manifest(
        {
            "fetch": {
                "blob": {
                    "url": "https://example.com/remote-name.bin",
                    "digest": ZERO_DIGEST,
                    "dest": "downloads/custom.bin",
                }
            }
        }
    )
    new = _manifest({})

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == [(context.deploy_root / "downloads" / "custom.bin").resolve()]


def test_resolve_orphan_sources_explicit_archive_directory_destination(
    tmp_path, benchplot_user_config
):
    """
    An archive with an explicit existing directory destination receives the
    inferred download filename inside it, matching the fetcher.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-archive-dir"
    )
    (context.deploy_root / "downloads" / "pkg").mkdir(parents=True)
    old = _manifest(
        {
            "fetch": {
                "blob": {
                    "url": "https://example.com/remote-name.bin",
                    "digest": ZERO_DIGEST,
                    "dest": "downloads/pkg",
                }
            }
        }
    )
    new = _manifest({})

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == [
        (context.deploy_root / "downloads" / "pkg" / "remote-name.bin").resolve()
    ]


def test_resolve_orphan_sources_protects_ancestor_of_retained_destination(
    tmp_path, benchplot_user_config
):
    """
    An old destination that encloses a retained new destination is protected
    even though the fetch key and destination both changed.
    """
    context = _orphan_source_context(benchplot_user_config, tmp_path, "s-plan-ancestor")
    old = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "src/custom",
                }
            }
        }
    )
    new = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "src/custom/nested",
                }
            }
        }
    )

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == []


def test_resolve_orphan_sources_protects_descendant_of_retained_destination(
    tmp_path, benchplot_user_config
):
    """
    An old destination nested inside a retained new destination is protected so
    an update cannot delete content within a retained source root.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-descendant"
    )
    old = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "src/custom/nested",
                }
            }
        }
    )
    new = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "src/custom",
                }
            }
        }
    )

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == []


def test_resolve_orphan_sources_retains_source_outside_deployment_root(
    tmp_path, benchplot_user_config, mocker
):
    """
    A cheribuild query that resolves a source outside the deployment tree, or
    to the deployment root itself, is conservatively retained instead of being
    handed to recursive deletion.
    """
    context = _orphan_source_context(benchplot_user_config, tmp_path, "s-plan-external")
    old = _manifest(
        {
            "fetch": {
                "llvm": {
                    "url": "cheribuild://morello-llvm-native",
                    "revision": SHA1,
                },
                "cheribsd": {
                    "url": "cheribuild://cheribsd-aarch64",
                    "revision": SHA1,
                },
            }
        }
    )
    new = _manifest({})
    external = tmp_path / "external-cheribuild-src"

    def fake_query(option_key, cfg_path, manifest=None):
        if option_key.startswith("morello-llvm-native"):
            return str(external)
        return str(context.deploy_root)

    mocker.patch.object(
        DeploymentContext, "query_cheribuild_option", side_effect=fake_query
    )

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == []


def test_resolve_orphan_sources_null_manifests(tmp_path, benchplot_user_config):
    """
    A null old manifest has nothing to clean and a null new manifest clears
    the whole deployment tree, so both plan no per-fetch deletion.
    """
    context = _orphan_source_context(benchplot_user_config, tmp_path, "s-plan-null")
    manifest = _manifest(
        {"fetch": {"repo": {"url": "https://example.com/repo.git", "revision": SHA1}}}
    )

    assert context.resolve_orphan_sources(None, manifest) == []
    assert context.resolve_orphan_sources(manifest, None) == []


def test_resolve_orphan_sources_queries_old_and_new_cheribuild_configs(
    tmp_path, benchplot_user_config, mocker
):
    """
    A ``cheribuild://`` destination is resolved through a cheribuild query
    against a configuration rebuilt from its own manifest, staged outside the
    session, and the temporary configuration is cleaned up afterwards.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-cheribuild"
    )
    old = _manifest(
        {
            "fetch": {
                "llvm": {
                    "url": "cheribuild://morello-llvm-native",
                    "revision": SHA1,
                    "dest": "src/old-llvm",
                }
            }
        }
    )
    new = _manifest(
        {
            "fetch": {
                "llvm": {
                    "url": "cheribuild://morello-llvm-native",
                    "revision": SHA1,
                    "dest": "src/new-llvm",
                }
            }
        }
    )
    session_root = context.session.session_root_path.resolve()
    queried: list[tuple[DeployManifest, Path, dict]] = []

    def fake_query(option_key, cfg_path, manifest=None):
        assert option_key == "morello-llvm-native/source-directory"
        cfg_path = Path(cfg_path)
        assert not cfg_path.is_relative_to(session_root)
        queried.append((manifest, cfg_path, json.loads(cfg_path.read_text())))
        return str(context.src_root / f"{manifest.fetch['llvm'].dest.name}-src")

    mocker.patch.object(
        DeploymentContext, "query_cheribuild_option", side_effect=fake_query
    )

    orphaned = context.resolve_orphan_sources(old, new)

    # The new manifest is queried first, then the old one, each with a
    # configuration rebuilt from its own manifest.
    assert [manifest is new for manifest, _, _ in queried] == [True, False]
    assert queried[0][2]["morello-llvm-native"]["source-directory"] == str(
        (context.deploy_root / "src" / "new-llvm").resolve()
    )
    assert queried[1][2]["morello-llvm-native"]["source-directory"] == str(
        (context.deploy_root / "src" / "old-llvm").resolve()
    )
    assert orphaned == [(context.src_root / "old-llvm-src").resolve()]
    for _, cfg_path, _ in queried:
        assert not cfg_path.exists()


def test_resolve_orphan_sources_unresolved_old_source_is_retained(
    tmp_path, benchplot_user_config, mocker
):
    """
    An old source that cannot be resolved is not a deletion candidate, while
    other resolvable old destinations are still orphaned.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-old-unresolved"
    )
    old = _manifest(
        {
            "fetch": {
                "repo": {"url": "https://example.com/repo.git", "revision": SHA1},
                "llvm": {
                    "url": "cheribuild://morello-llvm-native",
                    "revision": SHA1,
                },
            }
        }
    )
    new = _manifest({})
    query = mocker.patch.object(
        DeploymentContext,
        "query_cheribuild_option",
        side_effect=RuntimeError("cheribuild query failed"),
    )

    orphaned = context.resolve_orphan_sources(old, new)

    query.assert_called_once()
    assert orphaned == [(context.src_root / "repo").resolve()]


def test_resolve_orphan_sources_unresolved_new_source_suppresses_cleanup(
    tmp_path, benchplot_user_config, mocker
):
    """
    A new source that cannot be resolved conservatively suppresses all orphan
    deletions rather than risking removal of retained data.
    """
    context = _orphan_source_context(
        benchplot_user_config, tmp_path, "s-plan-new-unresolved"
    )
    old = _manifest(
        {"fetch": {"repo": {"url": "https://example.com/repo.git", "revision": SHA1}}}
    )
    new = _manifest(
        {
            "fetch": {
                "llvm": {
                    "url": "cheribuild://morello-llvm-native",
                    "revision": SHA1,
                    "dest": "src/llvm",
                }
            }
        }
    )
    mocker.patch.object(
        DeploymentContext,
        "query_cheribuild_option",
        side_effect=RuntimeError("cheribuild query failed"),
    )

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned == []


def test_resolve_orphan_sources_invalid_destination_raises(
    tmp_path, benchplot_user_config
):
    """
    An explicitly configured destination that escapes the deployment tree is
    still a normal configuration error, not a suppressed query failure.
    """
    context = _orphan_source_context(benchplot_user_config, tmp_path, "s-plan-escape")
    old = _manifest(
        {"fetch": {"repo": {"url": "https://example.com/repo.git", "revision": SHA1}}}
    )
    new = _manifest(
        {
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "../escaped",
                }
            }
        }
    )

    with pytest.raises(ConfigurationError, match="escapes directory"):
        context.resolve_orphan_sources(old, new)


def test_resolve_orphan_sources_does_not_touch_session(
    tmp_path, benchplot_user_config, mocker
):
    """
    Planning resolves destinations without creating the deployment tree,
    rewriting the manifest, or invoking any fetch/build entry point.
    """
    session = _make_session(benchplot_user_config, tmp_path, "s-plan-readonly")
    context = DeploymentContext.from_session(session)
    old = _manifest(
        {
            "fetch": {
                "repo": {"url": "https://example.com/repo.git", "revision": SHA1},
                "weights": {
                    "url": "https://example.com/weights.bin",
                    "digest": ZERO_DIGEST,
                },
            }
        }
    )
    new = _manifest({})
    manifest_path = session.session_root_path / session.session_manifest
    manifest_before = manifest_path.read_bytes()
    tree_before = sorted(
        path.relative_to(session.session_root_path)
        for path in session.session_root_path.rglob("*")
    )
    fetch_all = mocker.patch.object(DeploySourceFetcher, "fetch_all")
    run_cheribuild = mocker.patch.object(DeploymentContext, "run_cheribuild")

    orphaned = context.resolve_orphan_sources(old, new)

    assert orphaned
    assert not session.get_deploy_root_path().exists()
    assert manifest_path.read_bytes() == manifest_before
    tree_after = sorted(
        path.relative_to(session.session_root_path)
        for path in session.session_root_path.rglob("*")
    )
    assert tree_after == tree_before
    fetch_all.assert_not_called()
    run_cheribuild.assert_not_called()


# ==============================================================================
# Benchmark update resolution
# ==============================================================================

#: Benchmark name shared by the update fixtures and the pipelines below.
PLAN_BENCH_NAME = "bench"


def _plan_session(
    user_config,
    tmp_path,
    session_dir,
    parameterize,
    *,
    iterations=1,
    deploy=None,
    bench_name=PLAN_BENCH_NAME,
    parameterize_options=None,
) -> Session:
    """
    Build an existing session for update resolution from a minimal pipeline.
    """
    bench = {
        "name": bench_name,
        "iterations": iterations,
        "parameterize": parameterize,
        "generators": [],
    }
    if parameterize_options is not None:
        bench["parameterize_options"] = parameterize_options
    pipeline = PipelineConfig.schema().load(
        {"version": "1.0", "benchmark": bench, "deploy": deploy}
    )
    return Session.make_new(user_config, pipeline, tmp_path / session_dir)


def make_pipeline(
    parameterize=None,
    *,
    iterations=1,
    deploy=None,
    name=PLAN_BENCH_NAME,
    parameterize_options=None,
    **session_fields,
) -> PipelineConfig:
    """
    Build a minimal candidate :class:`PipelineConfig` for update resolution.
    """
    bench = {
        "name": name,
        "iterations": iterations,
        "parameterize": parameterize or {"target": ["local"]},
        "generators": [],
    }
    if parameterize_options is not None:
        bench["parameterize_options"] = parameterize_options
    raw = {"version": "1.0", "benchmark": bench, "deploy": deploy}
    raw.update(session_fields)
    return PipelineConfig.schema().load(raw)


def make_pipeline_2x2_superset() -> PipelineConfig:
    """Pipeline with a 3x2 matrix: adds an ``arch`` value to the 2x2 base."""
    return make_pipeline(
        {
            "target": ["local"],
            "arch": ["x86", "arm", "riscv"],
            "variant": ["base", "fast"],
        }
    )


def make_pipeline_2x2_subset() -> PipelineConfig:
    """Pipeline with a 1x2 matrix; rejected without ``--force``."""
    return make_pipeline(
        {"target": ["local"], "arch": ["x86"], "variant": ["base", "fast"]}
    )


def make_pipeline_iterations_decreased() -> PipelineConfig:
    """Pipeline with ``iterations=2``; rejected without ``--force``."""
    return make_pipeline({"target": ["local"]}, iterations=2)


@pytest.fixture
def session_1x1(tmp_path, benchplot_user_config):
    """Session with a single parameterization: ``{target: "local"}``."""
    return _plan_session(
        benchplot_user_config, tmp_path, "s-plan-1x1", {"target": ["local"]}
    )


@pytest.fixture
def session_2x2(tmp_path, benchplot_user_config):
    """Session with a 2x2 matrix: ``arch`` x ``variant``."""
    return _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-plan-2x2",
        {"target": ["local"], "arch": ["x86", "arm"], "variant": ["base", "fast"]},
    )


@pytest.fixture
def session_with_iterations(tmp_path, benchplot_user_config):
    """Session with ``iterations=5`` on a 1x1 matrix."""
    return _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-plan-iterations",
        {"target": ["local"]},
        iterations=5,
    )


def _session_tree(session: Session) -> list[Path]:
    return sorted(
        path.relative_to(session.session_root_path)
        for path in session.session_root_path.rglob("*")
    )


def _manifest_bytes(session: Session) -> bytes:
    return (session.session_root_path / session.session_manifest).read_bytes()


def _config(session: Session, **match):
    """
    Return the session configuration whose parameters contain ``match``.
    """
    for conf in session.config.configurations:
        if all(conf.parameters.get(key) == value for key, value in match.items()):
            return conf
    raise AssertionError(
        f"No configuration matching {match}: "
        f"{[c.parameters for c in session.config.configurations]}"
    )


def _uuids_by_parameters(session: Session) -> dict[tuple, str]:
    """
    Map each configuration's sorted parameter tuple to its UUID.
    """
    return {
        tuple(sorted(conf.parameters.items())): str(conf.uuid)
        for conf in session.config.configurations
    }


def test_superset_accepted(session_2x2):
    """
    New parameter values are applied as new rows while the shared rows match.
    """
    session = session_2x2
    old_uuids = _uuids_by_parameters(session)

    session.update(make_pipeline_2x2_superset())

    assert len(session.config.configurations) == 6
    assert {conf.parameters["arch"] for conf in session.config.configurations} == {
        "x86",
        "arm",
        "riscv",
    }
    for conf in session.config.configurations:
        if conf.parameters["arch"] == "riscv":
            assert str(conf.uuid) not in old_uuids.values()
        else:
            assert str(conf.uuid) == old_uuids[tuple(sorted(conf.parameters.items()))]


def test_equal_accepted(session_2x2):
    """
    An identical matrix matches every row with nothing dropped.
    """
    session = session_2x2
    old_uuids = _uuids_by_parameters(session)
    pipeline = make_pipeline(
        {"target": ["local"], "arch": ["x86", "arm"], "variant": ["base", "fast"]}
    )

    session.update(pipeline)

    assert len(session.config.configurations) == 4
    for conf in session.config.configurations:
        assert str(conf.uuid) == old_uuids[tuple(sorted(conf.parameters.items()))]


def test_subset_rejected_without_force(session_2x2):
    """
    Dropping parameter values orphans rows and is rejected without ``--force``,
    leaving the session configuration and manifest untouched.
    """
    session = session_2x2
    manifest_before = _manifest_bytes(session)
    configs_before = list(session.config.configurations)

    with pytest.raises(ValueError, match="Orphaned parameterization entries"):
        session.update(make_pipeline_2x2_subset())

    assert list(session.config.configurations) == configs_before
    assert _manifest_bytes(session) == manifest_before


def test_subset_accepted_with_force(session_2x2):
    """
    With ``--force`` the orphaned rows are discarded.
    """
    session = session_2x2

    session.update(make_pipeline_2x2_subset(), force=True)

    assert {conf.parameters["arch"] for conf in session.config.configurations} == {
        "x86"
    }
    assert len(session.config.configurations) == 2


def test_iteration_decrease_rejected_without_force(session_with_iterations):
    """
    A lower iteration count is rejected without ``--force`` and does not touch
    the session.
    """
    session = session_with_iterations
    manifest_before = _manifest_bytes(session)

    with pytest.raises(ValueError, match="Iteration count decreased"):
        session.update(make_pipeline_iterations_decreased())

    assert session.config.configurations[0].iterations == 5
    assert _manifest_bytes(session) == manifest_before


def test_iteration_decrease_accepted_with_force(session_with_iterations):
    """
    With ``--force`` the matched row takes the reduced iteration count and the
    excess iteration directories are removed.
    """
    session = session_with_iterations
    assert session.config.configurations[0].iterations == 5
    bench_dir = _benchmark_by_parameters(
        session, target="local"
    ).get_benchmark_data_path()
    for i in range(5):
        _write(bench_dir / str(i) / "results.txt", f"raw {i}\n")

    session.update(make_pipeline_iterations_decreased(), force=True)

    assert session.config.configurations[0].iterations == 2
    assert _iterations_present(bench_dir) == {0, 1}


def test_iteration_increase_applied(session_1x1):
    """
    A higher iteration count is applied to the matched row and the missing
    iteration directories are created.
    """
    session = session_1x1
    bench_dir = _benchmark_by_parameters(
        session, target="local"
    ).get_benchmark_data_path()
    _write(bench_dir / "0" / "results.txt", "raw\n")

    session.update(make_pipeline({"target": ["local"]}, iterations=3))

    assert session.config.configurations[0].iterations == 3
    assert _iterations_present(bench_dir) == {0, 1, 2}


def test_axis_removal_always_rejected(session_2x2):
    """
    Removing a parameter axis is rejected even with ``--force``.
    """
    pipeline = make_pipeline({"target": ["local"], "arch": ["x86", "arm"]})

    with pytest.raises(ValueError, match="Parameter axes removed"):
        session_2x2.update(pipeline, force=True)


def test_uuid_preserved_for_matched(session_2x2):
    """
    Matched rows carry their existing UUID into the candidate configuration.
    """
    session = session_2x2
    old_uuids = _uuids_by_parameters(session)

    session.update(make_pipeline_2x2_superset())

    matched = [
        conf
        for conf in session.config.configurations
        if conf.parameters["arch"] != "riscv"
    ]
    assert len(matched) == 4
    for conf in matched:
        assert str(conf.uuid) == old_uuids[tuple(sorted(conf.parameters.items()))]


def test_new_benchmark_gets_fresh_uuid(session_2x2):
    """
    Candidate rows without an existing match keep a fresh UUID.
    """
    session = session_2x2
    existing = {str(conf.uuid) for conf in session.config.configurations}

    session.update(make_pipeline_2x2_superset())

    fresh = [
        conf
        for conf in session.config.configurations
        if conf.parameters["arch"] == "riscv"
    ]
    assert fresh
    for conf in fresh:
        assert str(conf.uuid) not in existing


def test_session_fields_updated(session_1x1):
    """
    Session-level fields are replaced from the resolved candidate.
    """
    session = session_1x1

    session.update(
        make_pipeline(
            {"target": ["local"]},
            concurrent_workers=3,
            abort_on_failure=False,
            remote_session_path="/export/remote",
        )
    )

    assert session.config.concurrent_workers == 3
    assert session.config.abort_on_failure is False
    assert session.config.remote_session_path == Path("/export/remote")


def test_benchmark_rename_always_rejected(session_1x1):
    """
    Changing the benchmark name is rejected even with ``--force``.
    """
    with pytest.raises(ValueError, match="renames are not supported"):
        session_1x1.update(
            make_pipeline({"target": ["local"]}, name="renamed"), force=True
        )


def test_axis_addition_uses_first_candidate_value(tmp_path, benchplot_user_config):
    """
    Existing rows are extended with the first candidate-observed value of an
    added axis; other values of the axis are new parameterizations.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-plan-addition",
        {"target": ["local"], "arch": ["x86"]},
    )
    old_uuid = str(session.config.configurations[0].uuid)

    session.update(
        make_pipeline(
            {"target": ["local"], "arch": ["x86"], "variant": ["base", "fast"]}
        )
    )

    base = _config(session, arch="x86", variant="base")
    extension = _config(session, arch="x86", variant="fast")
    assert str(base.uuid) == old_uuid
    assert str(extension.uuid) != old_uuid


def test_axis_addition_respects_skip_and_generation_order(
    tmp_path, benchplot_user_config
):
    """
    The base value of an added axis is the first value observed in candidate
    generation order, accounting for skipped combinations.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-plan-skip",
        {"target": ["local"], "arch": ["x86"]},
    )
    pipeline = make_pipeline(
        {"target": ["local"], "arch": ["x86", "arm"], "variant": ["base", "fast"]},
        parameterize_options={"skip": [{"arch": "x86", "variant": "base"}]},
    )

    session.update(pipeline)

    # (x86, base) is skipped, so the existing row maps to variant "fast".
    matched = _config(session, arch="x86")
    assert matched.parameters == {
        "target": "local",
        "arch": "x86",
        "variant": "fast",
    }
    arm = [
        conf
        for conf in session.config.configurations
        if conf.parameters["arch"] == "arm"
    ]
    assert {(conf.parameters["arch"], conf.parameters["variant"]) for conf in arm} == {
        ("arm", "base"),
        ("arm", "fast"),
    }


def test_empty_candidate_rejected(session_1x1):
    """
    A candidate whose parameterization generates no rows is rejected explicitly.
    """
    pipeline = make_pipeline(
        {"target": ["local"]}, parameterize_options={"skip": [{"target": "local"}]}
    )

    with pytest.raises(AssertionError, match="new parameterization is empty"):
        session_1x1.update(pipeline)


def test_duplicate_join_keys_rejected(tmp_path, benchplot_user_config):
    """
    Duplicate parameterization keys are rejected before any matching so no
    many-to-many UUID or data mapping can occur.
    """
    raw = {
        "uuid": str(uuid.uuid4()),
        "name": PLAN_BENCH_NAME,
        "configurations": [
            {
                "name": PLAN_BENCH_NAME,
                "iterations": 1,
                "parameters": {"target": "local"},
                "uuid": str(uuid.uuid4()),
            },
            {
                "name": PLAN_BENCH_NAME,
                "iterations": 1,
                "parameters": {"target": "local"},
                "uuid": str(uuid.uuid4()),
            },
        ],
    }
    session_config = SessionRunConfig.schema().load(raw)
    session = Session(
        benchplot_user_config,
        session_config,
        session_path=tmp_path / "s-plan-duplicate",
        ensure_dirs=False,
    )

    with pytest.raises(ValueError, match="Duplicate parameterization keys"):
        session.update(make_pipeline({"target": ["local"]}))


def test_unsupported_pipeline_version_rejected(session_1x1):
    """
    Resolution uses the normal :meth:`SessionRunConfig.generate` dispatch, so an
    unsupported version fails exactly like ``session create``.
    """
    pipeline = PipelineConfig.schema().load(
        {
            "version": "2.0",
            "benchmark": {
                "name": PLAN_BENCH_NAME,
                "parameterize": {"target": ["local"]},
            },
        }
    )

    with pytest.raises(RuntimeError, match="Invalid configuration version"):
        session_1x1.update(pipeline)


def test_candidate_user_templates_resolved(session_1x1, benchplot_user_config):
    """
    Candidate user templates are resolved with the same semantics as a newly
    loaded session.
    """
    pipeline = PipelineConfig.schema().load(
        {
            "version": "1.0",
            "remote_session_path": "{user.session_path}/remote",
            "benchmark": {
                "name": PLAN_BENCH_NAME,
                "parameterize": {"target": ["local"]},
            },
        }
    )

    session_1x1.update(pipeline)

    assert (
        session_1x1.config.remote_session_path
        == benchplot_user_config.session_path / "remote"
    )


def test_deploy_target_coverage_uses_generation_semantics(
    tmp_path, benchplot_user_config
):
    """
    Resolution delegates root parameters, derived parameters, explicit target
    values and deploy-system first-match behavior to candidate generation, and
    preserves its configuration error for an uncovered target.
    """
    deploy = {
        "system": [
            {"name": "primary", "matches": {"arch": "a"}},
            {"name": "secondary", "matches": {"arch": "a"}},
            {"name": "fallback", "matches": {}},
        ],
    }
    pipeline = PipelineConfig.schema().load(
        {
            "version": "1.0",
            "benchmark": {
                "name": PLAN_BENCH_NAME,
                "parameterize": {"arch": ["a", "b"], "target": ["explicit"]},
                "parameterize_options": {
                    "derived": {
                        "kernel": [
                            {"matches": {"arch": "a"}, "value": "K1"},
                            {"matches": {}, "value": "K2"},
                        ]
                    }
                },
            },
            "deploy": deploy,
        }
    )
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-plan-targets",
        {"target": ["explicit"]},
        deploy=deploy,
    )

    session.update(pipeline)

    assert session.config.deploy is not None
    first = _config(session, arch="a")
    second = _config(session, arch="b")
    # Root and derived parameters come from generation.
    assert first.parameters["kernel"] == "K1"
    assert second.parameters["kernel"] == "K2"
    # An explicit target axis value overrides the matched system name...
    assert first.parameters["target"] == "explicit"
    assert second.parameters["target"] == "explicit"
    # ...while the first matching deploy system is still attached.
    assert first.system_target.name == "primary"
    assert second.system_target.name == "fallback"

    uncovered = PipelineConfig.schema().load(
        {
            "version": "1.0",
            "benchmark": {
                "name": PLAN_BENCH_NAME,
                "parameterize": {"arch": ["a", "b"], "target": ["explicit"]},
            },
            "deploy": {"system": [{"name": "only-a", "matches": {"arch": "a"}}]},
        }
    )
    with pytest.raises(ConfigurationError, match="Invalid configuration"):
        session.update(uncovered)


def test_rejected_update_leaves_session_untouched(session_1x1, mocker):
    """
    A failed update leaves the session configuration, manifest and directory
    tree untouched, and never initializes the standard directories.
    """
    session = session_1x1
    manifest_before = _manifest_bytes(session)
    tree_before = _session_tree(session)
    configs_before = list(session.config.configurations)
    ensure_dirs = mocker.patch.object(Session, "_ensure_dir_tree")

    with pytest.raises(ValueError, match="renames are not supported"):
        session.update(make_pipeline({"target": ["local"]}, name="renamed"))

    assert list(session.config.configurations) == configs_before
    ensure_dirs.assert_not_called()
    assert _manifest_bytes(session) == manifest_before
    assert _session_tree(session) == tree_before


# ==============================================================================
# Update mutation phase (integration)
# ==============================================================================


def _git_fetch(url, *, revision=SHA1, **extra) -> dict:
    return {"url": url, "revision": revision, **extra}


def _write(path: Path, content: str = "state\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def _benchmark_by_parameters(session: Session, **match):
    for bench in session.all_benchmarks():
        if all(bench.parameters.get(key) == value for key, value in match.items()):
            return bench
    raise AssertionError(
        f"No benchmark matching {match}: "
        f"{[b.parameters for b in session.all_benchmarks()]}"
    )


def _iterations_present(bench_dir: Path) -> set[int]:
    if not bench_dir.exists():
        return set()
    return {
        int(path.name)
        for path in bench_dir.iterdir()
        if path.is_dir() and path.name.isdigit()
    }


def _manifest_json(session: Session) -> dict:
    return json.loads(
        (session.session_root_path / session.session_manifest).read_text()
    )


def test_update_replaces_both_sections(tmp_path, benchplot_user_config):
    """
    Deployment and benchmark configuration are always updated together, and the
    old deployment outputs are cleaned while the manifest is committed.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-both",
        {"target": ["local"], "arch": ["x86"]},
        deploy={"fetch": {"old-repo": _git_fetch("https://example.com/old.git")}},
    )
    deploy_root = session.get_deploy_root_path()
    old_src = _write(deploy_root / "src" / "old-repo" / "file.c")
    dist_image = _write(deploy_root / "dist" / "img.tar.zst", "image")

    session.update(
        make_pipeline(
            {"target": ["local"], "arch": ["x86", "arm"]},
            deploy={"fetch": {"new-repo": _git_fetch("https://example.com/new.git")}},
        )
    )

    assert set(session.config.deploy.fetch) == {"new-repo"}
    assert {c.parameters["arch"] for c in session.config.configurations} == {
        "x86",
        "arm",
    }
    assert not old_src.exists()
    assert not dist_image.exists()
    manifest = _manifest_json(session)
    assert set(manifest["deploy"]["fetch"]) == {"new-repo"}
    assert {c["parameters"]["arch"] for c in manifest["configurations"]} == {
        "x86",
        "arm",
    }


def test_validation_failure_untouches_session(tmp_path, benchplot_user_config):
    """
    A rejected update performs no deploy cleanup, does not rewrite the manifest
    and does not recreate missing standard directories.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-reject",
        {"target": ["local"], "arch": ["x86", "arm"]},
        deploy={"fetch": {"repo": _git_fetch("https://example.com/repo.git")}},
    )
    deploy_root = session.get_deploy_root_path()
    source = _write(deploy_root / "src" / "repo" / "file.c")
    dist_image = _write(deploy_root / "dist" / "img.tar.zst", "image")
    top_script = _write(session.get_data_root_path() / "auto-run.sh", "#!/bin/sh\n")
    # A missing standard directory must not be recreated by a rejected update.
    shutil.rmtree(session.get_plot_root_path())
    manifest_before = _manifest_bytes(session)

    with pytest.raises(ValueError, match="Orphaned parameterization entries"):
        session.update(
            make_pipeline(
                {"target": ["local"], "arch": ["x86"]},
                deploy={"fetch": {"repo": _git_fetch("https://example.com/repo.git")}},
            )
        )

    assert source.exists()
    assert dist_image.exists()
    assert top_script.exists()
    assert not session.get_plot_root_path().exists()
    assert _manifest_bytes(session) == manifest_before


def test_deploy_partial_clean_retains_reusable_state(tmp_path, benchplot_user_config):
    """
    Update removes the distribution and staging artefacts but retains fetch
    sources, downloads, build and SDK directories.
    """
    deploy = {"fetch": {"repo": _git_fetch("https://example.com/repo.git")}}
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-partial",
        {"target": ["local"]},
        deploy=deploy,
    )
    deploy_root = session.get_deploy_root_path()
    retained = [
        _write(deploy_root / "src" / "repo" / "file.c"),
        _write(deploy_root / "downloads" / "pkg.tar.gz"),
        _write(deploy_root / "build" / "obj"),
        _write(deploy_root / "cherisdk" / "sdk"),
    ]
    dist_image = _write(deploy_root / "dist" / "img.tar.zst", "image")
    staging = _write(deploy_root / "extra-files" / "service.conf", "conf")

    session.update(make_pipeline({"target": ["local"]}, deploy=deploy))

    assert not dist_image.exists()
    assert not staging.exists()
    for path in retained:
        assert path.exists(), path


def test_deploy_orphaned_fetch_paths_removed(tmp_path, benchplot_user_config):
    """
    A fetch destination dropped or moved by the new manifest is removed, while
    unchanged destinations and the new destination are retained.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-fetch",
        {"target": ["local"]},
        deploy={
            "fetch": {
                "repo": _git_fetch("https://example.com/repo.git", dest="src/old"),
                "keep": _git_fetch("https://example.com/keep.git", dest="src/keep"),
            }
        },
    )
    deploy_root = session.get_deploy_root_path()
    old_dest = _write(deploy_root / "src" / "old" / "file.c")
    new_dest = _write(deploy_root / "src" / "new" / "file.c")
    kept_dest = _write(deploy_root / "src" / "keep" / "file.c")

    session.update(
        make_pipeline(
            {"target": ["local"]},
            deploy={
                "fetch": {
                    "repo": _git_fetch("https://example.com/repo.git", dest="src/new"),
                    "keep": _git_fetch("https://example.com/keep.git", dest="src/keep"),
                }
            },
        )
    )

    assert not old_dest.exists()
    assert new_dest.exists()
    assert kept_dest.exists()


def test_cheribuild_config_regenerated(tmp_path, benchplot_user_config):
    """
    A non-null deployment regenerates ``deploy/cheribuild.json`` from the new
    manifest without fetching or building anything.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-cheribuild",
        {"target": ["local"]},
        deploy={"cheribuild": {"targets": [], "config": {"old-option": True}}},
    )
    config_path = session.get_deploy_root_path() / "cheribuild.json"
    _write(config_path, '{"stale-option": true}\n')

    session.update(
        make_pipeline(
            {"target": ["local"]},
            deploy={"cheribuild": {"targets": [], "config": {"new": {"option": 7}}}},
        )
    )

    regenerated = json.loads(config_path.read_text())
    assert "stale-option" not in regenerated
    assert "old-option" not in regenerated
    assert regenerated["new"]["option"] == 7
    assert regenerated["source-root"] == str(session.get_deploy_root_path() / "src")


def test_cheribuild_orphan_query_uses_old_and_new_configs(
    tmp_path, benchplot_user_config, mocker
):
    """
    Update resolves ``cheribuild://`` fetch destinations through queries against
    configurations rebuilt from the old and new manifests, not the on-disk
    ``cheribuild.json``, so a partially applied update can be retried safely.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-cb-query",
        {"target": ["local"]},
        deploy={
            "fetch": {
                "llvm": {
                    "url": "cheribuild://morello-llvm-native",
                    "revision": SHA1,
                    "dest": "src/old-llvm",
                }
            }
        },
    )
    context = DeploymentContext.from_session(session)
    deploy_root = context.deploy_root
    old_dest = _write(deploy_root / "src" / "old-llvm-src" / "file.c")
    new_dest = _write(deploy_root / "src" / "new-llvm-src" / "file.c")
    _write(deploy_root / "cheribuild.json", '{"stale": true}\n')
    session_root = session.session_root_path.resolve()
    queried = []

    def fake_query(option_key, cfg_path, manifest=None):
        assert option_key == "morello-llvm-native/source-directory"
        cfg_path = Path(cfg_path)
        queried.append((manifest, cfg_path, json.loads(cfg_path.read_text())))
        return str(context.src_root / f"{manifest.fetch['llvm'].dest.name}-src")

    mocker.patch.object(
        DeploymentContext, "query_cheribuild_option", side_effect=fake_query
    )

    session.update(
        make_pipeline(
            {"target": ["local"]},
            deploy={
                "fetch": {
                    "llvm": {
                        "url": "cheribuild://morello-llvm-native",
                        "revision": SHA1,
                        "dest": "src/new-llvm",
                    }
                }
            },
        )
    )

    # The new manifest is queried first, then the old one, each with a config
    # rebuilt from its own manifest outside the session.
    assert [manifest is not None for manifest, _, _ in queried] == [True, True]
    assert queried[0][2]["morello-llvm-native"]["source-directory"] == str(
        (deploy_root / "src" / "new-llvm").resolve()
    )
    assert queried[1][2]["morello-llvm-native"]["source-directory"] == str(
        (deploy_root / "src" / "old-llvm").resolve()
    )
    for _, cfg_path, _ in queried:
        assert not cfg_path.is_relative_to(session_root)
    assert not old_dest.exists()
    assert new_dest.exists()
    assert "stale" not in json.loads((deploy_root / "cheribuild.json").read_text())


def test_deploy_with_null_previous_deploy(tmp_path, benchplot_user_config):
    """
    A session without a deployment can adopt a non-null deployment additively.
    """
    session = _plan_session(
        benchplot_user_config, tmp_path, "s-upd-null-old", {"target": ["local"]}
    )
    deploy = {"fetch": {"repo": _git_fetch("https://example.com/repo.git")}}

    session.update(make_pipeline({"target": ["local"]}, deploy=deploy))

    assert session.config.deploy is not None
    assert set(session.config.deploy.fetch) == {"repo"}
    assert (session.get_deploy_root_path() / "cheribuild.json").is_file()


def test_null_new_deploy_removes_entire_tree(tmp_path, benchplot_user_config):
    """
    A null deployment in the new pipeline clears the manifest and removes the
    whole deployment tree.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-null-new",
        {"target": ["local"]},
        deploy={"fetch": {"repo": _git_fetch("https://example.com/repo.git")}},
    )
    deploy_root = session.get_deploy_root_path()
    _write(deploy_root / "src" / "repo" / "file.c")
    _write(deploy_root / "build" / "obj")

    session.update(make_pipeline({"target": ["local"]}))

    assert session.config.deploy is None
    assert not deploy_root.exists()
    assert _manifest_json(session)["deploy"] is None


def test_idempotent(tmp_path, benchplot_user_config):
    """
    Applying the same update twice converges to an identical manifest and layout.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-idempotent",
        {"target": ["local"], "arch": ["x86"]},
        deploy={"fetch": {"repo": _git_fetch("https://example.com/repo.git")}},
    )
    pipeline = make_pipeline(
        {"target": ["local"], "arch": ["x86", "arm"]},
        deploy={"fetch": {"repo": _git_fetch("https://example.com/repo.git")}},
    )

    session.update(pipeline)
    manifest_after = _manifest_bytes(session)
    tree_after = _session_tree(session)

    session.update(pipeline)

    assert _manifest_bytes(session) == manifest_after
    assert _session_tree(session) == tree_after


def test_existing_run_data_preserved(tmp_path, benchplot_user_config):
    """
    Matched raw run data survives an update while the generated scripts are
    removed.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-data",
        {"target": ["local"]},
        iterations=2,
    )
    bench_dir = _benchmark_by_parameters(
        session, target="local"
    ).get_benchmark_data_path()
    results = [
        _write(bench_dir / str(i) / "results.txt", f"data {i}\n") for i in range(2)
    ]
    runner_script = _write(bench_dir / session.workload_run_script, "#!/bin/sh\n")
    top_script = _write(session.get_data_root_path() / "auto-run.sh", "#!/bin/sh\n")

    session.update(make_pipeline({"target": ["local"]}, iterations=2))

    for path in results:
        assert path.exists()
    assert not runner_script.exists()
    assert not top_script.exists()


def test_axis_addition_layout_and_uuid_mapping(tmp_path, benchplot_user_config):
    """
    The base row of an added axis keeps its UUID and data directory, while the
    other values of the axis get fresh UUIDs and directories.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-axis-add",
        {"target": ["local"], "arch": ["x86"]},
    )
    old_uuid = str(session.config.configurations[0].uuid)
    old_bench_dir = _benchmark_by_parameters(
        session, arch="x86"
    ).get_benchmark_data_path()
    old_data = _write(old_bench_dir / "0" / "results.txt", "raw\n")

    session.update(
        make_pipeline(
            {"target": ["local"], "arch": ["x86"], "variant": ["base", "fast"]}
        )
    )

    base = _benchmark_by_parameters(session, arch="x86", variant="base")
    extension = _benchmark_by_parameters(session, arch="x86", variant="fast")
    assert str(base.uuid) == old_uuid
    assert base.get_benchmark_data_path() == old_bench_dir
    assert old_data.exists()
    assert str(extension.uuid) != old_uuid
    assert _iterations_present(extension.get_benchmark_data_path()) == {0}


def test_new_benchmark_iteration_directories_created(tmp_path, benchplot_user_config):
    """
    Every new parameterization gets its iteration directories ``[0, N)`` and
    matched rows are extended to the new iteration count.
    """
    session = _plan_session(
        benchplot_user_config, tmp_path, "s-upd-new-dirs", {"target": ["local"]}
    )
    # The existing row already has the iteration 0 directory from its run.
    _write(
        _benchmark_by_parameters(session, target="local").get_benchmark_data_path()
        / "0"
        / "results.txt",
        "raw\n",
    )

    session.update(
        make_pipeline({"target": ["local"], "arch": ["x86", "arm"]}, iterations=2)
    )

    matched = _benchmark_by_parameters(session, arch="x86")
    new_row = _benchmark_by_parameters(session, arch="arm")
    assert _iterations_present(matched.get_benchmark_data_path()) == {0, 1}
    assert _iterations_present(new_row.get_benchmark_data_path()) == {0, 1}


def test_generated_scripts_cleaned(tmp_path, benchplot_user_config):
    """
    Update removes the top-level and every per-benchmark runner script, including
    orphaned ones, while matched raw data is retained and the forced contraction
    deletes the orphaned benchmark directory.
    """
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-scripts",
        {"target": ["local"], "arch": ["x86", "arm"]},
    )
    kept = _benchmark_by_parameters(session, arch="x86")
    dropped = _benchmark_by_parameters(session, arch="arm")
    kept_dir = kept.get_benchmark_data_path()
    dropped_dir = dropped.get_benchmark_data_path()
    kept_data = _write(kept_dir / "0" / "results.txt", "keep\n")
    kept_script = _write(kept_dir / session.workload_run_script, "#!/bin/sh\n")
    dropped_data = _write(dropped_dir / "0" / "results.txt", "orphan\n")
    dropped_script = _write(dropped_dir / session.workload_run_script, "#!/bin/sh\n")
    top_script = _write(session.get_data_root_path() / "auto-run.sh", "#!/bin/sh\n")

    session.update(make_pipeline({"target": ["local"], "arch": ["x86"]}), force=True)

    assert {conf.parameters["arch"] for conf in session.config.configurations} == {
        "x86"
    }
    assert not top_script.exists()
    assert not kept_script.exists()
    assert not dropped_script.exists()
    assert kept_data.exists()
    assert not dropped_dir.exists()
    assert not dropped_data.exists()


def test_retry_tolerates_partially_applied_layout(tmp_path, benchplot_user_config):
    """
    A retry after a partially applied update converges to the same manifest and
    layout instead of trusting the interrupted state.
    """
    deploy = {"fetch": {"repo": _git_fetch("https://example.com/repo.git")}}
    session = _plan_session(
        benchplot_user_config,
        tmp_path,
        "s-upd-retry",
        {"target": ["local"]},
        deploy=deploy,
    )
    pipeline = make_pipeline({"target": ["local"]}, deploy=deploy)

    session.update(pipeline)
    manifest_after = _manifest_bytes(session)
    tree_after = _session_tree(session)

    # Simulate an update interrupted after regenerating the staged artefacts but
    # before committing the manifest.
    deploy_root = session.get_deploy_root_path()
    _write(deploy_root / "dist" / "img.tar.zst", "stale")
    _write(deploy_root / "extra-files" / "service.conf", "stale")
    _write(deploy_root / "cheribuild.json", '{"stale": true}\n')

    session.update(pipeline)

    assert _manifest_bytes(session) == manifest_after
    assert _session_tree(session) == tree_after


def test_session_uuid_and_name_preserved(tmp_path, benchplot_user_config):
    """
    The candidate session identity is discarded: the existing UUID and name are
    kept both in memory and in the committed manifest.
    """
    session = _plan_session(
        benchplot_user_config, tmp_path, "s-upd-identity", {"target": ["local"]}
    )
    session_uuid = session.uuid
    session_name = session.name

    session.update(make_pipeline({"target": ["local"]}, iterations=3))

    assert session.uuid == session_uuid
    assert session.name == session_name
    manifest = _manifest_json(session)
    assert manifest["uuid"] == str(session_uuid)
    assert manifest["name"] == session_name
