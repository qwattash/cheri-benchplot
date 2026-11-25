"""
Tests for the shared generated-output cleanup introduced for `session update`:
`Session.clean_generated()` and the standalone `session clean --generated` CLI
mode.
"""

import json
import uuid
from pathlib import Path

import pytest

from pycheribenchplot.benchplot_cli import SessionSubCommand
from pycheribenchplot.core.config import DeployConfig, DeployManifest
from pycheribenchplot.core.deploy import DeploymentContext, DeploySourceFetcher
from pycheribenchplot.core.error import ConfigurationError
from pycheribenchplot.core.session import SESSION_RUN_FILE, Session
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
    manifest_path = session.session_root_path / SESSION_RUN_FILE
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
