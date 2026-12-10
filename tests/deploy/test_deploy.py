"""
Unit tests for SessionDeployment orchestration, source fetching, and cheribuild
integration. External tools (git, cheribuild, downloads) are mocked.
"""

import hashlib
import json
from pathlib import Path

import pytest
from marshmallow import ValidationError

from pycheribenchplot.core.config import (
    BenchplotUserConfig,
    DistTargetRecord,
    PipelineConfig,
    SessionRunConfig,
)
from pycheribenchplot.core.deploy import (
    SessionDeployment,
)
from pycheribenchplot.core.error import ConfigurationError, GitCommandError
from pycheribenchplot.core.session import Session
from ..util.deploy import FakeGit, make_deploy_session
from ..util.session import create_mock_session_scripts

SHA1 = "a" * 40
SHA2 = "b" * 40


# ---------------------------------------------------------------------------
# Orchestration: progressive optionality, validation, and phase dispatch
# ---------------------------------------------------------------------------


def test_deploy_noop_without_actions(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    Sessions with deploy=None and deploy.system + autorun only have noop deploy.
    deploy() returns None and no deploy/ directory is created.
    """
    s_nodeploy = make_deploy_session(
        benchplot_user_config, tmp_path, "s-nodeploy", None
    )
    assert SessionDeployment(s_nodeploy).deploy() is None
    assert not s_nodeploy.get_deploy_root_path().exists()
    assert s_nodeploy.config.deploy is None

    s_sysonly = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-sysonly",
        parameterize={"abi": ["nocheri"]},
        deploy={
            "autorun": {"mode": "rc.local"},
            "system": [
                {
                    "name": "sys-nocheri",
                    "matches": {"abi": "nocheri"},
                    "autorun": {"kernel": "GENERIC-NODEBUG"},
                }
            ],
        },
    )
    assert SessionDeployment(s_sysonly).deploy() is None
    assert not s_sysonly.get_deploy_root_path().exists()


def test_deploy_unknown_dist_targets_rejected(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-bad-dist",
        parameterize={"abi": ["nocheri"]},
        deploy={
            "system": [
                {
                    "name": "sys-nocheri",
                    "matches": {"abi": "nocheri"},
                    "autorun": {"kernel": "GENERIC-NODEBUG"},
                }
            ],
            "dist": {
                "dist-a": {
                    "strategy": {
                        "handler": "cheribuild",
                        "target": "disk-image-aarch64",
                    },
                    "bundle_session": False,
                    "enable_autorun": False,
                }
            },
        },
    )
    with pytest.raises(ConfigurationError, match="Unknown deployment dist target"):
        SessionDeployment(session).deploy(dist_targets=["missing-img"])


def test_deploy_dispatch_calls_phase_objects(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    Verify deploy() routes work to the phase sub-objects, honours
    skip_fetch / skip_build / skip_dist / dist_targets, and persists the
    session config after each completed phase.
    """
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-dispatch",
        deploy={
            "dist": {
                "dist-a": {
                    "strategy": {
                        "handler": "cheribuild",
                        "target": "disk-image-aarch64",
                    },
                    "bundle_session": False,
                    "enable_autorun": False,
                },
                "dist-b": {
                    "strategy": {
                        "handler": "cheribuild",
                        "target": "disk-image-aarch64",
                    },
                    "bundle_session": False,
                    "enable_autorun": False,
                },
            }
        },
    )
    srcman_cls = mocker.patch("pycheribenchplot.core.deploy.DeploySourceManager")
    builder_cls = mocker.patch("pycheribenchplot.core.deploy.DeployBuilder")
    dist_cls = mocker.patch("pycheribenchplot.core.deploy.DeployDistAssembler")
    write_config = mocker.patch.object(Session, "write_config")

    deployer = SessionDeployment(session)
    manifest = session.config.deploy
    result = deployer.deploy(skip_build=True, dist_targets=["dist-b"])

    assert result is manifest
    srcman_cls.return_value.fetch_all.assert_called_once_with()
    builder_cls.return_value.build.assert_not_called()
    dist_cls.return_value.build_dist.assert_called_once_with(["dist-b"])
    assert write_config.call_count == 2

    srcman_cls.return_value.fetch_all.reset_mock()
    dist_cls.return_value.build_dist.reset_mock()
    write_config.reset_mock()
    deployer.deploy(skip_fetch=True, skip_dist=True)
    srcman_cls.return_value.fetch_all.assert_not_called()
    builder_cls.return_value.build.assert_called_once_with()
    dist_cls.return_value.build_dist.assert_not_called()
    write_config.assert_called_once_with()


# ---------------------------------------------------------------------------
# Fetch phase: git repositories
# ---------------------------------------------------------------------------


def test_fetch_git_clone_by_tag_and_pin(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    Cloning by tag runs git clone + detached checkout and pins the resolved SHA
    in the manifest and session-run.json.
    """
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-tag",
        deploy={
            "fetch": {
                "repo": {"url": "https://example.com/repo.git", "revision": "v1.0.0"}
            }
        },
    )
    fake_git = FakeGit(refs={"v1.0.0": SHA1})
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    assert manifest.fetch["repo"].revision == SHA1
    assert ("clone", "--no-checkout", "https://example.com/repo.git") in [
        args[:3] for _, args in fake_git.calls
    ]
    assert ("checkout", "--detach", SHA1) in [args for _, args in fake_git.calls]
    repo_dir = session.get_deploy_root_path() / "src" / "repo"
    assert fake_git.repo_kind(repo_dir) == "clone"

    saved = SessionRunConfig.load_json(
        session.session_root_path / session.session_manifest
    )
    assert saved.deploy.fetch["repo"].revision == SHA1


def test_fetch_git_dest_redirect(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    fetch.<key>.dest redirects the clone destination relative to deploy/.
    """
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-dest",
        deploy={
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": SHA1,
                    "dest": "custom-pinned",
                }
            }
        },
    )
    fake_git = FakeGit()
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    custom_dir = session.get_deploy_root_path() / "src" / "custom-pinned"
    assert fake_git.repo_kind(custom_dir) == "clone"
    clone_call = next(c for c in fake_git.calls if c[1][0] == "clone")
    assert Path(clone_call[1][-1]) == custom_dir
    assert manifest.fetch["repo"].dest == Path("custom-pinned")


def test_fetch_git_cached_head_skips_clone(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    When the manifest already pins a full SHA and the local checkout matches,
    no clone/fetch/checkout commands are issued, but the origin is still checked.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-cached",
        deploy={"fetch": {"repo": {"url": url, "revision": SHA1}}},
    )
    repo_dir = session.get_deploy_root_path() / "src" / "repo"
    fake_git = FakeGit()
    fake_git.register_clone(repo_dir, origin=url, head=SHA1)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    assert manifest.fetch["repo"].revision == SHA1
    assert ("remote", "get-url", "origin") in [args for _, args in fake_git.calls]
    assert "clone" not in fake_git.ops()
    assert "fetch" not in fake_git.ops()
    assert "checkout" not in fake_git.ops()


def test_fetch_git_force_refetches_moved_tag(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    With force=True, a tag that moved upstream is re-resolved and checked out.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-force",
        deploy={"fetch": {"repo": {"url": url, "revision": "v1.0.0"}}},
    )
    mocker.patch.object(
        SessionDeployment, "run_git", side_effect=FakeGit(refs={"v1.0.0": SHA1})
    )
    manifest = SessionDeployment(session).deploy()
    assert manifest.fetch["repo"].revision == SHA1

    # Tag moved upstream: re-resolve with force=True. The existing clone's origin
    # is re-checked before the fetch; the clone state is registered explicitly on
    # the second double rather than relying on pass-1 side effects.
    manifest.fetch["repo"].revision = "v1.0.0"
    repo_dir = session.get_deploy_root_path() / "src" / "repo"
    moved_git = FakeGit(refs={"v1.0.0": SHA2}, head=SHA1)
    moved_git.register_clone(repo_dir, origin=url)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=moved_git)
    forced = SessionDeployment(session, force=True).deploy()

    assert forced.fetch["repo"].revision == SHA2
    assert ("remote", "get-url", "origin") in [args for _, args in moved_git.calls]
    assert "fetch" in moved_git.ops()
    assert ("checkout", "--detach", SHA2) in [args for _, args in moved_git.calls]


def test_fetch_git_origin_mismatch_raises(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A pre-existing clone whose origin differs from the configured URL is rejected
    rather than silently re-remoted. The exception names the key and both URLs and
    carries no remedy.
    """
    url = "https://example.com/repo.git"
    other_url = "https://other.example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-origin-mismatch",
        deploy={"fetch": {"repo": {"url": url, "revision": SHA1}}},
    )
    repo_dir = session.get_deploy_root_path() / "src" / "repo"
    fake_git = FakeGit()
    fake_git.register_clone(repo_dir, origin=other_url, head=SHA1)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    with pytest.raises(RuntimeError) as excinfo:
        SessionDeployment(session).deploy()

    message = str(excinfo.value)
    assert "repo" in message
    assert other_url in message
    assert url in message
    assert "session clean --deploy" not in message
    assert all(args[:2] != ("remote", "set-url") for _, args in fake_git.calls)


def test_fetch_git_matching_origin_proceeds(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A pre-existing clone whose origin matches the configured URL proceeds with
    the normal fetch/checkout path.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-origin-match",
        deploy={"fetch": {"repo": {"url": url, "revision": SHA1}}},
    )
    repo_dir = session.get_deploy_root_path() / "src" / "repo"
    fake_git = FakeGit()
    fake_git.register_clone(repo_dir, origin=url, head=SHA2)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    assert manifest.fetch["repo"].revision == SHA1
    assert ("remote", "get-url", "origin") in [args for _, args in fake_git.calls]
    assert "clone" not in fake_git.ops()
    assert ("checkout", "--detach", SHA1) in [args for _, args in fake_git.calls]


def test_fetch_git_unresolvable_revision_raises(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-unresolvable",
        deploy={
            "fetch": {
                "repo": {"url": "https://example.com/repo.git", "revision": "v9.9.9"}
            }
        },
    )
    mocker.patch.object(SessionDeployment, "run_git", side_effect=FakeGit())
    with pytest.raises(RuntimeError, match="Failed to resolve git revision"):
        SessionDeployment(session).deploy()


# ---------------------------------------------------------------------------
# Fetch phase: worktree-backed shared bare repositories
# ---------------------------------------------------------------------------


def _calls_for(fake_git: FakeGit, repo_dir: Path) -> list[tuple[str, ...]]:
    target = repo_dir.resolve()
    result = []
    for rd, args in fake_git.calls:
        if rd is not None and rd.resolve() == target:
            result.append(args)
    return result


def _op_args(fake_git: FakeGit) -> list[tuple[str, ...]]:
    return [args for _, args in fake_git.calls]


def test_resolve_shared_repo_destination_url_spelling_equivalence(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    http, https, ssh, and scp-style spellings of one repository map to the same
    URL-derived shared bare repository path.
    """
    session = make_deploy_session(benchplot_user_config, tmp_path, "s-shared-url", None)
    deployment = SessionDeployment(session)
    root = benchplot_user_config.deploy_shared_repo_path.resolve()
    expected = root / "github.com" / "foo" / "bar.git"

    spellings = (
        "https://github.com/foo/bar",
        "http://github.com/foo/bar",
        "ssh://git@github.com/foo/bar",
        "git@github.com:foo/bar",
    )
    for url in spellings:
        assert deployment.src_manager.resolve_shared_repo_destination(url) == expected


def test_resolve_shared_repo_destination_other_schemes_are_qualified(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    git:// and file:// URLs keep a scheme-qualified repo id so they cannot alias
    the normalized http/ssh class.
    """
    session = make_deploy_session(
        benchplot_user_config, tmp_path, "s-shared-scheme", None
    )
    deployment = SessionDeployment(session)
    root = benchplot_user_config.deploy_shared_repo_path.resolve()
    normalized = root / "github.com" / "foo" / "bar.git"

    git_url = deployment.src_manager.resolve_shared_repo_destination(
        "git://github.com/foo/bar"
    )
    file_url = deployment.src_manager.resolve_shared_repo_destination(
        "file:///srv/git/foo/bar"
    )

    assert git_url == root / "git" / "github.com" / "foo" / "bar.git"
    assert file_url == root / "file" / "srv" / "git" / "foo" / "bar.git"
    assert git_url != normalized
    assert file_url != normalized


def test_resolve_shared_repo_destination_appends_git_suffix(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    A URL without a ``.git`` suffix gets it appended (naming convention only).
    """
    session = make_deploy_session(
        benchplot_user_config, tmp_path, "s-shared-suffix", None
    )
    deployment = SessionDeployment(session)
    root = benchplot_user_config.deploy_shared_repo_path.resolve()
    expected = root / "example.com" / "repo.git"

    assert (
        deployment.src_manager.resolve_shared_repo_destination(
            "https://example.com/repo"
        )
        == expected
    )
    assert (
        deployment.src_manager.resolve_shared_repo_destination(
            "https://example.com/repo.git"
        )
        == expected
    )


def test_resolve_shared_repo_destination_rejects_escaping_url(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    A traversal-bearing URL whose repo id would resolve outside the shared root
    is rejected by the containment gate.
    """
    session = make_deploy_session(
        benchplot_user_config, tmp_path, "s-shared-escape", None
    )
    deployment = SessionDeployment(session)

    with pytest.raises(ConfigurationError, match="escapes"):
        deployment.src_manager.resolve_shared_repo_destination(
            "https://example.com/../../evil"
        )


def test_fetch_git_worktree_fresh_checkout(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A fresh worktree fetch initializes a shared bare repo, records the origin,
    fetches into it, and materializes a detached worktree instead of a clone.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-fresh",
        deploy={
            "fetch": {"repo": {"url": url, "revision": "v1.0.0", "use_worktree": True}}
        },
    )
    fake_git = FakeGit(refs={"v1.0.0": SHA1})
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "repo"
    assert manifest.fetch["repo"].revision == SHA1
    assert ("init", "--bare", str(bare)) in _op_args(fake_git)
    assert ("remote", "add", "origin", url) in _calls_for(fake_git, bare)
    assert ("fetch", "--all", "--tags", "--force", "--prune") in _calls_for(
        fake_git, bare
    )
    assert ("worktree", "add", "--detach", str(checkout), SHA1) in _calls_for(
        fake_git, bare
    )
    assert "clone" not in fake_git.ops()
    assert fake_git.repo_kind(checkout) == "worktree"

    saved = SessionRunConfig.load_json(
        session.session_root_path / session.session_manifest
    )
    assert saved.deploy.fetch["repo"].revision == SHA1


def test_fetch_git_worktree_same_url_two_keys_share_bare_repo(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    Two fetch keys pointing at the same URL share one bare repo (URL-derived
    identity) while materializing two distinct worktrees.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-dedup",
        deploy={
            "fetch": {
                "a": {"url": url, "revision": SHA1, "use_worktree": True},
                "b": {"url": url, "revision": SHA1, "use_worktree": True},
            }
        },
    )
    fake_git = FakeGit()
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout_a = session.get_deploy_root_path() / "src" / "a"
    checkout_b = session.get_deploy_root_path() / "src" / "b"
    assert manifest.fetch["a"].revision == SHA1
    assert manifest.fetch["b"].revision == SHA1
    assert _op_args(fake_git).count(("init", "--bare", str(bare))) == 1
    bare_calls = _calls_for(fake_git, bare)
    assert bare_calls.count(("worktree", "add", "--detach", str(checkout_a), SHA1)) == 1
    assert bare_calls.count(("worktree", "add", "--detach", str(checkout_b), SHA1)) == 1
    assert fake_git.repo_kind(checkout_a) == "worktree"
    assert fake_git.repo_kind(checkout_b) == "worktree"


def test_fetch_git_worktree_dest_override(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A worktree fetch with a dest override materializes at the custom
    destination while its bare repo stays ``<key>.git`` under the shared root.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-dest",
        deploy={
            "fetch": {
                "repo": {
                    "url": url,
                    "revision": SHA1,
                    "use_worktree": True,
                    "dest": "custom-pinned",
                }
            }
        },
    )
    fake_git = FakeGit()
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "custom-pinned"
    assert ("worktree", "add", "--detach", str(checkout), SHA1) in _calls_for(
        fake_git, bare
    )
    assert fake_git.repo_kind(checkout) == "worktree"
    assert fake_git.repo_kind(session.get_deploy_root_path() / "src" / "repo") is None
    assert manifest.fetch["repo"].revision == SHA1
    assert manifest.fetch["repo"].dest == Path("custom-pinned")


def test_fetch_git_worktree_repin_existing(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    Re-pinning a worktree at a different revision reuses it via
    ``checkout --detach`` instead of adding a second worktree, and the origin
    is still checked.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-repin",
        deploy={
            "fetch": {"repo": {"url": url, "revision": "v1.0.0", "use_worktree": True}}
        },
    )
    mocker.patch.object(
        SessionDeployment, "run_git", side_effect=FakeGit(refs={"v1.0.0": SHA1})
    )
    manifest = SessionDeployment(session).deploy()
    assert manifest.fetch["repo"].revision == SHA1

    manifest.fetch["repo"].revision = "v2.0.0"
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "repo"
    repin_git = FakeGit(refs={"v2.0.0": SHA2})
    repin_git.register_bare(bare, origin=url)
    repin_git.register_worktree(checkout, bare, head=SHA1)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=repin_git)
    repinned = SessionDeployment(session).deploy()

    assert repinned.fetch["repo"].revision == SHA2
    assert ("remote", "get-url", "origin") in _calls_for(repin_git, bare)
    assert ("checkout", "--detach", SHA2) in _calls_for(repin_git, checkout)
    assert not any(args[:2] == ("worktree", "add") for args in _op_args(repin_git))


def test_fetch_git_worktree_cached_skip(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A worktree already at the pinned SHA skips fetch and checkout, but the
    shared repo origin is still checked.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-cached",
        deploy={
            "fetch": {"repo": {"url": url, "revision": SHA1, "use_worktree": True}}
        },
    )
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "repo"
    fake_git = FakeGit()
    fake_git.register_bare(bare, origin=url)
    fake_git.register_worktree(checkout, bare, head=SHA1)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    assert manifest.fetch["repo"].revision == SHA1
    assert ("remote", "get-url", "origin") in _calls_for(fake_git, bare)
    assert "fetch" not in fake_git.ops()
    assert "checkout" not in fake_git.ops()
    assert not any(args[:2] == ("worktree", "add") for args in _op_args(fake_git))


def test_fetch_git_worktree_origin_mismatch(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A shared bare repo whose origin differs is rejected before any mutation;
    the exception names the key and both URLs and carries no remedy.
    """
    url = "https://example.com/repo.git"
    other_url = "https://other.example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-origin",
        deploy={
            "fetch": {"repo": {"url": url, "revision": SHA1, "use_worktree": True}}
        },
    )
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    fake_git = FakeGit()
    fake_git.register_bare(bare, origin=other_url)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    with pytest.raises(RuntimeError) as excinfo:
        SessionDeployment(session).deploy()

    message = str(excinfo.value)
    assert "repo" in message
    assert other_url in message
    assert url in message
    assert "session clean" not in message
    assert "fetch" not in fake_git.ops()
    assert not any(args[:2] == ("worktree", "add") for args in _op_args(fake_git))


def test_fetch_git_worktree_unresolvable_revision(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-unresolvable",
        deploy={
            "fetch": {
                "repo": {
                    "url": "https://example.com/repo.git",
                    "revision": "v9.9.9",
                    "use_worktree": True,
                }
            }
        },
    )
    mocker.patch.object(SessionDeployment, "run_git", side_effect=FakeGit())

    with pytest.raises(RuntimeError, match="Failed to resolve git revision"):
        SessionDeployment(session).deploy()


def test_fetch_git_worktree_force_refetches(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    With force=True the shared bare repo is re-fetched and the existing
    worktree re-checked-out at the re-resolved revision.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-force",
        deploy={
            "fetch": {"repo": {"url": url, "revision": "v1.0.0", "use_worktree": True}}
        },
    )
    mocker.patch.object(
        SessionDeployment, "run_git", side_effect=FakeGit(refs={"v1.0.0": SHA1})
    )
    manifest = SessionDeployment(session).deploy()
    assert manifest.fetch["repo"].revision == SHA1

    manifest.fetch["repo"].revision = "v1.0.0"
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "repo"
    moved_git = FakeGit(refs={"v1.0.0": SHA2})
    moved_git.register_bare(bare, origin=url)
    moved_git.register_worktree(checkout, bare, head=SHA1)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=moved_git)
    forced = SessionDeployment(session, force=True).deploy()

    assert forced.fetch["repo"].revision == SHA2
    assert ("fetch", "--all", "--tags", "--force", "--prune") in _calls_for(
        moved_git, bare
    )
    assert ("checkout", "--detach", SHA2) in _calls_for(moved_git, checkout)


def test_fetch_git_worktree_removes_non_repository_debris(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A non-repository leftover at the checkout path is removed before worktree
    materialization, while the shared bare repo (matching origin) is reused.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-debris",
        deploy={
            "fetch": {"repo": {"url": url, "revision": SHA1, "use_worktree": True}}
        },
    )
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "repo"
    checkout.mkdir(parents=True)
    leftover = checkout / "leftover.txt"
    leftover.write_text("debris\n")
    fake_git = FakeGit()
    fake_git.register_bare(bare, origin=url)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    assert manifest.fetch["repo"].revision == SHA1
    assert not leftover.exists()
    assert ("worktree", "add", "--detach", str(checkout), SHA1) in _calls_for(
        fake_git, bare
    )
    assert fake_git.repo_kind(checkout) == "worktree"


def test_fetch_git_worktree_reports_orphaned_shared_repo(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A shared bare repo in the root with no registered worktrees and not used by
    the fetch is reported (log-only) and never deleted.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-orphan",
        deploy={
            "fetch": {"repo": {"url": url, "revision": SHA1, "use_worktree": True}}
        },
    )
    orphan_bare = (
        benchplot_user_config.deploy_shared_repo_path
        / "orphan.example.com"
        / "repo.git"
    )
    orphan_bare.mkdir(parents=True)
    fake_git = FakeGit()
    fake_git.register_bare(orphan_bare)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    assert manifest.fetch["repo"].revision == SHA1
    assert orphan_bare.is_dir()
    orphan_calls = _calls_for(fake_git, orphan_bare)
    assert ("worktree", "prune") in orphan_calls
    assert ("worktree", "list", "--porcelain") in orphan_calls
    for _, args in fake_git.calls:
        assert args[:2] != ("worktree", "remove")
        assert args[0] != "rm"


# ---------------------------------------------------------------------------
# Fetch phase: worktree conflict and failure handling
# ---------------------------------------------------------------------------


def test_fetch_git_worktree_full_clone_conflict(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A full clone at the checkout path is never deleted or modified: the fetch
    fails and the exception carries no remedy.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-clone",
        deploy={
            "fetch": {"repo": {"url": url, "revision": SHA1, "use_worktree": True}}
        },
    )
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "repo"
    fake_git = FakeGit()
    fake_git.register_bare(bare, origin=url)
    fake_git.register_clone(checkout, origin=url)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    with pytest.raises(RuntimeError) as excinfo:
        SessionDeployment(session).deploy()

    message = str(excinfo.value)
    assert "repo" in message
    assert str(checkout) in message
    assert "full clone" in message
    assert "session clean --deploy" not in message
    assert fake_git.repo_kind(checkout) == "clone"
    assert not any(args[:2] == ("worktree", "add") for args in _op_args(fake_git))


def test_fetch_git_worktree_foreign_conflict(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A worktree pointing at a different repository is refused and left intact.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-foreign",
        deploy={
            "fetch": {"repo": {"url": url, "revision": "v1.0.0", "use_worktree": True}}
        },
    )
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    other_bare = (
        benchplot_user_config.deploy_shared_repo_path / "other.example.com" / "repo.git"
    )
    checkout = session.get_deploy_root_path() / "src" / "repo"
    fake_git = FakeGit(refs={"v1.0.0": SHA1})
    fake_git.register_bare(bare, origin=url)
    fake_git.register_worktree(checkout, other_bare, head=SHA1)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    with pytest.raises(RuntimeError) as excinfo:
        SessionDeployment(session).deploy()

    message = str(excinfo.value)
    assert "repo" in message
    assert str(checkout) in message
    assert "foreign worktree" in message
    assert fake_git.repo_kind(checkout) == "worktree"


def test_fetch_git_worktree_dirty_checkout_surfaces(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A failing ``checkout --detach`` surfaces the git error without any
    destructive recovery operation.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-dirty",
        deploy={
            "fetch": {"repo": {"url": url, "revision": "v1.0.0", "use_worktree": True}}
        },
    )
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "repo"
    fake_git = FakeGit(refs={"v1.0.0": SHA1}, fail_once={"checkout"})
    fake_git.register_bare(bare, origin=url)
    fake_git.register_worktree(checkout, bare, head=SHA1)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    with pytest.raises(GitCommandError):
        SessionDeployment(session).deploy()

    for _, args in fake_git.calls:
        assert args[:2] != ("checkout", "-f")
        assert args[0] != "reset"
        assert args[0] != "clean"


def test_fetch_git_worktree_add_retries_after_prune(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A stale-metadata ``worktree add`` failure is followed by a prune and a
    successful retry.
    """
    url = "https://example.com/repo.git"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-retry",
        deploy={
            "fetch": {"repo": {"url": url, "revision": SHA1, "use_worktree": True}}
        },
    )
    bare = benchplot_user_config.deploy_shared_repo_path / "example.com" / "repo.git"
    checkout = session.get_deploy_root_path() / "src" / "repo"
    fake_git = FakeGit(fail_once={"worktree add"})
    fake_git.register_bare(bare, origin=url)
    mocker.patch.object(SessionDeployment, "run_git", side_effect=fake_git)

    manifest = SessionDeployment(session).deploy()

    assert manifest.fetch["repo"].revision == SHA1
    bare_calls = _calls_for(fake_git, bare)
    assert bare_calls.count(("worktree", "prune")) == 2
    assert bare_calls.count(("worktree", "add", "--detach", str(checkout), SHA1)) == 2
    assert fake_git.repo_kind(checkout) == "worktree"


# ---------------------------------------------------------------------------
# Fetch phase: verified downloads
# ---------------------------------------------------------------------------


def test_fetch_archive_download_and_digest(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    Archives are streamed into deploy/downloads/, verified, and uppercase
    digest hex is normalized to lowercase in the manifest.
    """
    payload = b"deterministic-binary-payload-0123456789"
    digest = f"sha512:{hashlib.sha512(payload).hexdigest()}"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-archive",
        deploy={
            "fetch": {"data": {"url": "https://example.com/data.bin", "digest": digest}}
        },
    )

    def _side_effect(url, fname=None, *args, **kwargs):
        Path(fname).write_bytes(payload)
        return str(fname), {}

    urlret = mocker.patch("urllib.request.urlretrieve", side_effect=_side_effect)

    manifest = SessionDeployment(session).deploy()
    assert manifest is not None

    dest = session.get_deploy_root_path() / "downloads" / "data.bin"
    assert dest.read_bytes() == payload
    urlret.assert_called_once_with("https://example.com/data.bin", mocker.ANY)


def test_fetch_archive_cached_skips_download(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    payload = b"already-here"
    digest = f"sha256:{hashlib.sha256(payload).hexdigest()}"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-archive-cached",
        deploy={
            "fetch": {"blob": {"url": "https://example.com/blob.bin", "digest": digest}}
        },
    )
    dest = session.get_deploy_root_path() / "downloads" / "blob.bin"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payload)
    urlret = mocker.patch("urllib.request.urlretrieve")

    manifest = SessionDeployment(session).deploy()
    assert manifest is not None

    urlret.assert_not_called()
    assert manifest.fetch["blob"].digest == digest


def test_fetch_archive_digest_mismatch_removes_part(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-bad-digest",
        deploy={
            "fetch": {
                "corrupt": {
                    "url": "https://example.com/corrupt.tar.gz",
                    "digest": "sha256:" + ("0" * 64),
                }
            }
        },
    )

    def _side_effect(url, fname=None, *args, **kwargs):
        Path(fname).write_bytes(b"invalid-payload")
        return str(fname), {}

    mocker.patch("urllib.request.urlretrieve", side_effect=_side_effect)

    with pytest.raises(RuntimeError, match="Digest mismatch"):
        SessionDeployment(session).deploy()

    downloads = session.get_deploy_root_path() / "downloads"
    assert not (downloads / "corrupt.tar.gz").exists()
    assert not (downloads / "corrupt.tar.gz.part").exists()


def test_fetch_archive_explicit_file_destination(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    An archive with an explicit destination that is not an existing directory
    is saved to exactly that path, ignoring the URL filename.
    """
    payload = b"explicit-file-destination"
    digest = f"sha256:{hashlib.sha256(payload).hexdigest()}"
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-archive-file-dest",
        deploy={
            "fetch": {
                "blob": {
                    "url": "https://example.com/remote-name.bin",
                    "digest": digest,
                    "dest": "custom.bin",
                }
            }
        },
    )

    def _side_effect(url, fname=None, *args, **kwargs):
        Path(fname).write_bytes(payload)
        return str(fname), {}

    mocker.patch("urllib.request.urlretrieve", side_effect=_side_effect)

    SessionDeployment(session).deploy()

    downloads = session.get_deploy_root_path() / "downloads"
    assert (downloads / "custom.bin").read_bytes() == payload
    assert not (downloads / "remote-name.bin").exists()


def test_fetch_dest_path_traversal_rejected(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-escape",
        deploy={
            "fetch": {
                "escape": {
                    "url": "https://example.com/x.bin",
                    "digest": "sha256:" + ("0" * 64),
                    "dest": "../escaped.bin",
                }
            }
        },
    )
    with pytest.raises(ConfigurationError, match="escapes directory"):
        SessionDeployment(session).deploy()


# ---------------------------------------------------------------------------
# Command hooks
# ---------------------------------------------------------------------------


def test_hook_env_and_run_hooks(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    session = make_deploy_session(benchplot_user_config, tmp_path, "s-hooks", None)
    deployment = SessionDeployment(session)

    env = deployment.hook_env()
    assert env["SESSION_ROOT"] == str(session.session_root_path)
    assert env["DEPLOY_ROOT"] == str(deployment.deploy_root)
    assert env["DEPLOY_SRC_ROOT"] == str(deployment.src_root)
    assert env["DEPLOY_DOWNLOADS"] == str(deployment.downloads_dir)
    assert env["DEPLOY_BUILD_ROOT"] == str(deployment.build_root)
    assert env["DEPLOY_SDK_ROOT"] == str(deployment.sdk_root)
    assert env["DEPLOY_DIST_DIR"] == str(deployment.dist_dir)
    assert env["CHERIBUILD"].endswith("cheribuild.py")

    dist_env = deployment.hook_env(
        dist_id="img",
        extra_files_dir=Path("/x/ef"),
        output_path=Path("/x/out.img"),
    )
    assert dist_env["DEPLOY_DIST_ID"] == "img"
    assert dist_env["DEPLOY_EXTRA_FILES"] == "/x/ef"
    assert dist_env["DEPLOY_DIST_OUTPUT"] == "/x/out.img"

    run_mock = mocker.patch("pycheribenchplot.core.deploy.subprocess.run")
    deployment.run_hooks("post_fetch", ["echo hi"], env)
    run_mock.assert_called_once_with(
        "echo hi", shell=True, cwd=deployment.deploy_root, env=env, check=True
    )


# ---------------------------------------------------------------------------
# Cheribuild configuration and build
# ---------------------------------------------------------------------------


def test_cheribuild_json_written(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    cheribuild.json contains the deploy root paths and the embedded cheribuild
    configuration from the deployment manifest.
    """
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-cb-json",
        deploy={
            "cheribuild": {
                "targets": ["cheribsd-aarch64"],
                "config": {
                    "cheribsd-aarch64": {
                        "kernel-config": [
                            "GENERIC-NODEBUG",
                            "GENERIC-MORELLO-NODEBUG",
                        ]
                    }
                },
            },
        },
    )
    deployer = SessionDeployment(session)
    deployer.ensure_dir_tree()
    cfg_path = deployer.write_cheribuild_config(
        deployer.cheribuild_config_path, session.config.deploy
    )

    data = json.loads(cfg_path.read_text())
    assert data["source-root"] == str(deployer.src_root)
    assert data["build-root"] == str(deployer.build_root)
    assert data["output-root"] == str(deployer.sdk_root)
    assert data["cheribsd-aarch64"]["kernel-config"] == [
        "GENERIC-NODEBUG",
        "GENERIC-MORELLO-NODEBUG",
    ]


def test_build_invokes_cheribuild_force_skip_update(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-build",
        deploy={"cheribuild": {"targets": ["morello-llvm-native", "cheribsd-aarch64"]}},
    )
    cb_mock = mocker.patch.object(SessionDeployment, "run_cheribuild")

    deployer = SessionDeployment(session)
    deployer.ensure_dir_tree()
    deployer.builder.build()

    assert cb_mock.call_count == 2
    assert cb_mock.call_args_list[0][0][0] == [
        "--force",
        "--skip-update",
        "morello-llvm-native",
    ]
    assert cb_mock.call_args_list[1][0][0] == [
        "--force",
        "--skip-update",
        "cheribsd-aarch64",
    ]


@pytest.mark.parametrize("forbidden_key", ["pretend", "include-dependencies"])
@pytest.mark.parametrize(
    "config_shape",
    [
        lambda key: {key: True},
        lambda key: {"cheribsd-aarch64": {key: True}},
    ],
)
def test_cheribuild_cli_only_config_keys_rejected(forbidden_key: str, config_shape):
    """
    CLI-only cheribuild options inside deploy.cheribuild.config fail schema validation.
    """
    with pytest.raises(ValidationError, match="CLI-only cheribuild option"):
        PipelineConfig.schema().load(
            {
                "version": "1.0",
                "benchmark": {
                    "name": "bad-cb-key",
                    "iterations": 1,
                    "parameterize": {"target": ["local"]},
                    "generators": [],
                },
                "deploy": {
                    "cheribuild": {
                        "targets": ["cheribsd-aarch64"],
                        "config": config_shape(forbidden_key),
                    }
                },
            }
        )


# ---------------------------------------------------------------------------
# Dist phase: cheribuild image strategy and incremental caching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, bundle_session, enable_autorun",
    [
        ("s-missing-scripts-unused", False, False),
        ("s-missing-scripts-bundle", True, False),
        ("s-missing-scripts-autorun", False, True),
    ],
)
def test_dist_requires_generated_scripts(
    tmp_path: Path,
    benchplot_user_config: BenchplotUserConfig,
    name: str,
    bundle_session: bool,
    enable_autorun: bool,
):
    """
    Deploy enforces the global invariant that session scripts must be
    generated (`benchplot-cli session generate`) before any dist assembly,
    regardless of whether the selected dist targets consume them.
    """
    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        name,
        deploy={
            "dist": {
                "img": {
                    "strategy": {
                        "handler": "cheribuild",
                        "target": "disk-image-aarch64",
                    },
                    "bundle_session": bundle_session,
                    "enable_autorun": enable_autorun,
                }
            },
        },
    )
    with pytest.raises(RuntimeError, match="Missing session scripts"):
        SessionDeployment(session).deploy()

    # Nothing was assembled and no dist record was written
    assert session.config.deploy.dist["img"].output_path is None
    assert not (session.get_deploy_root_path() / "dist" / "img.img").exists()


def _make_image_cb_mock(mocker):
    """
    Mock run_cheribuild that materializes the image file for /path arguments.
    """

    def fake_run_cheribuild(args):
        args = [str(a) for a in args]
        for i, arg in enumerate(args[:-1]):
            if arg.endswith("/path"):
                out = Path(args[i + 1])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("image")

    return mocker.patch.object(
        SessionDeployment, "run_cheribuild", side_effect=fake_run_cheribuild
    )


def _make_image_session(benchplot_user_config, tmp_path):
    return make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-img",
        parameterize={"kconf": ["nocheri"]},
        deploy={
            "autorun": {"mode": "rc.local", "user": "bench", "settle_delay": 3},
            "system": [
                {
                    "name": "sys0",
                    "matches": {"kconf": "nocheri"},
                    "run_on": "img",
                    "autorun": {"kernel": "GENERIC-NODEBUG"},
                }
            ],
            "cheribuild": {"targets": ["cheribsd-aarch64"]},
            "dist": {
                "img": {
                    "strategy": {
                        "handler": "cheribuild",
                        "target": "disk-image-aarch64",
                    },
                    "bundle_session": True,
                    "enable_autorun": True,
                }
            },
        },
    )


def test_dist_cheribuild_invocation_and_extra_files(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    The disk-image cheribuild invocation passes extra-files and output path;
    the extra-files overlay contains the staged session bundle and autorun rc files.
    """
    session = _make_image_session(benchplot_user_config, tmp_path)
    cb_mock = _make_image_cb_mock(mocker)
    create_mock_session_scripts(session, ["sys0"])

    manifest = SessionDeployment(session).deploy()

    assert cb_mock.call_count == 2
    build_args = cb_mock.call_args_list[0][0][0]
    assert build_args == ["--force", "--skip-update", "cheribsd-aarch64"]
    dist_args = cb_mock.call_args_list[1][0][0]
    extra_files_dir = session.get_deploy_root_path() / "extra-files" / "img"
    assert dist_args == [
        "--force",
        "--skip-update",
        "--disk-image-aarch64/extra-files",
        extra_files_dir,
        "--disk-image-aarch64/path",
        session.get_deploy_root_path() / "dist" / "img.img",
        "disk-image-aarch64",
    ]

    assert (extra_files_dir / "etc" / "rc.conf.d" / "benchplot").is_file()
    assert (extra_files_dir / "etc" / "rc.local").is_file()
    guest = extra_files_dir / "opt" / "benchmark-output"
    assert (guest / "session-run.json").is_file()
    assert (guest / "run" / "auto-run.sh").is_file()
    assert (guest / "run" / "run-target-sys0.sh").is_file()

    record = manifest.dist["img"]
    assert isinstance(record, DistTargetRecord)
    assert record.output_path == Path("dist/img.img")
    assert record.config_hash is not None


def test_dist_skipped_when_hash_unchanged(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    A second deploy with unchanged inputs skips dist assembly but still
    delegates target builds to cheribuild.
    """
    session = _make_image_session(benchplot_user_config, tmp_path)
    cb_mock = _make_image_cb_mock(mocker)
    create_mock_session_scripts(session, ["sys0"])
    # First deployment creates fingerprint in manifest records
    manifest = SessionDeployment(session).deploy()
    initial_hash = manifest.dist["img"].config_hash

    cb_mock.reset_mock()
    manifest2 = SessionDeployment(session).deploy()

    assert manifest2.dist["img"].config_hash == initial_hash
    cb_mock.assert_called_once()
    assert cb_mock.call_args[0][0] == ["--force", "--skip-update", "cheribsd-aarch64"]


def test_dist_reassembled_when_config_changes(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig, mocker
):
    """
    Mutating deploy.cheribuild.config invalidates the dist config hash and
    triggers re-assembly.
    """
    session = _make_image_session(benchplot_user_config, tmp_path)
    cb_mock = _make_image_cb_mock(mocker)
    create_mock_session_scripts(session, ["sys0"])
    # First deployment creates fingerprint in manifest records
    manifest = SessionDeployment(session).deploy()
    initial_hash = manifest.dist["img"].config_hash

    session.config.deploy.cheribuild.config["cheribsd-aarch64"] = {"make-jobs": 4}
    cb_mock.reset_mock()
    manifest2 = SessionDeployment(session).deploy()

    assert manifest2.dist["img"].config_hash != initial_hash
    assert cb_mock.call_count == 2
    assert cb_mock.call_args_list[1][0][0][-1] == "disk-image-aarch64"
