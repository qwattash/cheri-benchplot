"""
End-to-end deployment integration test using real local git repositories,
real archives, and real bsdtar. No cheribuild targets are involved.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pycheribenchplot.core.config import (
    BenchplotUserConfig,
    DeployManifest,
    PipelineConfig,
)
from pycheribenchplot.core.deploy import SessionDeployment
from pycheribenchplot.core.session import Session
from .util.deploy import (
    create_mock_bsd_rootfs,
    extract_tar,
    init_git_repo,
    make_deploy_session,
    make_tar_gz,
)
from .util.session import benchplot_user_config


def _git_output(repo: Path, *args: str) -> str:
    """
    Run git plumbing in ``repo`` and return its stripped stdout.
    """
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _shared_repo_path(shared_root: Path, url: str) -> Path:
    """
    URL-derived shared bare repository path for a ``file://`` fetch URL,
    mirroring production's decision-17 mapping (scheme-qualified first segment).
    """
    upstream = url.removeprefix("file://").lstrip("/")
    return shared_root / f"file/{upstream}.git"


def _update_pipeline(name: str, deploy: dict) -> PipelineConfig:
    """
    Candidate pipeline for ``Session.update`` matching a session built by
    ``make_deploy_session`` (same benchmark name and parameterization) with the
    given ``deploy`` block.
    """
    raw = {
        "version": "1.0",
        "benchmark": {
            "name": name,
            "iterations": 1,
            "parameterize": {"target": ["local"]},
            "generators": [],
        },
        "deploy": deploy,
    }
    return PipelineConfig.schema().load(raw)


@pytest.mark.slow
def test_deploy_end_to_end_local(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    Full fetch -> dist pipeline against local file:// sources: revisions are
    pinned and persisted, the rootfs archive contains the staged overlay, and
    re-deploying a session reloaded from session-run.json skips all fetch and
    dist work even with the upstream sources removed.
    """
    upstream = tmp_path / "upstream-repo"
    sha1, _ = init_git_repo(upstream)
    helper = tmp_path / "helper-repo"
    helper_sha1, _ = init_git_repo(helper)
    tar_path = tmp_path / "payload.tar.gz"
    tar_digest = make_tar_gz(tar_path, {"data.txt": "payload\n"})
    rootfs_dir = tmp_path / "mock-rootfs"
    create_mock_bsd_rootfs(rootfs_dir)
    marker = tmp_path / "post-dist.log"

    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-e2e",
        parameterize={"kconf": ["nocheri"]},
        deploy={
            "autorun": {"mode": "rc.local"},
            "system": [
                {
                    "name": "sys0",
                    "matches": {"kconf": "nocheri"},
                    "run_on": "rootfs-tar",
                    "autorun": {"kernel": "GENERIC-NODEBUG"},
                }
            ],
            "fetch": {
                "tagged": {"url": f"file://{upstream}", "revision": "v1.0.0"},
                "helper": {
                    "url": f"file://{helper}",
                    "revision": helper_sha1,
                    "dest": "src/helper-custom",
                },
                "payload": {"url": f"file://{tar_path}", "digest": tar_digest},
            },
            "dist": {
                "rootfs-tar": {
                    "strategy": {
                        "handler": "bsd-rootfs-archive",
                        "target": str(rootfs_dir),
                    },
                    "bundle_session": True,
                    "command_hooks": {
                        "pre_dist": [
                            "mkdir -p $DEPLOY_EXTRA_FILES/usr/payload",
                            "tar -xf $DEPLOY_DOWNLOADS/payload.tar.gz -C $DEPLOY_EXTRA_FILES/usr/payload",
                        ],
                        "post_dist": [f'echo done >> "{marker}"'],
                    },
                }
            },
        },
    )

    manifest = SessionDeployment(session).deploy()
    assert manifest is not None
    assert isinstance(manifest, DeployManifest)

    # Pinned revisions persisted to session-run.json
    raw = json.loads((session.session_root_path / session.session_manifest).read_text())
    assert raw["deploy"]["fetch"]["tagged"]["revision"] == sha1
    assert raw["deploy"]["fetch"]["helper"]["revision"] == helper_sha1
    assert raw["deploy"]["fetch"]["payload"]["digest"] == tar_digest
    assert raw["deploy"]["dist"]["rootfs-tar"]["config_hash"]
    assert marker.read_text() == "done\n"

    # Real clone + detached checkout content
    deploy_root = session.get_deploy_root_path()
    assert (deploy_root / "src" / "tagged" / "README.md").read_text() == "rev 1\n"
    assert (deploy_root / "src" / "helper-custom" / "README.md").read_text() == (
        "rev 1\n"
    )

    # Archive contents: preserved METALOG files, autorun overlay, session bundle,
    # and pre_dist-unpacked payload
    archive = deploy_root / "dist" / "rootfs-tar.tar.zst"
    extracted = extract_tar(archive, tmp_path / "extracted")
    assert (extracted / "etc" / "rc.conf").read_text() == (
        'ifconfig_DEFAULT="DHCP"\nsshd_enable="YES"\n'
    )
    assert (extracted / "etc" / "rc.conf.d" / "benchplot").is_file()
    assert (extracted / "etc" / "rc.local").is_file()
    guest = extracted / "opt" / "benchmark-output"
    assert (guest / "session-run.json").is_file()
    assert (guest / "run" / "auto-run.sh").is_file()
    assert (guest / "run" / "run-target-sys0.sh").is_file()
    assert (extracted / "usr" / "payload" / "data.txt").read_text() == "payload\n"

    # Reload from session-run.json with all upstream sources removed:
    # fetch cache and dist cache must make the re-deploy fully offline.
    upstream.rename(tmp_path / "upstream-repo.bak")
    helper.rename(tmp_path / "helper-repo.bak")
    tar_path.rename(tmp_path / "payload.tar.gz.bak")
    marker.unlink()

    reloaded = Session.from_path(benchplot_user_config, session.session_root_path)
    assert reloaded is not None
    assert isinstance(reloaded.config.deploy, DeployManifest)
    manifest2 = SessionDeployment(reloaded).deploy()
    assert manifest2 is not None
    assert not marker.exists()  # dist was skipped: post_dist hook did not run
    assert (
        manifest2.dist["rootfs-tar"].config_hash
        == manifest.dist["rootfs-tar"].config_hash
    )


@pytest.mark.slow
def test_deploy_worktree_end_to_end_local(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    A worktree fetch against a local file:// upstream creates a shared bare
    repository and a detached worktree pinned at the tag; removing the upstream
    and re-deploying the reloaded session succeeds via the cached revision with
    the worktree HEAD unchanged.
    """
    upstream = tmp_path / "upstream-repo"
    sha1, _ = init_git_repo(upstream)
    url = f"file://{upstream}"

    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-e2e",
        deploy={
            "fetch": {
                "tagged": {
                    "url": url,
                    "revision": "v1.0.0",
                    "use_worktree": True,
                }
            }
        },
    )

    manifest = SessionDeployment(session).deploy()
    assert manifest is not None
    assert manifest.fetch["tagged"].revision == sha1

    raw = json.loads((session.session_root_path / session.session_manifest).read_text())
    assert raw["deploy"]["fetch"]["tagged"]["revision"] == sha1

    bare = _shared_repo_path(benchplot_user_config.deploy_shared_repo_path, url)
    checkout = session.get_deploy_root_path() / "src" / "tagged"
    assert bare.is_dir()
    assert _git_output(bare, "rev-parse", "--is-bare-repository") == "true"
    assert _git_output(checkout, "rev-parse", "HEAD") == sha1
    common_dir = Path(
        _git_output(checkout, "rev-parse", "--path-format=absolute", "--git-common-dir")
    )
    assert common_dir.resolve() == bare.resolve()
    assert (checkout / "README.md").read_text() == "rev 1\n"

    # Remove the upstream: the reloaded session re-deploys offline via the
    # cached revision and leaves the worktree HEAD untouched.
    shutil.rmtree(upstream)
    reloaded = Session.from_path(benchplot_user_config, session.session_root_path)
    assert reloaded is not None
    manifest2 = SessionDeployment(reloaded).deploy()
    assert manifest2 is not None
    assert manifest2.fetch["tagged"].revision == sha1
    assert _git_output(checkout, "rev-parse", "HEAD") == sha1


@pytest.mark.slow
def test_deploy_worktree_shared_repo_two_sessions(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    Two sessions over the same upstream share a single bare repository while
    each worktree is detached at its own pinned revision; the shared origin is
    never re-pointed.
    """
    upstream = tmp_path / "upstream-repo"
    sha1, sha2 = init_git_repo(upstream)
    url = f"file://{upstream}"
    shared_root = benchplot_user_config.deploy_shared_repo_path
    bare = _shared_repo_path(shared_root, url)

    session_a = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-shared-a",
        deploy={
            "fetch": {
                "shared": {"url": url, "revision": "v1.0.0", "use_worktree": True}
            }
        },
    )
    session_b = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-shared-b",
        deploy={
            "fetch": {"shared": {"url": url, "revision": sha2, "use_worktree": True}}
        },
    )

    manifest_a = SessionDeployment(session_a).deploy()
    manifest_b = SessionDeployment(session_b).deploy()
    assert manifest_a.fetch["shared"].revision == sha1
    assert manifest_b.fetch["shared"].revision == sha2

    # One shared bare repo, derived from the upstream URL, for both sessions.
    assert sorted(p.resolve() for p in shared_root.rglob("*.git")) == [bare.resolve()]
    assert _git_output(bare, "rev-parse", "--is-bare-repository") == "true"
    checkout_a = session_a.get_deploy_root_path() / "src" / "shared"
    checkout_b = session_b.get_deploy_root_path() / "src" / "shared"
    assert _git_output(checkout_a, "rev-parse", "HEAD") == sha1
    assert _git_output(checkout_b, "rev-parse", "HEAD") == sha2
    assert _git_output(bare, "remote", "get-url", "origin") == url


@pytest.mark.slow
def test_deploy_worktree_survives_session_deletion(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    A worktree rmtree'd with its session leaves stale admin metadata in the
    shared bare repo; a new session with the same key prunes it and re-creates
    the worktree successfully.
    """
    upstream = tmp_path / "upstream-repo"
    sha1, _ = init_git_repo(upstream)
    url = f"file://{upstream}"
    bare = _shared_repo_path(benchplot_user_config.deploy_shared_repo_path, url)

    session_a = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-del-a",
        deploy={
            "fetch": {
                "shared": {"url": url, "revision": "v1.0.0", "use_worktree": True}
            }
        },
    )
    SessionDeployment(session_a).deploy()
    checkout_a = session_a.get_deploy_root_path() / "src" / "shared"
    assert _git_output(checkout_a, "rev-parse", "HEAD") == sha1

    session_a.clean_all(clean_deploy=True)
    assert not checkout_a.exists()
    # The rmtree strands the worktree admin entry in the shared bare repo.
    assert str(checkout_a) in _git_output(bare, "worktree", "list", "--porcelain")

    session_b = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-del-b",
        deploy={
            "fetch": {
                "shared": {"url": url, "revision": "v1.0.0", "use_worktree": True}
            }
        },
    )
    manifest_b = SessionDeployment(session_b).deploy()
    assert manifest_b.fetch["shared"].revision == sha1
    checkout_b = session_b.get_deploy_root_path() / "src" / "shared"
    assert _git_output(checkout_b, "rev-parse", "HEAD") == sha1
    assert (checkout_b / "README.md").read_text() == "rev 1\n"


@pytest.mark.slow
def test_deploy_worktree_update_reremotes(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    ``session update`` is the supported re-remote path: re-pointing a fetch
    entry at a different upstream orphans the old checkout, and the next deploy
    materializes a fresh worktree from the new upstream's bare repo while the
    old bare repo is retained as an orphan.
    """
    upstream_a = tmp_path / "upstream-a"
    sha_a, _ = init_git_repo(upstream_a)
    upstream_b = tmp_path / "upstream-b"
    sha_b, _ = init_git_repo(upstream_b)
    url_a = f"file://{upstream_a}"
    url_b = f"file://{upstream_b}"
    shared_root = benchplot_user_config.deploy_shared_repo_path
    bare_a = _shared_repo_path(shared_root, url_a)
    bare_b = _shared_repo_path(shared_root, url_b)

    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-update",
        deploy={
            "fetch": {
                "shared": {"url": url_a, "revision": "v1.0.0", "use_worktree": True}
            }
        },
    )
    manifest = SessionDeployment(session).deploy()
    assert manifest.fetch["shared"].revision == sha_a
    checkout = session.get_deploy_root_path() / "src" / "shared"
    assert _git_output(checkout, "rev-parse", "HEAD") == sha_a

    session.update(
        _update_pipeline(
            session.name,
            deploy={
                "fetch": {
                    "shared": {
                        "url": url_b,
                        "revision": "v1.0.0",
                        "use_worktree": True,
                    }
                }
            },
        )
    )
    # The URL change orphans the old checkout, which update removes.
    assert not checkout.exists()

    reremoted = SessionDeployment(session).deploy()
    assert reremoted.fetch["shared"].revision == sha_b
    assert _git_output(checkout, "rev-parse", "HEAD") == sha_b
    assert _git_output(bare_b, "rev-parse", "--is-bare-repository") == "true"
    assert _git_output(bare_b, "remote", "get-url", "origin") == url_b
    # The old bare repo is machine-global state outside the session deploy tree:
    # retained, not an orphan, and still carrying its original origin.
    assert bare_a.is_dir()
    assert _git_output(bare_a, "remote", "get-url", "origin") == url_a


@pytest.mark.slow
def test_deploy_worktree_recovers_from_bare_repo_deletion(
    tmp_path: Path, benchplot_user_config: BenchplotUserConfig
):
    """
    A shared bare repo removed externally strands the session-side worktree;
    the next deploy treats the checkout as non-repository debris, removes it,
    and re-creates the worktree from a freshly initialized bare repo.
    """
    upstream = tmp_path / "upstream-repo"
    sha1, _ = init_git_repo(upstream)
    url = f"file://{upstream}"
    bare = _shared_repo_path(benchplot_user_config.deploy_shared_repo_path, url)

    session = make_deploy_session(
        benchplot_user_config,
        tmp_path,
        "s-wt-debris",
        deploy={
            "fetch": {
                "shared": {"url": url, "revision": "v1.0.0", "use_worktree": True}
            }
        },
    )
    SessionDeployment(session).deploy()
    checkout = session.get_deploy_root_path() / "src" / "shared"
    assert _git_output(checkout, "rev-parse", "HEAD") == sha1
    assert bare.is_dir()

    shutil.rmtree(bare)
    recovered = SessionDeployment(session).deploy()
    assert recovered.fetch["shared"].revision == sha1
    assert _git_output(bare, "rev-parse", "--is-bare-repository") == "true"
    assert _git_output(bare, "remote", "get-url", "origin") == url
    assert _git_output(checkout, "rev-parse", "HEAD") == sha1
    assert (checkout / "README.md").read_text() == "rev 1\n"
