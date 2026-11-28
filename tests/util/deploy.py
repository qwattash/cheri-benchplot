"""
Shared helpers for deployment tests: fakes for external tools (git, bsdtar),
local fixture builders (git repos, archives, mock rootfs), and assertion helpers.
"""

import dataclasses as dc
import hashlib
import stat
import subprocess
import tarfile
from pathlib import Path

from pycheribenchplot.core.config import BenchplotUserConfig, PipelineConfig
from pycheribenchplot.core.error import GitCommandError
from pycheribenchplot.core.session import Session


@dc.dataclass
class _RepoState:
    """In-memory git repository state modelled by :class:`FakeGit`."""

    path: Path
    kind: str
    git_dir: Path
    common_dir: Path
    origin: str | None = None
    head: str | None = None


def _norm(path: Path) -> Path:
    return Path(path).resolve()


class FakeGit:
    """
    Pure in-memory stand-in for :meth:`SessionDeployment.run_git`.

    Repository state lives in a registry keyed by path (see ``repos``) plus a
    global ref -> SHA table. State is either supplied by the tests through
    ``register_bare`` / ``register_clone`` / ``register_worktree`` (to simulate
    state left by a previous deploy run) or mutated by the ``clone``, ``init``,
    ``remote add``, ``checkout`` and ``worktree add`` operations.

    The ``rev-parse --git-dir`` / ``--git-common-dir`` / ``--is-bare-repository``
    probes are answered from the registry; an unregistered path returns rc 128
    (not a repository), matching real git. ``remote get-url origin`` reads the
    recorded origin and ``remote set-url`` is unimplemented so it fails loudly.
    No filesystem side effects are ever performed.

    Register state when a test exercises a second deploy pass or otherwise
    pre-existing repositories; a fresh first pass needs no registration because
    the operations above populate the registry as they go.

    Mirrors the real interface: returns ``(returncode, stdout)`` tuples, with an
    empty ``stdout`` for non-capturing invocations, and raises
    :class:`GitCommandError` for injected failures when run through
    ``check=True``.

    Records every invocation in ``calls`` as ``(repo_dir, args)`` tuples.
    """

    def __init__(
        self,
        refs: dict[str, str] | None = None,
        head: str | None = None,
        fail_once: set[str] | None = None,
    ):
        self.refs = dict(refs or {})
        self.head = head
        self.fail_once = set(fail_once or ())
        self.repos: dict[Path, _RepoState] = {}
        self.calls: list[tuple[Path | None, tuple[str, ...]]] = []

    # -- in-memory repository registry -------------------------------------

    def register_bare(
        self, path: Path, origin: str | None = None, head: str | None = None
    ) -> None:
        self._register(path, "bare", Path(path), Path(path), origin, head)

    def register_clone(
        self, path: Path, origin: str | None = None, head: str | None = None
    ) -> None:
        git_dir = Path(path) / ".git"
        self._register(path, "clone", git_dir, git_dir, origin, head)

    def register_worktree(
        self, path: Path, bare: Path, head: str | None = None
    ) -> None:
        git_dir = Path(bare) / "worktrees" / Path(path).name
        self._register(path, "worktree", git_dir, Path(bare), None, head)

    def repo_kind(self, path: Path) -> str | None:
        state = self._lookup(path)
        return state.kind if state is not None else None

    def _register(
        self,
        path: Path,
        kind: str,
        git_dir: Path,
        common_dir: Path,
        origin: str | None,
        head: str | None,
    ) -> None:
        self.repos[_norm(path)] = _RepoState(
            path=Path(path),
            kind=kind,
            git_dir=git_dir,
            common_dir=common_dir,
            origin=origin,
            head=head,
        )

    def _lookup(self, path: Path | None) -> _RepoState | None:
        if path is None:
            return None
        return self.repos.get(_norm(path))

    # -- callable ----------------------------------------------------------

    def __call__(
        self,
        *args,
        repo_dir: Path | None = None,
        check: bool = True,
        capture_output: bool = False,
    ) -> tuple[int, str]:
        code, stdout = self._dispatch(args, repo_dir, check)
        # ``run_git`` returns empty output for non-capturing invocations.
        return (code, stdout if capture_output else "")

    def _dispatch(
        self,
        args: tuple,
        repo_dir: Path | None,
        check: bool,
    ) -> tuple[int, str]:
        str_args = tuple(str(a) for a in args)
        self.calls.append((repo_dir, str_args))
        fail_key = self._fail_key(str_args)
        if fail_key in self.fail_once:
            # One-shot failure injection: a real git failure raises when
            # run through ``check=True``, which is what the retry paths catch.
            self.fail_once.discard(fail_key)
            return self._fail(str_args, check)
        op = str_args[0]
        if op == "clone":
            # ``git clone --no-checkout <url> <dir>``: register the clone (no
            # filesystem side effects).
            self.register_clone(Path(str_args[-1]), origin=str_args[-2])
            return self._completed(str_args, 0)
        if op == "init":
            # ``git init --bare <path>``: register the bare repository.
            self.register_bare(Path(str_args[-1]))
            return self._completed(str_args, 0)
        if op == "remote":
            return self._remote(str_args, repo_dir)
        if op == "fetch":
            return self._completed(str_args, 0)
        if op == "worktree":
            return self._worktree(str_args, repo_dir)
        if op == "checkout":
            sha = self._resolve(str_args[-1], repo_dir) or str_args[-1]
            self._set_head(repo_dir, sha)
            return self._completed(str_args, 0)
        if op == "rev-parse":
            return self._rev_parse(str_args, repo_dir)
        raise AssertionError(f"FakeGit does not implement 'git {op}'")

    @staticmethod
    def _fail_key(str_args: tuple[str, ...]) -> str:
        if str_args[0] == "worktree" and len(str_args) > 1:
            return f"worktree {str_args[1]}"
        return str_args[0]

    def _fail(self, str_args: tuple[str, ...], check: bool) -> tuple[int, str]:
        if check:
            raise GitCommandError(["git", *str_args], 1)
        return (1, "")

    def _remote(
        self, str_args: tuple[str, ...], repo_dir: Path | None
    ) -> tuple[int, str]:
        if str_args[1:] == ("get-url", "origin"):
            state = self._lookup(repo_dir)
            if state is None or state.origin is None:
                # Mirrors real git on a repository without an origin remote.
                return self._completed(str_args, 1)
            return self._completed(str_args, 0, f"{state.origin}\n")
        if str_args[1:2] == ("add",) and repo_dir is not None:
            state = self._lookup(repo_dir)
            if state is None:
                raise AssertionError(
                    f"FakeGit cannot add a remote to unregistered repo {repo_dir}"
                )
            state.origin = str_args[-1]
            return self._completed(str_args, 0)
        raise AssertionError(f"FakeGit does not implement 'git {' '.join(str_args)}'")

    def _worktree(
        self, str_args: tuple[str, ...], repo_dir: Path | None
    ) -> tuple[int, str]:
        sub = str_args[1]
        if sub == "prune":
            return self._completed(str_args, 0)
        if sub == "add":
            # ``git worktree add --detach <path> <commit>``: register the linked
            # worktree against the bare repo (no filesystem side effects).
            checkout = Path(str_args[-2])
            self.register_worktree(checkout, Path(repo_dir), head=str_args[-1])
            return self._completed(str_args, 0)
        if sub == "list":
            # ``git worktree list --porcelain``: one ``worktree <path>`` line per
            # worktree registered against this repo; empty when none.
            lines = []
            for state in self.repos.values():
                if state.kind == "worktree" and _norm(state.common_dir) == _norm(
                    repo_dir
                ):
                    lines.append(f"worktree {state.path}\n")
            return self._completed(str_args, 0, "".join(lines))
        raise AssertionError(f"FakeGit does not implement 'git {' '.join(str_args)}'")

    def _rev_parse(
        self, str_args: tuple[str, ...], repo_dir: Path | None
    ) -> tuple[int, str]:
        if "--is-shallow-repository" in str_args:
            return self._completed(str_args, 0, "false\n")
        if "--is-bare-repository" in str_args:
            state = self._lookup(repo_dir)
            if state is None:
                return self._completed(str_args, 128)
            value = "true" if state.kind == "bare" else "false"
            return self._completed(str_args, 0, f"{value}\n")
        if "--git-common-dir" in str_args:
            state = self._lookup(repo_dir)
            if state is None:
                return self._completed(str_args, 128)
            return self._completed(str_args, 0, f"{state.common_dir}\n")
        if "--git-dir" in str_args:
            state = self._lookup(repo_dir)
            if state is None:
                return self._completed(str_args, 128)
            return self._completed(str_args, 0, f"{state.git_dir}\n")
        sha = self._resolve(str_args[-1], repo_dir)
        if sha is None:
            return self._completed(str_args, 128)
        return self._completed(str_args, 0, f"{sha}\n")

    def _resolve(self, ref: str, repo_dir: Path | None = None) -> str | None:
        ref = ref.removesuffix("^{commit}").removeprefix("origin/")
        if ref == "HEAD":
            state = self._lookup(repo_dir)
            if state is not None and state.head is not None:
                return state.head
            return self.head
        if ref in self.refs:
            return self.refs[ref]
        if len(ref) == 40 and all(c in "0123456789abcdef" for c in ref.lower()):
            # Full commit SHAs resolve to themselves
            return ref
        return None

    def _set_head(self, repo_dir: Path | None, sha: str) -> None:
        self.head = sha
        state = self._lookup(repo_dir)
        if state is not None:
            state.head = sha

    @staticmethod
    def _completed(args, returncode: int, stdout: str = "") -> tuple[int, str]:
        return (returncode, stdout)

    def ops(self) -> list[str]:
        return [args[0] for _, args in self.calls]


def init_git_repo(repo_dir: Path) -> tuple[str, str]:
    """
    Create a local git repository with two commits and tag ``v1.0.0`` on the
    first commit. Returns ``(sha1, sha2)``.
    """
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", repo_dir], check=True)
    subprocess.run(
        ["git", "-C", repo_dir, "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", repo_dir, "config", "user.name", "Benchplot Test"],
        check=True,
    )

    (repo_dir / "README.md").write_text("rev 1\n")
    subprocess.run(["git", "-C", repo_dir, "add", "README.md"], check=True)
    subprocess.run(["git", "-C", repo_dir, "commit", "-m", "commit 1"], check=True)
    sha1 = subprocess.run(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    subprocess.run(["git", "-C", repo_dir, "tag", "v1.0.0"], check=True)

    (repo_dir / "README.md").write_text("rev 2\n")
    subprocess.run(["git", "-C", repo_dir, "commit", "-am", "commit 2"], check=True)
    sha2 = subprocess.run(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return sha1, sha2


def make_tar_gz(archive_path: Path, files: dict[str, str]) -> str:
    """
    Create a ``.tar.gz`` archive containing ``files`` and return its ``sha256:<hex>`` digest.
    """
    src_root = archive_path.parent / f".staging-{archive_path.stem}"
    src_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tf:
        for rel_name, content in files.items():
            file_path = src_root / rel_name
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content)
            tf.add(file_path, arcname=rel_name)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def create_mock_bsd_rootfs(rootfs_dir: Path) -> None:
    """
    Populate a mock FreeBSD rootfs directory with default ``/etc/rc.conf``,
    ``/bin/sh``, ``/boot/kernel/kernel``, and valid ``METALOG.world`` + ``METALOG.kernel``.
    """
    (rootfs_dir / "etc").mkdir(parents=True, exist_ok=True)
    (rootfs_dir / "bin").mkdir(parents=True, exist_ok=True)
    (rootfs_dir / "boot" / "kernel").mkdir(parents=True, exist_ok=True)

    (rootfs_dir / "etc" / "rc.conf").write_text(
        'ifconfig_DEFAULT="DHCP"\nsshd_enable="YES"\n'
    )
    sh_bin = rootfs_dir / "bin" / "sh"
    sh_bin.write_text("#!/bin/sh\n")
    sh_bin.chmod(0o555)
    kern_bin = rootfs_dir / "boot" / "kernel" / "kernel"
    kern_bin.write_bytes(b"\x7fELFmock-freebsd-kernel")
    kern_bin.chmod(0o555)

    (rootfs_dir / "METALOG.world").write_text(
        "#mtree\n"
        ". type=dir uname=root gname=wheel mode=0755\n"
        "./bin type=dir uname=root gname=wheel mode=0755\n"
        "./bin/sh type=file uname=root gname=wheel mode=0555\n"
        "./etc type=dir uname=root gname=wheel mode=0755\n"
        "./etc/rc.conf type=file uname=root gname=wheel mode=0644\n"
    )
    (rootfs_dir / "METALOG.kernel").write_text(
        "#mtree\n"
        ". type=dir uname=root gname=wheel mode=0755\n"
        "./boot type=dir uname=root gname=wheel mode=0755\n"
        "./boot/kernel type=dir uname=root gname=wheel mode=0755\n"
        "./boot/kernel/kernel type=file uname=root gname=wheel mode=0555\n"
    )


def extract_tar(archive: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["bsdtar", "-xf", archive, "-C", dest], check=True)
    return dest


def assert_tar_all_root_wheel(archive: Path) -> None:
    res = subprocess.run(
        ["bsdtar", "-tvf", archive],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in res.stdout.splitlines():
        assert " root " in line and " wheel " in line, (
            f"Expected root:wheel ownership in tar entry: {line}"
        )


def assert_mode(path: Path, expected: int) -> None:
    actual = stat.S_IMODE(path.stat().st_mode)
    assert actual == expected, f"Expected {oct(expected)} on {path}, got {oct(actual)}"


def make_deploy_session(
    user_config: BenchplotUserConfig,
    tmp_path: Path,
    name: str,
    deploy: dict | None,
    parameterize: dict[str, list] | None = None,
    generators: list[dict] | None = None,
    assets: dict | None = None,
) -> Session:
    """
    Build a session from a minimal pipeline with the given ``deploy`` block.
    """
    raw = {
        "version": "1.0",
        "benchmark": {
            "name": name,
            "iterations": 1,
            "parameterize": parameterize or {"target": ["local"]},
            "generators": generators or [],
        },
        "deploy": deploy,
    }
    if assets:
        raw["assets"] = assets
    pipeline = PipelineConfig.schema().load(raw)
    return Session.make_new(user_config, pipeline, tmp_path / name)
