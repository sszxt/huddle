"""install.sh, run for real against stand-ins for uv and huddle.

The installer is the most exposed file in the project (it is piped from curl
into sh on every PC), so its logic is exercised here rather than only read:
which uv it uses, that it installs at the locked versions, that it hands its
arguments to `huddle setup`, and that it refuses what it should. Nothing is
installed: `uv` and `huddle` are scripts that record how they were called.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL_SH = REPO / "install.sh"

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason="install.sh targets Linux"),
    pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh"),
    pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="refuses root"),
]


def stub(path: Path, body: str) -> None:
    path.write_text("#!/bin/sh\n" + body, newline="\n")
    path.chmod(0o755)


@pytest.fixture
def sandbox(tmp_path: Path) -> dict[str, Path]:
    """A HOME with a recording uv on PATH, whose tool bin holds a recording huddle."""
    home, bin_dir, tools = tmp_path / "home", tmp_path / "bin", tmp_path / "tools"
    for directory in (home, bin_dir, tools):
        directory.mkdir()
    log = tmp_path / "calls.log"
    stub(
        bin_dir / "uv",
        f'echo "uv $*" >> "{log}"\n'
        # Keep what --constraints pointed at, before the installer deletes it.
        'prev=""; for a in "$@"; do '
        f'[ "$prev" = --constraints ] && cp "$a" "{tmp_path}/constraints.seen"; prev="$a"; '
        "done\n"
        f'[ "$1 $2" = "tool dir" ] && echo "{tools}"\n'
        "exit 0\n",
    )
    stub(tools / "huddle", f'echo "huddle $*" >> "{log}"\n')
    return {"home": home, "bin": bin_dir, "log": log, "tmp": tmp_path}


def run_installer(
    sandbox: dict[str, Path], *args: str, **env: str
) -> subprocess.CompletedProcess[str]:
    environment = {
        "HOME": str(sandbox["home"]),
        "PATH": f"{sandbox['bin']}:/usr/bin:/bin",
        "HUDDLE_SOURCE": str(REPO),
        **env,
    }
    return subprocess.run(
        ["sh", str(INSTALL_SH), *args],
        env=environment,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )


def calls(sandbox: dict[str, Path]) -> list[str]:
    return sandbox["log"].read_text().splitlines()


def test_installs_at_the_locked_versions_then_runs_setup(sandbox: dict[str, Path]) -> None:
    result = run_installer(sandbox, "--cluster", "lab")
    assert result.returncode == 0, result.stderr
    install = next(call for call in calls(sandbox) if call.startswith("uv tool install"))
    assert "--constraints" in install
    assert install.endswith(str(REPO))
    assert (sandbox["tmp"] / "constraints.seen").read_text() == (
        REPO / "constraints.txt"
    ).read_text()
    assert calls(sandbox)[-1] == "huddle setup --cluster lab"


def test_the_constraints_temp_file_is_removed(sandbox: dict[str, Path]) -> None:
    """The last step execs setup, which would skip an EXIT trap."""
    tmpdir = sandbox["tmp"] / "tmpdir"
    tmpdir.mkdir()
    assert run_installer(sandbox, TMPDIR=str(tmpdir)).returncode == 0
    assert list(tmpdir.iterdir()) == []


def test_a_checkout_without_constraints_still_installs(
    sandbox: dict[str, Path], tmp_path: Path
) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    result = run_installer(sandbox, HUDDLE_SOURCE=str(checkout))
    assert result.returncode == 0, result.stderr
    install = next(call for call in calls(sandbox) if call.startswith("uv tool install"))
    assert "--constraints" not in install


def test_the_shipped_constraints_match_the_lock() -> None:
    """constraints.txt is generated from uv.lock; a stale one installs old versions."""
    lock = (REPO / "uv.lock").read_text()
    pinned = [
        line.split(" ", 1)[0]
        for line in (REPO / "constraints.txt").read_text().splitlines()
        if line and not line.startswith((" ", "#"))
    ]
    assert pinned, "constraints.txt pins nothing"
    for requirement in pinned:
        name, version = requirement.split("==")
        assert f'name = "{name}"\nversion = "{version}"' in lock, requirement


RELEASE_JSON = '{\n  "url": "x",\n  "tag_name": "v9.9.9",\n  "name": "9.9.9"\n}\n'


def fake_github(sandbox: dict[str, Path], *, releases: str | None) -> None:
    """A curl that answers the releases API with ``releases`` (or fails) and
    serves constraints.txt, recording every URL it was asked for."""
    stub(
        sandbox["bin"] / "curl",
        f'echo "curl $*" >> "{sandbox["tmp"]}/curl.log"\n'
        'out=""; prev=""; for a in "$@"; do [ "$prev" = -o ] && out="$a"; prev="$a"; done\n'
        'case "$*" in\n'
        "  *api.github.test*)\n"
        + (f"    printf '%s' '{releases}'\n" if releases is not None else "    exit 22\n")
        + "    ;;\n"
        f'  *) cp "{REPO}/constraints.txt" "$out" ;;\n'
        "esac\n",
    )


def installed_from(sandbox: dict[str, Path]) -> str:
    return next(call for call in calls(sandbox) if call.startswith("uv tool install")).split()[-1]


def test_a_plain_install_takes_the_latest_release_not_main(sandbox: dict[str, Path]) -> None:
    fake_github(sandbox, releases=RELEASE_JSON)
    result = run_installer(
        sandbox, HUDDLE_SOURCE="", HUDDLE_RELEASES_URL="https://api.github.test/latest"
    )
    assert result.returncode == 0, result.stderr
    assert installed_from(sandbox).endswith("/archive/v9.9.9.tar.gz")
    assert "latest release, v9.9.9" in result.stdout
    # The same tag picks the constraints, so the dependencies match the code.
    assert "/huddle/v9.9.9/constraints.txt" in (sandbox["tmp"] / "curl.log").read_text()


def test_an_explicit_ref_skips_the_lookup(sandbox: dict[str, Path]) -> None:
    fake_github(sandbox, releases=RELEASE_JSON)
    result = run_installer(
        sandbox,
        HUDDLE_SOURCE="",
        HUDDLE_REF="main",
        HUDDLE_RELEASES_URL="https://api.github.test/latest",
    )
    assert result.returncode == 0, result.stderr
    assert installed_from(sandbox).endswith("/archive/main.tar.gz")
    assert "api.github.test" not in (sandbox["tmp"] / "curl.log").read_text()


@pytest.mark.parametrize(
    "releases",
    [None, "{}", '{"tag_name": ""}', '{"tag_name": "v1; rm -rf ~"}'],
    ids=["unreachable", "no-release", "empty-tag", "unsafe-tag"],
)
def test_a_failed_lookup_stops_instead_of_installing_main(
    sandbox: dict[str, Path], releases: str | None
) -> None:
    fake_github(sandbox, releases=releases)
    result = run_installer(
        sandbox, HUDDLE_SOURCE="", HUDDLE_RELEASES_URL="https://api.github.test/latest"
    )
    assert result.returncode != 0
    assert "could not find the latest Huddle release" in result.stderr
    assert "HUDDLE_REF" in result.stderr
    assert not sandbox["log"].exists(), "nothing was installed"
