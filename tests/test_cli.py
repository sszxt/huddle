"""Every `huddle` command, through the real command line.

The commands are thin, but they are what a person types, and their failure
paths (a missing config, no llama.cpp yet, no model configured) are exactly
the first-run experience. Long-running commands (`serve`, `agent`, `tui`) are
checked for what they hand to uvicorn or the dashboard, not run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from huddle import __version__
from huddle.cli import GRACEFUL_SHUTDOWN_SECONDS, app
from huddle.discovery import DiscoveredPeer
from huddle.doctor import Check, Level, Report
from huddle.setup import SetupError
from tests.fakes.gguf_builder import write_gguf

runner = CliRunner()


@pytest.fixture
def config_file(tmp_path: Path, fake_llama_server: Path, models_dir: Path) -> Path:
    path = tmp_path / "huddle.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "node": {"name": "clinode"},
                "binaries": {"llama_server": str(fake_llama_server)},
                "models": {"dir": str(models_dir), "default": "tiny.gguf"},
                "discovery": {"enabled": False},
            }
        )
    )
    return path


def run(*args: str) -> Any:
    return runner.invoke(app, list(args))


# -- reading config ---------------------------------------------------------------------


def test_config_prints_the_resolved_settings(config_file: Path) -> None:
    result = run("config", "--config", str(config_file))
    assert result.exit_code == 0, result.output
    shown = json.loads(result.output)
    assert shown["node"]["name"] == "clinode"
    # Defaults are filled in, not just what the file says.
    assert shown["api"]["port"] == 8000


def test_a_named_config_that_does_not_exist_is_exit_2(tmp_path: Path) -> None:
    result = run("config", "--config", str(tmp_path / "nope.yaml"))
    assert result.exit_code == 2
    assert "config not found" in result.output


def test_an_invalid_config_is_exit_2_with_the_reason(tmp_path: Path) -> None:
    bad = tmp_path / "huddle.yaml"
    bad.write_text("api:\n  port: 99999\n")
    result = run("config", "--config", str(bad))
    assert result.exit_code == 2
    assert "invalid config" in result.output
    assert "api.port" in result.output


def test_huddle_config_env_is_used_when_no_flag_is_given(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HUDDLE_CONFIG", str(config_file))
    result = run("config")
    assert json.loads(result.output)["node"]["name"] == "clinode"


# -- llama.cpp --------------------------------------------------------------------------


def test_version_reports_both_builds(config_file: Path) -> None:
    result = run("version", "--config", str(config_file))
    assert result.exit_code == 0, result.output
    assert f"huddle {__version__}" in result.output
    assert "987498f" in result.output
    assert "differs" not in result.output, "the fake is built at the pin"


def test_version_says_when_the_build_is_not_the_pinned_one(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HUDDLE_FAKE_VERSION", "version: 0.4.1-dev (build 1, commit 4c9233c)")
    result = run("version", "--config", str(config_file))
    assert "this build differs" in result.output


def test_version_without_llama_cpp_points_at_setup(tmp_path: Path) -> None:
    path = tmp_path / "huddle.yaml"
    path.write_text(yaml.safe_dump({"binaries": {"llama_server": str(tmp_path / "missing")}}))
    result = run("version", "--config", str(path))
    assert result.exit_code == 0
    assert "huddle setup" in result.output


def test_devices_lists_what_llama_cpp_sees(config_file: Path) -> None:
    result = run("devices", "--config", str(config_file))
    assert result.exit_code == 0, result.output
    assert "Vulkan0" in result.output
    assert "MiB free" in result.output


def test_devices_without_llama_cpp_is_exit_1(tmp_path: Path) -> None:
    path = tmp_path / "huddle.yaml"
    path.write_text(yaml.safe_dump({"binaries": {"llama_server": str(tmp_path / "missing")}}))
    result = run("devices", "--config", str(path))
    assert result.exit_code == 1


# -- models -----------------------------------------------------------------------------


def test_model_describes_a_gguf_without_loading_it(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    write_gguf(path, n_layers=7, n_embd=128)
    result = run("model", str(path))
    assert result.exit_code == 0, result.output
    assert "layers          7" in result.output
    assert "kv cache @4096" in result.output


def test_model_defaults_to_the_configured_model(config_file: Path) -> None:
    result = run("model", "--config", str(config_file))
    assert result.exit_code == 0, result.output
    assert "layers          12" in result.output


def test_model_with_no_default_is_a_message_not_a_traceback(tmp_path: Path) -> None:
    """It used to escape as a ValueError traceback."""
    path = tmp_path / "huddle.yaml"
    path.write_text("models:\n  dir: /nowhere\n")
    result = run("model", "--config", str(path))
    assert result.exit_code == 1
    assert "no default configured" in result.output
    assert "Traceback" not in result.output


def test_model_on_a_file_that_is_not_gguf_is_exit_1(tmp_path: Path) -> None:
    path = tmp_path / "notes.gguf"
    path.write_text("these are not weights")
    result = run("model", str(path))
    assert result.exit_code == 1


# -- the network ----------------------------------------------------------------------------


def test_discover_lists_nodes_and_both_their_addresses(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def found(*args: Any, **kwargs: Any) -> list[DiscoveredPeer]:
        return [
            DiscoveredPeer(
                name="gamer",
                host="100.64.0.2",
                agent_port=8000,
                rpc_port=50052,
                seen_at="192.168.1.20",
                role="node",
                id="abcdef123456",
                llamacpp_version="version: 0.4.1-dev (build 10976, commit 987498f45)",
            )
        ]

    monkeypatch.setattr("huddle.discovery.discover", found)
    result = run("discover", "--config", str(config_file), "--timeout", "0.1")
    assert result.exit_code == 0, result.output
    assert "gamer" in result.output
    assert "connect on   100.64.0.2" in result.output
    assert "seen at      192.168.1.20" in result.output
    assert "id abcdef12" in result.output


def test_discover_with_nobody_around_says_what_to_check(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def nobody(*args: Any, **kwargs: Any) -> list[DiscoveredPeer]:
        return []

    monkeypatch.setattr("huddle.discovery.discover", nobody)
    result = run("discover", "--config", str(config_file), "--timeout", "0.1")
    assert "no peers found" in result.output
    assert "same cluster" in result.output


@pytest.mark.parametrize(("healthy", "code"), [(True, 0), (False, 1)])
def test_doctor_exit_code_follows_the_checks(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, healthy: bool, code: int
) -> None:
    async def checked(config: Any, api: Any) -> Report:
        level = Level.OK if healthy else Level.FAIL
        return Report(node="clinode", checks=[Check("binaries", level, "looked")])

    monkeypatch.setattr("huddle.doctor.run_doctor", checked)
    result = run("doctor", "--config", str(config_file))
    assert result.exit_code == code
    assert "binaries" in result.output

    as_json = run("doctor", "--config", str(config_file), "--json")
    assert json.loads(as_json.output)["healthy"] is healthy


# -- long-running commands -------------------------------------------------------------------


def test_serve_binds_where_asked_and_shuts_down_in_bounded_time(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(app: Any, **kwargs: Any) -> None:
        seen.update(kwargs, app=app)

    monkeypatch.setattr("uvicorn.run", fake_run)
    result = run("serve", "--config", str(config_file), "--host", "127.0.0.1", "--port", "8123")
    assert result.exit_code == 0, result.output
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 8123)
    assert seen["timeout_graceful_shutdown"] == GRACEFUL_SHUTDOWN_SECONDS
    # The override reaches the app too: it advertises the port to its peers.
    assert seen["app"].state.cluster.config.api.port == 8123


def test_agent_never_autostarts_a_model(config_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: seen.update(kwargs, app=app))
    result = run("agent", "--config", str(config_file))
    assert result.exit_code == 0, result.output
    assert seen["port"] == 8081
    assert seen["app"].state.service.config.backend.autostart is False
    assert seen["timeout_graceful_shutdown"] == GRACEFUL_SHUTDOWN_SECONDS


def test_tui_uses_the_requested_refresh_interval(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        "huddle.tui.app.run_tui",
        lambda config, *, poll_interval: seen.update(config=config, interval=poll_interval),
    )
    result = run("tui", "--config", str(config_file), "--interval", "2.5")
    assert result.exit_code == 0, result.output
    assert seen["interval"] == 2.5
    assert seen["config"].node.name == "clinode"


# -- setup ---------------------------------------------------------------------------------


def test_setup_passes_its_options_through(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr("huddle.setup.run_setup", lambda **kwargs: seen.update(kwargs))
    result = run("setup", "--cluster", "lab", "--models-dir", str(tmp_path / "m"), "--no-firewall")
    assert result.exit_code == 0, result.output
    assert seen["cluster"] == "lab"
    assert seen["models_dir"] == (tmp_path / "m").resolve()
    assert seen["firewall"] is False
    assert seen["service"] is True


@pytest.mark.parametrize("command", ["setup", "uninstall"])
def test_a_setup_failure_is_exit_1_with_the_message(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    def fail(**kwargs: Any) -> None:
        raise SetupError("sudo was refused")

    monkeypatch.setattr(f"huddle.setup.run_{command}", fail)
    result = run(command)
    assert result.exit_code == 1
    assert "sudo was refused" in result.output
