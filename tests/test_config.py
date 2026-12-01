from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from huddle.config import HuddleConfig

MINIMAL: dict[str, Any] = {
    "binaries": {"llama_server": "/opt/llama.cpp/llama-server"},
    "models": {"dir": "/models", "default": "qwen.gguf"},
}


def write_config(tmp_path: Path, data: Mapping[str, Any]) -> Path:
    path = tmp_path / "huddle.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_loads_minimal_config(tmp_path: Path) -> None:
    config = HuddleConfig.load(write_config(tmp_path, MINIMAL))
    assert config.binaries.llama_server == Path("/opt/llama.cpp/llama-server")
    assert config.models.default == "qwen.gguf"


def test_rpc_bind_defaults_to_all_interfaces(tmp_path: Path) -> None:
    """Huddle deliberately departs from llama.cpp's 127.0.0.1 default."""
    config = HuddleConfig.load(write_config(tmp_path, MINIMAL))
    assert config.rpc.bind == "0.0.0.0"
    assert config.rpc.cache is True


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    """A typo in YAML should fail loudly, not be silently ignored."""
    data = {**MINIMAL, "backend": {"prot": 9999}}
    with pytest.raises(ValidationError):
        HuddleConfig.load(write_config(tmp_path, data))


def test_duplicate_peer_names_rejected(tmp_path: Path) -> None:
    data = {
        **MINIMAL,
        "peers": [
            {"name": "box", "host": "192.168.0.54"},
            {"name": "box", "host": "192.168.0.55"},
        ],
    }
    with pytest.raises(ValidationError, match="duplicate peer names"):
        HuddleConfig.load(write_config(tmp_path, data))


def test_peer_rpc_endpoint_format(tmp_path: Path) -> None:
    data = {**MINIMAL, "peers": [{"name": "box", "host": "192.168.0.54", "rpc_port": 50100}]}
    config = HuddleConfig.load(write_config(tmp_path, data))
    assert config.peers[0].rpc_endpoint == "192.168.0.54:50100"


def test_model_resolution(tmp_path: Path) -> None:
    config = HuddleConfig.load(write_config(tmp_path, MINIMAL))
    assert config.models.resolve() == Path("/models/qwen.gguf")
    assert config.models.resolve("other.gguf") == Path("/models/other.gguf")
    assert config.models.resolve("/abs/path.gguf") == Path("/abs/path.gguf")


def test_model_resolution_without_default(tmp_path: Path) -> None:
    data = {**MINIMAL, "models": {"dir": "/models"}}
    config = HuddleConfig.load(write_config(tmp_path, data))
    with pytest.raises(ValueError, match="no model requested"):
        config.models.resolve()


def test_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUDDLE_MODEL", "override.gguf")
    config = HuddleConfig.load(write_config(tmp_path, MINIMAL))
    assert config.models.default == "override.gguf"


def test_no_config_file_is_a_valid_node() -> None:
    """A freshly installed node runs on defaults alone."""
    config = HuddleConfig.load(None)
    assert config.models.dir.name == "models"
    assert config.binaries.llama_server.name == "llama-server"


def test_installed_llamacpp_is_found(tmp_path: Path) -> None:
    from huddle import paths

    release = paths.installed_llamacpp()
    assert release is not None
    release.mkdir(parents=True)
    (release / "llama-server").write_text("")
    (release / "ggml-rpc-server").write_text("")

    config = HuddleConfig.load(None)
    assert config.binaries.llama_server == release / "llama-server"
    assert config.binaries.rpc_server == release / "ggml-rpc-server"


def test_rpc_server_is_only_taken_from_beside_llama_server(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    (build / "llama-server").write_text("")
    (build / "rpc-server").write_text("")  # upstream README's older name
    config = HuddleConfig.model_validate(
        {"binaries": {"llama_server": str(build / "llama-server")}}
    )
    assert config.binaries.rpc_server == build / "rpc-server"

    alone = tmp_path / "alone"
    alone.mkdir()
    config = HuddleConfig.model_validate(
        {"binaries": {"llama_server": str(alone / "llama-server")}}
    )
    assert config.binaries.rpc_server is None


def test_explicit_null_rpc_server_stays_unset(tmp_path: Path) -> None:
    """A node made unable to lend its GPUs on purpose must stay that way."""
    (tmp_path / "llama-server").write_text("")
    (tmp_path / "ggml-rpc-server").write_text("")
    config = HuddleConfig.model_validate(
        {"binaries": {"llama_server": str(tmp_path / "llama-server"), "rpc_server": None}}
    )
    assert config.binaries.rpc_server is None


def test_config_file_lookup_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from huddle import paths
    from huddle.config import find_config_file

    monkeypatch.chdir(tmp_path)
    assert find_config_file() is None, "no file anywhere: run on defaults"

    user = paths.default_config_file()
    user.parent.mkdir(parents=True)
    user.write_text("{}")
    assert find_config_file() == user

    (tmp_path / "huddle.yaml").write_text("{}")
    assert find_config_file() == Path("huddle.yaml"), "a checkout's own file comes first"

    monkeypatch.setenv("HUDDLE_CONFIG", "/etc/elsewhere.yaml")
    assert find_config_file() == Path("/etc/elsewhere.yaml")
    assert find_config_file(Path("given.yaml")) == Path("given.yaml")


def test_the_example_config_loads_and_matches_the_defaults() -> None:
    """huddle.example.yaml documents the defaults; it must also be valid."""
    example = HuddleConfig.load(Path(__file__).parents[1] / "huddle.example.yaml")
    defaults = HuddleConfig.load(None)
    assert example.model_dump() == defaults.model_dump()


def test_an_empty_section_means_its_defaults(tmp_path: Path) -> None:
    path = tmp_path / "huddle.yaml"
    path.write_text("binaries:\n  # llama_server: /somewhere\nmodels:\n")
    assert HuddleConfig.load(path).models.dir == HuddleConfig.load(None).models.dir


def test_an_empty_section_still_takes_its_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`models:` with every key commented out is YAML null; with HUDDLE_MODEL
    set, the override was written into None and crashed with a TypeError."""
    path = tmp_path / "huddle.yaml"
    path.write_text("models:\n  # default: qwen.gguf\napi:\n")
    monkeypatch.setenv("HUDDLE_MODEL", "qwen.gguf")
    monkeypatch.setenv("HUDDLE_API_PORT", "9000")
    config = HuddleConfig.load(path)
    assert config.models.default == "qwen.gguf"
    assert config.api.port == 9000


@pytest.mark.parametrize("text", ["- just\n- a list\n", "a string\n", "42\n"])
def test_a_file_that_is_not_a_mapping_says_so(tmp_path: Path, text: str) -> None:
    path = tmp_path / "huddle.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="must be a mapping of sections"):
        HuddleConfig.load(path)


@pytest.mark.parametrize(
    "section",
    [
        {"api": {"port": 0}},
        {"api": {"port": 65536}},
        {"rpc": {"port": -1}},
        {"backend": {"port": 70000}},
        {"node": {"agent_port": 0}},
        {"peers": [{"name": "p", "host": "h", "rpc_port": 100000}]},
    ],
)
def test_ports_out_of_range_are_refused_at_load(section: dict[str, Any]) -> None:
    """Out of range used to fail only at bind time, minutes into a model load."""
    with pytest.raises(ValidationError, match=r"(less|greater) than or equal"):
        HuddleConfig.model_validate(section)


@pytest.mark.parametrize(
    ("section", "clash"),
    [
        ({"api": {"port": 8080}}, "api.port and backend.port"),
        ({"rpc": {"port": 8000}}, "api.port and rpc.port"),
        ({"node": {"agent_port": 50052}}, "node.agent_port and rpc.port"),
    ],
)
def test_ports_that_clash_are_refused(section: dict[str, Any], clash: str) -> None:
    with pytest.raises(ValidationError, match=clash):
        HuddleConfig.model_validate(section)


def test_env_example_lists_exactly_the_variables_huddle_reads() -> None:
    """.env.example is documentation people copy: no variable in it may be one
    Huddle ignores, and no override may be missing from it."""
    import re

    from huddle.config import _ENV_OVERRIDES

    text = (Path(__file__).parents[1] / ".env.example").read_text()
    listed = set(re.findall(r"^#? ?([A-Z][A-Z0-9_]+)=", text, re.MULTILINE))
    read = {*_ENV_OVERRIDES, "HUDDLE_CONFIG", "HF_TOKEN"}
    assert listed == read


@pytest.mark.parametrize("section", [{"ctx_size": 0}, {"ctx_size": -4096}, {"parallel": 0}])
def test_context_and_slots_must_be_positive(section: dict[str, Any]) -> None:
    """A context of 0 would be planned as no KV cache at all."""
    with pytest.raises(ValidationError):
        HuddleConfig.model_validate({"backend": section})
