"""Node and cluster configuration.

Every key has a default, so a freshly installed node runs with no config file
at all: binaries are found where `huddle setup` installs them (or on PATH) and
models live under the XDG data directory. Binary paths are still never
hardcoded, only defaulted. Config loads from YAML, with ``HUDDLE_*``
environment overrides for the handful of values that change per invocation.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from huddle import paths

DEFAULT_RPC_PORT = 50052
DEFAULT_AGENT_PORT = 8081
DEFAULT_BACKEND_PORT = 8080
DEFAULT_API_PORT = 8000

# A TCP port something can bind. Out of range used to surface only at bind
# time, as an OverflowError from deep inside uvicorn or llama.cpp.
Port = Annotated[int, Field(ge=1, le=65535)]


class Model(BaseModel):
    """Base for config sections: reject unknown keys so typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


class BinariesConfig(Model):
    """Paths to this node's llama.cpp binaries.

    Both must come from the *same* llama.cpp build. The RPC protocol performs a
    version handshake and refuses mismatched peers, so a cluster running mixed
    builds fails at connect time with a version-mismatch error.
    """

    llama_server: Path = Field(default_factory=paths.find_llama_server)
    rpc_server: Path | None = None

    @model_validator(mode="after")
    def _rpc_server_from_same_build(self) -> BinariesConfig:
        # Left unset, take the worker that sits beside llama-server. Set to null
        # explicitly, stay without one: that node was deliberately made unable
        # to lend its GPUs.
        if "rpc_server" not in self.model_fields_set:
            self.rpc_server = paths.find_rpc_server(self.llama_server)
        return self


class NodeConfig(Model):
    """Identity and agent bind address for this machine."""

    name: str = Field(default_factory=socket.gethostname)
    agent_host: str = "127.0.0.1"
    agent_port: Port = DEFAULT_AGENT_PORT
    # Peers tell nodes apart by a random id kept in the state directory, not by
    # name. Set it only for machines cloned from one disk image after first run.
    id: str | None = None
    state_dir: Path | None = None


class InvalidModelName(ValueError):
    """A model named in a request that is not a plain GGUF file in the models directory."""


class ModelsConfig(Model):
    """Where GGUF files live on this node.

    Only the head node needs the model: llama.cpp reads it locally and streams
    tensors to RPC peers, so there is nothing to distribute to workers.
    """

    dir: Path = Field(default_factory=paths.default_models_dir)
    default: str | None = None

    def check_name(self, name: str | None) -> None:
        """Refuse a model name from a request unless it is a plain file in ``dir``.

        Whoever can reach a node's port can name a model, so a request may not
        reach outside the models directory with an absolute path or ``..``.
        ``resolve`` stays permissive because the config file and the local CLI
        are trusted and legitimately point at files elsewhere; the configured
        default is accepted as written for the same reason. Call this where a
        name arrives from the network.
        """
        if not name or name == self.default:
            return
        plain = "/" not in name and "\\" not in name and "\0" not in name
        if not plain or name in (".", "..") or not name.lower().endswith(".gguf"):
            raise InvalidModelName(
                f"{name!r} is not a model file name: give the name of a .gguf file "
                "in the models directory, with no path"
            )

    def resolve(self, name: str | None = None) -> Path:
        """Return the absolute path of a model by file name."""
        chosen = name or self.default
        if chosen is None:
            raise ValueError("no model requested and no default configured")
        candidate = Path(chosen)
        return candidate if candidate.is_absolute() else self.dir / candidate


class BackendConfig(Model):
    """How the head ``llama-server`` process is launched."""

    host: str = "127.0.0.1"
    port: Port = DEFAULT_BACKEND_PORT
    # At least 1: the planner sizes the KV cache from this, so 0 (llama.cpp's
    # "use the model's own") would be planned as no cache at all.
    ctx_size: int = Field(default=4096, ge=1)
    parallel: int = Field(default=1, ge=1)
    # Accepts an exact layer count, "auto", or "all" (llama.cpp upstream syntax).
    n_gpu_layers: int | str = "all"
    api_key: str | None = None
    autostart: bool = True
    # Full llama.cpp output on disk (llama-server --log-file). Verbose output
    # overwhelms journald and our in-memory buffers, and a failed load is exactly
    # when the whole log is needed. Off until confirmed on the pinned build.
    log_file: Path | None = None
    extra_args: list[str] = Field(default_factory=list)


class RpcConfig(Model):
    """How this node's ``rpc-server`` is launched.

    ``bind`` defaults to ``0.0.0.0`` rather than llama.cpp's own ``127.0.0.1``.
    Upstream's default makes a worker unreachable from other machines in a way
    that looks exactly like a firewall problem, so Huddle is explicit.

    ``cache`` is on by default: without it every model load re-streams the full
    weights over the network, which on 1 GbE costs minutes.
    """

    bind: str = "0.0.0.0"
    port: Port = DEFAULT_RPC_PORT
    cache: bool = True
    devices: list[str] = Field(default_factory=list)
    threads: int | None = None
    # What peers should dial to reach this node. Bind is 0.0.0.0, which is not
    # an address anyone can connect to, so report something routable instead —
    # on this cluster, the node's Tailscale address.
    advertise: str | None = None
    # A worker lent to a head that stops renewing for this long is stopped. A
    # powered-off head never closes its connection, and ggml-rpc-server only
    # frees a client's memory when the connection closes — so without this the
    # GPU would stay full until someone restarted the worker by hand.
    lease_timeout: float = Field(default=60.0, gt=0)


class PlannerConfig(Model):
    """How conservatively to fill devices.

    ``headroom`` is the fraction of a device's free memory left for compute
    buffers and fragmentation. Overshooting is not a slow cluster, it is an
    out-of-memory failure at load, so the default is deliberately generous.
    """

    headroom: float = Field(default=0.15, ge=0.0, lt=1.0)
    # Fixed margin per device, on top of `headroom`. Zero by default because the
    # proportional headroom alone is what the real two-node cluster was verified
    # with; raise it if loads fail near the limit.
    reserve_mib: float = Field(default=0.0, ge=0.0)
    # Integrated GPUs advertise system RAM as if it were VRAM. Enabling this
    # takes them at their word, which is rarely what you want.
    use_unified_memory: bool = False
    # A plan is an estimate. When a load runs out of device memory anyway, replan
    # with more margin on the device that failed, this many times.
    oom_retries: int = Field(default=2, ge=0)
    # How much margin each retry adds. 1024 MiB mirrors llama.cpp's own
    # --fit-target default, upstream's figure for a per-device safety margin.
    oom_step_mib: float = Field(default=1024.0, gt=0.0)


class DiscoveryConfig(Model):
    """Finding peers on the LAN instead of listing them.

    Discovered peers are merged with any configured under ``peers``; an explicit
    entry always wins, because someone who wrote an address down meant it.
    """

    # On by default: finding each other is what makes a fresh install join a
    # cluster with nothing to configure.
    enabled: bool = True
    # Nodes join only others with the same name, so two groups of machines on
    # one network can stay separate clusters. Everyone left at the default
    # finds everyone else: that is the zero-config case.
    cluster: str = Field(default="default", min_length=1, max_length=63)
    timeout: float = Field(default=3.0, gt=0)
    # Browses to make before giving up. At boot the network may not be ready and
    # peers may still be booting, so a single short browse finds nothing and the
    # cluster silently plans as a single node — which for a large model means an
    # out-of-memory failure rather than a small cluster.
    attempts: int = Field(default=3, ge=1)
    # The address peers should dial us on: a stable one (a Tailscale address,
    # say) when set. Unset, ``rpc.advertise``, else this machine's LAN address,
    # which the advertiser re-announces whenever DHCP moves it.
    advertise: str | None = None
    # Refuse peers built from a different llama.cpp. The RPC handshake rejects
    # them anyway, but at connect time with an unhelpful message.
    require_matching_version: bool = True
    # How often each known node is asked what it is doing. Liveness comes from
    # this, not from mDNS: a powered-off node's records outlive it by an hour.
    poll_interval: float = Field(default=3.0, gt=0)
    # At startup, how long to listen before deciding the cluster is what has
    # been heard so far — for instance, whether someone else is already serving.
    settle: float = Field(default=5.0, ge=0)


class SupervisorConfig(Model):
    """How hard to try to keep a wanted cluster running."""

    watch_interval: float = Field(default=5.0, gt=0)
    # Restarts allowed before giving up. With backoff, 10 attempts span roughly
    # twenty minutes — long enough to ride out a peer rebooting.
    max_restarts: int = Field(default=10, ge=0)
    # Failed restarts back off exponentially up to this many seconds, so a fast
    # failing cause does not burn every attempt in half a minute.
    backoff_max: float = Field(default=300.0, gt=0)
    # Running this long without dying forgives earlier restarts. Without it a
    # long-lived cluster with occasional crashes eventually exhausts the limit
    # and stops recovering for good.
    stable_after: float = Field(default=600.0, gt=0)
    # While the cluster is coming up (after a start or a crash), a plan that
    # leaves out an unreachable known peer is not accepted for this long.
    # Otherwise a peer that is merely slower to boot shrinks the cluster — seen
    # on the real nodes: a 32B came up with 34 of 64 layers on CPU.
    peer_wait: float = Field(default=120.0, ge=0)
    # While layers run on CPU, look this often for reachable peers the plan is
    # not using, and replan to include them. 0 disables.
    rejoin_interval: float = Field(default=60.0, ge=0)


class PeerConfig(Model):
    """A remote node participating in the cluster."""

    name: str
    host: str
    agent_port: Port = DEFAULT_AGENT_PORT
    rpc_port: Port = DEFAULT_RPC_PORT
    # The node's own identity, once known. Configured peers usually leave it
    # out; it is learned from the peer when first asked.
    id: str | None = None

    @property
    def rpc_endpoint(self) -> str:
        """``host:port`` as llama.cpp's ``--rpc`` flag expects it."""
        return f"{self.host}:{self.rpc_port}"


class ApiConfig(Model):
    """The public OpenAI-compatible API, the web UI, and this node's agent routes.

    All on one port, reachable from the LAN by default: other nodes borrow
    this one's GPU and pass chat requests on through it. Bound to 127.0.0.1
    instead, a node can still borrow others' GPUs but lends none of its own.
    """

    host: str = "0.0.0.0"
    port: Port = DEFAULT_API_PORT
    api_key: str | None = None


class AccountsConfig(Model):
    """Sign-in for the web UI, with each person's chat history kept on this node.

    Accounts belong to this node alone: every node keeps its own. Off, the web
    UI works as it did before accounts: anyone who can reach it may chat, and
    history stays in each browser.
    """

    enabled: bool = True
    # One SQLite file for users, sessions and chats.
    db: Path = Field(default_factory=paths.default_accounts_db)
    # How long a sign-in lasts before the browser must sign in again.
    session_days: float = Field(default=30.0, gt=0)


class HuddleConfig(Model):
    """Top-level configuration for one node."""

    node: NodeConfig = Field(default_factory=NodeConfig)
    binaries: BinariesConfig = Field(default_factory=BinariesConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    rpc: RpcConfig = Field(default_factory=RpcConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    accounts: AccountsConfig = Field(default_factory=AccountsConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
    peers: list[PeerConfig] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _empty_sections_are_defaults(cls, data: Any) -> Any:
        # A section whose keys are all commented out parses as null; that
        # means "the defaults", not an error.
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if value is not None}
        return data

    @model_validator(mode="after")
    def _check_peer_names_unique(self) -> HuddleConfig:
        names = [peer.name for peer in self.peers]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(f"duplicate peer names: {', '.join(sorted(duplicates))}")
        return self

    @model_validator(mode="after")
    def _check_ports_distinct(self) -> HuddleConfig:
        # `huddle serve` binds the API, its llama-server and its worker at
        # once; `huddle agent` binds the agent port and the worker. A clash
        # otherwise shows up as one of them failing to bind, minutes into a
        # model load.
        serve = {
            "api.port": self.api.port,
            "backend.port": self.backend.port,
            "rpc.port": self.rpc.port,
        }
        agent = {"node.agent_port": self.node.agent_port, "rpc.port": self.rpc.port}
        for group in (serve, agent):
            by_port: dict[int, list[str]] = {}
            for name, port in group.items():
                by_port.setdefault(port, []).append(name)
            for port, names in by_port.items():
                if len(names) > 1:
                    raise ValueError(f"{' and '.join(names)} are both {port}; each needs its own")
        return self

    @classmethod
    def load(cls, path: str | Path | None) -> HuddleConfig:
        """Load config from a YAML file, applying environment overrides.

        With no file, every default applies: that is a valid node.
        """
        raw: Any = {}
        if path is not None:
            with Path(path).open() as handle:
                raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError(
                f"{path} must be a mapping of sections (node:, models:, ...), "
                f"not a {type(raw).__name__}"
            )
        return cls.model_validate(_apply_env_overrides(raw))


def find_config_file(explicit: Path | None = None) -> Path | None:
    """The config file to use, or None to run on defaults.

    In order: an explicit path, ``$HUDDLE_CONFIG``, ``./huddle.yaml`` (how
    nodes deployed from a checkout have always run), then the per-user file
    `huddle setup` writes.
    """
    if explicit is not None:
        return explicit
    from_env = os.environ.get("HUDDLE_CONFIG")
    if from_env:
        return Path(from_env)
    for candidate in (Path("huddle.yaml"), paths.default_config_file()):
        if candidate.is_file():
            return candidate
    return None


# Environment overrides, kept deliberately small: only values that legitimately
# vary per invocation rather than per machine.
_ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "HUDDLE_MODEL": ("models", "default"),
    "HUDDLE_CLUSTER": ("discovery", "cluster"),
    "HUDDLE_API_PORT": ("api", "port"),
    "HUDDLE_AGENT_PORT": ("node", "agent_port"),
    "HUDDLE_RPC_PORT": ("rpc", "port"),
}


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """Overlay ``HUDDLE_*`` environment variables onto a parsed config dict."""
    merged = {key: dict(value) if isinstance(value, dict) else value for key, value in raw.items()}
    for env_name, (section, key) in _ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value is None:
            continue
        if merged.get(section) is None:
            # Missing, or present with every key commented out (YAML null).
            merged[section] = {}
        if isinstance(merged[section], dict):
            merged[section][key] = value
        # Anything else is a malformed section; validation reports it.
    return merged
