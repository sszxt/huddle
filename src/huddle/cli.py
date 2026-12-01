"""Command-line entry point."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

from huddle import __version__
from huddle.config import HuddleConfig, find_config_file
from huddle.llamacpp import LlamaCppError, binary_version, list_devices

app = typer.Typer(help="Run LLMs across a cluster of Linux machines.", no_args_is_help=True)

ConfigOption = Annotated[
    Path | None,
    typer.Option(
        "--config",
        "-f",
        help="Path to huddle.yaml (default: $HUDDLE_CONFIG, ./huddle.yaml, "
        "then ~/.config/huddle/huddle.yaml; none of them is required)",
    ),
]
DEFAULT_CONFIG: Path | None = None

# How long a stopping server waits for open connections before cutting them.
# A streamed reply can run for minutes, and uvicorn's default is to wait for
# it forever: systemd would then SIGKILL the service after TimeoutStopSec (90 s)
# and the shutdown that stops llama-server and releases borrowed workers would
# never run. Ten seconds lets short replies finish and leaves time for that.
GRACEFUL_SHUTDOWN_SECONDS = 10


def _load(path: Path | None) -> HuddleConfig:
    found = find_config_file(path)
    if found is not None and not found.exists():
        # Only a path someone named can be missing: the others are looked for.
        typer.secho(f"config not found: {found}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    try:
        return HuddleConfig.load(found)
    except Exception as exc:
        typer.secho(f"invalid config: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc


def _configure_logging() -> None:
    """Route Huddle's own log records to stderr for both long-running commands.

    uvicorn configures only its own loggers. Without this, discovery, worker
    starts and orphan warnings on a worker node went nowhere at all.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s - %(message)s")


@app.command()
def version(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Print the Huddle version, and the llama.cpp build it runs."""
    from huddle.pin import load_pin

    typer.echo(f"huddle {__version__}")
    pin = load_pin()
    settings = _load(config)
    try:
        build = binary_version(settings.binaries.llama_server)
    except LlamaCppError:
        typer.echo("llama.cpp not installed (run `huddle setup`)")
        return
    typer.echo(f"llama.cpp {build}")
    if pin is not None:
        from huddle.llamacpp import version_commit

        commit = version_commit(build) or ""
        matches = bool(commit) and (pin.ref.startswith(commit) or commit.startswith(pin.ref))
        typer.echo(
            f"  pinned release {pin.release or pin.ref[:9]}"
            + ("" if matches else "  (this build differs: run `huddle setup`)")
        )


@app.command()
def setup(
    cluster: Annotated[
        str | None,
        typer.Option(help="Cluster name: PCs on this network with the same name join up"),
    ] = None,
    models_dir: Annotated[
        Path | None, typer.Option(help="Where to keep models (default ~/.local/share/huddle)")
    ] = None,
    service: Annotated[
        bool, typer.Option(help="Install and start a systemd service (needs sudo)")
    ] = True,
    firewall: Annotated[
        bool, typer.Option(help="Open Huddle's ports to the local subnet (needs sudo)")
    ] = True,
) -> None:
    """Install llama.cpp and make this machine a Huddle node. Re-run to upgrade."""
    from huddle.setup import SetupError, run_setup

    try:
        run_setup(
            cluster=cluster,
            models_dir=models_dir.expanduser().resolve() if models_dir else None,
            service=service,
            firewall=firewall,
            echo=typer.echo,
        )
    except SetupError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def uninstall(
    purge: Annotated[
        bool, typer.Option(help="Also delete downloaded models, config and node identity")
    ] = False,
) -> None:
    """Remove the service, firewall rules and llama.cpp that `huddle setup` added."""
    from huddle.setup import SetupError, run_uninstall

    try:
        run_uninstall(purge=purge, echo=typer.echo)
    except SetupError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("config")
def show_config(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Show the resolved configuration."""
    typer.echo(json.dumps(_load(config).model_dump(mode="json"), indent=2))


@app.command()
def devices(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """List the compute devices llama.cpp can see on this node."""
    settings = _load(config)
    try:
        found = list_devices(settings.binaries.llama_server)
        build = binary_version(settings.binaries.llama_server)
    except LlamaCppError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"llama.cpp {build}")
    if not found:
        typer.secho("no devices reported", fg=typer.colors.YELLOW)
        return
    for device in found:
        memory = ""
        if device.total_mib is not None:
            free = f", {device.free_mib} MiB free" if device.free_mib is not None else ""
            memory = f"  [{device.total_mib} MiB{free}]"
        typer.echo(f"  {device.id}: {device.name}{memory}")


@app.command()
def serve(
    config: ConfigOption = DEFAULT_CONFIG,
    host: Annotated[str | None, typer.Option(help="Override the API bind address")] = None,
    port: Annotated[int | None, typer.Option(help="Override the API port")] = None,
) -> None:
    """Run Huddle: the node agent and the OpenAI-compatible API."""
    import uvicorn

    from huddle.app import create_app

    settings = _load(config)
    # Into the config, not just uvicorn: the node advertises this port to its
    # peers, and a loopback host decides that it cannot lend its GPU.
    settings.api.host = host or settings.api.host
    settings.api.port = port or settings.api.port
    _configure_logging()
    uvicorn.run(
        create_app(settings),
        host=settings.api.host,
        port=settings.api.port,
        log_level="info",
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
    )


@app.command()
def agent(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Run only the node agent, for a worker node with no public API."""
    import uvicorn

    from huddle.agent.app import create_app

    settings = _load(config)
    settings.backend.autostart = False
    _configure_logging()
    uvicorn.run(
        create_app(settings),
        host=settings.node.agent_host,
        port=settings.node.agent_port,
        log_level="info",
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
    )


@app.command("model")
def show_model(
    path: Annotated[
        Path | None, typer.Argument(help="Path to a .gguf file; defaults to the configured model")
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG,
    ctx: Annotated[int, typer.Option(help="Context length for the KV cache estimate")] = 4096,
) -> None:
    """Inspect a GGUF model's metadata without loading it."""
    from huddle.gguf import GGUFError, read_gguf

    try:
        target = path if path is not None else _load(config).models.resolve()
    except ValueError as exc:
        typer.secho(f"{exc}: pass a .gguf path", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        info = read_gguf(target)
    except (GGUFError, OSError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    mib = 1024 * 1024
    typer.echo(f"{info.name or info.path.name}  [{info.architecture}, {info.quantization}]")
    typer.echo(f"  layers          {info.n_layers}")
    typer.echo(f"  embedding       {info.n_embd}")
    typer.echo(f"  heads           {info.n_head} ({info.n_head_kv} kv)")
    typer.echo(f"  trained ctx     {info.n_ctx_train}")
    typer.echo(f"  file size       {info.file_size / mib:,.0f} MiB")
    typer.echo(f"  tensor bytes    {info.tensor_bytes / mib:,.0f} MiB")
    typer.echo(f"  per layer       {info.mean_layer_bytes / mib:,.1f} MiB")
    typer.echo(f"  non-layer       {info.overhead_bytes / mib:,.1f} MiB")
    typer.echo(f"  kv cache @{ctx}  {info.kv_cache_bytes(ctx) / mib:,.1f} MiB")


@app.command()
def plan(
    config: ConfigOption = DEFAULT_CONFIG,
    model: Annotated[
        str | None, typer.Option(help="Model file name; defaults to configured")
    ] = None,
    ctx: Annotated[int | None, typer.Option(help="Context length; defaults to configured")] = None,
) -> None:
    """Show how layers would be split across this cluster."""
    import asyncio

    from huddle.coordinator.cluster import query_peers
    from huddle.coordinator.service import place
    from huddle.gguf import GGUFError, read_gguf
    from huddle.hardware import probe
    from huddle.process import ProcessError

    settings = _load(config)
    n_ctx = ctx or settings.backend.ctx_size

    try:
        info = read_gguf(settings.models.resolve(model))
    except (GGUFError, OSError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    local = probe(settings.node.name, settings.binaries.llama_server)
    reports = asyncio.run(query_peers(settings))

    for report in reports:
        if not report.reachable:
            typer.secho(
                f"peer {report.peer.name} unreachable: {report.error}", fg=typer.colors.YELLOW
            )

    try:
        result, endpoints = place(settings, info, local, reports, n_ctx=n_ctx)
    except ProcessError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"{info.name or info.path.name}  [{info.architecture}, {info.quantization}]")
    typer.echo(f"  {info.n_layers} layers, {result.per_layer_mib:,.1f} MiB each at ctx {n_ctx:,}")
    typer.echo("")
    for line in result.summary():
        typer.echo("  " + line)
    typer.echo("")
    for warning in result.warnings:
        typer.secho(f"  ! {warning}", fg=typer.colors.YELLOW)
    typer.echo("  flags:")
    typer.echo(f"    -ngl {result.ngl}   ({result.n_gpu_layers} layers + output head)")
    if result.tensor_split:
        typer.echo(f"    --tensor-split {','.join(f'{v:g}' for v in result.tensor_split)}")
    if endpoints:
        typer.echo(f"    --rpc {','.join(endpoints)}")


@app.command("admin-code")
def admin_code(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Print the code that lets the first (admin) account be created from another device.

    Creating the first account from this PC's own browser needs no code. From
    anywhere else on the network it does, so that whoever reaches the page first
    cannot take the admin account. Once an account exists the code is gone.
    """
    from huddle.accounts.store import AccountStore

    settings = _load(config)
    if not settings.accounts.enabled:
        typer.echo("Accounts are turned off on this PC (accounts.enabled: false).")
        raise typer.Exit(code=0)
    store = AccountStore(settings.accounts.db)
    try:
        store.open()
        code = store.setup_code()
    except Exception as exc:
        typer.secho(f"cannot read {settings.accounts.db}: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        store.close()
    if code is None:
        typer.echo("An account already exists, so no setup code is needed.")
    else:
        typer.echo(code)


@app.command()
def discover(
    config: ConfigOption = DEFAULT_CONFIG,
    timeout: Annotated[float, typer.Option(help="Seconds to browse for")] = 5.0,
) -> None:
    """Find Huddle nodes on the local network."""
    import asyncio

    from huddle.discovery import discover as browse
    from huddle.discovery import load_identity

    settings = _load(config)
    me = load_identity(settings)
    typer.echo(f"browsing for {timeout:g}s (cluster {settings.discovery.cluster!r}) ...")
    peers = asyncio.run(
        browse(settings.discovery, exclude=settings.node.name, exclude_id=me.id, timeout=timeout)
    )

    if not peers:
        typer.secho("no peers found", fg=typer.colors.YELLOW)
        typer.echo("  other PCs must be running Huddle on this network, in the same cluster")
        return

    for peer in peers:
        typer.echo(f"  {peer.name}  ({peer.role or 'worker'}, id {(peer.id or '?')[:8]})")
        typer.echo(f"    connect on   {peer.host}  (agent {peer.agent_port}, rpc {peer.rpc_port})")
        if peer.seen_at and peer.seen_at != peer.host:
            # These differing is the normal case, not a warning: multicast sees a
            # DHCP lease, while we dial the stable address it advertised.
            typer.echo(f"    seen at      {peer.seen_at}  (link-local, not used)")
        if peer.llamacpp_version:
            typer.echo(f"    llama.cpp    {peer.llamacpp_version}")


@app.command()
def tui(
    config: ConfigOption = DEFAULT_CONFIG,
    interval: Annotated[
        float | None,
        typer.Option(help="Refresh interval in seconds; defaults to supervisor.watch_interval"),
    ] = None,
) -> None:
    """Interactive terminal dashboard: monitor and control the cluster."""
    from huddle.tui.app import run_tui

    settings = _load(config)
    # Deliberately no _configure_logging(): rich.Live owns the terminal here,
    # and a library's INFO-level log line (httpx logs one per HTTP request)
    # writing straight to stderr corrupts the screen instead of appearing
    # in a log pane.
    run_tui(settings, poll_interval=interval)


@app.command()
def doctor(
    config: ConfigOption = DEFAULT_CONFIG,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output")] = False,
) -> None:
    """Check this node and the cluster, and explain anything wrong."""
    import asyncio

    import httpx

    from huddle.doctor import Report, api_base_url, render, run_doctor

    settings = _load(config)

    async def go() -> Report:
        async with httpx.AsyncClient(base_url=api_base_url(settings)) as api:
            return await run_doctor(settings, api)

    report = asyncio.run(go())
    if as_json:
        typer.echo(json.dumps(report.as_dict(), indent=2))
    else:
        for line in render(report):
            typer.echo(line)
    if not report.healthy:
        raise typer.Exit(code=1)
