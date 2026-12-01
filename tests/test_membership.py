"""The membership table under the failures a real LAN produces.

Each node's view of the others is built from polling ``/agent/state``. These
tests drive that polling through a mock transport, so they can make a node
answer with someone else's identity, answer garbage, or be unreachable at an
address httpx cannot even parse, and check that the table stays truthful and
the polling keeps going.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from huddle.agent.service import BackendService
from huddle.config import HuddleConfig, PeerConfig
from huddle.coordinator.service import ClusterService
from huddle.discovery import DiscoveredPeer, Identity
from huddle.membership import MISSES_OFFLINE, Membership, NodeReport
from huddle.state import StateStore

ME = Identity(id="me-id", name="me")
Handler = Callable[[httpx.Request], httpx.Response]


def config(**discovery: object) -> HuddleConfig:
    return HuddleConfig.model_validate(
        {"node": {"name": "me"}, "discovery": {"require_matching_version": False, **discovery}}
    )


def report(node_id: str, name: str, **fields: Any) -> httpx.Response:
    return httpx.Response(200, json=NodeReport(id=node_id, name=name, **fields).model_dump())


def membership(
    handler: Handler,
    *,
    remembered: Sequence[PeerConfig] = (),
    settings: HuddleConfig | None = None,
) -> Membership:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Membership(settings or config(), ME, remembered=remembered, client=client)


def remembered(name: str, host: str, node_id: str) -> PeerConfig:
    return PeerConfig(name=name, host=host, agent_port=8000, rpc_port=50052, id=node_id)


# -- an address that now answers as another node --------------------------------------


async def test_an_address_answering_as_another_node_is_not_that_node() -> None:
    """A DHCP lease moved, or the PC was reinstalled: same address, new identity."""
    table = membership(
        lambda request: report("new-id", "newpc"),
        remembered=[remembered("oldpc", "10.0.0.5", "old-id")],
    )
    await table.refresh()
    old = table.by_id("old-id")
    assert old is not None
    assert not old.alive
    assert old.report is None, "the other node's report must not be adopted"
    assert old.error == "this address now answers as another node"


async def test_one_node_at_one_address_is_planned_once() -> None:
    """Before the fix, the old entry came back alive with the new node's report,
    and the node was planned twice: its GPU counted twice, its endpoint twice
    in --rpc."""
    table = membership(
        lambda request: report("new-id", "newpc"),
        remembered=[remembered("oldpc", "10.0.0.5", "old-id")],
    )
    # mDNS finds the node now living at that address, under its own identity.
    table._on_up(
        DiscoveredPeer(name="newpc", host="10.0.0.5", agent_port=8000, rpc_port=50052, id="new-id")
    )
    await table.refresh()

    peers = table.plan_peers(None)
    assert [peer.rpc_endpoint for peer in peers] == ["10.0.0.5:50052"]
    assert peers[0].id == "new-id", "the live node, not the remembered one, is kept"


async def test_a_configured_address_follows_whoever_answers_there() -> None:
    """Writing an address down is a decision about the address."""
    settings = config()
    settings.peers = [PeerConfig(name="box", host="10.0.0.7", id="old-id")]
    table = membership(lambda request: report("new-id", "box"), settings=settings)
    await table.refresh()
    member = table.known()[0]
    assert member.alive
    assert member.id == "new-id"


# -- failures that used to end polling for good ------------------------------------------


async def test_an_unparseable_address_is_a_miss_not_a_crash() -> None:
    """An unbracketed IPv6 address makes httpx raise InvalidURL, which is not an
    HTTPError: it escaped _poll and ended the polling loop."""
    table = membership(
        lambda request: report("x", "x"), remembered=[remembered("v6", "fe80::1", "v6-id")]
    )
    await table.refresh()  # must not raise
    member = table.by_id("v6-id")
    assert member is not None
    assert member.misses == MISSES_OFFLINE + 1
    assert member.error


async def test_a_legacy_agent_answering_garbage_is_a_miss() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/agent/state":
            return httpx.Response(404)
        return httpx.Response(200, json=[1, 2, 3])

    table = membership(handler, remembered=[remembered("odd", "10.0.0.8", "odd-id")])
    await table.refresh()
    member = table.by_id("odd-id")
    assert member is not None and not member.alive


async def test_polling_outlives_any_single_failure() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise RuntimeError("something nobody planned for")

    table = membership(
        handler,
        remembered=[remembered("flaky", "10.0.0.9", "flaky-id")],
        settings=config(poll_interval=0.05, settle=0),
    )
    await table.start()
    try:
        await asyncio.sleep(0.4)
        assert table._poller is not None and not table._poller.done(), "polling stopped"
        assert calls >= 3, "polling kept asking"
    finally:
        await table.stop()


# -- two nodes that both mean to resume ---------------------------------------------------


async def resuming_cluster(
    huddle_config: HuddleConfig, tmp_path: Path, other_since: Callable[[float], float]
) -> tuple[ClusterService, StateStore]:
    """This node set to resume a model, and one other live node that is too.

    ``other_since`` maps this node's resume time to the other's.
    """
    huddle_config.discovery.settle = 0
    store = StateStore(tmp_path / "state")
    store.set_resume("tiny.gguf", [])
    mine = store.load().resume_since
    assert mine is not None
    theirs = other_since(mine)

    def handler(request: httpx.Request) -> httpx.Response:
        return report("other-id", "other", resume_since=theirs, can_head=True)

    table = membership(handler, remembered=[remembered("other", "10.0.0.2", "other-id")])
    await table.refresh()
    cluster = ClusterService(
        huddle_config, BackendService(huddle_config), identity=ME, membership=table, state=store
    )
    return cluster, store


async def test_after_a_power_cut_the_older_resume_stands_down(
    huddle_config: HuddleConfig, tmp_path: Path
) -> None:
    """Both PCs come back meaning to serve; each would leave the other out of
    its plan as a head, and both would run alone forever."""
    cluster, store = await resuming_cluster(huddle_config, tmp_path, lambda mine: mine + 100)
    await cluster.boot()
    assert not cluster.status().desired, "this node must not start"
    assert store.load().resume_model is None, "and must not try again at the next boot"


async def test_the_newer_resume_goes_ahead(huddle_config: HuddleConfig, tmp_path: Path) -> None:
    cluster, store = await resuming_cluster(huddle_config, tmp_path, lambda mine: mine - 100)
    assert cluster._newer_resume() is None
    assert store.load().resume_model == "tiny.gguf"


async def test_a_tie_is_broken_by_identity_so_exactly_one_proceeds(
    huddle_config: HuddleConfig, tmp_path: Path
) -> None:
    # Same second on both; "other-id" sorts after "me-id", so the other goes.
    cluster, _ = await resuming_cluster(huddle_config, tmp_path, lambda mine: mine)
    assert cluster._newer_resume() is not None


async def test_an_offline_remembered_node_is_still_waited_for() -> None:
    """Remembered peers that have not answered are planned as unreachable, so a
    boot waits for them rather than shrinking the cluster."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    table = membership(handler, remembered=[remembered("later", "10.0.0.3", "later-id")])
    await table.refresh()
    assert [peer.name for peer in table.plan_peers(None)] == ["later"]
