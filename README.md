# Huddle

[![ci](https://github.com/sszxt/huddle/actions/workflows/ci.yml/badge.svg)](https://github.com/sszxt/huddle/actions/workflows/ci.yml)

Run GGUF models across several Linux machines when no single box has enough
memory to hold them.

Huddle GPU-accelerates on Linux by orchestrating llama.cpp's RPC backend:
cross-vendor by way of Vulkan, so NVIDIA, AMD, Intel and CPU-only nodes can
share one cluster.

Huddle does not implement inference or model parallelism. llama.cpp already
splits layers across networked `rpc-server` processes. Huddle decides the split,
starts and supervises the processes, and puts an OpenAI- and
Anthropic-compatible API in front.

![The web UI's chat screen](docs/img/chat.png)

![The Cluster page: one node, its CPU, memory and GPUs, and where the model's layers sit](docs/img/cluster.png)

*Screenshots of the web UI running against the fake llama.cpp binaries used
by the tests, in headless Chrome: the reply is the fake's fixed text, and the
GPUs and layers are its synthetic inventory, not a real cluster. The address
is masked. Retake them with `scripts/ui-smoke/screenshots.mjs`.*

## Install

Run this on every Linux PC that should share its GPU:

```sh
curl -fsSL https://raw.githubusercontent.com/sszxt/huddle/main/install.sh | sh
```

Then open <http://localhost:8000> on any of them. The PCs find each other on
the local network; there is nothing to configure. The home screen shows how
much the cluster can hold and offers models that fit — one click downloads a
model and starts it, borrowing the other PCs' GPUs when it needs them.

The installer asks for your password once (sudo) and:

- installs Huddle with [uv](https://docs.astral.sh/uv/), which brings its own
  Python, at the exact dependency versions CI tested (`constraints.txt`);
- downloads llama.cpp's official prebuilt Vulkan release at the pinned build
  and checks its checksum — nothing is compiled; only the Vulkan runtime and
  your GPU driver are needed;
- starts Huddle as a systemd service, so it is back after every reboot;
- opens Huddle's two ports (8000, 50052) to the local subnet only, if `ufw`
  or `firewalld` is filtering. With no firewall active it says so with a
  warning: the ports are then open on every network the PC joins.

Re-run the same command to upgrade, on every PC: they must all run the same
llama.cpp build, which comes with Huddle. `huddle uninstall` removes the
service, firewall rules and llama.cpp (`--purge` also deletes downloaded
models, accounts and chat history). Pass options through with `sh -s --`,
e.g. `| sh -s -- --cluster lab` to keep this group of PCs separate from others
on the same network.

[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) covers configuration, backups,
upgrades, monitoring, TLS and troubleshooting.

### How the PCs work together

Every PC runs the same thing. The one where you start a model becomes the
*head*: it holds the model file and borrows GPUs from the others, which each
run a worker for it. You can chat from any PC's page — requests go to the
head — and starting a model on another PC hands the cluster over to it. One
model runs at a time. A PC that joins later is used the next time a model is
loaded, or straight away if the running model has layers on CPU it could take.
The head brings its model back after a reboot, waiting briefly for the PCs it
last ran with.

## Status

**On real hardware (history, autumn 2026):** a two-node cluster of two
RTX 5070s served a 32B Q4_K_M model that fits on neither GPU alone, fully
offloaded (64/64 layers) and split across both, at 27.7 tok/s generation.
Placement, supervision after a lost worker, peer rejoin and `huddle doctor`
were all exercised there. Those machines are no longer available, so
**nothing has run on GPUs since 2026-11-09**: everything since, including the
hardening described in
[PRODUCTION_READINESS_REPORT.md](PRODUCTION_READINESS_REPORT.md), is verified
against fake llama.cpp binaries, in a headless browser and in CI, and is
unverified on hardware.

| What | Where it was checked |
|---|---|
| Layer placement, multi-node split, worker-loss recovery, rejoin, doctor | real two-node cluster (dated, above) |
| Prebuilt llama.cpp release (devices, placement, speed match the source build) | real head node (dated) |
| Pinned llama.cpp checksums | against GitHub's published digests (`scripts/check-pin.py`; a CI step) |
| Everything in the control plane, API, accounts, setup and installer | 610 tests against fakes, 90% line coverage (CI runs them on every push) |
| Web UI | headless Chrome against the fakes (`scripts/ui-smoke/`; a CI job) |
| A two-PC install from the one-line installer | **not yet** |

- **v0** — single node behind an OpenAI-compatible API
- **v1** — multi-node layer split, supervision and restart, model switching,
  systemd units
- **v2** — peer discovery over mDNS
- **v3** — capacity-aware placement (out-of-memory replanning, peer rejoin)
  plus `huddle tui`, a terminal dashboard built with `rich` for watching and
  controlling the cluster, with GPU utilization/temperature/power and
  generation speed. Demoed against a live cluster on real hardware, including
  real GPU metrics and measured tok/s.
- **Model downloads** — search Hugging Face and pull a GGUF straight to a
  node's model directory, no manual `scp`/`hf download` required. Available
  both from `huddle tui` and from the web UI's Workspace page. Unit-tested
  against fakes and demoed manually; not yet exercised end-to-end against the
  real Hugging Face Hub through either UI.
- **Install and automatic clustering** — the one-line installer above, zero
  configuration, every PC equal (whichever one loads a model is the head),
  mDNS membership with worker leases, handover between PCs, and a first-run
  screen that offers models sized to the cluster. The prebuilt llama.cpp
  release was checked against the source build on the real head node
  (identical devices, placement and speed); the rest is tested against the
  fakes, including two nodes in one process on an in-memory network. Not
  yet run as a two-PC install on the real hardware.
- **Web UI** — a chat front end at `/ui`, laid out after Open WebUI's chat
  screen: streaming chat against the cluster's OpenAI-compatible API, model
  switching, per-user chat history (see Accounts), and the model manager under
  Workspace. A Cluster page maps every node live: addresses, CPU, memory, each
  GPU's VRAM/utilization/temperature/power, round-trip time from the head, and
  which layers sit on which device. Plain HTML, CSS and JS, no build step.
  Checked in a browser against the fake binaries only; not yet run against a
  live cluster.

- **Accounts** — sign-in for the web UI, as Open WebUI does it: the first
  account created is the admin. Made from the PC itself it needs nothing; from
  another device it needs a one-time setup code (`huddle admin-code`, also in
  the service log), so whoever reaches the page first on the network cannot
  take the admin account. Later sign-ups wait as *pending* until the
  admin approves them in the Admin Panel, where the admin can also add, edit
  and remove users, turn sign-ups off, or let new accounts in directly. Each
  user's chat history is kept on the PC serving the page, in one SQLite file
  (`~/.local/share/huddle/huddle.db`); every PC keeps its own accounts. Chats
  a browser kept from before sign-in can be imported on first sign-in.
  `accounts.enabled: false` returns to browser-only history with no sign-in.
  Tested against the fakes and driven in a headless browser (sign-up,
  approval, chat saved and reloaded, import); not yet run on a real node.

More nodes add capacity, not speed: pipeline parallelism runs one stage at a
time, and every node boundary costs a network round trip per token.

## Requirements

- Linux, x86_64 or arm64, with systemd. The prebuilt llama.cpp is built on
  Ubuntu; other glibc distributions usually work but are not tested here.
- A GPU with a Vulkan driver (NVIDIA, AMD or Intel). Without one, models run
  on CPU.
- PCs on the same local network, where multicast (mDNS) reaches between them.

## Commands

```sh
huddle doctor      # checks this PC, its peers and the live cluster
huddle discover    # lists the Huddle PCs on this network
huddle plan        # shows how a model's layers would be split
huddle admin-code  # the code the first account needs when made from another device
huddle tui         # terminal dashboard: monitor, control, download models
huddle setup       # re-run the install steps (what install.sh ends with)
```

Configuration is optional. Settings go in `~/.config/huddle/huddle.yaml`
(`huddle.example.yaml` lists every key); a `huddle.yaml` in the working
directory or `$HUDDLE_CONFIG` takes precedence, which is how a checkout runs.
The service also loads `~/.config/huddle/huddle.env` if it exists:
`.env.example` lists the variables Huddle reads, such as `HF_TOKEN` for gated
model downloads.

## API

Every PC serves the API on port 8000 and passes requests to the one running
the model, so a client can point at any of them. The routes are llama-server's
own: Huddle passes requests and replies on without translating them, and
streams arrive as they are generated.

| Route | Format |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions` | OpenAI Chat Completions, legacy Completions |
| `POST /v1/responses` | OpenAI Responses |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/embeddings`, `/v1/rerank` | embeddings and reranking, for models that support them |
| `POST /v1/chat/completions/input_tokens`, `/v1/responses/input_tokens`, `/v1/messages/count_tokens` | token counts |
| `GET /v1/models` | the loaded model |

So the OpenAI SDKs take `base_url="http://<pc>:8000/v1"` and the Anthropic
SDKs `base_url="http://<pc>:8000"`. With `api.api_key` set, send it as a
bearer token or in `x-api-key`. These routes are unit-tested against fake
llama.cpp binaries; the Responses, Messages and rerank routes have not yet
been run against a real llama-server.

## Development

```sh
uv sync
uv run huddle serve                  # from a checkout, with ./huddle.yaml or no config
uv run pytest && uv run ruff check && uv run mypy
```

After changing dependencies, regenerate the installer's pins with
`uv export --locked --no-dev --no-hashes --no-emit-project --format requirements.txt -o constraints.txt`
(CI fails if it is stale).

`HUDDLE_SOURCE=path/to/checkout sh install.sh` installs a working tree instead
of the GitHub release. `scripts/bootstrap-node.sh` builds llama.cpp from source
at the pinned commit (`src/huddle/llamacpp.pin`). `huddle setup` installs
upstream's Vulkan build only; upstream's release page also lists Linux CUDA,
ROCm and CPU builds, which Huddle does not install yet. Whatever a node runs,
every node must run the same llama.cpp commit.

`scripts/gpu-watch.py` shows GPU memory held by llama.cpp on each node,
separately from desktop applications.

## Security

**Huddle trusts your local network.** PCs join each other automatically, with
no pairing, so anything on the same network can use the cluster: the web UI and
API on port 8000 (also reachable from other devices at `http://<pc>:8000`), the
node control routes, and llama.cpp's RPC backend on port 50052, which has no
authentication and no encryption — upstream states it must never run on an
open network. Use Huddle on a home or lab network you control, never on public
or guest Wi-Fi. The installer opens the ports to the local subnet only; bind
`api.host: 127.0.0.1` to keep a PC from lending its GPU or serving its UI to
others. A WireGuard/Tailscale overlay (`discovery.advertise`) adds encryption
if the network is not otherwise trusted. Only model requests (`/v1/*`) check
`api.api_key`, which must then match on every PC; a signed-in web UI user
needs no key.

Web UI accounts keep people out of each other's chat history, not strangers
out of the cluster: model loading and the node routes stay open to the
network, and `/v1/*` stays open unless `api.api_key` is set. Passwords are
stored as scrypt hashes and sessions by their hash, but the page is plain HTTP,
so a password crosses the network unencrypted — another reason to keep Huddle
on a network you trust. The setup code treats a request as coming from "this
PC" by its connection address; behind a reverse proxy on the same PC every
request looks local, so there the first account is open to whoever gets there
first — create it before exposing the page.

What Huddle does to narrow that trust:

- **No cross-site writes.** Any web page a LAN user opens could otherwise
  POST to `http://<pc>:8000/cluster/stop`. Writes that a browser marks as
  coming from another origin are refused on every route; the other nodes, the
  CLI and OpenAI clients send no such header and are unaffected. This does not
  stop DNS rebinding, which would need authentication on the control routes.
- **A Content-Security-Policy on the web UI**: scripts only from the node, no
  framing, and model output cannot load remote images (which could carry a
  conversation to another server).
- **Private files**: the accounts database (and its WAL files) and the config
  file `huddle setup` writes are readable by their owner only.
- **The firewall step refuses to open ports** to a VPN tunnel address or a
  public network, and says so when there is no firewall at all.

## Tests

```sh
uv run pytest                    # everything, against the fakes (a few minutes)
uv run pytest tests/test_races.py tests/test_membership.py   # a slice
uv run pytest --cov=huddle       # with coverage

# The web UI in headless Chrome (Node 22+): serve it against the fakes in one
# terminal, then run the check in another. Each run needs a fresh server.
sh scripts/ui-smoke/serve-fake.sh
node scripts/ui-smoke/check.mjs "$(command -v google-chrome)"
```

There is no GPU anywhere in the test suite. Fake llama.cpp binaries in
`tests/fakes/` accept the real flag surface, record the command line Huddle
builds, reproduce llama.cpp's layer placement and out-of-memory output, and
stream a fixed reply. On top of them:

- **Contracts**: exact argv for llama-server and rpc-server, golden files
  captured from the real cluster (device lists, placement, OOM, aborts).
- **Properties**: the planner checked over thousands of generated clusters
  (Hypothesis); the GGUF reader fuzzed with hostile headers.
- **Clusters in one process**: two nodes on an in-memory LAN for discovery,
  leases and handover; a real second agent over HTTP for worker start, loss
  and recovery.
- **Races and failures**: a stop during a load, requests during a load, a
  worker silent past its lease, an address reused by another node, hostile
  mDNS records, a log line too long to read, a missing binary.
- **The edges people touch**: every CLI command, `huddle setup` (commands
  recorded, not run), the installer script run against stand-ins for uv and
  huddle, the config file and `.env.example`.
- **The web UI**: every request the page makes is checked against the
  server's routes, and `scripts/ui-smoke/` drives it in headless Chrome
  (sign-up, a streamed chat, dialogs, deletes, the Content-Security-Policy).

CI also checks formatting, strict types, shell scripts, that `constraints.txt`
matches `uv.lock`, and that the pinned llama.cpp checksums match the release.

A green run shows the code does what it was told; only a real cluster shows it
works.
