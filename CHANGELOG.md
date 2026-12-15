# Changelog

All notable changes to Huddle. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Entries say what was checked and where: "unit-tested" means against the fake
llama.cpp binaries in `tests/fakes/`, which shows the code does what it was
told and nothing more.

## [Unreleased]

### Added
- Web UI screenshots in the README (`docs/img/`), taken against the fakes by
  `scripts/ui-smoke/screenshots.mjs`.

### Changed
- `install.sh` installs the latest GitHub release instead of `main`, and stops
  with an explanation if it cannot look the release up. `HUDDLE_REF=main`
  installs unreleased code. Unit-tested against stand-ins for `uv` and `curl`.

## [0.3.0] - 2026-12-15

Production-readiness pass (2026-12-01): see PRODUCTION_READINESS_REPORT.md for
every finding and its test. All of it is unit-tested against the fakes and the
web UI was driven in headless Chrome; none of it has run on GPU hardware.

### Security
- Writes that a browser marks as coming from another site are refused on every
  route. Before, any web page a LAN user opened could stop the cluster, start a
  model or stop a worker another PC was borrowing (`/cluster/*` and `/agent/*`
  take no body, so nothing gave the request away).
- The web UI is served with a Content-Security-Policy, `nosniff`, a same-origin
  referrer policy and no framing. Images in model output are links, not
  fetched: a fetched image URL could carry the conversation elsewhere.
- The accounts database's `-wal` and `-shm` files were created readable by
  every local user (0644); now 0600, repaired on every start. The config file
  setup writes is 0600 (it is where `api.api_key` goes).
- `huddle setup` warns when no firewall is active instead of reporting success,
  no longer reads a refused sudo as "no firewall", and refuses to open ports to
  a VPN tunnel address or a public network.
- mDNS records with unusable ports or addresses are ignored.
- `backend.api_key` reaches llama-server through its environment
  (`LLAMA_API_KEY`), not its command line. Before, every local user could read
  it with `ps`, and anyone on the network could read it from `/agent/backend`.
  A `LLAMA_API_KEY` left in the environment Huddle starts from no longer
  reaches llama-server. Unit-tested against the fakes, which now check the key
  the way llama-server does.

### Fixed
- `"stream": true` sent to `/v1/embeddings`, which never streams, came back
  labelled `text/event-stream` around a plain JSON body.
- Setting `backend.api_key` made every chat request fail with 401: Huddle
  never sent the key to its own llama-server.
- A stop that arrived during a model load was undone when the load finished:
  the model came straight back, counted as a crash, and in a handover between
  PCs two heads could end up running.
- After a DHCP lease moved or a PC was reinstalled, the old entry adopted the
  new node's report, and that node's GPU was planned twice.
- A log line over 64 KiB from llama-server (a whole prompt at `-lv 5`) stopped
  Huddle reading its output; once the pipe filled, llama-server blocked and the
  cluster hung.
- Membership polling, the supervisor and other background tasks could die on
  an unexpected error without a word; polling now survives any one failure and
  every background task logs its failure.
- A worker on a PC that lost power was never treated as lost; past its lease
  it now is, and the cluster rebuilds before a request hangs on it.
- Hardware probes and GGUF reads ran on the event loop, stalling replies and
  peers' state polls during every plan.
- After a power cut, two PCs that had both been asked to serve each started;
  the more recent decision now wins and the other lends instead.
- A manual model load reported "backend_down", and chat requests during it were
  told to load a model; both now say it is loading, with a Retry-After.
- A missing llama.cpp binary answered 500 on `/agent/*`; now 409 with the reason.
- Starting again after the head died duplicated the worker list.
- A leftover llama-server on the backend port could pass for a new one.
- The lease watcher could stop a worker that a new head had just borrowed.
- Supervisor decisions made before waiting for the cluster lock could tear down
  a model switched in meanwhile.
- `/v1/*` bodies that are valid JSON but not objects answered 500.
- Config: an empty section plus a `HUDDLE_*` override crashed; ports are
  range-checked and must not clash; `ctx_size`/`parallel` must be positive; a
  file that is not a mapping says so.
- `huddle model` with no default model printed a traceback.
- Stopping the service waited forever for open streams; now 10 seconds.
- Setup: old llama.cpp releases are removed only after the service restarts;
  changing a port closes the old firewall rule; firewalld lets mDNS through;
  the unit honours moved XDG directories and quotes paths; options an existing
  config overrides are reported; `--purge` removes accounts and chat history.
- install.sh installs at the versions in `constraints.txt` (from `uv.lock`)
  and runs nothing if the download is cut off.
- Web UI: Enter in a confirmation dialog confirmed even with Cancel focused;
  a chat deleted while its reply streamed came back; a reply stopped before
  its first token, or interrupted by a reload, showed a loading skeleton
  forever; a second chat's reply took the first one's Stop button; a failed
  history load showed the browser's own chats as the account's; sign-out and
  download failures were silent; keyboard focus was invisible and message
  actions unreachable by keyboard.

### Added
- The API passes on llama-server's OpenAI Responses (`/v1/responses`),
  Anthropic Messages (`/v1/messages`) and rerank (`/v1/rerank`) routes, and
  its token counts (`/v1/chat/completions/input_tokens`,
  `/v1/responses/input_tokens`, `/v1/messages/count_tokens`), with streams
  passed through unbuffered and every route answering from any PC. A stream
  cut off mid-reply ends with the error event its format uses. `api.api_key`
  is also accepted in `x-api-key`, as Anthropic's SDKs send it. Unit-tested
  against the fakes; not yet run against a real llama-server.
- `~/.config/huddle/huddle.env`, loaded by the service if present, and
  `.env.example` listing the variables Huddle reads (`HF_TOKEN`, `HUDDLE_*`).
- `docs/DEPLOYMENT.md`; `PRODUCTION_READINESS_REPORT.md`.
- Tests for the CLI, races, membership failures, hostile mDNS records, the
  installer script and the UI's API contract; `scripts/ui-smoke/` drives the
  web UI in headless Chrome. CI checks shell scripts, `constraints.txt`, the
  llama.cpp pin against the release's published digests, and runs the UI check.

### Added (earlier in this release)
- Web UI accounts: the first account is the admin, later sign-ups wait for
  approval, and each user's chat history is kept on the PC serving the page
  (SQLite, scrypt password hashes). Unit-tested; not yet run on a real node.
- LICENSE (MIT), packaging metadata, issue templates.
- `huddle admin-code`: the first account, when created from another device,
  needs a one-time setup code (logged at start-up); from the PC itself it needs
  none. Wrong guesses count against the sign-in rate limit.
- Upstream failures reach API callers as OpenAI-shaped errors
  (`error.message/type/code`, and `detail` for the web UI): 503 with
  `Retry-After` while the cluster restarts its model server, 502 when it cannot
  be reached, 504 on a timeout. A stream that dies part-way ends with an error
  event and `[DONE]` instead of silently stopping.

### Fixed (earlier in this release)
- A model named in a request (`/cluster/start`, `/cluster/model`,
  `/cluster/plan`, `/agent/backend/start`) can no longer be an absolute path or
  contain `..`; it must be a plain `.gguf` file name. Download requests are
  validated the same way (`owner/name` repos, relative `.gguf` paths only).
- The first sign-up could be taken by anyone on the network (see
  `huddle admin-code` above).
- A dead model server surfaced as a bare 500.
- A corrupt or hostile `.gguf` header could make Huddle raise an unexpected
  error or try to allocate gigabytes (a lying length, a layer count of a
  billion, arrays nested thousands deep). It is now refused with a plain
  "not a readable GGUF" error. Found by fuzzing the parser.
- `huddle plan` now shows the placement a start would use: it applies
  `planner.reserve_mib` and drops peers that were given no layers.
- A GPU reporting 0 MiB free was planned as if its whole memory were free.

## [0.2.0] - 2026-09-28

### Added
- One-line installer (`install.sh`) and `huddle setup`: installs the pinned
  prebuilt llama.cpp release (checksum-verified), a systemd service and
  subnet-only firewall rules. No compiling.
- Zero-config clustering: every PC is equal, found over mDNS, and whichever
  loads a model becomes the head. Workers are leased and handed over between
  PCs.
- Web UI first-run screen with a catalog of models sized to the cluster, and
  models listed from every PC.
- Cluster page showing each node's hardware, round-trip time and which layers
  sit on which device.

### Changed
- llama.cpp is pinned to upstream release b10976 instead of a source build.

## [0.1.0] - 2026-09-15

The version from the first commit; nothing was tagged. Everything built up to
the installer work (2026-09-15 to 2026-09-26) is listed here.

### Added
- Single-node OpenAI-compatible API in front of `llama-server`.
- Multi-node layer split over llama.cpp RPC: GGUF header parser, placement
  planner, supervised restart, model switching, systemd units.
- mDNS peer discovery, out-of-memory replanning, peer rejoin.
- `huddle doctor`, `huddle tui`, Hugging Face model search and download, and
  a chat web UI.

Measured on two Ubuntu nodes with one RTX 5070 each (a past run, not
repeated since the hardware became unavailable): a 32B Q4_K_M model that fits
on neither GPU served fully offloaded across both at 27.7 tok/s generation.
