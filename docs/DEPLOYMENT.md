# Deploying and running Huddle

How to put Huddle on a group of Linux PCs and keep it running. For what
Huddle is, see the [README](../README.md); for what has and has not been
verified, see [PRODUCTION_READINESS_REPORT.md](../PRODUCTION_READINESS_REPORT.md).

**Where Huddle belongs:** a home or lab network you control. PCs join each
other with no pairing, the cluster's control routes and llama.cpp's RPC port
have no authentication, and the web UI is plain HTTP. Never expose any of its
ports to the internet or run it on public or guest Wi-Fi.

## 1. Before you start

Each PC needs:

- Linux on x86_64 or arm64 with systemd. The prebuilt llama.cpp is built on
  Ubuntu; other glibc distributions usually work but are not tested.
- A GPU with a Vulkan driver (NVIDIA, AMD or Intel). Without one, models run
  on CPU. Check with `vulkaninfo --summary` or, after installing,
  `huddle devices`.
- A user account with `sudo` (setup asks once; nothing runs as root after).
- `curl`. Python is not needed: uv brings its own.
- Disk for models: a 7B Q4 model is about 4.5 GB, a 32B about 19 GB, on the PC
  that loads it. PCs that only lend their GPU keep a tensor cache instead
  (`~/.cache/llama.cpp/rpc`), the size of the layers they held.

The network:

| Port | Protocol | What | Reachable from |
|---|---|---|---|
| 8000 | TCP | web UI, OpenAI API, cluster and agent routes | the LAN |
| 50052 | TCP | llama.cpp RPC worker (no auth, no encryption) | the LAN |
| 5353 | UDP | mDNS, for finding the other PCs | the LAN (multicast) |
| 8080 | TCP | this PC's llama-server | loopback only |

`huddle setup` opens 8000 and 50052 to the local subnet (and mDNS, under
firewalld) if ufw or firewalld is active. Every PC must run **the same
llama.cpp build**, which comes with Huddle: install the same Huddle version
on all of them.

## 2. Install

On every PC:

```sh
curl -fsSL https://raw.githubusercontent.com/sszxt/huddle/main/install.sh | sh
```

It installs the latest GitHub release, not `main`, and says which tag it chose.
If that lookup fails (GitHub unreachable or rate-limited) it stops and says so
rather than installing something else. To pin a version, so PCs installed on
different days match, pass the tag as `HUDDLE_REF`, the same one on every PC;
`HUDDLE_REF=main` installs unreleased code:

```sh
curl -fsSL https://raw.githubusercontent.com/sszxt/huddle/main/install.sh | HUDDLE_REF=v0.3.0 sh
```

The installer:

1. installs uv if missing, then Huddle with `uv tool install`, at the exact
   dependency versions in `constraints.txt` (exported from `uv.lock`, the
   versions CI tested);
2. runs `huddle setup`, which downloads upstream's prebuilt llama.cpp release
   at the pinned build and refuses it unless its sha256 matches
   `src/huddle/llamacpp.pin`, installs any missing shared libraries with
   apt/dnf/pacman, writes `~/.config/huddle/huddle.yaml` (mode 0600) if there
   is none, installs and starts `/etc/systemd/system/huddle.service`, and opens
   the firewall to the local subnet.

Read what setup prints. Lines starting with `!` need your attention:

- `! no active firewall`: ports 8000 and 50052 are reachable from every network
  this PC joins. On a laptop, `sudo ufw enable` and re-run `huddle setup`.
- `! ... is a single address (a VPN tunnel?)` or `is not a private network`:
  the default route is not your LAN (a full-tunnel VPN, a Tailscale exit node),
  so nothing was opened. Open the ports to your LAN yourself, or re-run setup
  with the VPN off.
- `! llama.cpp sees no GPU`: install your GPU's Vulkan driver, then re-run.

Options go after `sh -s --`, for example a cluster name that keeps this group
of PCs separate from others on the same network:

```sh
curl -fsSL .../install.sh | sh -s -- --cluster lab
```

Setup never rewrites an existing config; an option that disagrees with it is
reported and ignored. Edit the file instead.

### First account

Open `http://<any-pc>:8000`. The first account becomes the admin. From the
PC itself it needs nothing; from another device it needs the setup code that
`huddle admin-code` prints (also in `journalctl -u huddle`), so whoever reaches
the page first cannot take the admin account. Later sign-ups wait as *pending*
until the admin approves them (Admin Panel). Accounts belong to the PC serving
the page; each PC has its own.

## 3. Configuration

Configuration is optional; every key has a default.

- **`~/.config/huddle/huddle.yaml`**: everything. `huddle.example.yaml` in the
  repository lists every key with its default and why. Unknown keys are
  refused, so a typo fails loudly at start. Check the result with
  `huddle config`.
- **`~/.config/huddle/huddle.env`**: environment variables for the service,
  loaded by the systemd unit if the file exists. `.env.example` in the
  repository lists the ones Huddle reads: `HF_TOKEN` (for gated Hugging Face
  downloads; keep it here, not in YAML), `HUDDLE_CONFIG`, and the `HUDDLE_*`
  overrides for single values. Make it `chmod 600`.

Restart after editing either: `sudo systemctl restart huddle`. Re-run
`huddle setup` after changing `api.port` or `rpc.port`, so the firewall rules
follow.

Settings worth knowing:

| Key | Default | When to change it |
|---|---|---|
| `api.api_key` | none | Require a key on `/v1/*` (OpenAI clients). Must be the same on every PC. A signed-in web UI user needs none. |
| `api.host` | `0.0.0.0` | `127.0.0.1` keeps this PC from lending its GPU or serving its UI to others. |
| `discovery.cluster` | `default` | Separate groups of PCs on one network. |
| `discovery.advertise` | LAN address | A stable address (Tailscale/WireGuard) for peers to dial. |
| `backend.ctx_size` | 4096 | Longer context costs KV-cache memory on every device. |
| `planner.headroom` | 0.15 | Raise if loads fail with out-of-memory near the limit. |
| `accounts.enabled` | true | `false`: no sign-in, chat history stays in each browser. |

## 4. Upgrading

Re-run the install command on **every** PC, with the same `HUDDLE_REF` (or at
the same time, so each finds the same latest release). The
llama.cpp pin travels with Huddle, and the RPC handshake refuses a peer built
from a different llama.cpp, so a cluster with mixed versions loses the PCs
that differ (`huddle doctor` names them).

Setup restarts the service and only then removes the previous llama.cpp
release, so a setup that stops part-way leaves the node running the old one.

### The accounts database

Users, sessions and chats live in one SQLite file,
`~/.local/share/huddle/huddle.db` (WAL mode; the `-wal` and `-shm` files beside
it are part of it). It is created mode 0600 and tightened to 0600 on every
start. Its schema version is stored in the file (`PRAGMA user_version`):
Huddle creates the schema on first start, and refuses a file written by a
newer Huddle rather than damage it, so a downgrade fails loudly. There has
been one schema version so far; a future change to it will migrate in
`AccountStore.open` at start, with no separate step to run. Back the file up
before an upgrade (section 5).

## 5. Backups

What to keep, per PC:

- `~/.local/share/huddle/huddle.db`: accounts and chat history.
- `~/.config/huddle/`: config and environment file.
- `~/.local/state/huddle/state.json`: the node's identity and what it should
  resume after a reboot. Losing it is harmless; the node gets a new identity.
- Models (`~/.local/share/huddle/models`) can be downloaded again.

Back up the database while Huddle runs with SQLite's online backup, which is
safe in WAL mode (copying the file alone can miss recent writes in `-wal`):

```sh
sqlite3 ~/.local/share/huddle/huddle.db ".backup '/path/to/huddle-$(date +%F).db'"
```

To restore: `sudo systemctl stop huddle`, delete `huddle.db-wal` and
`huddle.db-shm`, copy the backup to `huddle.db`, `chmod 600` it, start again.

## 6. Operating it

```sh
systemctl status huddle            # running?
journalctl -u huddle -f            # Huddle's log (llama.cpp output is in /agent/backend/logs)
huddle doctor                      # checks binaries, build, devices, peers, placement
curl -s localhost:8000/health      # one-line status, for monitoring
huddle tui                         # live dashboard
```

`/health` reports `status`:

| status | meaning | action |
|---|---|---|
| `ok` | serving (here, or on the head this PC forwards to) | none |
| `starting` | a model is loading; large ones take minutes | wait |
| `degraded` | a model is wanted but the server is down; `detail` says why | read `detail`; the supervisor retries with backoff; if it says the restart limit is exhausted, fix the cause and start the model again |
| `backend_down` | no model loaded | load one in the web UI |

Alert on `degraded`, not on `backend_down`. The supervisor restarts a crashed
model server (and the workers it depends on) with exponential backoff, up to
`supervisor.max_restarts` attempts, forgiving earlier ones after a stable
`supervisor.stable_after`. A worker whose PC stops answering for longer than
`rpc.lease_timeout` is treated as lost, and the cluster is rebuilt without
waiting for a request to fail.

Stopping: `sudo systemctl stop huddle` waits up to 10 seconds for open chats,
then stops llama-server and releases any GPUs it borrowed. A model loaded by
hand comes back after a reboot unless it was stopped in the UI.

## 7. Putting TLS in front

The web UI is plain HTTP, so passwords and session cookies cross the LAN in
the clear. To add TLS, put a reverse proxy (Caddy, nginx) on the same PC in
front of port 8000 and bind Huddle to loopback (`api.host: 127.0.0.1`).
Caveats:

- Create the first (admin) account **before** exposing the proxy: behind a
  proxy on the same PC every request comes from 127.0.0.1, so the setup-code
  check sees every visitor as local.
- Pass the `Host` header through unchanged (the proxy default in Caddy;
  `proxy_set_header Host $host;` in nginx): browser writes are only accepted
  when their `Origin` matches it.
- Disable response buffering for `/v1/` (nginx: `proxy_buffering off;`), or
  streamed replies arrive in one piece at the end.
- Binding to loopback also stops this PC lending its GPU; use a second
  listener or keep the proxy for the UI only on one PC.

## 8. Removing it

```sh
huddle uninstall            # service, firewall rules, llama.cpp; keeps models and chats
huddle uninstall --purge    # also models, config, node identity, accounts and chats
uv tool uninstall huddle    # the command itself
```

`--purge` does not touch a `models.dir` you set elsewhere, or llama.cpp's
tensor cache in `~/.cache/llama.cpp/rpc` (delete it to free that space).

## 9. Troubleshooting

| Symptom | Likely cause | Check |
|---|---|---|
| PCs do not see each other | mDNS blocked, different `discovery.cluster`, or different networks | `huddle discover` on each; firewall allows udp/5353 |
| A peer is listed but never used | different llama.cpp build | `huddle doctor` ("same commit"); re-run the installer on every PC |
| Load fails with out of memory | plan too tight | `huddle plan`; raise `planner.headroom` or lower `backend.ctx_size` |
| Connection timeouts to 50052 | firewall dropping the RPC port | re-run `huddle setup`, or open 50052 to the subnet |
| Chat answers "still loading" | the head is loading a model | wait; `/health` shows `starting` |
| "cross-site request refused" (403) | a browser page from another origin, or a proxy rewriting `Host` | see section 7 |
