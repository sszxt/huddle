# Production readiness report

Huddle 0.2.0 + the changes released as 0.3.0, audited and hardened on 2026-12-01.

## Verdict

**Ready as a beta for its intended setting: a home or lab LAN whose members
trust each other.** Every critical and high-severity finding below is fixed
and has a regression test. **Not ready for untrusted networks**, by design
(no authentication on the cluster's control routes or llama.cpp's RPC port,
plain HTTP), and **not re-verified on GPU hardware**: the two test PCs have
been unavailable since 2026-11-09, so everything here was verified against
fake llama.cpp binaries, in headless Chrome and with static checks. The first
real two-PC install (section 6) is the remaining gate before calling it
production.

## 1. What Huddle is

A control plane over llama.cpp: each Linux PC runs one `huddle serve`
process (FastAPI). Nodes find each other over mDNS and poll each other's
`/agent/state`. The node where a model is loaded becomes the head: it plans a
layer split across every node's GPUs (`coordinator/planner.py`), leases a
`ggml-rpc-server` worker on each peer it needs, starts `llama-server --rpc`,
supervises the lot, and proxies an OpenAI-compatible API to it. A web UI
(plain ES modules) offers chat, per-user history in SQLite, a model browser
and a cluster view. `install.sh` + `huddle setup` install the pinned
prebuilt llama.cpp, a systemd unit and firewall rules. There is no database
server, no build step and no container; deployment is per-PC.

## 2. How the audit was done

- Read the whole codebase (10.2k lines of Python, 2.6k of JavaScript, the
  installer, scripts, CI), plus the project's own incident history.
- Three independent read-only reviews in parallel (web UI; install and
  deployment; control-plane concurrency). Every finding was then checked
  against the code before acting on it; findings that did not hold up were
  dropped.
- Measured the starting point: 478 tests passing, 86% line coverage, with the
  weakest modules `tui/app.py` 30%, `cli.py` 41%, `setup.py` 70%,
  `discovery.py` 72%.
- For each bug, a failing test first where practical (the log-drain hang, the
  stop-during-load race and the wrong `starting` status were each reproduced
  before being fixed), then the fix.

## 3. Findings and fixes

Severity is for the intended deployment (trusted LAN, a handful of PCs).

### Critical / high

| # | Finding | Impact | Fix | Test |
|---|---|---|---|---|
| H1 | Cross-site request forgery on the control routes. `/api/*` checked `Origin`, but `/cluster/*` and `/agent/*` did not, and several take no body. | Any web page a LAN user opened could stop the cluster, start a model, or stop a worker another PC was borrowing, with an auto-submitted form. | `SameOriginMiddleware` on every route of both apps: writes a browser marks as cross-site (`Origin` ≠ `Host`, or `Sec-Fetch-Site`) get 403. Non-browser clients send neither header. | `tests/test_sameorigin.py` |
| H2 | A stop during a model load was undone: the load re-marked the cluster wanted after releasing its lock, before the waiting stop resumed. | The model came back seconds after being stopped, counted as a crash; in a handover between PCs, two heads. The resume flag also survived reboots. | Stops are counted; a start that finishes after a stop arrived refuses to claim the cluster (`_claim_start`). | `tests/test_races.py::test_a_stop_during_a_load_is_not_undone` |
| H3 | Membership adopted a different node's report when an address was reused (DHCP move, reinstall). | One PC's GPU planned twice and its endpoint passed twice to `--rpc`: load failures and OOM retries. | Reports with another node's id are a miss (configured addresses follow the new node); `plan_peers` keeps one entry per endpoint, live first. | `tests/test_membership.py` |
| H4 | `ManagedProcess._drain` died on a line over 64 KiB (asyncio's readline limit). | Nothing read llama-server's output again; once the pipe filled, llama-server blocked: a hung cluster, no error. `-lv 5` can log a whole prompt on one line. | Overlong lines are dropped with a marker and draining continues. | `tests/test_process.py::test_an_overlong_line_does_not_stop_the_output_being_read` (hung before the fix) |
| H5 | Setup reported "✓ no active firewall" and a refused sudo as "no firewall"; it opened ports to whatever the default route was (a VPN /32, a public network). | Unauthenticated control and RPC ports open on every network a laptop joins, with a green tick. | A warning instead of a tick; a failed `ufw status` stops setup; the C locale for parsing; private, non-tunnel subnets only. | `tests/test_setup.py` (firewall tests) |
| H6 | `install.sh` installed whatever dependency versions were newest that day (no lock), from an unbounded `main`. | A breaking upstream release breaks every new install while CI stays green; PCs installed on different days differ. | `constraints.txt` exported from `uv.lock`, used by the installer; CI fails if it is stale. Older refs without it still install. | `tests/test_install_script.py`; CI step |

### Medium

| # | Finding | Fix | Test |
|---|---|---|---|
| M1 | Membership polling ended for good on any unexpected error (e.g. `httpx.InvalidURL` from an IPv6 address), silently; other background tasks likewise. | Every failure is a miss; the loop survives any round; `tasks.spawn` logs any background task's failure when it happens. | `test_membership.py` (polling tests) |
| M2 | A worker on a PC that lost power was never treated as lost (silence was "not evidence"). Requests would hang on it. | Past `rpc.lease_timeout` without an answer the worker is gone (its agent has stopped it by then anyway), and the cluster rebuilds. | `test_races.py::test_a_worker_silent_past_its_lease_counts_as_lost` |
| M3 | `build_plan` ran the hardware probe (subprocesses, seconds) and the GGUF read on the event loop. | `asyncio.to_thread`. | `test_races.py::test_planning_does_not_stall_other_requests` |
| M4 | The documented `resume_since` tie-break was never implemented: after a power cut two PCs could both resume and stay separate heads. | The newer decision proceeds; the other stands down and lends. Ties by id. | `test_membership.py` (resume tests) |
| M5 | The accounts database's WAL/SHM files (holding hashes and chats) were 0644. | Database pre-created 0600 so SQLite's side files inherit it; tightened on every open. | `test_accounts.py` (permission tests) |
| M6 | A missing llama.cpp binary answered a bare 500 on `/agent/*`; a borrowing head reported only "500". | Converted to `ProcessError` at the service boundary: 409 with the reason. | `test_agent.py` |
| M7 | A manual load reported `starting: false`: `/health` said `backend_down`, the API told callers to load a model. (Found by a new test.) | Loads are tracked explicitly (`_loading`); requests during one get 503 `model_loading` with `Retry-After`. | `test_races.py::test_a_request_during_a_load_is_told_to_retry` |
| M8 | Setup: old llama.cpp release deleted before the restart; changed ports left old rules open and forgotten; firewalld blocked mDNS; XDG directories could differ between setup and service; config file 0644. | Prune after restart; replace rules on any change; mDNS rich rule; XDG and an env file in the unit; config 0600. | `test_setup.py` |
| M9 | Web UI: Enter confirmed a dialog even with Cancel focused (deleting chats or users); a chat deleted mid-stream came back; model output could load remote images (exfiltration); no CSP; interrupted or empty replies stuck as a skeleton; one Stop slot for all chats. | Each fixed; CSP and security headers on every response. | `scripts/ui-smoke/check.mjs` (20 checks, headless Chrome); `test_web.py` |
| M10 | Malformed mDNS records raised inside background tasks; the advertised address went unvalidated into URLs and `--rpc`. | `peer_from_record`, a pure parser that drops unusable records. | `test_discovery.py` |

### Low

All fixed, each with a test: non-object JSON bodies on `/v1/*` (500 → 400);
config crashes and gaps (empty section + override, non-mapping file, port
range, port clashes, `ctx_size`/`parallel` bounds); `huddle model` traceback;
unbounded graceful shutdown (now 10 s, so cleanup runs before systemd's
SIGKILL); a lease watcher that could stop a newly lent worker; a stray
llama-server satisfying readiness; duplicate workers after restarting a dead
head; supervisor decisions applied to a newer plan; peer calls without a
connect timeout while holding the cluster lock; `--purge` keeping chat
history; installer not wrapped in a function; unit file quoting; re-run
options silently ignored; links without `noopener`; silent sign-out and
download failures; account history mixed with browser history on a failed
load; unlabelled icon buttons; role select demoting on arrow keys; invisible
keyboard focus and unreachable message actions.

## 4. What remains (known, not fixed)

| Risk | Why it is not fixed | Mitigation now | Suggested next step |
|---|---|---|---|
| Control routes (`/cluster/*`, `/agent/*`) have no authentication | Deliberate: zero-config joining on a trusted LAN. Cross-site browser attacks are now blocked; **DNS rebinding is not** (a page served from a name that resolves to the node is same-origin). | Trusted LAN only; firewall to the subnet. | An optional cluster secret sent by nodes and checked on control routes, or a `Host` allowlist. |
| llama.cpp RPC (50052) is unauthenticated and unencrypted | Upstream's protocol. | Subnet firewall; Tailscale/WireGuard via `discovery.advertise`. | — |
| Plain HTTP for the web UI | No certificates on a zero-config LAN. | Reverse proxy with TLS (docs/DEPLOYMENT.md §7). | — |
| **Nothing re-run on GPUs since 2026-11-09** | No hardware. | Fakes reproduce llama.cpp's argv, placement and OOM output from golden files. | A real-binary end-to-end job in CI with a tiny CPU model (planned; the CPU asset's digest is published). Then a two-PC install. |
| CI jobs added in this pass (shell checks, constraints, pin check, UI smoke) have not run on GitHub | Not pushed. Each was run locally: shellcheck, actionlint, the pin check against the live release, the UI check. | — | Push a branch and confirm the run. |
| ~~Backend `api_key` is on llama-server's command line (visible in `ps` to local users)~~ | **Fixed after this report** (issue #3): the key goes in llama-server's environment (`LLAMA_API_KEY`, checked at b10976). It was also served by `/agent/backend`'s argv, and setting it made every proxied request 401. | — | — |
| No systemd sandboxing (`NoNewPrivileges` etc.) | `nvidia-modprobe` is setuid; sandboxing could stop GPU init on a headless boot, and that cannot be tested without hardware. | Runs as the user, not root. | Try on hardware, then add. |
| Shutdown waits for an in-progress model download | `hf_hub_download` runs in a thread that cannot be cancelled. | systemd kills after 90 s. | Download in a subprocess. |
| Two tabs editing one chat overwrite each other | Chats are saved whole, no version check. | — | Send `updated_at`, 409 on conflict. |
| Web fonts load from Google | UI design choice. | Fallback fonts offline. | Vendor the two fonts. |
| Expired sessions are purged only at start; sign-in throttling is per process and in memory | LAN scale. | — | Periodic purge. |
| `tui/app.py` coverage is low (interactive loop) | Terminal input is awkward to test; the poller and renderer are covered. | — | Drive the key handler directly. |

## 5. Verification performed

All on the dev PC (Windows 11, WSL2 Ubuntu) and with read-only GitHub API calls. No GPU code, no model, no llama.cpp ran.

| Check | Result |
|---|---|
| `ruff check`, `ruff format --check` | clean |
| `mypy --strict` (src + tests, 90 files) | clean |
| Full test suite against the fakes | **610 passed, 0 failed** (was 478), 9 min 19 s on the dev PC |
| Line coverage | **90%** (was 86%): `cli.py` 41→95%, `setup.py` 70→81%, `membership.py` 85→90%, `discovery.py` 72→75%; `tui/app.py` unchanged at 30% |
| Web UI in headless Chrome (`scripts/ui-smoke/check.mjs`) | 20/20 checks, 0 CSP violations, 0 unexpected console errors |
| Pinned llama.cpp checksums vs GitHub's published digests (`scripts/check-pin.py`) | both match (vulkan-x64, vulkan-arm64) |
| `shellcheck --severity=warning`, `sh -n`, `dash -n` on install.sh and scripts | clean |
| `actionlint` on the workflow | clean |
| Clean shutdown under SIGTERM | llama-server child stopped, no orphans |

New test files: `test_sameorigin.py`, `test_races.py`, `test_membership.py`,
`test_cli.py`, `test_install_script.py`; extended: `test_accounts.py`,
`test_agent.py`, `test_api.py`, `test_config.py`, `test_discovery.py`,
`test_process.py`, `test_setup.py`, `test_web.py`, `test_symmetric.py`.

## 6. Before calling it production

1. Push a branch and see every CI job green, including the new ones.
2. Add the real-binary job: CPU llama.cpp release (digest already published),
   a tiny GGUF, two nodes on loopback, a real completion, a killed worker
   recovering. Runs on GitHub's runners, never on the dev PC.
3. Install on two real PCs with the one-line installer, and walk
   `docs/DEPLOYMENT.md` end to end: first account, a model too big for one
   GPU, a worker PC powered off mid-chat, a reboot of each.
4. Decide on control-route authentication if the cluster will ever share a
   network with people or devices you do not trust.

## 7. Documentation

- `README.md`: install, honest status table, security posture, tests.
- `docs/DEPLOYMENT.md`: prerequisites, install, configuration, database and
  backups, upgrades, monitoring with `/health`, TLS, removal, troubleshooting.
- `.env.example`: every environment variable Huddle reads (a test keeps it
  exact).
- `CHANGELOG.md`: this pass under Unreleased.
