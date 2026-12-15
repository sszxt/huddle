#!/usr/bin/env python3
"""A stand-in for ``llama-server``.

The dev box has no llama.cpp, so the suite drives this instead. It mirrors the
subset of upstream's interface Huddle actually depends on, and — the real point
— records the argv it was invoked with, so tests can assert on the exact command
line Huddle would have run.

Controlled by environment variables:
  LLAMA_API_KEY        llama-server's own: comma-separated API keys, checked on
                       every route but /health and /v1/health, as upstream does
  HUDDLE_FAKE_ARGV     file to write the received argv to, as JSON
  HUDDLE_FAKE_DEVICES  newline-separated device lines for --list-devices
  HUDDLE_FAKE_DELAY    seconds to wait before binding, to exercise readiness
  HUDDLE_FAKE_MAX_LOCAL_LAYERS
                       run out of device memory, with llama.cpp's real Vulkan
                       error lines, when a single-node launch offloads more
                       entries (-ngl: layers plus the output head) than this
  HUDDLE_FAKE_OOM_DEVICE
                       device named in that error (default Vulkan0)
  HUDDLE_FAKE_VERSION  what --version reports, to simulate a mismatched build
  HUDDLE_FAKE_LOG_FLOOD
                       lines of filler to print after startup, the way -lv 5
                       buries everything useful under noise
  HUDDLE_FAKE_TOKENS_PER_SEC
                       emit a canned "... tokens per second)" line after
                       startup, to exercise BackendStatus.tokens_per_sec

At -lv 5 it prints "layer N assigned to device X" lines using the rule measured
on real hardware: entries 0..n_layer, the first n_layer+1-ngl on CPU, the rest
split contiguously by --tensor-split in device order, RPC devices first.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# The GGUF reader is plain stdlib, so the fake can use the real one to learn how
# many layers the model has, the same way llama.cpp does.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from huddle.gguf import GGUFError, read_gguf

# The pinned prebuilt release's own output (b10976 on sameer), so version
# checks see what they would see on a node installed by `huddle setup`.
FAKE_VERSION = "version: 0.4.1-dev (build 10976, commit 987498f45)"

DEFAULT_DEVICES = (
    "Available devices:\n"
    "  Vulkan0: NVIDIA GeForce RTX 5070 (12227 MiB, 11041 MiB free)\n"
    "  Vulkan1: Intel(R) Graphics (RPL-S) (8192 MiB, 7900 MiB free)\n"
)

CHAT_REPLY = "huddle fake response"

# tools/server/server-http.cpp at b10976: routes that need no API key.
PUBLIC_PATHS = frozenset({"/health", "/v1/health"})


def api_keys_from_env() -> tuple[str, ...]:
    """Keys the way llama-server reads LLAMA_API_KEY: comma-separated, empties dropped."""
    return tuple(key for key in os.environ.get("LLAMA_API_KEY", "").split(",") if key)


def build_parser() -> argparse.ArgumentParser:
    """Accept the flag surface Huddle builds, so a wrong flag fails loudly."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-m", "--model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("-c", "--ctx-size", type=int, default=4096)
    parser.add_argument("-np", "--parallel", type=int, default=1)
    parser.add_argument("-ngl", "--gpu-layers", "--n-gpu-layers", dest="gpu_layers", default="0")
    parser.add_argument("--rpc")
    parser.add_argument("--tensor-split")
    parser.add_argument("--alias")
    parser.add_argument("--log-file")
    parser.add_argument("-lv", "--verbosity", type=int, default=3)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--version", action="store_true")
    return parser


class Handler(BaseHTTPRequestHandler):
    args: argparse.Namespace
    api_keys: tuple[str, ...] = ()

    def log_message(self, *_: object) -> None:  # keep test output readable
        pass

    def _authorized(self) -> bool:
        """llama-server's key check: Bearer or X-Api-Key, with its 401 body."""
        if not self.api_keys or self.path in PUBLIC_PATHS:
            return True
        given = self.headers.get("Authorization") or self.headers.get("X-Api-Key") or ""
        if given.removeprefix("Bearer ") in self.api_keys:
            return True
        self._send(
            401,
            {"error": {"message": "Invalid API Key", "type": "authentication_error", "code": 401}},
        )
        return False

    def _send(self, code: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._authorized():
            return
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/props":
            self._send(200, {"model_path": self.args.model, "n_ctx": self.args.ctx_size})
        elif self.path == "/v1/models":
            name = self.args.alias or (self.args.model or "fake-model")
            self._send(200, {"object": "list", "data": [{"id": name, "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            return
        reply = POST_ROUTES.get(self.path)
        if reply is None:
            self._send(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            request = json.loads(raw)
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid json"})
            return

        events = STREAMS.get(self.path)
        if events is not None and request.get("stream"):
            self._stream(events(request))
        else:
            self._send(200, reply(request))

    def _stream(self, events: list[tuple[str | None, object]]) -> None:
        """Emit SSE events one write at a time, so proxy buffering bugs surface
        in tests. An event with a name gets an ``event:`` line, as upstream's
        Responses and Anthropic streams do."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for name, data in events:
            line = data if isinstance(data, str) else json.dumps(data)
            prefix = f"event: {name}\n" if name else ""
            self.wfile.write(f"{prefix}data: {line}\n\n".encode())
            self.wfile.flush()


# Reply shapes follow llama-server at b10976 (tools/server/server-task.cpp,
# server-common.cpp), trimmed to the fields a client checks first.
Request = dict[str, object]
Event = tuple[str | None, object]


def model_of(request: Request) -> object:
    return request.get("model", "fake-model")


def count_tokens(value: object) -> int:
    """A stand-in tokenizer: one token per word of every string in the request."""
    if isinstance(value, str):
        return len(value.split())
    if isinstance(value, list):
        return sum(count_tokens(item) for item in value)
    if isinstance(value, dict):
        return sum(count_tokens(item) for key, item in value.items() if key != "model")
    return 0


def chat_reply(request: Request) -> dict[str, object]:
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "model": model_of(request),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": CHAT_REPLY},
                "finish_reason": "stop",
            }
        ],
    }


def chat_stream(request: Request) -> list[Event]:
    events: list[Event] = [
        (
            None,
            {
                "id": "chatcmpl-fake",
                "object": "chat.completion.chunk",
                "model": model_of(request),
                "choices": [{"index": 0, "delta": {"content": token + " "}}],
            },
        )
        for token in CHAT_REPLY.split()
    ]
    return [*events, (None, "[DONE]")]


def embeddings_reply(request: Request) -> dict[str, object]:
    return {
        "object": "list",
        "model": model_of(request),
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    }


def responses_reply(request: Request) -> dict[str, object]:
    return {
        "id": "resp_fake",
        "object": "response",
        "model": model_of(request),
        "status": "completed",
        "output": [
            {
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "annotations": [], "text": CHAT_REPLY}],
            }
        ],
    }


def responses_stream(request: Request) -> list[Event]:
    """Named events, and no [DONE]: upstream ends this stream by closing it."""
    created = {"id": "resp_fake", "object": "response", "status": "in_progress"}
    deltas: list[Event] = [
        (
            "response.output_text.delta",
            {"type": "response.output_text.delta", "item_id": "msg_fake", "delta": token + " "},
        )
        for token in CHAT_REPLY.split()
    ]
    return [
        ("response.created", {"type": "response.created", "response": created}),
        *deltas,
        (
            "response.completed",
            {"type": "response.completed", "response": responses_reply(request)},
        ),
    ]


def messages_reply(request: Request) -> dict[str, object]:
    return {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "model": model_of(request),
        "content": [{"type": "text", "text": CHAT_REPLY}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": count_tokens(request.get("messages")), "output_tokens": 3},
    }


def messages_stream(request: Request) -> list[Event]:
    """Anthropic's event sequence; like Responses, it has no [DONE]."""
    message = {**messages_reply(request), "content": [], "stop_reason": None}
    deltas: list[Event] = [
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": token + " "},
            },
        )
        for token in CHAT_REPLY.split()
    ]
    return [
        ("message_start", {"type": "message_start", "message": message}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        *deltas,
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 3},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]


def input_tokens_reply(request: Request) -> dict[str, object]:
    # Upstream labels both OpenAI counts "response.input_tokens", chat included.
    return {"object": "response.input_tokens", "input_tokens": count_tokens(request)}


def count_tokens_reply(request: Request) -> dict[str, object]:
    return {"input_tokens": count_tokens(request)}


def rerank_reply(request: Request) -> dict[str, object]:
    """Scores are the share of query words in each document, best first."""
    query = set(str(request.get("query", "")).lower().split())
    documents = request.get("documents")
    texts = [str(d) for d in documents] if isinstance(documents, list) else []
    scores = [
        len(query & set(text.lower().split())) / len(query) if query else 0.0 for text in texts
    ]
    ranked = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)
    top_n = request.get("top_n")
    if isinstance(top_n, int):
        ranked = ranked[:top_n]
    tokens = count_tokens(request.get("query")) + count_tokens(texts)
    return {
        "model": model_of(request),
        "object": "list",
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        "results": [{"index": i, "relevance_score": scores[i]} for i in ranked],
    }


POST_ROUTES: dict[str, Callable[[Request], dict[str, object]]] = {
    "/v1/chat/completions": chat_reply,
    "/v1/completions": chat_reply,
    "/v1/embeddings": embeddings_reply,
    "/v1/responses": responses_reply,
    "/v1/messages": messages_reply,
    "/v1/rerank": rerank_reply,
    "/v1/chat/completions/input_tokens": input_tokens_reply,
    "/v1/responses/input_tokens": input_tokens_reply,
    "/v1/messages/count_tokens": count_tokens_reply,
}

STREAMS: dict[str, Callable[[Request], list[Event]]] = {
    "/v1/chat/completions": chat_stream,
    "/v1/completions": chat_stream,
    "/v1/responses": responses_stream,
    "/v1/messages": messages_stream,
}


def emit(args: argparse.Namespace, line: str) -> None:
    """Print a log line, and append it to --log-file as llama.cpp would."""
    print(line, flush=True)
    if args.log_file:
        with open(args.log_file, "a") as handle:
            handle.write(line + "\n")


def local_device_ids() -> list[str]:
    listing = os.environ.get("HUDDLE_FAKE_DEVICES", DEFAULT_DEVICES)
    return [
        line.split(":", 1)[0].strip()
        for line in listing.splitlines()
        if ":" in line and not line.lower().startswith("available")
    ]


def f32(value: float) -> float:
    """Round to the nearest 32-bit float, as the C++ below computes in ``float``."""
    return float(struct.unpack("f", struct.pack("f", value))[0])


def split_points(weights: list[float]) -> list[float]:
    """The cumulative split points llama.cpp builds from ``--tensor-split``.

    Same order of operations as ``llama_model::load_tensors`` (b10976): running
    sums of the raw weights first, then each divided by the grand total, all in
    ``float``. For integer weights the sums are exact, so the last point is 1.0.
    """
    sums, running = [], 0.0
    for weight in weights:
        running = f32(running + weight)
        sums.append(running)
    total = running or 1.0
    return [f32(s / total) for s in sums]


def device_for_entry(weights: list[float], position: int, offloaded: int) -> int:
    """Which device holds the ``position``-th offloaded entry (0-based).

    llama.cpp takes ``upper_bound`` of ``position / offloaded`` over the split
    points: the first device whose point is strictly greater.
    """
    fraction = f32(position / offloaded)
    points = split_points(weights)
    return next((k for k, point in enumerate(points) if point > fraction), len(points) - 1)


def placement_lines(args: argparse.Namespace) -> list[str]:
    """Layer assignment output, following llama.cpp's layer-split rule."""
    try:
        n_layer = read_gguf(args.model).n_layers if args.model else 0
    except (GGUFError, OSError):
        return []

    total = n_layer + 1  # llama.cpp counts the output layer as one more entry
    try:
        requested = int(args.gpu_layers)
    except ValueError:
        requested = total
    offloaded = max(0, min(requested, total))
    first_gpu = total - offloaded

    local = local_device_ids()
    weights = [float(w) for w in args.tensor_split.split(",")] if args.tensor_split else []
    if not weights:
        names, weights = local[:1], [1.0]
    else:
        remote = len(weights) - len(local) if args.rpc else 0
        names = [f"RPC{i}" for i in range(max(remote, 0))] + local
        names = names[: len(weights)]

    lines = []
    for layer in range(total):
        device = "CPU"
        if layer >= first_gpu and offloaded:
            device = names[device_for_entry(weights, layer - first_gpu, offloaded)]
        lines.append(
            f"0.00.000.000 D load_tensors: layer {layer:3} assigned to device {device}, is_swa = 0"
        )
    return lines


def out_of_memory(args: argparse.Namespace) -> bool:
    """Whether this launch should fail the way an over-full GPU does.

    Only single-node launches: with --rpc the fake cannot tell which split
    position belongs to which device, since peers expose several each.
    """
    limit = os.environ.get("HUDDLE_FAKE_MAX_LOCAL_LAYERS")
    if limit is None or args.rpc:
        return False
    try:
        return int(args.gpu_layers) > int(limit)
    except ValueError:
        return True  # "all" or "auto" asks for everything


def main() -> int:
    argv_file = os.environ.get("HUDDLE_FAKE_ARGV")
    if argv_file:
        with open(argv_file, "w") as handle:
            json.dump(sys.argv, handle)

    args, _unknown = build_parser().parse_known_args()

    if args.version:
        print(os.environ.get("HUDDLE_FAKE_VERSION", FAKE_VERSION), file=sys.stderr)
        return 0

    if args.list_devices:
        sys.stdout.write(os.environ.get("HUDDLE_FAKE_DEVICES", DEFAULT_DEVICES))
        return 0

    delay = float(os.environ.get("HUDDLE_FAKE_DELAY", "0"))
    if delay:
        time.sleep(delay)

    if out_of_memory(args):
        device = os.environ.get("HUDDLE_FAKE_OOM_DEVICE", "Vulkan0")
        # Verbatim shape of the real failure captured on omarchy.
        emit(args, "ggml_vulkan: Device memory allocation of size 1071374336 failed.")
        emit(args, "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory")
        emit(args, f"E alloc_tensor_range: failed to allocate {device} buffer of size 1071374336")
        emit(args, f"E llama_model_load: error loading model: unable to allocate {device} buffer")
        emit(args, "E srv  llama_server: exiting due to model loading error")
        return 1

    Handler.args = args
    Handler.api_keys = api_keys_from_env()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    if args.verbosity >= 5:
        # llama.cpp prints a fitting dry run and then the real load.
        for _ in range(2):
            for line in placement_lines(args):
                emit(args, line)
    for i in range(int(os.environ.get("HUDDLE_FAKE_LOG_FLOOD", "0"))):
        emit(args, f"0.00.000.000 D arg_name_suffix: '' ({i})")
    tps = os.environ.get("HUDDLE_FAKE_TOKENS_PER_SEC")
    if tps:
        emit(
            args,
            f"eval time =   123.45 ms /    10 runs (  12.34 ms per token, {tps} tokens per second)",
        )
    emit(args, f"fake llama-server listening on {args.host}:{args.port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
