"""OpenAI-compatible embedding server, hardened.

Endpoints:
    POST /v1/embeddings   {"model":alias,"input":"..."|[..],"encoding_format":"float"|"base64",
                           "dimensions":N?}  -> OpenAI-shaped response
    POST /v1/rerank       {"model":alias,"query":"...","documents":["..."]|[{"text"}],
                           "top_n":N?,"return_documents":bool?}  -> {"results":[...]}
                           bi-encoder cosine (engine/embeddings.py#handle_rerank)
    GET  /v1/models       -> registered models (with NPU-availability flags)
    GET  /health[?deep=1] -> liveness ("ok") or deep probe (runs a probe embed)
    GET  /readyz          -> readiness probe (same deep check as /health?deep=1)
    GET  /metrics         -> request/text/error counts, latency, avg batch, per-backend
                             (JSON; `?format=prometheus` or `Accept: text/plain`
                             returns Prometheus text exposition format, engine/prometheus.py)

Hardening over the v0 server:
  - Thread-safety: each (model,backend) runs on a SINGLE worker thread. HTTP
    handler threads enqueue and block on a future; the worker is the only thing
    that touches the backend -> no concurrent embed() calls, no BO corruption.
  - Dynamic micro-batching: the worker coalesces concurrent requests into one
    embed() call (up to --max-batch texts within --batch-window-ms). For the NPU
    this turns a burst of single-query RAG lookups into one batch-64 forward,
    amortising the padding that otherwise wastes 64x compute per lone query.
  - Validation: input size/count limits with proper OpenAI-style error codes.
  - Graceful shutdown: SIGTERM/SIGINT stop workers + close the socket.

All bert384 models share one singleton Bf16Backend (see backends.py), which
matters because amdxdna serialises kernel execution, not because of any context
count limit (24+ hw_contexts hold simultaneously, measured). A different-shape
NPU family (qwen) uses its own kernels; the server loads lazily and reports a
clear 503 if a model/backend cannot be loaded.
"""
from __future__ import annotations
import json
import signal
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Queue

from .backends import (make_backend, gpu_available, npu_available,
                        compile_requested, EmbedBackend)
from .embeddings import (DEFAULT_MAX_INPUT_ITEMS, DEFAULT_MAX_TEXT_CHARS,
                         Limits, handle_embeddings, handle_rerank)
from .prometheus import prometheus_text
from .npu_geometry import NPU_BATCH
from .models import all_specs, resolve

# defaults tunable via CLI
DEFAULT_MAX_BATCH = NPU_BATCH     # one NPU forward; CPU benefits too. Derived
# from engine.npu_geometry.NPU_COMPILED_M -- do not restate a literal here (#81).
DEFAULT_BATCH_WINDOW_MS = 5.0   # coalesce window; 0 = no batching (still serialised)
LOG_LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40}
LOG_FORMATS = ("text", "json")


# ─── structured logging (#209) ──────────────────────────────────────────────

class ServerLog:
    """Small stderr logger with text/json formats and a level threshold.

    Kept dependency-free so the stdlib-only diagnostics package shape stays
    intact and tests can inject a stream. Fields are JSON-native values.
    """

    def __init__(self, level: str = "info", format: str = "text", stream=None):
        if level not in LOG_LEVELS:
            raise ValueError(f"unknown log level {level!r}; choose from {sorted(LOG_LEVELS)}")
        if format not in LOG_FORMATS:
            raise ValueError(f"unknown log format {format!r}; choose from {LOG_FORMATS}")
        self.level = level
        self.format = format
        self.stream = stream if stream is not None else sys.stderr
        self._threshold = LOG_LEVELS[level]
        self._lock = threading.Lock()

    def log(self, level: str, event: str, message: str = "", **fields):
        if LOG_LEVELS[level] < self._threshold:
            return
        if self.format == "json":
            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "level": level,
                "event": event,
            }
            if message:
                record["message"] = message
            record.update(fields)
            line = json.dumps(record, sort_keys=True)
        else:
            extra = " ".join(f"{k}={v}" for k, v in sorted(fields.items()))
            line = f"[{level}] {event}"
            if message:
                line += f": {message}"
            if extra:
                line += f" {extra}"
        with self._lock:
            self.stream.write(line + "\n")
            self.stream.flush()


# ─── metrics ─────────────────────────────────────────────────────────────────

@dataclass
class Metrics:
    requests: int = 0
    texts: int = 0
    errors: int = 0
    # per-BATCH averages divide by the batch count, so they must accumulate over
    # successful batches only; mixing failed batches (0 texts run, 0.0 ms) into
    # the same accumulators distorts the one number operators use to see whether
    # micro-batching coalesces (#39).
    ok_texts: int = 0
    ok_ms: float = 0.0
    batches: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def observe(self, n_texts: int, ms: float, ok: bool):
        with self._lock:
            self.requests += 1
            self.texts += n_texts
            if ok:
                self.batches += 1
                self.ok_texts += n_texts
                self.ok_ms += ms
            else:
                self.errors += 1

    def snapshot(self) -> dict:
        with self._lock:
            avg_batch = (self.ok_texts / self.batches) if self.batches else 0.0
            avg_ms = (self.ok_ms / self.batches) if self.batches else 0.0
            return {
                "requests": self.requests, "texts": self.texts,
                "errors": self.errors, "batches": self.batches,
                "avg_texts_per_batch": round(avg_batch, 2),
                "avg_inference_ms": round(avg_ms, 2),
                "total_inference_ms": round(self.ok_ms, 1),
            }


# ─── single-worker micro-batcher (thread-safe by construction) ───────────────

@dataclass(frozen=True)
class BatchOutcome:
    """What one submit() produced: the caller's vectors, the wall time it
    waited (queue + coalesced embed, ms) and the batch size it shared."""
    vecs: object            # np.ndarray [n_texts, dim]
    wall_ms: float
    batch_size: int


class BatchWorker:
    """One worker thread per backend. Serialises embed() AND coalesces requests.

    submit(texts) blocks until the worker has run (possibly batched with others).
    """

    def __init__(self, eng: EmbedBackend, metrics: Metrics,
                 max_batch: int, window_ms: float, name: str, log=None):
        self.eng = eng
        self.metrics = metrics
        self.max_batch = max_batch
        self.window_ms = window_ms
        self.name = name
        self.log = log if log is not None else ServerLog()
        self.q: Queue = Queue()
        self._stop = False
        self.thread = threading.Thread(target=self._loop, name=f"worker-{name}", daemon=True)
        self.thread.start()

    @property
    def backend_name(self) -> str:
        """The backend's own name (for the response's `xdna_meta.backend`)."""
        return str(getattr(self.eng, "name", "") or "")

    def submit(self, texts: list[str]) -> "BatchOutcome":
        """Run `texts` (coalesced with concurrent requests) -> BatchOutcome.

        Raises whatever the embed raised (transported through the Future)."""
        fut: Future = Future()
        self.q.put((texts, fut))
        t0 = time.monotonic()
        vecs, batch_size = fut.result()          # propagates worker exceptions
        wall_ms = (time.monotonic() - t0) * 1000
        return BatchOutcome(vecs=vecs, wall_ms=wall_ms, batch_size=batch_size)

    def stop(self):
        self._stop = True
        self.q.put(([], None))                   # nudge the blocking get()

    def _loop(self):
        while not self._stop:
            try:
                first = self.q.get(timeout=1.0)
            except Empty:
                continue
            if first[1] is None:
                continue                          # stop nudge
            items = [first]
            total = len(first[0])
            # window_ms is milliseconds; monotonic() is seconds -> divide.
            deadline = time.monotonic() + self.window_ms / 1000.0
            while total < self.max_batch:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                try:
                    it = self.q.get(timeout=timeout)
                except Empty:
                    break
                if it[1] is None:
                    continue
                items.append(it)
                total += len(it[0])
            # run once for the whole coalesced batch
            all_texts = [t for ts, _ in items for t in ts]
            sizes = [len(ts) for ts, _ in items]
            t0 = time.monotonic()
            try:
                vecs = self.eng.embed(all_texts)
                ms = (time.monotonic() - t0) * 1000
                self.metrics.observe(len(all_texts), ms, ok=True)
                self.log.log("debug", "batch.done", texts=len(all_texts),
                             ms=round(ms, 2), worker=self.name)
            # blind: one poisoned batch must not kill the worker thread;
            # the exception is TRANSPORTED to each awaiting caller via
            # fut.set_exception, not swallowed
            except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
                self.metrics.observe(len(all_texts), 0.0, ok=False)
                for _, fut in items:
                    if fut is not None:
                        fut.set_exception(e)
                self.log.log("error", "batch.failed", str(e), worker=self.name)
                continue
            # split results back to each request's future: (slice, batch size).
            # The batch size travels IN the future's result; it used to be an
            # attribute stashed on the Future object (#167).
            off = 0
            for (_, fut), sz in zip(items, sizes):
                fut.set_result((vecs[off:off + sz], len(all_texts)))
                off += sz


# ─── engine pool (lazy, cached workers) ──────────────────────────────────────

class EnginePool:
    """Lazily builds + caches one BatchWorker per (alias, backend)."""

    def __init__(self, default_alias, default_backend, max_batch, window_ms,
                 use_compile: bool | None = None, log=None):
        self.default_alias = default_alias
        self.default_backend = default_backend
        self.max_batch = max_batch
        self.window_ms = window_ms
        self.use_compile = bool(use_compile if use_compile is not None
                                 else compile_requested())
        self.log = log if log is not None else ServerLog()
        self.metrics = Metrics()
        self._workers: dict[tuple, BatchWorker] = {}
        self._specs: dict[tuple, object] = {}
        self._lock = threading.Lock()

    def get(self, alias: str, backend: str) -> tuple[BatchWorker, object]:
        key = (alias, backend)
        w = self._workers.get(key)
        if w is not None:
            return w, self._specs[key]
        with self._lock:
            w = self._workers.get(key)
            if w is not None:
                return w, self._specs[key]
            spec = resolve(alias)          # once per (alias, backend)
            eng = make_backend(backend, spec,
                        use_compile=self.use_compile)
            eng.warmup()
            self._workers[key] = BatchWorker(
                eng, self.metrics, self.max_batch, self.window_ms,
                name=f"{alias}:{backend}", log=self.log)
            self._specs[key] = spec
            self.log.log("info", "pool.loaded", f"{alias} ({backend})",
                         model=alias, backend=backend)
            return self._workers[key], spec

    def running(self) -> list[tuple[str, str]]:
        """The (alias, backend) pairs whose workers are live (for /metrics)."""
        return sorted(self._workers)

    def stop_all(self):
        for w in self._workers.values():
            w.stop()


# ─── HTTP plumbing ───────────────────────────────────────────────────────────

def _send(h: BaseHTTPRequestHandler, code: int, obj):
    body = json.dumps(obj).encode()
    h.send_response(code)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(body)))
    h.end_headers()
    h.wfile.write(body)


def _send_text(h: BaseHTTPRequestHandler, code: int, text: str, ctype: str):
    body = text.encode("utf-8")
    h.send_response(code)
    h.send_header("Content-Type", ctype)
    h.send_header("Content-Length", str(len(body)))
    h.end_headers()
    h.wfile.write(body)


def _err(h, code, msg, etype="invalid_request_error"):
    _send(h, code, {"error": {"message": msg, "type": etype, "code": code}})


def _deep_probe(pool: EnginePool) -> str | None:
    """Run the default model/backend probe; return an error string or None.

    One home for the deep health check shared by /health?deep=1 and /readyz.
    """
    try:
        w, _ = pool.get(pool.default_alias, pool.default_backend)
        w.submit(["health probe"])
        return None
    # blind: a deep health probe runs arbitrary backend code;
    # any failure IS the "degraded"/"unready" answer, with the reason
    # preserved in the 503 body
    except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
        return str(e)


def make_handler(pool: EnginePool, max_items: int, max_chars: int, log=None):
    limits = Limits(max_items=max_items, max_chars=max_chars)
    logger = log if log is not None else getattr(pool, "log", None) or ServerLog()

    class Handler(BaseHTTPRequestHandler):
        server_version = "xdna-embed/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            logger.log("info", "http.request", fmt % args,
                       client=self.address_string())

        def _read_json(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return None
            if n == 0:
                return {}
            if n > 16 * 1024 * 1024:
                return None
            raw = self.rfile.read(n)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return None

        # ── GET routes ──
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            if path == "/health":
                deep = "deep=1" in qs or "deep=true" in qs
                if not deep:
                    return _send(self, 200, {"status": "ok"})
                err = _deep_probe(pool)
                if err is None:
                    return _send(self, 200, {"status": "ok", "deep": True,
                                             "model": pool.default_alias})
                return _send(self, 503, {"status": "degraded", "error": err})
            if path == "/readyz":
                err = _deep_probe(pool)
                if err is None:
                    return _send(self, 200, {"status": "ready",
                                             "model": pool.default_alias})
                return _send(self, 503, {"status": "unready", "error": err})
            if path == "/metrics":
                snap = pool.metrics.snapshot()
                workers = pool.running()
                accept = self.headers.get("Accept", "")
                if "format=prometheus" in qs or "text/plain" in accept:
                    return _send_text(self, 200,
                                      prometheus_text(snap, len(workers)),
                                      "text/plain; version=0.0.4; charset=utf-8")
                snap["backends"] = [
                    {"model": a, "backend": b, "running": True}
                    for (a, b) in workers]
                return _send(self, 200, snap)
            if path == "/v1/models":
                gpu_ok = gpu_available()
                # the compiled/eager choice is a property of how this server was
                # started; report it per model so a caller comparing two servers
                # can tell 2.7 ms from 0.65 ms apart from the mode.
                compiled = pool.use_compile
                data = []
                for s in all_specs().values():
                    data.append({
                        "id": s.alias, "object": "model",
                        "owned_by": "xdna-embed",
                        "npu": bool(s.npu and npu_available()),
                        # the accelerator runs ANY registered model with no
                        # per-shape kernels, so this is a machine property
                        # rather than a model one.
                        "gpu": gpu_ok,
                        # `compiled` is the mode this server was started in (--compile
                        # / --no-compile / XDNA_TORCH_COMPILE). It only changes the
                        # forward on the gpu/cpu paths: the NPU backend is hand-
                        # dispatched kernels with nothing for Inductor to capture,
                        # so on an npu-only box this field is informational only.
                        "compiled": bool(compiled),
                        "dim": s.dim, "pooling": s.pooling,
                    })
                return _send(self, 200, {"object": "list", "data": data})
            return _err(self, 404, f"unknown path {path}", "not_found")

        # ── POST /v1/embeddings ──
        # Transport only: read JSON (the one failure the contract module cannot
        # see -- an absent/invalid body), then the whole OpenAI contract is
        # engine/embeddings.py#handle_embeddings (#167).
        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/embeddings", "/v1/rerank"):
                return _err(self, 404, "unknown path", "not_found")
            body = self._read_json()
            if body is None:
                return _err(self, 400, "invalid or missing JSON body")
            if path == "/v1/embeddings":
                status, payload = handle_embeddings(body, pool, limits)
            else:
                status, payload = handle_rerank(body, pool, limits)
            return _send(self, status, payload)

    return Handler


# ─── entrypoint ──────────────────────────────────────────────────────────────

def warm_models(pool: EnginePool, alias: str,
                extra_models: list[str] | None) -> list[str]:
    """Pre-load each `--models` alias on the pool's default backend (#178).

    Without this, the first request for a routed model pays the load/kernel
    cost inside the request. A warmup failure propagates: a server asked to
    serve a model it cannot load must refuse to start instead of returning 503s
    forever."""
    warmed = []
    for extra in extra_models or []:
        if extra == alias:
            continue
        pool.get(extra, pool.default_backend)
        warmed.append(extra)
    return warmed


def serve(host: str, port: int, alias: str, backend: str,
          max_batch: int = DEFAULT_MAX_BATCH,
          window_ms: float = DEFAULT_BATCH_WINDOW_MS,
          max_items: int = DEFAULT_MAX_INPUT_ITEMS,
          max_chars: int = DEFAULT_MAX_TEXT_CHARS,
          use_compile: bool | None = None,
          extra_models: list[str] | None = None,
          log_level: str = "info", log_format: str = "text"):
    log = ServerLog(level=log_level, format=log_format)
    pool = EnginePool(alias, backend, max_batch, window_ms, use_compile, log=log)
    warmed = warm_models(pool, alias, extra_models)
    Handler = make_handler(pool, max_items, max_chars, log=log)
    httpd = ThreadingHTTPServer((host, port), Handler)

    shutting = {"v": False}

    def _shutdown(signum, frame):
        if shutting["v"]:
            return
        shutting["v"] = True
        log.log("info", "server.signal", f"caught signal {signum}; draining workers",
                signal=signum)
        pool.stop_all()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _shutdown)

    log.log("info", "server.start", f"http://{host}:{port}",
            model=alias, backend=backend, warmed=warmed, max_batch=max_batch,
            window_ms=window_ms, use_compile=pool.use_compile,
            max_items=max_items, max_chars=max_chars)
    try:
        httpd.serve_forever()
    finally:
        pool.stop_all()
        httpd.server_close()
        log.log("info", "server.stopped")
