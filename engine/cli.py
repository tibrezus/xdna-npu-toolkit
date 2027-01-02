"""xdna-embed — llama.cpp-style CLI for embedding models on the AMD XDNA NPU.

    xdna-embed embed -m minilm -b npu "dogs play in the park"
    xdna-embed embed -m qwen3-0.6b -b cpu --input corpus.txt --output vecs.npy
    xdena-embed server -m minilm -b auto --port 8080
    xdna-embed bench -m qwen3-0.6b
    xdna-embed compile google-bert/bert-base-uncased
    xdna-embed list
    xdna-embed info
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__, reranker
from .models import all_specs, resolve
from .auto import AutoBackend
from .backends import (BACKENDS, make_backend, npu_available, gpu_available, gpu_name,
                        compile_requested, npu_device_node)
from .npu_geometry import (HOST_KERNEL_TARGET, KERNEL_TARGETS, NPU_BATCH,
                           kernel_target_for_generation, kernel_target_status,
                           machine_generation)
from xdna_npu.errors import StackNotReadyError, XdnaToolkitError
from xdna_npu.validate import Status, memlock_check
from . import bench
from . import provision
from .provision import ProvisionError
from .server import LOG_FORMATS, LOG_LEVELS

from xdna_npu.ansi import BOLD, CYAN, DIM, GREEN, RED, YELLOW
from xdna_npu.ansi import c as _c  # the one colour vocabulary (#98)


# ─── formatting ──────────────────────────────────────────────────────────────

def banner(model: str, backend: str):
    sys.stderr.write(
        f"\n{_c('xdna-embed', BOLD)} {_c(f'v{__version__}', DIM)}  "
        f"AMD XDNA NPU embedding engine\n"
        f"{_c('─' * 52, DIM)}\n"
        f"  model    : {model}\n"
        f"  backend  : {backend}\n\n")


# ─── helpers ─────────────────────────────────────────────────────────────────

def _read_inputs(args) -> list[str]:
    if args.input:
        if args.input == "-":
            return sys.stdin.read().splitlines()
        with Path(args.input).open("r") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]
    if not args.texts:
        # read from stdin if piped
        if not sys.stdin.isatty():
            return [ln.rstrip("\n") for ln in sys.stdin if ln.strip()]
        sys.stderr.write("error: no input. Pass texts, --input FILE, or pipe stdin.\n")
        sys.exit(2)
    return list(args.texts)


def _backend_for(backend: str, spec, use_compile: bool | None = None):
    """Construct backend, with a friendly error if the device can't serve it.

    `use_compile` must survive every fallback path: the cpu fallbacks below
    pass it as an explicit bool, otherwise a user who asked for --compile
    would get a silent no-op. None means "decide from the environment"
    (XDNA_TORCH_COMPILE).
    """
    if backend == "gpu" and not gpu_available():
        sys.stderr.write(
            "warn: -b gpu requested, but torch sees no accelerator "
            "(needs a ROCm/HIP or CUDA torch build); falling back to cpu.\n")
        return make_backend("cpu", spec, use_compile=False)
    if backend == "npu" and spec.npu is None:
        sys.stderr.write(
            f"warn: model '{spec.alias}' has no compiled NPU kernels; "
            f"falling back to cpu. (The NPU is not a universal JIT — "
            f"see `xdna-embed list`.)\n")
        return make_backend("cpu", spec, use_compile=False)
    try:
        return make_backend(backend, spec, use_compile=use_compile)
    except XdnaToolkitError as e:
        # Taxonomy errors are machine/device diagnoses -- format them as the
        # CLI's one-line error (exit 1). A plain RuntimeError is a design or
        # registry bug (unknown adapter, bad geometry): per the taxonomy it
        # must NOT be formatted as if it were a diagnosis -- it propagates as
        # the loud traceback a bug deserves (#101).
        sys.stderr.write(f"error: {e}\n")
        sys.exit(1)


# ─── subcommands ─────────────────────────────────────────────────────────────

def cmd_embed(args):
    spec = resolve(args.model)
    banner(args.model, args.backend)
    eng = _backend_for(args.backend, spec, use_compile=args.use_compile)
    texts = _read_inputs(args)
    sys.stderr.write(f"  input    : {len(texts)} text(s)\n")
    sys.stderr.write(f"{_c('─' * 52, DIM)}\n")

    t0 = time.time()
    eng.warmup()
    load_ms = (time.time() - t0) * 1000
    sys.stderr.write(f"  load     : {load_ms:>8.1f} ms\n")

    t0 = time.time()
    vecs = eng.embed(texts)
    eval_ms = (time.time() - t0) * 1000
    chosen = getattr(eng, "name", args.backend)
    if isinstance(eng, AutoBackend):
        chosen = f"auto->{eng.chosen}"
    sys.stderr.write(
        f"  eval     : {eval_ms:>8.1f} ms  ({_c(chosen, CYAN)})  "
        f"[{eval_ms/max(len(texts),1)*1000:.1f} us/text]\n")
    sys.stderr.write(f"  dim      : {vecs.shape[1]}\n\n")

    _emit(args, texts, vecs)


def _emit(args, texts, vecs):
    fmt = args.format
    if fmt == "numpy":
        if args.output:
            np.save(args.output, vecs)
            sys.stderr.write(f"  wrote {args.output}  shape={vecs.shape}\n")
        else:
            sys.stderr.write("  (use --output FILE with --format numpy)\n")
        return
    if fmt == "json":
        obj = [{"text": t, "embedding": v.tolist()} for t, v in zip(texts, vecs)]
        print(json.dumps(obj, indent=2) if args.pretty else json.dumps(obj))
        return
    # "compact": one vector per line, space-separated floats (like llama-embedding)
    for v in vecs:
        print(" ".join(f"{x:.6f}" for x in v))


def cmd_rerank(args):
    """`xdna-embed rerank`: score query/documents with a cross-encoder (#223)."""
    spec = resolve(args.model)
    if not reranker.is_cross_encoder(spec):
        sys.stderr.write(
            f"error: '{spec.alias}' is an embedder — reranking falls back to "
            f"cosine only on the server; the CLI rerank command needs a "
            f"cross-encoder (try -m qwen3-reranker)\n")
        return 2
    t0 = time.perf_counter()
    try:
        if args.backend == "cpu":
            scores = reranker.cpu_scorer(spec)(args.query, args.documents,
                                               instruction=args.instruction)
            chosen = "cpu"
        else:
            scores = reranker.npu_scorer(spec)(args.query, args.documents,
                                               instruction=args.instruction)
            chosen = "npu"
    except (StackNotReadyError, ImportError, OSError) as exc:
        sys.stderr.write(f"error: cross-encoder backend unavailable: {exc}\n")
        return 1
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    except RuntimeError as exc:
        sys.stderr.write(f"error: cross-encoder inference failed: {exc}\n")
        return 1
    wall_ms = (time.perf_counter() - t0) * 1000
    order = sorted(range(len(args.documents)),
                   key=lambda i: (-float(scores[i]), i))
    if args.top_n is not None:
        order = order[:args.top_n]
    rows = [{"index": i, "relevance_score": round(float(scores[i]), 6),
             "document": args.documents[i]} for i in order]
    if args.json:
        print(json.dumps({"model": spec.alias, "backend": chosen,
                          "query": args.query,
                          "wall_ms": round(wall_ms, 2), "results": rows},
                         indent=2))
    else:
        sys.stderr.write(f"  backend  : {chosen}  ({wall_ms:.1f} ms, "
                         f"{len(args.documents)} docs)\n\n")
        for r in rows:
            print(f"{r['relevance_score']:.6f}  [{r['index']}]  "
                  f"{r['document'][:80]}")
    return 0


def cmd_server(args):
    from .server import serve
    banner(args.model, args.backend)
    spec = resolve(args.model)
    if args.backend == "npu" and spec.npu is None:
        sys.stderr.write(
            f"warn: default model '{args.model}' has no NPU kernels; "
            f"requests for it will use cpu unless the body sets a compiled alias.\n")
    extra = [m.strip() for m in (args.models or "").split(",") if m.strip()]
    serve(args.host, args.port, args.model, args.backend,
          max_batch=args.max_batch, window_ms=args.batch_window_ms,
          max_items=args.max_input_items, max_chars=args.max_text_chars,
          use_compile=args.use_compile, extra_models=extra,
          log_level=args.log_level, log_format=args.log_format)


def _compile_mode(args) -> bool:
    """Resolve the compile mode for a command: an explicit flag always wins.

    --compile sets True, --no-compile sets False, and with neither the env gate
    (XDNA_TORCH_COMPILE) decides. The explicit False exists for deployments that
    pin the env var globally but need to measure the eager path, and for
    bisecting a regression where the CUDA-graph replay is the suspect.
    """
    if getattr(args, "use_compile", None) is None:
        return compile_requested()
    return bool(args.use_compile)


def cmd_bench(args):
    spec = resolve(args.model)
    json_out = getattr(args, "json", False)
    verify = getattr(args, "verify", False)
    if not json_out:
        banner(args.model, args.backend)
    sizes = [int(s) for s in args.sizes.split(",")] if args.sizes else [1, 8, 32, 64]
    compiled = _compile_mode(args)
    sizes_csv = ",".join(str(s) for s in sizes)

    if args.internal:
        # single-backend worker invoked by the parent: machine-readable rows
        # (JSON), never the table -- the table is the parent's to render (#168).
        rows = bench.measure(make_backend, args.backend, spec, sizes, compiled,
                             verify=verify)
        for line in bench.rows_to_json(rows).splitlines():
            print(line)
        return

    if args.backend == "all":
        backends = ["cpu"] + (["gpu"] if gpu_available() else []) \
            + (["npu"] if spec.npu is not None else []) + ["auto"]
    else:
        backends = [args.backend]

    if not json_out:
        print(bench.HEADER)
        print(bench.SEPARATOR)
    all_rows = []
    for b in backends:
        if args.backend == "all":
            # subprocess for context isolation (one NPU backend per process)
            rows = bench.run_subprocess(args.model, b, sizes_csv, compiled,
                                        verify=verify)
        else:
            rows = bench.measure(make_backend, b, spec, sizes, compiled,
                                 verify=verify)
        all_rows.extend(rows)
        if not json_out:
            for line in bench.render_rows(rows):
                print(line)
        elif verify:
            for r in rows:
                if r.verify_cos_min is not None:
                    print(f"verify {r.tag}: cos_min={r.verify_cos_min:.6f} "
                          f"over {r.verify_texts} texts", file=sys.stderr)
                    break
    if json_out:
        print(json.dumps(bench.report(spec, all_rows, args.backend, sizes,
                                      compiled, verify), indent=2))


def cmd_compile(args):
    """`xdna-embed compile <model>` (#175): build + register the NPU kernels."""
    from .compile import compile_model
    target = args.target
    if target == "auto":
        target = kernel_target_for_generation(machine_generation()) or HOST_KERNEL_TARGET
    try:
        res = compile_model(args.model, alias=args.alias, pooling=args.pooling,
                            max_seq=args.max_seq, target=target)
    except (XdnaToolkitError, ValueError) as e:
        # Taxonomy errors (machine/toolchain) and invalid input (unsupported
        # config, taken alias) are one-line diagnoses at the CLI boundary.
        sys.stderr.write(f"error: {e}\n")
        sys.exit(1)
    print(f"  model    : {args.model}")
    print(f"  family   : {res.family}  ({'reused kernels' if res.reused else 'built kernels'}, target {target})")
    for sh in res.shapes:
        print(f"  gemm     : {sh['name']:<9} K={sh['K']:<5} N={sh['N']:<5} "
              f"{sh['xclbin_bytes']:>7} B xclbin")
    print(f"  manifest : {res.manifest_path}")
    print()
    print(f"  run it   : xdna-embed embed -m {res.alias} -b npu \"hello\"")


def cmd_list(args):
    print(f"{'alias':<14} {'hf_id':<46} {'dim':>5} {'pool':<11} {'NPU':<5}")
    print("-" * 84)
    npu_ok = npu_available()
    for s in all_specs().values():
        npu_state = (s.npu or "-")
        if s.npu and not npu_ok:
            npu_state += " (no device)"
        print(f"{s.alias:<14} {s.hf_id:<46} {s.dim:>5} {s.pooling:<11} {npu_state:<5}")
    print()
    print(_c("Models with an NPU adapter name have compiled bf16 GEMM kernels "
             "and run on the NPU. Others are CPU-only (use --backend cpu). "
             "Arbitrary HuggingFace ids also work on CPU, e.g. "
             "-m intfloat/multilingual-e5-small. `xdna-embed compile <model>` "
             "builds kernels for a BERT-class encoder.", DIM))


def cmd_info(args):
    print(f"{_c('xdna-embed', BOLD)} device / backend status\n{'─'*44}")
    # NPU device -- reported from the discovery result, not from a constant, so
    # "no" is never printed next to a node found at another index (accel1), and
    # a present-but-unusable node is not called usable.
    node = npu_device_node()
    present = bool(node)
    print(f"  NPU device   : {node if node else _c('none found', RED)}")
    print(f"  present      : {_c('yes', GREEN) if present else _c('no', RED)}")
    if present:
        try:
            st = Path(node).stat()
            print(f"  perms        : {oct(st.st_mode & 0o777)}")
        except OSError as exc:
            # A node can disappear between discovery and the stat (driver/udev
            # reload); `info` is a report: it states the gap and continues.
            print(f"  perms        : {_c(f'unreadable ({exc.strerror})', YELLOW)}")
    # Accelerator (the #25 path: integrated Radeon via torch's ROCm/HIP build)
    gname = gpu_name()
    print(f"  accelerator  : {_c(gname, GREEN) if gname else _c('none visible to torch', RED)}")
    # memlock (needed for NPU access) -- the SAME assessment `xdna-npu validate`
    # reports, from ONE home (#165: xdna_npu.validate#memlock_check). Before
    # #165 this line re-read RLIMIT_MEMLOCK with its own criterion ("UNLIMITED
    # needed") while validate passed at >=256 MiB, so the two CLIs disagreed on
    # the same machine; there is no getrlimit call in engine/ any more.
    ml = memlock_check()
    ml_col = {Status.PASS.value: GREEN, Status.WARN.value: YELLOW,
              Status.FAIL.value: RED}.get(ml.status.value, "")
    print(f"  memlock      : {ml.detail}  {_c(f'[{ml.status.value}]', ml_col)}")
    # Kernel target vs this machine's NPU generation (#179): the shipped
    # families target aie2 (XDNA 1); an XDNA 2 device needs aie2p kernels.
    ks = kernel_target_status(machine_generation())
    ks_col = RED if "MISMATCH" in ks else ""
    print(f"  kernels      : {_c(ks, ks_col)}")
    print()
    print("  compiled NPU models:")
    for s in all_specs().values():
        if s.npu:
            print(f"    - {s.alias:<12} (adapter: {s.npu})  {_c('ready', GREEN) if present else _c('device missing', YELLOW)}")
    print()
    print(_c("Tip: run `xdna-npu doctor` for the full stack diagnostic, "
             "`xdna-npu enable` (root) to fix memlock/power.", DIM))


def cmd_models(args):
    rep = provision.models_report()
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0
    print(f"cache: {rep['cache']['xdna_home']}")
    print(f"gemms: {rep['cache']['gemms_root']}")
    print(f"{'alias':<22} {'npu':<10} {'weights':<9} {'kernels':<9} {'status':<18} next")
    print("-" * 100)
    for m in rep["models"]:
        print(f"{m['alias']:<22} {str(m['npu'] or '-'):<10} {m['weights']:<9} "
              f"{m['kernels']:<9} {m['status']:<18} {m['next_command']}")
    return 0


def cmd_prepare(args):
    target = args.target
    if target == "auto":
        target = kernel_target_for_generation(machine_generation()) or HOST_KERNEL_TARGET
    try:
        res = provision.prepare_model(
            args.model, compile_if_missing=args.compile, target=target)
    except (ProvisionError, XdnaToolkitError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"  model      : {res['alias']} ({res['hf_id']})")
        print(f"  status     : {res['status']} (changed: {res['changed']})")
        for key in ("weights", "kernels"):
            info = res.get(key) or {}
            print(f"  {key:<10} : {info.get('status')}  {info.get('path') or ''}".rstrip())
        if res.get("downloaded"):
            print(f"  downloaded : {', '.join(res['downloaded'])}")
        if res.get("already_present"):
            print(f"  present    : {', '.join(res['already_present'])}")
        if res.get("error"):
            print(f"  error      : {res['error']}", file=sys.stderr)
        print(f"  next       : {res['next_command']}")
    return 0 if res.get("ok") else 1


def cmd_doctor(args):
    rep = provision.doctor_report(args.model)
    if args.json:
        print(json.dumps(rep, indent=2))
        return rep["exit_code"]
    print(f"xdna-embed doctor — model {rep['model']}  [{rep['status']}]")
    print("-" * 72)
    for c in rep["checks"]:
        print(f"  [{c['status']}] {c['id']:<16} ({c['category']}) {c['detail']}")
        if c.get("hint"):
            print(f"      → {c['hint']}")
        if c.get("next_command"):
            print(f"      next: {c['next_command']}")
    return rep["exit_code"]


def cmd_selftest(args):
    rep = provision.selftest_report(args.model)
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1
    print(f"xdna-embed selftest — model {rep['alias']}  [{rep['status']}]")
    for name, info in rep["backends"].items():
        if info.get("available"):
            print(f"  {name:<4}: {info['ms']:.3f} ms  shape={info['shape']}")
        else:
            print(f"  {name:<4}: unavailable — {info.get('error', '')}")
    if rep.get("cos_min") is not None:
        print(f"  cos(cpu, npu) min : {rep['cos_min']:.6f}")
    return 0 if rep["ok"] else 1


# ─── arg parser ──────────────────────────────────────────────────────────────

# Unified-CLI environment defaults (#210); explicit flags always override
# these parsed defaults. The unified `xdna` resolver validates them first and
# maps a JSON config file onto them, keeping flags > env > config > XDG.
def _env_text(name: str, default):
    value = (os.environ.get(name) or "").strip()
    return value or default


def _env_choice(name: str, choices, default: str) -> str:
    value = _env_text(name, default)
    return value if value in choices else default


def _env_port(name: str, default: int) -> int:
    value = _env_text(name, "")
    try:
        port = int(value) if value else default
    except ValueError:
        return default
    return port if 1 <= port <= 65535 else default


def build_parser():
    p = argparse.ArgumentParser(
        prog="xdna-embed",
        description="llama.cpp-style embedding engine for the AMD XDNA NPU.",
    )
    p.add_argument("--version", action="version", version=f"xdna-embed {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # embed
    pe = sub.add_parser("embed", help="embed text(s) and print/store vectors")
    pe.add_argument("texts", nargs="*", help="text(s) to embed")
    pe.add_argument("-m", "--model", default=_env_text("XDNA_EMBED_MODEL", "minilm"),
                    help="model alias or HF id (default: minilm)")
    pe.add_argument("-b", "--backend", default=_env_choice("XDNA_EMBED_BACKEND", BACKENDS, "auto"),
                    choices=BACKENDS)
    pe.add_argument("-i", "--input", help="input file (one text per line), or '-' for stdin")
    pe.add_argument("-o", "--output", help="output file (with --format numpy)")
    pe.add_argument("-f", "--format", default="compact", choices=["compact", "json", "numpy"])
    pe.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    pe.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="torch.compile(reduce-overhead): CUDA-graph replay collapses the "
                         "~160 kernel launches per forward (1.6-1.7x on the accelerator, "
                         "batch>=8). Costs ~8s cold, so opt-in. Also settable via "
                         "XDNA_TORCH_COMPILE=1; --no-compile overrides that env gate.")
    pe.set_defaults(func=cmd_embed)

    # server
    ps = sub.add_parser("server", help="OpenAI-compatible /v1/embeddings HTTP server")
    ps.add_argument("-m", "--model", default=_env_text("XDNA_EMBED_MODEL", "minilm"))
    ps.add_argument("--models", default=_env_text("XDNA_EMBED_MODELS", None),
                    help="comma-separated aliases to warm at startup "
                    "(e.g. minilm,bge-small); each is loaded on the server's backend")
    ps.add_argument("-b", "--backend", default=_env_choice("XDNA_EMBED_BACKEND", BACKENDS, "auto"),
                    choices=BACKENDS)
    ps.add_argument("--host", default=_env_text("XDNA_EMBED_HOST", "127.0.0.1"))
    ps.add_argument("--port", type=int, default=_env_port("XDNA_EMBED_PORT", 8080))
    ps.add_argument("--max-batch", type=int, default=NPU_BATCH,
                    help=f"max texts coalesced into one embed() call (default {NPU_BATCH} = one NPU forward)")
    ps.add_argument("--batch-window-ms", type=float, default=5.0,
                    help="coalesce window in ms (0 disables batching; calls still serialised)")
    ps.add_argument("--max-input-items", type=int, default=4096)
    ps.add_argument("--max-text-chars", type=int, default=32768)
    ps.add_argument("--log-level", choices=list(LOG_LEVELS),
                    default=_env_choice("XDNA_EMBED_LOG_LEVEL", tuple(LOG_LEVELS), "info"),
                    help="minimum log level for structured server logs (default: info)")
    ps.add_argument("--log-format", choices=list(LOG_FORMATS),
                    default=_env_choice("XDNA_EMBED_LOG_FORMAT", LOG_FORMATS, "text"),
                    help="server log format: text (default) or one JSON object per line")
    ps.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="see `embed --compile`; a server pays the ~8s cold compile once "
                         "at warmup, which is where it pays off. --no-compile pins eager "
                         "even when XDNA_TORCH_COMPILE is set in the environment.")
    ps.set_defaults(func=cmd_server)

    # bench
    pb = sub.add_parser("bench", help="benchmark backends across batch sizes")
    pb.add_argument("-m", "--model", default=_env_text("XDNA_EMBED_MODEL", "qwen3-0.6b"))
    pb.add_argument("-b", "--backend",
                    default=_env_choice("XDNA_EMBED_BACKEND", [*BACKENDS, "all"], "cpu"),
                    choices=[*BACKENDS, "all"])
    pb.add_argument("--sizes", help="comma-separated batch sizes (default 1,8,32,64)")
    pb.add_argument("--json", action="store_true",
                    help="emit one JSON report document (schema xdna-embed-bench/1) "
                         "instead of the table: rows carry samples + min/median/max spread")
    pb.add_argument("--verify", action="store_true",
                    help="also compute cos(backend, cpu) on a 4-text smoke batch "
                         "(needs the CPU reference model available)")
    pb.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="benchmark the compiled (CUDA-graph) forward; rows are tagged "
                         "+compiled so a comparison cannot mix modes. --no-compile pins "
                         "eager even with XDNA_TORCH_COMPILE set.")
    pb.add_argument("--internal", action="store_true", help=argparse.SUPPRESS)
    pb.set_defaults(func=cmd_bench)

    # compile
    pc = sub.add_parser("compile",
                        help="compile bf16 NPU GEMM kernels for a BERT-class encoder")
    pc.add_argument("model", help="HuggingFace model id or local model directory")
    pc.add_argument("--alias", help="register the compiled model under this alias "
                                    "(default: the model id as given)")
    pc.add_argument("--pooling", choices=["mean", "cls", "last_token"],
                    help="pooling for the compiled model (default: mean)")
    pc.add_argument("--max-seq", type=int, default=None,
                    help="host-side seq split to pad to; must divide the "
                         "compiled M=4096 (default 64 -> batch 64; e.g. 2048 "
                         "-> batch 2 for long-context models like jina-v2, #227)")
    pc.add_argument("--target", choices=[*KERNEL_TARGETS, "auto"], default="auto",
                    help="kernel target: aie2 (XDNA 1/Phoenix, default on XDNA 1), "
                         "aie2p (XDNA 2/Strix), or auto = this device's generation "
                         f"(falls back to {HOST_KERNEL_TARGET} without a device)")
    pc.set_defaults(func=cmd_compile)

    # list
    pl = sub.add_parser("list", help="show models + which have NPU kernels")
    pl.set_defaults(func=cmd_list)

    # info
    pi = sub.add_parser("info", help="show NPU device + backend status")
    pi.set_defaults(func=cmd_info)

    # models
    pm = sub.add_parser("models", help="show model weights/kernels readiness")
    pm.add_argument("--json", action="store_true", help="machine-readable report")
    pm.set_defaults(func=cmd_models)

    # prepare
    pp = sub.add_parser("prepare", help="download/verify model weights and kernels")
    pp.add_argument("model", help="model alias or HuggingFace id")
    pp.add_argument("--compile", action="store_true",
                    help="compile kernels when no published family exists")
    pp.add_argument("--target", choices=[*KERNEL_TARGETS, "auto"], default="auto",
                    help="kernel target for --compile (default: this device, else aie2)")
    pp.add_argument("--json", action="store_true", help="machine-readable report")
    pp.set_defaults(func=cmd_prepare)

    # doctor
    pd = sub.add_parser("doctor", help="diagnose device stack vs model artifacts")
    pd.add_argument("-m", "--model", default=provision.DEFAULT_MODEL)
    pd.add_argument("--json", action="store_true", help="machine-readable report")
    pd.set_defaults(func=cmd_doctor)

    # selftest
    pst = sub.add_parser("selftest", help="tiny CPU-vs-NPU correctness/latency check")
    pst.add_argument("-m", "--model", default=provision.DEFAULT_MODEL)
    pst.add_argument("--json", action="store_true", help="machine-readable report")
    pst.set_defaults(func=cmd_selftest)

    pr = sub.add_parser(
        "rerank", help="cross-encoder reranking (Qwen3-Reranker-0.6B, #223)")
    pr.add_argument("--query", required=True, help="the search query")
    pr.add_argument("documents", nargs="+", help="candidate documents")
    pr.add_argument("-m", "--model", default="qwen3-reranker")
    pr.add_argument("-b", "--backend", default="npu", choices=("npu", "cpu"))
    pr.add_argument("--instruction", default=reranker.DEFAULT_INSTRUCTION)
    pr.add_argument("--top-n", type=int, default=None)
    pr.add_argument("--json", action="store_true", help="machine-readable output")
    pr.set_defaults(func=cmd_rerank)

    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    rc = args.func(args)
    if isinstance(rc, int):
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
