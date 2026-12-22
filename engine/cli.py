"""xdna-embed — llama.cpp-style CLI for embedding models on the AMD XDNA NPU.

    xdna-embed embed -m minilm -b npu "dogs play in the park"
    xdna-embed embed -m qwen3-0.6b -b cpu --input corpus.txt --output vecs.npy
    xdena-embed server -m minilm -b auto --port 8080
    xdna-embed bench -m qwen3-0.6b
    xdna-embed list
    xdna-embed info
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .models import REGISTRY, resolve
from .auto import AutoBackend
from .backends import (BACKENDS, make_backend, npu_available, gpu_available, gpu_name,
                        compile_requested, npu_device_node)
from .npu_geometry import NPU_BATCH
from xdna_npu.errors import XdnaToolkitError
from xdna_npu.timeouts import MODEL_RUN_TIMEOUT
from xdna_npu.validate import Status, memlock_check

# Bound for the re-exec'd bench worker (`_bench_one_subprocess`). The child
# loads torch + backend and runs the size sweep -- the same workload class as
# runner.py's model runs. The NUMBER is not repeated here: it is MODEL_RUN_TIMEOUT
# from xdna_npu/timeouts.py, the one home for cross-module bounds (an earlier
# local copy claimed to "borrow" runner.py's 300 while duplicating the value --
# a second home for one fact, #99 review). Without a bound a wedged backend
# hangs `xdna-embed bench -b all` forever with no row and no diagnosis (#99).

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


def cmd_server(args):
    from .server import serve
    banner(args.model, args.backend)
    spec = resolve(args.model)
    if args.backend == "npu" and spec.npu is None:
        sys.stderr.write(
            f"warn: default model '{args.model}' has no NPU kernels; "
            f"requests for it will use cpu unless the body sets a compiled alias.\n")
    serve(args.host, args.port, args.model, args.backend,
          max_batch=args.max_batch, window_ms=args.batch_window_ms,
          max_items=args.max_input_items, max_chars=args.max_text_chars,
          use_compile=args.use_compile)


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


def _bench_one_subprocess(model: str, backend: str, sizes_csv: str,
                          compiled: bool = False) -> list[str]:
    """Run one (model, backend) combo in a fresh subprocess for context isolation.

    One NPU backend per process. Not because of a context-count limit (this
    box registers 24 xclbins / 96 hw_contexts at once, measured — see
    `iron/results/npu-capability-coverage.md`) but because a warm NPU process
    carries compiled-kernel and device state that would contaminate the next
    combo's measurement. Each combo gets its own process.
    """
    # subprocess is imported at module scope so the launch is stubbable in
    # tests (same reasoning as ioctl.find_device_node's module-scope glob).
    py = sys.executable
    cmd = [py, "-m", "engine.cli", "bench",
           "-m", model, "-b", backend, "--sizes", sizes_csv, "--internal"]
    # inherit the same env the parent runs with (sys.path etc. set by wrappers)
    env = os.environ.copy()
    if compiled:
        # the mode travels as a flag on the child's argv (it is a bench subcommand
        # arg), plus the env var so any nested child agrees by construction.
        cmd.append("--compile")
        env["XDNA_TORCH_COMPILE"] = "1"
    try:
        out = subprocess.run(cmd, env=env, capture_output=True, text=True,  # noqa: S603 -- argv[0]=sys.executable (this interpreter), the rest argparse-built flags (model alias/backend validated upstream, sizes are ints re-joined from [int(s)...]) -- no caller string reaches a NEW binary; #99 timeout bound present
                             # parents[1], neither resolve() nor absolute(): no
                             # symlink resolution, no normpath -- same decision
                             # as the _frozen_seam sys.path entry.
                             cwd=Path(__file__).parents[1],
                             timeout=MODEL_RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        # Same shape as the unavailable rows below: a hung backend must cost a
        # diagnosable table row, not a hang or a traceback (#99).
        return [f"{backend:<10} {'-':>6} {'-':>9} {'-':>9}  "
                f"unavailable (no answer in {MODEL_RUN_TIMEOUT}s -- "
                "hung backend?)"]
    rows = [ln for ln in out.stdout.splitlines()
            if ln.strip() and not ln.startswith(("backend", "---"))]
    if not rows and out.returncode != 0:
        avail = f"(stderr: {out.stderr.strip().splitlines()[-1][:50]})"
        rows = [f"{backend:<10} {'-':>6} {'-':>9} {'-':>9}  unavailable {avail}"]
    return rows


def cmd_bench(args):
    spec = resolve(args.model)
    banner(args.model, args.backend)
    sizes = [int(s) for s in args.sizes.split(",")] if args.sizes else [1, 8, 32, 64]
    sample = "dogs and cats play together in the sunny park on a warm afternoon"
    print(f"{'backend':<14} {'batch':>6} {'ms/text':>9} {'ms/batch':>9} {'dim':>5}")
    print("-" * 47)

    compiled = _compile_mode(args)
    if args.internal:
        # single-backend worker invoked by the parent; runs in-process.
        backends = [args.backend]
    elif args.backend == "all":
        backends = ["cpu"] + (["gpu"] if gpu_available() else []) \
            + (["npu"] if spec.npu is not None else []) + ["auto"]
    else:
        backends = [args.backend]

    sizes_csv = ",".join(str(s) for s in sizes)
    for b in backends:
        if args.internal or args.backend not in ("all",):
            # in-process path (single backend)
            for row in _bench_one_inproc(b, spec, sizes, sample, compiled):
                print(row)
        else:
            # subprocess for isolation
            for row in _bench_one_subprocess(args.model, b, sizes_csv, compiled):
                print(row)


def _bench_one_inproc(b, spec, sizes, sample, compiled: bool = False):
    rows = []
    try:
        eng = make_backend(b, spec, use_compile=compiled)
        eng.warmup()
    # blind: benching a backend runs arbitrary model/init code; "unavailable"
    # is the row, the reason goes into the printed row itself
    except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
        return [f"{b:<14} {'-':>6} {'-':>9} {'-':>9}  (unavailable: {str(e)[:30]})"]
    for n in sizes:
        texts = [sample] * n
        warm = 4 if n <= 8 else 2
        for _ in range(warm):
            eng.embed(texts)
        iters = max(3, 40 // max(n, 1))
        samples = []
        for _ in range(iters):
            t0 = time.time()
            eng.embed(texts)
            samples.append(time.time() - t0)
        dt = min(samples)
        chosen = getattr(eng, "chosen", None) or getattr(eng, "name", b)
        tag = f"{b}->{chosen}" if b == "auto" and chosen else b
        if compiled:
            # tag the mode: a compiled row is not comparable with an eager row
            # and a benchmark that mixes them silently is worse than no data.
            tag += "+compiled"
        rows.append(f"{tag:<14} {n:>6} {dt*1000/n:>9.3f} {dt*1000:>9.1f} {eng.dim:>5}")
    return rows


def cmd_list(args):
    print(f"{'alias':<14} {'hf_id':<46} {'dim':>5} {'pool':<11} {'NPU':<5}")
    print("-" * 84)
    npu_ok = npu_available()
    for s in REGISTRY.values():
        npu_state = (s.npu or "-")
        if s.npu and not npu_ok:
            npu_state += " (no device)"
        print(f"{s.alias:<14} {s.hf_id:<46} {s.dim:>5} {s.pooling:<11} {npu_state:<5}")
    print()
    print(_c("Models with an NPU adapter name have compiled bf16 GEMM kernels "
             "and run on the NPU. Others are CPU-only (use --backend cpu). "
             "Arbitrary HuggingFace ids also work on CPU, e.g. "
             "-m intfloat/multilingual-e5-small.", DIM))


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
    print()
    print("  compiled NPU models:")
    for s in REGISTRY.values():
        if s.npu:
            print(f"    - {s.alias:<12} (adapter: {s.npu})  {_c('ready', GREEN) if present else _c('device missing', YELLOW)}")
    print()
    print(_c("Tip: run `xdna-npu doctor` for the full stack diagnostic, "
             "`xdna-npu enable` (root) to fix memlock/power.", DIM))


# ─── arg parser ──────────────────────────────────────────────────────────────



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
    pe.add_argument("-m", "--model", default="minilm", help="model alias or HF id (default: minilm)")
    pe.add_argument("-b", "--backend", default="auto", choices=BACKENDS)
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
    ps.add_argument("-m", "--model", default="minilm")
    ps.add_argument("-b", "--backend", default="auto", choices=BACKENDS)
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8080)
    ps.add_argument("--max-batch", type=int, default=NPU_BATCH,
                    help=f"max texts coalesced into one embed() call (default {NPU_BATCH} = one NPU forward)")
    ps.add_argument("--batch-window-ms", type=float, default=5.0,
                    help="coalesce window in ms (0 disables batching; calls still serialised)")
    ps.add_argument("--max-input-items", type=int, default=4096)
    ps.add_argument("--max-text-chars", type=int, default=32768)
    ps.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="see `embed --compile`; a server pays the ~8s cold compile once "
                         "at warmup, which is where it pays off. --no-compile pins eager "
                         "even when XDNA_TORCH_COMPILE is set in the environment.")
    ps.set_defaults(func=cmd_server)

    # bench
    pb = sub.add_parser("bench", help="benchmark backends across batch sizes")
    pb.add_argument("-m", "--model", default="qwen3-0.6b")
    pb.add_argument("-b", "--backend", default="cpu", choices=[*BACKENDS, "all"])
    pb.add_argument("--sizes", help="comma-separated batch sizes (default 1,8,32,64)")
    pb.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="benchmark the compiled (CUDA-graph) forward; rows are tagged "
                         "+compiled so a comparison cannot mix modes. --no-compile pins "
                         "eager even with XDNA_TORCH_COMPILE set.")
    pb.add_argument("--internal", action="store_true", help=argparse.SUPPRESS)
    pb.set_defaults(func=cmd_bench)

    # list
    pl = sub.add_parser("list", help="show models + which have NPU kernels")
    pl.set_defaults(func=cmd_list)

    # info
    pi = sub.add_parser("info", help="show NPU device + backend status")
    pi.set_defaults(func=cmd_info)

    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
