"""Command-line interface for xdna-npu.

Usage:
    xdna-npu doctor      Full diagnostic + feasibility verdict (the main command)
    xdna-npu detect      NPU hardware detection only
    xdna-npu validate    Stack checks (driver/fw/XRT/plugin/memlock)
    xdna-npu setup       Guided, verified enablement plan (--dry-run/--yes)
    xdna-npu enable      Apply the memlock + power-mode fixes (needs root)
    xdna-npu probe       Live probes + recorded capability facts for this box
    xdna-npu status      One-line machine-readable status
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess

from . import __version__
from .ansi import BLUE, BOLD, GREEN, RED, YELLOW
from .ansi import c as _c  # the one colour vocabulary (#98)
from .detect import detect
from .diagnostics import cmd_diagnostics
from .embed import AMD_INDEX, AMD_PKGS, INSTALL_TIMEOUT, probe_ep
from .errors import XdnaToolkitError
from .export_model import export_to_onnx
from .runner import (EmbedConfig, MODELS_DIR_ENV, default_models_dir,
                     run_on_cpu, run_on_npu, status as runner_status)
from .enable import enable
from .machine import check_dict, device_dict, machine_report
from .onboarding import apply_setup, setup_plan
from .probe import probe_report
from .validate import validate_stack
from .verdict import assess

# --- formatting helpers --------------------------------------------------------

PASS, FAIL, WARN, INFO = "PASS", "FAIL", "WARN", "INFO"


def _color_for(status: str) -> str:
    return {PASS: GREEN, FAIL: RED, WARN: YELLOW, INFO: BLUE}.get(status, "")


def _box(title: str) -> None:
    print()
    print(_c(f"── {title} ", BOLD) + _c("─" * max(8, 60 - len(title)), BLUE))


# --- commands ------------------------------------------------------------------

def _render_detect(dev) -> None:
    """The NPU-hardware block: one renderer, shared by `detect` and `doctor`."""
    print(f"  PCI address     : {dev.pci_address or 'not found'}")
    print(f"  Vendor:Device   : {_hex(dev.vendor_id)}:{_hex(dev.device_id)}")
    print(f"  Driver          : {dev.driver or '-'}")
    print(f"  Device node     : {dev.device_node or '-'}")
    print(f"  Codename        : {dev.codename or 'unknown'}")
    print(f"  XDNA generation : {dev.xdna_gen or 'unknown'}")
    print(f"  AIE family      : {dev.aie_family or 'unknown'}")
    if dev.aie_info:
        print(f"  AIE array (live): {dev.aie_info.cols} cols x {dev.aie_info.rows} rows, "
              f"col_size={dev.aie_info.col_size}, AIE v{dev.aie_info.aie_version}")
    if dev.firmware_loaded:
        print(f"  Firmware (live) : {dev.firmware_loaded}")
    if dev.firmware_files:
        print(f"  Firmware files  : {len(dev.firmware_files)} in "
              f"/lib/firmware/amdnpu/{_hex(dev.device_id)}_00/")
    if dev.ioctl_error:
        print(_c(f"  ioctl error     : {dev.ioctl_error}", RED))


def cmd_detect(args: argparse.Namespace) -> int:
    dev = detect()
    if args.json:
        print(json.dumps(device_dict(dev), indent=2))
        return 0
    _box("NPU hardware")
    _render_detect(dev)
    return 0


def _render_checks(checks) -> int:
    """Print stack checks (no box), return the number that FAIL."""
    failed = 0
    for c in checks:
        sym = {PASS: "✓", FAIL: "✗", WARN: "!", INFO: "·"}[c.status.value]
        print(f"  {_c(sym, _color_for(c.status.value))} {_c(f'[{c.status.value}]', _color_for(c.status.value))} {c.name}")
        print(f"      {c.detail}")
        if c.hint:
            print(f"      {_c('→ ' + c.hint, YELLOW)}")
        if c.status.value == FAIL:
            failed += 1
    return failed


def cmd_validate(args: argparse.Namespace) -> int:
    dev = detect()
    checks = validate_stack(dev)
    if args.json:
        print(json.dumps([check_dict(c) for c in checks], indent=2))
        return 0
    _box("Stack validation")
    return 1 if _render_checks(checks) else 0


def cmd_doctor(args: argparse.Namespace) -> int:
    # ONE detection pass for the whole report (#165): the fact set comes from
    # machine_report(), the CLI only renders it (text, or one JSON document).
    rep = machine_report()
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
        return 1 if rep.failed else 0
    _box("NPU hardware")
    _render_detect(rep.device)
    _box("Stack validation")
    _render_checks(rep.checks)
    v = rep.verdict
    _box("LLM feasibility verdict")
    color = GREEN if v.can_run_llm else RED
    print(_c(f"  {v.summary}", color))
    print(f"  {v.detail}")
    if v.recommendation:
        print()
        for line in v.recommendation.splitlines():
            print(f"    {line}")
    print()
    print(_c("─" * 64, BLUE))
    return 1 if rep.failed else 0


def cmd_enable(args: argparse.Namespace) -> int:
    _box("Enable NPU (memlock + power mode)")
    res = enable()
    for k, val in res.items():
        if k.endswith("_error"):
            print(_c(f"  ✗ {k}: {val}", RED))
        else:
            print(_c(f"  ✓ {k}: {val}", GREEN))
    return 0


def _render_setup_plan(plan) -> None:
    _box("Setup plan")
    _render_detect(plan.report.device)
    if plan.power_mode is not None:
        print(f"  Power mode      : {plan.power_mode}")
    print(f"  Status          : {plan.status}")
    for action in plan.actions:
        root = "root" if action.needs_root else "no root"
        mode = "automatic" if action.automatic else "manual"
        print(f"  → {action.id}: {action.description} ({root}, {mode})")
        print(f"      {action.reason}")
        if action.command:
            print(f"      {action.command}")
    for blocker in plan.blockers:
        print(_c(f"  ✗ {blocker.id}: {blocker.detail}", RED))
        if blocker.hint:
            print(_c(f"      → {blocker.hint}", YELLOW))
    print(f"  Next command    : {plan.next_command}")


def cmd_setup(args: argparse.Namespace) -> int:
    plan = setup_plan()
    if args.json:
        if args.dry_run or not args.yes:
            doc = plan.to_dict()
            doc["dry_run"] = bool(args.dry_run)
            doc["applied"] = False
            print(json.dumps(doc, indent=2))
            return 1 if plan.blockers else 0
        result = apply_setup(plan)
        doc = result.to_dict()
        doc["dry_run"] = False
        doc["applied"] = bool(result.after is not plan and result.exit_code == 0)
        print(json.dumps(doc, indent=2))
        return result.exit_code

    _render_setup_plan(plan)
    if args.dry_run:
        return 1 if plan.blockers else 0
    if plan.blockers:
        return 1
    if not plan.automatic_actions:
        return 0
    if not args.yes:
        verb = "Apply" if not plan.ready else "Plan contains"
        try:
            answer = input(f"{verb} {len(plan.automatic_actions)} action(s), some as root? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("Aborted; nothing was changed.")
            return 1
    result = apply_setup(plan)
    _box("Setup result")
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip())
    if result.error:
        print(_c(f"  ✗ {result.error}", RED))
    for note in result.notes:
        print(f"  {note}")
    if result.after is not None:
        print(f"  Status          : {result.after.status}")
    print(f"  Next command    : {result.next_command}")
    return result.exit_code


def cmd_embed_check(args: argparse.Namespace) -> int:
    _box("AMD VitisAI Execution Provider probe (XDNA 1)")
    p = probe_ep(args.python)
    sym = "✓" if p.session_initialized else "✗"
    col = GREEN if p.session_initialized else RED
    print(_c(f"  {sym} EP listed by onnxruntime : {p.vitisai_available}", col))
    print(_c(f"  {sym} EP initializes on NPU   : {p.session_initialized}", col))
    print(f"  providers                   : {', '.join(p.providers)}")
    print(f"  at-runtime compile available: {p.compile_supported}"
          + (" (deployment-only build)" if p.deployment_only else ""))
    if not p.session_initialized:
        print()
        print(_c("  messages:", YELLOW))
        for m in p.messages[-8:]:
            for line in m.splitlines()[-6:]:
                print(f"      {line}")
        print()
        print(_c("  → Install the stack: xdna-npu embed-setup (needs Python 3.12)", YELLOW))
    return 0 if p.session_initialized else 1


def cmd_embed_setup(args: argparse.Namespace) -> int:
    _box("Setup AMD VitisAI stack for XDNA 1 embeddings")
    import shutil
    py = args.python
    if not py:
        from .embed import find_python312
        py = find_python312()
        if not py:
            print(_c("  ✗ No CPython 3.12 found. Install one first:", RED))
            print("      uv python install 3.12   # fastest")
            print("      (then: xdna-npu embed-setup)")
            return 1
    print(f"  Using Python: {py}")
    uv = shutil.which("uv")
    installer = "uv pip" if uv else "pip"
    pip = [uv, "pip", "install", "--python", py, "--extra-index-url",
           AMD_INDEX,
           "--index-strategy", "unsafe-best-match"] if uv \
        else [py, "-m", "pip", "install", "--extra-index-url", AMD_INDEX]
    print(f"  Installing: {', '.join(['numpy<2'] + AMD_PKGS)}")
    # subprocess.run is the package's ONE launch API (the AST guard and the
    # test stubs assume it). Honest note: .call would be exactly as safe --
    # measured, CPython's call also kills and reaps the child on TimeoutExpired
    # (`with Popen(...): p.wait(timeout)` + p.kill()), identical to run -- so
    # run-vs-call here is uniformity, not child cleanup; an earlier comment
    # claimed otherwise and was wrong. The #99 fix is the BOUND: the install
    # is legitimately long (it resolves and fetches the VitisAI wheel set --
    # minutes on this machine), and the alternative to a bound is an
    # `embed-setup` that can hang forever.
    try:
        rc = subprocess.run(  # noqa: S603 -- installer resolved via shutil.which + pinned AMD_PKGS/numpy<2 package list (module constants): the operator's own `pip install`, no attacker-fed argv
            pip + ["numpy<2"] + AMD_PKGS,
            timeout=INSTALL_TIMEOUT).returncode
    except subprocess.TimeoutExpired:
        print(_c(f"  ✗ install failed: {installer} did not finish within {INSTALL_TIMEOUT}s "
                 "(hung resolver or pypi.amd.com? re-run xdna-npu embed-setup)", RED))
        return 124   # coreutils timeout convention
    if rc != 0:
        print(_c("  ✗ install failed", RED))
        return rc
    print(_c("  ✓ installed. Probing EP ...", GREEN))
    return cmd_embed_check(args)


def cmd_embed_status(args: argparse.Namespace) -> int:
    _box("Embedding runner readiness")
    st = runner_status()
    ok = st["vitisai_stack_installed"]
    sym = "✓" if ok else "✗"
    col = GREEN if ok else YELLOW
    print(_c(f"  {sym} AMD stack installed     : {ok}", col))
    print(f"  Python 3.12               : {st['python3.12'] or '(not found)'}")
    print(f"  dynamic-dispatch kernels  : {st['custom_op_lib'] or '(not installed)'}")
    print(f"  {st['note']}")
    return 0 if ok else 1


def cmd_embed_export(args: argparse.Namespace) -> int:
    _box("Export embedding model to ONNX")
    from .runner import cpu_python_with_transformers
    py = args.python or cpu_python_with_transformers()
    out = args.out or os.path.join(".", args.model.split("/")[-1])  # noqa: PTH118  -- os.path.join(".", name) is the only spelling producing the pinned ./<name> default; Path normalises the dot away (pinned in tests/test_cli.py)
    print(f"  model : {args.model}")
    print(f"  out   : {out}")
    print(f"  python: {py}")
    try:
        path = export_to_onnx(args.model, out, python=py)
    except (XdnaToolkitError, OSError, subprocess.SubprocessError) as exc:
        # Boundary catch (#101): the reachable failures are the taxonomy
        # (export stack not ready), OSError (out dir unwritable) and a hung
        # export (SubprocessError). Anything else is a bug and crashes loudly
        # instead of printing as if it were a diagnosis.
        print(_c(f"  ✗ {exc}", RED))
        return 1
    print(_c(f"  ✓ exported -> {path}", GREEN))
    print(f"  test: xdna-npu embed-run 'hello world' --cpu --model {path} --tokenizer {out}")
    return 0


def cmd_embed_run(args: argparse.Namespace) -> int:
    _box("Embedding inference")
    text = args.text
    if args.cpu:
        if not args.model:
            print(_c("  ✗ --model <onnx> is required for CPU mode", RED))
            return 2
        r = run_on_cpu(text, args.model, tokenizer_dir=args.tokenizer, python=args.python)
    else:
        # strip() so a whitespace-only value is treated as absent: `--model
        # "   "` used to pass `if not args.model` and reach run_on_npu with
        # model_name="   ", i.e. a path ending in a directory nobody typed,
        # and rc=0 instead of the rc=2 hint the empty value gets (#118 gate).
        model = (args.model or "").strip()
        device = (args.device or "").strip() or "phx"
        cfg = EmbedConfig(model_name=model, device=device,
                          models_dir=args.models_dir)
        if not model:
            print(_c("  ✗ --model <name> is required for NPU mode (a compiled PHX embedding model)", RED))
            print(f"     Place it under {cfg.models_dir}/<name>/  (see wiki: Embed-Runner)")
            return 2
        r = run_on_npu(text, cfg, python=args.python)
    if r.error:
        print(_c(f"  ✗ error: {r.error}", RED))
        # Model-I/O diagnostics captured from the scripts' ids/inputs/outputs
        # markers: the first thing a failed compiled-model run needs.
        for key, names in r.io.items():
            print(f"  {key}: {', '.join(names)}")
        return 1
    print(f"  device : {r.device}")
    print(f"  dim    : {r.dim}")
    print(f"  time   : {r.ms:.2f} ms")
    if r.embedding:
        preview = ", ".join(f"{v:+.4f}" for v in r.embedding[:6])
        print(f"  vector : [{preview}, ...] ({r.dim}-d)")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    rep = probe_report()
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
        return 1 if rep.failed else 0
    _box("Capability probe")
    sym = {"pass": "✓", "fail": "✗", "unavailable": "·"}
    for p in rep.probes:
        color = GREEN if p.status == "pass" else (RED if p.status == "fail" else YELLOW)
        print(f"  {_c(sym[p.status], color)} {_c(f'[{p.status}]', color)} {p.id}  "
              f"({p.source})")
        print(f"      {p.detail}")
        if p.reason:
            print(f"      {_c('→ ' + p.reason, YELLOW)}")
    return 1 if rep.failed else 0


def cmd_status(args: argparse.Namespace) -> int:
    dev = detect()
    v = assess(dev)
    cols = dev.aie_info.cols if dev.aie_info else "?"
    print(f"npu={dev.device_node or 'none'} gen={dev.xdna_gen or '?'} cols={cols} "
          f"fw={dev.firmware_loaded or '?'} llm_capable={'yes' if v.can_run_llm else 'no'}")
    return 0


# --- helpers -------------------------------------------------------------------

def _hex(v) -> str:
    return f"0x{v:04x}" if v is not None else "-"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="xdna-npu",
        description="Detect, validate, enable and assess the AMD XDNA NPU on Linux.",
    )
    p.add_argument("-V", "--version", action="version", version=f"xdna-npu {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--json", action="store_true", help="machine-readable JSON output")

    sp = sub.add_parser("doctor", help="full diagnostic + feasibility verdict")
    add_common(sp)
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("detect", help="NPU hardware detection")
    add_common(sp)
    sp.set_defaults(func=cmd_detect)

    sp = sub.add_parser("validate", help="stack checks (driver/fw/XRT/memlock)")
    add_common(sp)
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("setup", help="guided enablement plan + verified fixes")
    add_common(sp)
    sp.add_argument("--dry-run", action="store_true",
                    help="show the plan without prompting or changing anything")
    sp.add_argument("--yes", action="store_true",
                    help="apply required fixes without an interactive confirmation")
    sp.set_defaults(func=cmd_setup)

    sp = sub.add_parser("enable", help="apply memlock + power-mode fixes (needs root)")
    sp.set_defaults(func=cmd_enable)

    sp = sub.add_parser("embed-check", help="probe the AMD VitisAI EP on the XDNA 1 NPU")
    sp.add_argument("--python", help="path to a Python 3.12 interpreter")
    sp.set_defaults(func=cmd_embed_check)

    sp = sub.add_parser("embed-setup", help="install the AMD VitisAI stack for embeddings")
    sp.add_argument("--python", help="path to a Python 3.12 interpreter")
    sp.set_defaults(func=cmd_embed_setup)

    sp = sub.add_parser("embed-status", help="embedding runner readiness (NPU stack + custom-op lib)")
    sp.add_argument("--python", help="path to a Python 3.12 interpreter")
    sp.set_defaults(func=cmd_embed_status)

    sp = sub.add_parser("embed-export", help="export a HF embedding model to ONNX (for the CPU reference path)")
    sp.add_argument("model", help="HuggingFace model id, e.g. sentence-transformers/all-MiniLM-L6-v2")
    sp.add_argument("--out", help="output directory (default: ./<model-name>)")
    sp.add_argument("--python", help="interpreter with torch+transformers (default: auto-detect)")
    sp.set_defaults(func=cmd_embed_export)

    sp = sub.add_parser("embed-run", help="run an embedding model (NPU compiled, or CPU reference)")
    sp.add_argument("text", help="text to embed")
    models_home = default_models_dir()
    sp.add_argument("--model", help=f"NPU: model name under {models_home}/; CPU: path to .onnx")
    sp.add_argument("--models-dir",
                    help=f"override the NPU compiled-model dir (default: {models_home}; env {MODELS_DIR_ENV})")
    sp.add_argument("--cpu", action="store_true", help="run on CPU with stock onnxruntime (reference backend)")
    sp.add_argument("--tokenizer", help="tokenizer dir (CPU mode; defaults to model dir)")
    sp.add_argument("--device", default="phx", help="NPU target: phx (XDNA1) or stx (XDNA2)")
    sp.add_argument("--python", help="path to a Python 3.12 interpreter (NPU mode)")
    sp.set_defaults(func=cmd_embed_run)

    sp = sub.add_parser("probe", help="what works on this box, and why not (live + recorded)")
    add_common(sp)
    sp.set_defaults(func=cmd_probe)

    sp = sub.add_parser("status", help="one-line machine-readable status")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("diagnostics",
                        help="redacted support bundle (JSON) for bug reports")
    add_common(sp)
    sp.add_argument("--output", help="write the bundle to FILE instead of stdout")
    sp.set_defaults(func=cmd_diagnostics)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
