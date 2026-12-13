"""One colour vocabulary for both CLIs (#98).

Two private `_c` helpers used to live side by side with opposite parameter
orders, both parameters `str`, so a swapped call site type-checked and
rendered garbage with nothing failing. These tests pin the four facts that
make that impossible to re-introduce:

1. the ONE home's order, `(text, code)`, by exact rendered bytes (a swapped
   signature renders a different string; an `in` assert would not);
2. the plain (non-TTY) path -- the capability both predecessor helpers had,
   preserved verbatim (unifying the vocabulary is not non-tty-safety beyond
   that; NO_COLOR et al. would need their own issue);
3. the escape bytes live only in `xdna_npu/ansi.py` -- an AST scan over
   production, so a re-fork that inlines its escapes is a failure;
4. both CLIs resolve the SAME function object, so a re-fork that shadows the
   shared `_c` alias in either CLI is a failure even without inlined escapes.
"""

import ast
import sys
from pathlib import Path

from xdna_npu import ansi

ROOT = Path(__file__).resolve().parents[1]
HOME = "xdna_npu/ansi.py"
ANSI_MARKS = ("\x1b[", "\033[")


class _FakeStdout:
    """Stands in for sys.stdout so `use_color()` is decided by the test."""

    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_c_is_text_first_code_second(monkeypatch):
    """Exact bytes, not containment: swapping the definition's parameter
    order makes c("hello", GREEN) render 'hello' + GREEN + RESET, which no
    containment check on an equal-value swap would notice."""
    monkeypatch.setattr(sys, "stdout", _FakeStdout(tty=True))
    assert ansi.c("hello", ansi.GREEN) == "\033[32mhello\033[0m"
    assert ansi.c("hello", ansi.DIM) == "\033[2mhello\033[0m"


def test_no_ansi_when_stdout_is_not_a_tty(monkeypatch):
    """The helper asked for plain reaches no escape at all -- exact equality,
    so even a stray RESET is a failure."""
    monkeypatch.setattr(sys, "stdout", _FakeStdout(tty=False))
    assert ansi.c("hello", ansi.GREEN) == "hello"
    assert ansi.c("hello", ansi.BOLD) == "hello"


def _production_files():
    for pkg in ("engine", "xdna_npu"):
        yield from sorted((ROOT / pkg).rglob("*.py"))


def test_escape_bytes_live_only_in_the_ansi_home():
    """Structural guard: module-level ANSI-escape constants exist ONLY in
    `xdna_npu/ansi.py`, and no function anywhere in production contains an
    escape literal. A re-fork that inlines its escapes fails here; one that
    reuses the constants instead fails the identity test below, because it
    must shadow the shared import to matter."""
    module_offenders, function_offenders = [], []
    for path in _production_files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        inside_functions = {
            id(node)
            for fn in ast.walk(tree)
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
            for node in ast.walk(fn)
            if isinstance(node, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and any(mark in node.value for mark in ANSI_MARKS)
            ):
                if id(node) in inside_functions:
                    function_offenders.append(rel)
                elif rel != HOME:
                    module_offenders.append(rel)
    assert not function_offenders, (
        f"ANSI escapes inside functions (re-forked vocabulary): {function_offenders}"
    )
    assert not module_offenders, (
        f"ANSI escape constants outside the one home ({HOME}): {module_offenders}"
    )


def test_both_clis_resolve_the_same_function_object():
    """The vocabulary is genuinely shared: both CLIs' `_c` names ARE the one
    home's `c` (identity, not equality -- an inlined equal copy fails this;
    so does a local def shadowing the import in either CLI)."""
    import engine.cli
    import xdna_npu.cli

    assert xdna_npu.cli._c is ansi.c
    assert engine.cli._c is ansi.c
    assert xdna_npu.cli._c.__module__ == "xdna_npu.ansi"
