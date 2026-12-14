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
from engine import cli as engine_cli
from xdna_npu import cli as ansi_home_cli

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


def _colour_calls(mod):
    """Every `_c(...)` call site in a CLI module, from its source AST.

    The two blockers #98 shipped with were call-site errors, not signature
    errors: one call lost its code argument (`TypeError` at runtime) and one
    was never flipped at all (the old `(code, text)` order, so the colour NAME
    "dim" became the payload and the payload lost its colour). A helper-level
    test cannot see either, so the call sites themselves are the unit under
    test.
    """
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name) and n.func.id == "_c"]


COLOUR_NAMES = {"GREEN", "RED", "YELLOW", "BLUE", "CYAN", "BOLD", "DIM", "RESET"}


def test_every_colour_call_takes_exactly_text_and_code():
    """Arity, not just order: a call that drops the code argument type-checks
    nowhere and crashes the command at run time."""
    offenders = []
    for mod in (ansi_home_cli, engine_cli):
        for call in _colour_calls(mod):
            if len(call.args) != 2 or call.keywords:
                offenders.append(f"{mod.__name__}:{call.lineno} "
                                 f"{len(call.args)} args, {len(call.keywords)} kwargs")
    assert not offenders, "_c() must be called with exactly (text, code): " + \
        "; ".join(offenders)


def test_no_colour_call_passes_a_colour_NAME_as_the_text():
    """The inverted-order signature: the old engine helper took the colour NAME
    (`'dim'`) first, so an unflipped site renders the literal word `dim` and
    silently drops the styling. Both parameters are str, so nothing else can
    catch it -- and the two CLIs' opposite orders is exactly the hazard this
    issue exists to remove, so the check is pinned while the vocabulary is
    unified rather than left to review."""
    offenders = []
    for mod in (ansi_home_cli, engine_cli):
        for call in _colour_calls(mod):
            first = call.args[0]
            if (isinstance(first, ast.Constant) and isinstance(first.value, str)
                    and first.value.strip().lower() in {n.lower() for n in COLOUR_NAMES}):
                offenders.append(f"{mod.__name__}:{call.lineno} text={first.value!r}")
    assert not offenders, "colour NAME passed as the text (old (code, text) order): " + \
        "; ".join(offenders)


def test_no_colour_call_inlines_an_escape_or_a_colour_literal():
    """The code argument must be a name, never a string literal: a fresh
    `"\\033[32m"` or `"dim"` at a call site re-forks the vocabulary where the
    escape-bytes scan alone cannot see it (a bare `"dim"` IS the old order's
    payload/argument confusion). A name is not resolved further: `xdna_npu/cli.py`
    legitimately binds `color = GREEN if ... ` into a local, and requiring the
    name itself to be a shared constant would be a claim the test cannot make.
    """
    offenders = []
    for mod in (ansi_home_cli, engine_cli):
        for call in _colour_calls(mod):
            if isinstance(call.args[1], ast.Constant):
                offenders.append(f"{mod.__name__}:{call.args[1].lineno} "
                                 f"literal code {call.args[1].value!r}")
    assert not offenders, "code argument must be a shared constant name, not a " \
        f"literal: {offenders}"


def test_engine_list_and_info_render_the_styled_text(monkeypatch):
    """The two commands that carried the defects, EXECUTED, not inspected.

    A helper-level test passes for both shipped bugs: one call dropped its
    code argument (a TypeError only at run time) and one was never flipped
    (the literal word `dim` printed instead of dimmed prose). Redirecting
    into a stream that reports isatty() lets the TTY branch run for real,
    which capsys alone cannot do (it is never a tty).
    """
    import io
    from engine import cli as ecli
    from engine.cli import build_parser

    def render(fn, name):
        class _Tty(io.StringIO):
            def isatty(self_inner):
                return True

        buf = _Tty()
        monkeypatch.setattr(sys, "stdout", buf)
        try:
            # Built from the parser: `list`/`info` read no flags today, but a
            # hand-made empty Namespace means the next flag added to either
            # command breaks THIS colour test with an AttributeError (#118's
            # fixture lesson -- an unrelated test failing on a flag change).
            fn(build_parser().parse_args([name]))
        finally:
            monkeypatch.undo()      # restore stdout even if the command raises
        return buf.getvalue()

    out = render(ecli.cmd_list, "list")
    assert "\033[2mModels with an NPU adapter name" in out, repr(out[-200:])
    assert "\033[2mdim\033[0m" not in out, repr(out[-200:])

    out = render(ecli.cmd_info, "info")
    assert "\033[2mTip: run `xdna-npu doctor`" in out, repr(out[-200:])
    assert "\033[2mdim\033[0m" not in out, repr(out[-200:])
