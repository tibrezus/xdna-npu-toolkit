"""The exception taxonomy's structural guards (#101).

Issue #101's complaint was not "errors exist" but "nothing can distinguish
them": one exception class for every failure mode, plus blind catches that
discard the distinction. The fix is a two-category hierarchy rooted at
``xdna_npu.errors.XdnaToolkitError``. These tests pin the STRUCTURE, so the
taxonomy cannot silently rot the way the catches did:

* the hierarchy shape and its single home (errors.py);
* no parallel exception homes -- detected by INHERITANCE, not by name:
  a new production class subclassing ``BaseException``/``Exception`` (or any
  known exception class) fails here even if it is not called ``*Error``;
* no unused class / no class without its justification (each category is
  raised somewhere, the base is caught at a boundary);
* no bare ``except:`` and no undocumented catch-all in production. A
  catch-all is any handler whose type resolves to catch EVERYTHING: bare,
  ``Exception``, ``BaseException``, or a tuple containing either --
  ``BaseException`` is flagged too, and is strictly worse: it also catches
  ``KeyboardInterrupt``/``SystemExit``, so a ``blind:`` handler of that kind
  eats Ctrl-C. The marker contract: a NON-EMPTY reason after ``blind:``,
  written either as the comment on the ``except`` line itself or in the
  comment block DIRECTLY attached to it (no blank line between marker and
  handler). A marker floating above a blank line, above a statement inside
  the ``try:`` body, or inside a string literal does NOT document anything
  -- each of those bypasses is pinned below as a failing case;
* every taxonomy-class re-raise inside an ``except`` block chains ``from`` --
  dropping any ``from exc`` wrap fails here, structurally, not just the one
  site the behavioural pin exercises.

Precedent for a legitimate marker: ``engine/backends.py``'s auto-calibration
probe, whose breadth is genuine -- third-party backend init can fail in any
way and "unavailable" is the verdict.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import ctypes
from pathlib import Path

import pytest

from xdna_npu import errors, ioctl

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_DIRS = (REPO_ROOT / "engine", REPO_ROOT / "xdna_npu")

TAXONOMY_CLASSES = {
    "XdnaToolkitError": "xdna_npu/errors.py",
    "StackNotReadyError": "xdna_npu/errors.py",
    "DeviceOperationError": "xdna_npu/errors.py",
}
# The one leaf that lives outside errors.py, next to its raisers.
IOCTL_LEAF = {"NpuIoctlError": "xdna_npu/ioctl.py"}
# Names a `raise` must use to fall under the cause-chain rule.
TAXONOMY_RAISE_NAMES = {"XdnaToolkitError", "StackNotReadyError",
                        "DeviceOperationError", "NpuIoctlError"}


def production_sources() -> list[Path]:
    return sorted(
        p
        for d in PRODUCTION_DIRS
        for p in d.rglob("*.py")
        if "__pycache__" not in p.parts
    )


def parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"))


EXC_ROOTS = {"Exception", "BaseException"}


def _base_names(bases: list[ast.expr]) -> list[str]:
    out = []
    for b in bases:
        if isinstance(b, ast.Name):
            out.append(b.id)
        elif isinstance(b, ast.Attribute):
            # The DOTTED name, not just the attribute: `class Klaxon(subprocess.
            # SubprocessError)` must be recognisable as an unresolvable base
            # (keeping only `SubprocessError` hid it from the one-home guard --
            # builtins has no such name, so the seed test saw nothing).
            parts = []
            node = b
            while isinstance(node, ast.Attribute):
                parts.append(node.attr)
                node = node.value
            if isinstance(node, ast.Name):
                parts.append(node.id)
            out.append(".".join(reversed(parts)))
    return out


def _is_exc_base(name: str) -> bool:
    """True if `name` resolves to an exception type -- the seeds of the walk.

    A DOTTED base is resolved for REAL (import the module, read the attribute)
    instead of guessed at, so `subprocess.SubprocessError` seeds and
    `ctypes.Structure` does not: the ioctl kernel-struct mirrors must not be
    mistaken for exception homes (#117 review round 3 -- a blanket "any base
    this walk cannot resolve seeds" rule flagged all three of them). An
    UNRESOLVABLE dotted name still seeds: hiding is the failure mode, and a
    false positive here is loud, not silent.
    """
    if name.startswith("builtins."):
        name = name.split(".", 1)[1]
    b = getattr(builtins, name, None)
    if isinstance(b, type) and issubclass(b, BaseException):
        return True
    if "." not in name:
        return False      # a local class name -- the transitive walk covers it
    mod, _, attr = name.rpartition(".")
    try:
        obj = getattr(importlib.import_module(mod), attr)
    except Exception:
        return True       # unresolvable -> seed conservatively
    return isinstance(obj, type) and issubclass(obj, BaseException)


def exception_classdefs_in(tree: ast.AST) -> set[str]:
    """Names of classes in one tree that inherit from an exception base,
    directly or transitively. Inheritance is the signal -- a name suffix is
    not: ``class Abort(BaseException)`` is as much an exception home as
    ``AbortError`` would be (that bypass is pinned by a test below)."""
    # Seeding: a builtin exception base, or ANY other base at all. Over-seeding
    # is deliberate -- the assertion is "production defines no exception home
    # outside errors.py", so a base this suite cannot resolve (subprocess.
    # SubprocessError, json.JSONDecodeError, a sibling module class) must still
    # count; an under-seeded walk is what let `class Klaxon(subprocess.Subprocess
    # Error)` hide (#117 review).
    classdefs: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classdefs[node.name] = _base_names(node.bases)
    out = {n for n, bases in classdefs.items()
           if any(_is_exc_base(b) for b in bases)}
    changed = True
    while changed:                      # transitive: subclass of a subclass
        changed = False
        for n, bases in classdefs.items():
            if n not in out and set(bases) & out:
                out.add(n)
                changed = True
    return out


def error_classdefs() -> dict[str, str]:
    """name -> module-relative file, for every production exception class
    (inheritance-based; see exception_classdefs_in). The transitive walk is
    cross-file: ioctl.py's leaf bases on errors.py's DeviceOperationError."""
    classdefs: dict[str, tuple[str, list[str]]] = {}
    for path in production_sources():
        rel = str(path.relative_to(REPO_ROOT))
        for node in ast.walk(parse(path)):
            if isinstance(node, ast.ClassDef):
                classdefs[node.name] = (rel, _base_names(node.bases))
    out = {n for n, (_rel, bases) in classdefs.items()
           if any(_is_exc_base(b) for b in bases)}
    changed = True
    while changed:
        changed = False
        for n, (_rel, bases) in classdefs.items():
            if n not in out and set(bases) & out:
                out.add(n)
                changed = True
    return {n: classdefs[n][0] for n in out}


def raises_of(path: Path) -> set[str]:
    """Names of exception classes raised in this module (call position)."""
    out: set[str] = set()
    for node in ast.walk(parse(path)):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            fn = node.exc.func
            if isinstance(fn, ast.Name):
                out.add(fn.id)
            elif isinstance(fn, ast.Attribute):
                out.add(fn.attr)
    return out


def except_types(path: Path) -> list[ast.expr]:
    out = []
    for node in ast.walk(parse(path)):
        if isinstance(node, ast.ExceptHandler) and node.type is not None:
            out.append(node.type)
    return out


# ─── hierarchy shape ────────────────────────────────────────────────────────

def test_taxonomy_home_and_shape():
    """One base, two categories, one home -- and nothing more. A third
    category or a per-message class must fail here (speculative generality,
    AGENTS rule 5; docs/adr/0005)."""
    assert errors.XdnaToolkitError.__module__ == "xdna_npu.errors"
    assert issubclass(errors.XdnaToolkitError, RuntimeError)
    direct = {c.__name__ for c in errors.XdnaToolkitError.__subclasses__()}
    assert direct == {"StackNotReadyError", "DeviceOperationError"}, direct
    for cls in (errors.StackNotReadyError, errors.DeviceOperationError):
        assert cls.__module__ == "xdna_npu.errors"
        assert issubclass(cls, errors.XdnaToolkitError)


def test_npu_ioctl_error_is_the_device_leaf():
    """The one pre-existing class joins the taxonomy under the device
    category: an ioctl failure is the driver refusing a query (the
    "validate reports" kind), so detect()'s existing narrow catch is
    category-correct without changing."""
    assert ioctl.NpuIoctlError.__module__ == "xdna_npu.ioctl"
    assert issubclass(ioctl.NpuIoctlError, errors.DeviceOperationError)


def test_no_parallel_exception_homes():
    """Every production exception class is a taxonomy member or the ioctl
    leaf -- a NEW ``class SomethingError`` elsewhere in production is either
    a category the taxonomy must absorb (amend errors.py + this test) or a
    parallel home (forbidden)."""
    assert error_classdefs() == {**TAXONOMY_CLASSES, **IOCTL_LEAF}


def test_every_taxonomy_class_pulls_its_weight():
    """No unused class: each category is RAISED by at least one production
    module, and the base is CAUGHT by at least one boundary (its job is the
    common catch type, never a raise target)."""
    raised: dict[str, set[str]] = {name: set() for name in TAXONOMY_CLASSES}
    base_caught: set[str] = set()
    for path in production_sources():
        if path.name == "errors.py":
            continue
        raised_in_file = raises_of(path)
        for name in TAXONOMY_CLASSES:
            if name in raised_in_file:
                raised[name].add(path.name)
        for t in except_types(path):
            names = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
            names |= {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
            if "XdnaToolkitError" in names:
                base_caught.add(path.name)
    assert raised["StackNotReadyError"], "no production site raises StackNotReadyError"
    assert raised["DeviceOperationError"], "no production site raises DeviceOperationError"
    assert base_caught, "XdnaToolkitError is never caught -- a category nobody distinguishes"


# ─── the blind-catch invariant ──────────────────────────────────────────────

def _is_catch_all(type_node: ast.expr | None) -> bool:
    """True for every form that means "catch everything": bare (None is
    handled by the caller), ``Exception``, ``BaseException``, or any tuple
    containing either. ``BaseException`` is flagged deliberately and is the
    STRICTLY WORSE form: it also catches ``KeyboardInterrupt``/``SystemExit``,
    so a blind handler of that kind eats Ctrl-C -- it needs a marker even
    more than ``except Exception`` does."""
    if type_node is None:
        return True
    names = {n.id for n in ast.walk(type_node) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(type_node) if isinstance(n, ast.Attribute)}
    return bool(names & EXC_ROOTS)


def _marker_reason(text: str) -> str | None:
    """The reason text after ``blind:`` in one comment segment, or None if
    the segment carries no marker with a NON-EMPTY reason."""
    i = text.find("blind:")
    if i < 0:
        return None
    return text[i + len("blind:"):].strip()


def _comment_tokens(src: str) -> list[tuple[int, int, str]]:
    """(line, col, text) of every REAL COMMENT token, from tokenize.

    Raw string scanning was the bug: `except Exception: _ = "# blind: x"`
    has no comment at all (the `#` is inside a string literal), a triple-quoted
    string whose LAST physical line begins with `#` is not a comment, and
    neither is a comment indented into the try body above the handler.
    """
    import io
    import tokenize

    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                out.append((tok.start[0], tok.start[1], tok.string))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


def _attached_comments(src: str, lines: list[str],
                       handler: ast.ExceptHandler) -> list[str]:
    """Comment tokens that can document THIS handler: a trailing comment on
    its own line, or the contiguous block of comments above it at the SAME
    indentation. Indentation is what separates a handler's own comment from
    one that belongs to the last statement of the try body."""
    col = handler.col_offset
    out: list[str] = []
    for lineno, tcol, text in _comment_tokens(src):
        if lineno == handler.lineno:
            out.append(text)
        elif lineno < handler.lineno:
            # Attached only if EVERY physical line strictly between the comment
            # (1-indexed token line) and the handler is itself a comment at the
            # handler's indentation. `lines` is 0-indexed, so the lines between
            # token line `lineno` and the handler are indices
            # lineno .. handler.lineno-2 -- an off-by-one here made a
            # multi-line comment block above a handler look detached (measured:
            # all 8 legitimate markers failed at once).
            ok = tcol == col
            for k in range(lineno, handler.lineno - 1):
                stripped = lines[k].strip()
                if not (stripped.startswith("#")
                        and len(lines[k]) - len(lines[k].lstrip()) == col):
                    ok = False
                    break
            if ok:
                out.append(text)
    return out


def _blind_marker_missing(src: str, lines: list[str],
                          handler: ast.ExceptHandler) -> str | None:
    """Reason a catch-all handler is undocumented, or None if it carries a
    valid ``blind:`` marker. Valid = the marker appears (a) in the comment on
    the except line itself, or (b) in the comment block DIRECTLY attached
    above it -- contiguous comment lines, no blank line between marker and
    handler. A marker separated from the handler by a blank line sits inside
    the try body or belongs to earlier code and documents nothing."""
    attached = _attached_comments(src, lines, handler)
    if not attached:
        return "no comment token on the except line nor an attached block " \
               "at the handler's own indentation"
    for text in attached:
        reason = _marker_reason(text)
        if reason is not None:
            return None if reason else f"empty reason in {text!r}"
    return "attached comment block carries no non-empty blind: reason"


def blind_catch_problems(tree: ast.AST, src: str, rel: str) -> list[str]:
    """Violations of the blind-catch invariant in one parsed module."""
    problems: list[str] = []
    lines = src.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if not _is_catch_all(node.type):
            continue
        if node.type is None:
            problems.append(f"{rel}:{node.lineno}: bare `except:`")
            continue
        names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
        if "BaseException" in names:
            # No marker makes this acceptable: BaseException also catches
            # KeyboardInterrupt and SystemExit, so a handler of this kind eats
            # Ctrl-C. A marker documents a decision; it cannot license this one.
            problems.append(f"{rel}:{node.lineno}: `except BaseException` is "
                            "never acceptable (it eats KeyboardInterrupt/"
                            "SystemExit); catch a named class or Exception")
            continue
        missing = _blind_marker_missing(src, lines, node)
        if missing is not None:
            problems.append(f"{rel}:{node.lineno}: catch-all without a valid "
                            f"`blind:` marker ({missing})")
    return problems


def documented_blind_sites() -> list[tuple[str, str]]:
    """The (file, marker-first-line) inventory of deliberately-blind catches
    that carry a valid marker -- pinned to exactly the eight known sites so
    any change to the blind-catch surface must UPDATE this inventory to pass
    (the list is the one home for 'which catches are deliberately broad').
    Keyed by the marker TEXT, not the line number: lines drift with every
    edit above a handler, the reason does not. Uses the same comment-token
    helpers as the guard, so the inventory and the acceptance rule cannot
    disagree (the old string-based copy here is what let a marked
    `except BaseException` be counted as a legitimate site)."""
    sites: list[tuple[str, str]] = []
    for path in production_sources():
        rel = str(path.relative_to(REPO_ROOT))
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        for node in ast.walk(parse(path)):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None or not _is_catch_all(node.type):
                continue
            names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
            if "BaseException" in names:
                continue            # never acceptable, so never a "site"
            if _blind_marker_missing(src, lines, node) is not None:
                continue
            marked = [t for t in _attached_comments(src, lines, node)
                      if _marker_reason(t) is not None]
            if marked:
                sites.append((rel, marked[0].strip()))
    return sorted(sites)


def test_no_bare_except_and_every_catch_all_is_documented():
    """No production module contains a bare ``except:``; every catch-all
    form (bare / Exception / BaseException / tuple containing either) carries
    an attached, non-empty ``blind:`` why-marker. Narrowing a documented
    catch back to a bare form without the marker fails here: that is the
    permanent form of the #101 invariant."""
    problems: list[str] = []
    for path in production_sources():
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8")
        problems += blind_catch_problems(parse(path), text, str(rel))
    assert not problems, "\n".join(problems)


def test_the_blind_catch_inventory_is_exactly_the_eight_documented_sites():
    """The marker contract is satisfiable in exactly the eight places the
    ADR documents (engine auto-calibration x3, bench row, server worker/
    health/pool/submit). A NEW documented blind catch must amend this list
    and ADR-0005; an undocumented one fails the test above."""
    assert documented_blind_sites() == sorted([
        ("engine/backends.py",
         "# blind: third-party backend init fails in ANY way (torch"),
        ("engine/backends.py",
         "# blind: measuring a candidate runs arbitrary model code; any"),
        ("engine/backends.py",
         "# blind: degrade-don't-raise contract -- a device/adapter"),
        ("engine/cli.py",
         "# blind: benching a backend runs arbitrary model/init code; \"unavailable\""),
        ("engine/server.py",
         "# blind: one poisoned batch must not kill the worker thread;"),
        ("engine/server.py",
         "# blind: a deep health probe runs arbitrary backend code;"),
        ("engine/server.py",
         "# blind: model/backend load runs arbitrary HF/torch code; any"),
        ("engine/server.py",
         "# blind: inference runs arbitrary backend code; the 500 body"),
    ]), documented_blind_sites()


# ─── the guard's own behaviour: the bypasses it must reject ─────────────

def _flagged(src: str) -> list[str]:
    tree = ast.parse(src)
    return blind_catch_problems(tree, src, "synthetic.py")


@pytest.mark.parametrize("src", [
    # 1. tuple containing Exception (the old guard matched only the bare Name)
    "try:\n    pass\nexcept (Exception,):\n    pass\n",
    # 2. BaseException -- strictly worse: also eats KeyboardInterrupt/SystemExit
    "try:\n    pass\nexcept BaseException:\n    pass\n",
    # 3. 'blind:' inside a STRING literal on the except line
    "try:\n    pass\nexcept Exception: _ = 'blind:'\n",
    # 4. empty reason after the marker
    "try:\n    pass\nexcept Exception:  # blind:\n    pass\n",
    # 5. marker inside the try body, separated from the handler by a blank line
    "try:\n    pass\n    # blind: whatever\n\nexcept Exception:\n    pass\n",
    # 6. code directly above the handler, marker nowhere attached
    "# blind: whatever\ndef f():\n    try:\n        pass\n    except Exception:\n        pass\n",
    # 7. a multi-line STRING whose interior line starts with `#`: it is not a
    #    comment token at all (raw string scanning accepted this bypass).
    "try:\n    x = '''\n    # blind: fake\n    '''\nexcept Exception:\n    pass\n",
    # 8. a comment indented INSIDE the try body, directly above the handler:
    #    it belongs to the body statement, not the handler.
    "try:\n    pass\n    # blind: inside the try body\nexcept Exception:\n    pass\n",
    # 9. BaseException WITH a valid attached marker: a marker documents a
    #    decision; it cannot make eating KeyboardInterrupt/SystemExit one.
    "try:\n    pass\n# blind: arbitrary third-party code fails in any way\nexcept BaseException:\n    pass\n",
])
def test_the_guard_rejects_each_bypass(src):
    """Each historically-passing bypass of the marker check must FAIL: a
    guard that accepts these cannot distinguish documented from undocumented
    blind catches -- the guard itself would be the defect."""
    problems = _flagged(src)
    assert problems, f"guard accepted a bypass:\n{src}"


@pytest.mark.parametrize("src", [
    # trailing comment on the except line, with a reason
    "try:\n    pass\nexcept Exception:  # blind: why the breadth is required\n    pass\n",
    # attached comment block directly above (the form the 8 real sites use)
    "try:\n    pass\n# blind: why the breadth is required, what it degrades into\nexcept Exception:\n    pass\n",
    # a wrapped multi-line block (only the marker line needs the reason)
    "try:\n    pass\n# blind: arbitrary third-party code fails in any way;\n# the reason goes to stderr\nexcept Exception:\n    pass\n",
])
def test_the_guard_accepts_attached_markers(src):
    assert _flagged(src) == [], _flagged(src)


def test_the_guard_flags_a_differently_named_exception_home():
    """Parallel-home detection is by INHERITANCE, not the *Error suffix:
    a differently named class subclassing BaseException must be flagged."""
    assert "Abort" in exception_classdefs_in(ast.parse(
        "class Abort(BaseException):\n    pass\n"))
    assert "Innocent" not in exception_classdefs_in(ast.parse(
        "class Innocent:\n    pass\nclass Sub(Innocent):\n    pass\n"))
    assert "Leaf" in exception_classdefs_in(ast.parse(
        "class Root(Exception):\n    pass\nclass Leaf(Root):\n    pass\n"))


# ─── cause chain ────────────────────────────────────────────────────────────

def test_ioctl_wrap_preserves_the_cause(monkeypatch):
    """The ioctl wraps wrap OSError into NpuIoctlError with `from` -- the
    driver's errno must survive as __cause__, or a diagnosis loses its
    evidence. Pins the chaining the taxonomy relies on."""
    def boom(fd, req, data):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(ioctl.fcntl, "ioctl", boom)
    with pytest.raises(ioctl.NpuIoctlError) as ei:
        ioctl._query(-1, 1, ctypes.create_string_buffer(16), node="/dev/accel/accel0")
    assert isinstance(ei.value.__cause__, OSError)
    assert ei.value.__cause__.errno == 13


def unchained_taxonomy_wraps(tree: ast.AST) -> list[tuple[int, str]]:
    """(line, class) of every taxonomy-class raise inside an ``except`` block
    that lacks ``from`` -- a wrap that drops the cause."""
    bad: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Raise)
                    # Missing `from`, OR `from None`, which EXPLICITLY drops the
                    # cause -- both leave a diagnosis without its evidence.
                    and (sub.cause is None
                         or (isinstance(sub.cause, ast.Constant)
                             and sub.cause.value is None))
                    and isinstance(sub.exc, ast.Call)):
                fn = sub.exc.func
                name = (fn.id if isinstance(fn, ast.Name)
                        else fn.attr if isinstance(fn, ast.Attribute) else None)
                if name in TAXONOMY_RAISE_NAMES:
                    bad.add((sub.lineno, name or "?"))
    return sorted(bad)


def test_every_taxonomy_re_raise_in_an_except_chains_the_cause():
    """Structural form of the cause-chain rule (#101 review): EVERY
    taxonomy-class raise inside an ``except`` block must carry ``from`` --
    ioctl has three wrap sites (ioctl failure, refused open x2) and enable's
    timeout diagnoses two more; dropping the ``from exc`` at ANY of them
    must fail here, not just the one site the behavioural pin above
    exercises. A ``__cause__``-less diagnosis loses the driver's errno /
    timeout evidence."""
    problems: list[str] = []
    for path in production_sources():
        for lineno, name in unchained_taxonomy_wraps(parse(path)):
            rel = path.relative_to(REPO_ROOT)
            problems.append(f"{rel}:{lineno}: `{name}` raised inside an except "
                            "block without `from`")
    assert not problems, "\n".join(problems)


def test_the_cause_chain_scan_rejects_a_dropped_from():
    """The scan itself must distinguish: a wrap without ``from`` is flagged,
    the same wrap with ``from`` is clean, and a non-taxonomy raise (a plain
    RuntimeError wrap) is out of scope."""
    bad = "try:\n    f()\nexcept OSError as exc:\n    raise NpuIoctlError('x')\n"
    good = "try:\n    f()\nexcept OSError as exc:\n    raise NpuIoctlError('x') from exc\n"
    other = "try:\n    f()\nexcept OSError as exc:\n    raise RuntimeError('x')\n"
    assert unchained_taxonomy_wraps(ast.parse(bad)) == [(4, "NpuIoctlError")]
    assert unchained_taxonomy_wraps(ast.parse(good)) == []
    assert unchained_taxonomy_wraps(ast.parse(other)) == []
