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
  ``Exception``, or a tuple containing either -- each needs a marker. The
  marker contract: a NON-EMPTY reason after ``blind:``, written either as
  the comment on the ``except`` line itself or in the comment block
  DIRECTLY attached to it (no blank line between marker and handler; the
  marker lines above the handler must be PURE comment lines, and a comment
  inside an f-string expression is string content, not documentation).
  A marker floating above a blank line, above a statement inside the
  ``try:`` body, trailing on a code line above the handler, or inside a
  string literal does NOT document anything -- each of those bypasses is
  pinned below as a failing case. ``BaseException`` is FORBIDDEN outright,
  in any spelling (``builtins.BaseException`` and a tuple member
  included): it also catches ``KeyboardInterrupt``/``SystemExit``, so a
  handler of that kind eats Ctrl-C, and no ``blind:`` marker licenses it;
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
import sys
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


DYNAMIC_BASE = "*dynamic*"   # a base expression this walk cannot even name


def _base_names(bases: list[ast.expr]) -> list[str]:
    """The resolvable base NAMES, plus `*dynamic*` for any base expression
    this walk cannot name. The old version silently DROPPED those (a starred
    base returned []), so `_bases = (RuntimeError,);
    class K(*_bases)` was an invisible exception home (round-3 review) --
    un-namable must mean seedable: hiding is the failure mode."""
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
            else:
                out.append(DYNAMIC_BASE)
        else:
            # Starred, Call, Subscript, ...: `class K(*_bases)` must seed.
            out.append(DYNAMIC_BASE)
    return out


def _import_bindings(tree: ast.AST) -> dict[str, str]:
    """File-level import bindings, bound name -> imported dotted path
    (``as`` aliases included; relative imports keep their leading dots).
    The lookup a BARE base name goes through before the walk gives up:
    `from subprocess import SubprocessError` + `class K(SubprocessError)`
    used to fall through to the "local class" branch and hide (round-3
    review -- the guard never imported what the file had already bound)."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            for a in node.names:
                out[a.asname or a.name] = f"{prefix}.{a.name}" if a.name else prefix
    return out


def _is_exc_base(name: str, imports: dict[str, str] | None = None,
                 local: frozenset[str] = frozenset()) -> bool:
    """True if `name` resolves to an exception type -- the seeds of the walk.

    Resolution order (round-3 review): a bare name goes through the file's
    IMPORT BINDINGS first (`from subprocess import SubprocessError` seeds;
    `DeviceOperationError as DOE` resolves through the alias), then builtins;
    a DOTTED name is resolved for REAL (import the module, read the
    attribute), so `subprocess.SubprocessError` seeds and `ctypes.Structure`
    does not -- the ioctl kernel-struct mirrors are not exception homes. A
    bare name that is a CLASSDEF of the same module is left to the
    transitive walk (`class Sub(Innocent)`); anything still unrecognised
    seeds CONSERVATIVELY -- hiding is the failure mode, a false positive
    here is loud, not silent. `*dynamic*` (a base the walk cannot name)
    seeds too.
    """
    if name == DYNAMIC_BASE:
        return True
    if imports:
        bound = imports.get(name)
        if bound is not None and bound != name:
            return _is_exc_base(bound, imports, local)
    if name.startswith("builtins."):
        name = name.split(".", 1)[1]
    b = getattr(builtins, name, None)
    if isinstance(b, type) and issubclass(b, BaseException):
        return True
    if b is not None:
        # A RESOLVED builtin that is not an exception (`str`, `dict`): decided,
        # not unknown -- `class Status(str, Enum)` must not seed.
        return False
    if "." not in name:
        # Un-dotted and unresolvable: a classdef of the same module is the
        # transitive walk's business; an UNKNOWN name seeds loud instead of
        # hiding behind "some module we cannot see".
        return name not in local
    mod, _, attr = name.rpartition(".")
    try:
        obj = getattr(importlib.import_module(mod), attr)
    except Exception:  # noqa: BLE001 -- the catch IS the lookup's failure mode (any import/attr error means "cannot resolve, seed conservatively"); dev-tree AST helper, not product surface, so no record is owed -- the guard tests in THIS file pin the seeding behaviour
        return True       # unresolvable -> seed conservatively
    return isinstance(obj, type) and issubclass(obj, BaseException)


def _class_homes(files: list[tuple[str, ast.AST]]) -> dict[str, set[str]]:
    """name -> set of files defining a class that inherits from an exception
    base, directly or transitively. The walk's entries are a LIST of
    (file, name, bases): keying by NAME alone let a duplicate definition
    OVERWRITE the first -- `class StackNotReadyError(Exception)` appended to
    engine/cli.py was silently replaced by errors.py's entry and the
    one-home guard PASSED on the parallel home, same for two same-named
    classes in one file (round-3 review MAJOR). Inheritance is the signal --
    a name suffix is not: `class Abort(BaseException)` is as much an
    exception home as `AbortError` would be (that bypass is pinned below).
    A name claimed by more than one file survives as TWO homes, so no
    equality against a single-home map can pass while it does."""
    entries: list[tuple[str, str, list[str]]] = []
    imports: dict[str, dict[str, str]] = {}
    local: dict[str, frozenset[str]] = {}
    for rel, tree in files:
        defs = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        entries += [(rel, n.name, _base_names(n.bases)) for n in defs]
        imports[rel] = _import_bindings(tree)
        local[rel] = frozenset(n.name for n in defs)
    homes = {(rel, name) for rel, name, bases in entries
             if any(_is_exc_base(b, imports[rel], local[rel]) for b in bases)}
    changed = True
    while changed:                      # transitive: subclass of a subclass
        changed = False
        names = {name for _rel, name in homes}
        for rel, name, bases in entries:
            if (rel, name) not in homes and set(bases) & names:
                homes.add((rel, name))
                changed = True
    claimed: dict[str, set[str]] = {}
    for rel, name in homes:
        claimed.setdefault(name, set()).add(rel)
    return claimed


def exception_classdefs_in(tree: ast.AST) -> set[str]:
    """Names of classes in one tree that inherit from an exception base,
    directly or transitively (see _class_homes for the inheritance signal
    and the duplicate-name handling)."""
    return set(_class_homes([("<tree>", tree)]))


def error_classdefs() -> dict[str, set[str]]:
    """name -> set of module-relative files defining a production exception
    class (inheritance-based; see _class_homes). The transitive walk is
    cross-file: ioctl.py's leaf bases on errors.py's DeviceOperationError.
    A name claimed by TWO files is a parallel home the pinned map cannot
    equal -- collapsing it back into one entry would re-create the
    duplicate-name bypass."""
    return _class_homes([(str(p.relative_to(REPO_ROOT)), parse(p))
                         for p in production_sources()])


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

def _one_home(d: dict[str, str]) -> dict[str, set[str]]:
    """The pinned {name: file} map in the shape error_classdefs() returns."""
    return {name: {rel} for name, rel in d.items()}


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
    parallel home (forbidden). One file per name: a name claimed by a SECOND
    file survives as two homes and cannot equal this map (the duplicate-name
    overwrite is pinned by its own test below)."""
    assert error_classdefs() == _one_home({**TAXONOMY_CLASSES, **IOCTL_LEAF})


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
    # The base's own weight: it is the common CATCH type, never a raise
    # target (errors.py: "Nothing in production raises the bare base"). The
    # dict above already collected the raises; nothing asserted their absence,
    # so a `raise XdnaToolkitError(...)` anywhere kept all tests green
    # (round-3 review MAJOR).
    assert not raised["XdnaToolkitError"], \
        f"production raises the bare base: {sorted(raised['XdnaToolkitError'])}"


# ─── the blind-catch invariant ──────────────────────────────────────────────

def _handler_type_names(type_node: ast.expr | None,
                        imports: dict[str, str] | None = None) -> set[str]:
    """Every name a handler's type expression names: a bare ``Name.id``, and
    an ``Attribute``'s full dotted name AND its attr -- so
    ``builtins.BaseException`` (bare or inside a tuple) names BaseException
    in every spelling. ONE home for this collection: the catch-all test and
    the BaseException ban used to collect names independently and the ban's
    copy matched bare ``ast.Name`` only, so ``except builtins.BaseException:``
    with a marker was ACCEPTED and COUNTED as a documented site (round-3
    review MAJOR)."""
    if type_node is None:
        return set()
    names: set[str] = set()
    for n in ast.walk(type_node):
        if isinstance(n, ast.Name):
            names.add(n.id)
            # A handler class may be an ALIAS: `from builtins import Base
            # Exception as BE` + `except BE:` names BaseException, and name
            # collection that ignores the file's import bindings saw only
            # "BE" -- the same alias blind spot that let `class K(DOE)` hide
            # from the one-home guard (round-3 gate MINOR).
            if imports:
                bound = imports.get(n.id)
                if bound:
                    names.add(bound)
                    names.add(bound.rpartition(".")[2])
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
            names.add(ast.unparse(n))
    return names


def _is_catch_all(type_node: ast.expr | None,
                   imports: dict[str, str] | None = None) -> bool:
    """True for every form that means "catch everything": bare (None is
    handled by the caller), ``Exception``, ``BaseException``, or any tuple
    containing either. ``BaseException`` is not flagged so much as FORBIDDEN
    (see the ban in blind_catch_problems): it also catches
    ``KeyboardInterrupt``/``SystemExit``, so a handler of that kind eats
    Ctrl-C -- no marker licenses it, whatever the spelling."""
    if type_node is None:
        return True
    return bool(_handler_type_names(type_node, imports) & EXC_ROOTS)


def _marker_reason(text: str) -> str | None:
    """The reason text after ``blind:`` in one comment segment, or None if
    the segment carries no marker with a NON-EMPTY reason."""
    i = text.find("blind:")
    if i < 0:
        return None
    return text[i + len("blind:"):].strip()


def _comment_tokens(src: str) -> list[tuple[int, int, str, bool]]:
    """(line, col, text, inside_fstring) of every REAL COMMENT token, from
    tokenize.

    Raw string scanning was the bug: `except Exception: _ = "# blind: x"`
    has no comment at all (the `#` is inside a string literal), a triple-quoted
    string whose LAST physical line begins with `#` is not a comment, and
    neither is a comment indented into the try body above the handler. The
    4th field flags PEP 701 (3.12) COMMENT tokens INSIDE an f-string
    expression: `except Exception: _ = f'{1  # blind: x\n}'` yields a
    comment on the handler's own line that is string CONTENT, not
    documentation (round-3 review MAJOR); FSTRING_START/END tokens from the
    same stream track the depth.
    """
    import io
    import tokenize

    fstring_start = getattr(tokenize, "FSTRING_START", None)
    fstring_end = getattr(tokenize, "FSTRING_END", None)
    out: list[tuple[int, int, str, bool]] = []
    depth = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if fstring_start is not None and tok.type == fstring_start:
                depth += 1
            elif fstring_end is not None and tok.type == fstring_end:
                depth = max(0, depth - 1)
            elif tok.type == tokenize.COMMENT:
                out.append((tok.start[0], tok.start[1], tok.string, depth > 0))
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
    for lineno, tcol, text, in_fstring in _comment_tokens(src):
        if in_fstring:
            # String content, even on the handler's own line (PEP 701).
            continue
        if lineno == handler.lineno:
            out.append(text)
        elif lineno < handler.lineno:
            # Attached only if the marker line is a PURE comment line at the
            # handler's indentation AND every physical line strictly between
            # it and the handler is such a comment too. "Pure" is the round-3
            # fix: a trailing comment on a closing-delimiter line directly
            # above the handler (`  ) # blind: trailing` under a col-4
            # handler) had the right token line AND column but documents the
            # code it trails, not the handler. `lines` is 0-indexed, so the
            # lines between token line `lineno` and the handler are indices
            # lineno .. handler.lineno-2 -- an off-by-one here made a
            # multi-line comment block above a handler look detached (measured:
            # all 8 legitimate markers failed at once).
            ok = (tcol == col
                  and not lines[lineno - 1][:tcol].strip())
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
    imports = _import_bindings(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if not _is_catch_all(node.type, imports):
            continue
        if node.type is None:
            problems.append(f"{rel}:{node.lineno}: bare `except:`")
            continue
        if "BaseException" in _handler_type_names(node.type, imports):
            # No marker makes this acceptable: BaseException also catches
            # KeyboardInterrupt and SystemExit, so a handler of this kind eats
            # Ctrl-C. A marker documents a decision; it cannot license this one.
            # The shared _handler_type_names keeps this ban and the catch-all
            # test in step: a name-only collection let the dotted spelling
            # (`builtins.BaseException`) slip past the ban into the marker
            # check (round-3 review MAJOR).
            problems.append(f"{rel}:{node.lineno}: `except BaseException` is "
                            "never acceptable (it eats KeyboardInterrupt/"
                            "SystemExit); catch a named class or Exception")
            continue
        missing = _blind_marker_missing(src, lines, node)
        if missing is not None:
            problems.append(f"{rel}:{node.lineno}: catch-all without a valid "
                            f"`blind:` marker ({missing})")
    return problems


def documented_blind_sites(
        sources: list[Path] | None = None) -> list[tuple[str, str]]:
    """The (file, marker-first-line) inventory of deliberately-blind catches
    that carry a valid marker -- pinned to exactly the eight known sites so
    any change to the blind-catch surface must UPDATE this inventory to pass
    (the list is the one home for 'which catches are deliberately broad').
    Keyed by the marker TEXT, not the line number: lines drift with every
    edit above a handler, the reason does not. Uses the same comment-token
    helpers as the guard, so the inventory and the acceptance rule cannot
    disagree (the old string-based copy here is what let a marked
    `except BaseException` be counted as a legitimate site). The `sources`
    parameter exists ONLY for this inventory's own self-tests: the ban and
    the marker rule must be exercisable on synthetic files, or a mutation of
    either stays green (round-3 review MAJOR)."""
    sites: list[tuple[str, str]] = []
    for path in (sources if sources is not None else production_sources()):
        try:
            rel = str(path.relative_to(REPO_ROOT))
        except ValueError:          # synthetic self-test source outside the repo
            rel = str(path)
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        tree = parse(path)
        imports = _import_bindings(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None or not _is_catch_all(node.type, imports):
                continue
            if "BaseException" in _handler_type_names(node.type, imports):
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
    form that a marker can license (bare / Exception / tuple containing
    either) carries an attached, non-empty ``blind:`` why-marker, and
    ``BaseException`` -- in any spelling, tuple member included -- is
    banned outright. Narrowing a documented catch back to a bare form
    without the marker fails here: that is the permanent form of the #101
    invariant."""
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
    # 10. the DOTTED spelling slips past a name-only ban (round-3 review):
    #     `builtins.BaseException` with a marker is still forbidden ...
    "try:\n    pass\nexcept builtins.BaseException:  # blind: reason\n    pass\n",
    # 11. ... including as a tuple member
    "try:\n    pass\nexcept (builtins.BaseException,):  # blind: reason\n    pass\n",
    # 12. a trailing comment on a CLOSING DELIMITER line directly above the
    #     handler: the token line is handler.lineno-1 and the column matches,
    #     but the '#' trails code, so it documents that line, not the handler
    #     (round-3 review MAJOR; the comment column equals the handler's).
    "def f():\n"
    "    try:\n"
    "        pass\n"
    "        x = (1\n"
    "  ) # blind: trailing\n"
    "    except Exception:\n"
    "        pass\n",
    # 13. PEP 701 (3.12) COMMENT token INSIDE an f-string expression on the
    #     handler's own line (round-3 review MAJOR): string content, not a
    #     marker.
    "try:\n    pass\nexcept Exception: _ = f'{1  # blind: inside f-string\n}'\n",
    # 14. the BaseException ban reached through an ALIAS -- name collection
    #     that ignores import bindings saw only "BE".
    "from builtins import BaseException as BE\ntry:\n    pass\n# blind: a why\nexcept BE:\n    pass\n",
    # 15. an ALIASED Exception with no marker must still read as a catch-all.
    "from builtins import Exception as E\ntry:\n    pass\nexcept E:\n    pass\n",
])
def test_the_guard_rejects_each_bypass(src):
    """Each historically-passing bypass of the marker check must FAIL: a
    guard that accepts these cannot distinguish documented from undocumented
    blind catches -- the guard itself would be the defect.

    Shape 13 (a `#` INSIDE an f-string expression) is PEP 701 SYNTAX: it PARSES
    only from 3.12, so on the declared 3.9 floor the interpreter raises SyntaxError
    before the marker check can see a token -- the shape does not EXIST there.
    Skipping that one case WITH the reason stated is honest; rewriting the fixture
    to parse on 3.9 would delete the bypass the case exists to pin."""
    if "f'{" in src and sys.version_info < (3, 12):
        pytest.skip(
            "PEP 701 allows '#' inside an f-string expression only from 3.12; at "
            "the declared floor this fixture is a SyntaxError, so there is no "
            "token for the check to be fooled by"
        )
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


# ─── the guards' self-tests: each capability pinned, so mutating it fails ──

def test_duplicate_class_names_in_another_file_cannot_overwrite_a_home():
    """The walk's entries keyed by NAME alone: a `class StackNotReadyError(
    Exception)` appended to engine/cli.py was silently overwritten by
    errors.py's definition and `test_no_parallel_exception_homes` PASSED on
    the parallel home (round-3 review MAJOR). Every definition must survive
    the walk, and a name claimed by two files must be visible as two homes."""
    homes = _class_homes([
        ("engine/cli.py", ast.parse(
            "class StackNotReadyError(Exception):\n    pass\n")),
        ("xdna_npu/errors.py", ast.parse(
            "class StackNotReadyError(XdnaToolkitError):\n    pass\n")),
    ])
    assert homes["StackNotReadyError"] == {"engine/cli.py", "xdna_npu/errors.py"}, homes


def test_duplicate_class_names_in_one_file_cannot_overwrite_a_home():
    """Same failure mode inside ONE file: the second same-named classdef
    overwrote the first's BASES, so `class Twice(Exception)` followed by a
    plain `class Twice` made the exception definition invisible to the seed.
    Two plain same-named classes must stay NON-homes (the loud direction is
    pinned, not just the quiet one)."""
    homes = _class_homes([("engine/cli.py", ast.parse(
        "class Twice(Exception):\n    pass\n"
        "class Twice:\n    pass\n"))])
    assert "Twice" in homes, homes
    plain = _class_homes([("engine/cli.py", ast.parse(
        "class Twice:\n    pass\nclass Twice:\n    pass\n"))])
    assert "Twice" not in plain, plain


@pytest.mark.parametrize("src, name, present", [
    # dotted stdlib base: resolved for REAL, not guessed
    ("class K(subprocess.SubprocessError):\n    pass\n", "K", True),
    # dotted NON-exception: the ioctl kernel-struct mirrors are not homes
    ("class S(ctypes.Structure):\n    pass\n", "S", False),
    # from-import base, plain name
    ("from subprocess import SubprocessError\n"
     "class K(SubprocessError):\n    pass\n", "K", True),
    # from-import with an as-alias of a taxonomy class
    ("from xdna_npu.errors import DeviceOperationError as DOE\n"
     "class K(DOE):\n    pass\n", "K", True),
    # from builtins with an as-alias
    ("from builtins import RuntimeError as RE\n"
     "class K(RE):\n    pass\n", "K", True),
    # call base -- the other un-namable form (sentinel, not a silent drop)
    ("def b():\n    return Exception\n"
     "class K(b()):\n    pass\n", "K", True),
    # subscript base and Attribute rooted in a non-Name: the sentinel has to
    # cover every base expression the walk cannot name, not just Starred
    ("B = [Exception]\nclass K(B[0]):\n    pass\n", "K", True),
    ("def f():\n    return Exception\n"
     "class K(f().Exc):\n    pass\n", "K", True),
    # a bare base this walk cannot resolve AT ALL seeds conservatively: the
    # round-2 code returned False here and unknown bases hid silently
    ("class K(NeverHeardOfIt):\n    pass\n", "K", True),
    # a base imported from a NON-exception module resolves to NOT-a-home:
    # this is the direction the import bindings are load-bearing in once
    # unknown bare names seed conservatively (stub the bindings and this
    # false-positive tripwire fires)
    ("from enum import Enum\nclass S(Enum):\n    pass\n", "S", False),
    # starred (dynamic) base -- _base_names used to drop it silently
    ("_bases = (RuntimeError,)\nclass K(*_bases):\n    pass\n", "K", True),
    # local non-exception base: transitive walk, NOT conservative seeding
    ("class Innocent:\n    pass\nclass Sub(Innocent):\n    pass\n", "Sub", False),
])
def test_exception_home_detection_pins_each_base_form(src, name, present):
    """Every seed-resolution capability of the one-home guard, against
    synthetic sources through the same helper the production scan uses.
    Round-3 review: the round-2 fixes had NO self-test -- stubbing the
    dotted resolution to `return False` or deleting the import-binding
    lookup kept all 22 tests green. Each `present` case is the mutation
    tripwire: delete the capability it pins and this test fails."""
    homes = exception_classdefs_in(ast.parse(src))
    assert (name in homes) is present, (name, present, homes)


def test_documented_blind_sites_rejects_marked_base_exception(tmp_path):
    """documented_blind_sites shares the guard's ban and marker rule -- the
    inventory must not count a marked `except builtins.BaseException` (the
    dotted spelling bypassed the inventory's own name-only ban, round-3
    review MAJOR), while a marked catch-all of the licensed forms is a site.
    Runs on synthetic sources through the `sources` parameter."""
    banned = tmp_path / "banned.py"
    banned.write_text(
        "try:\n"
        "    pass\n"
        "except builtins.BaseException:  # blind: would eat Ctrl-C\n"
        "    pass\n", encoding="utf-8")
    assert documented_blind_sites([banned]) == [], documented_blind_sites([banned])

    licensed = tmp_path / "licensed.py"
    licensed.write_text(
        "try:\n"
        "    pass\n"
        "except (Exception,):  # blind: third-party code fails in any way\n"
        "    pass\n", encoding="utf-8")
    assert len(documented_blind_sites([licensed])) == 1, documented_blind_sites([licensed])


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


@pytest.mark.parametrize("src, expected", [
    # `from None` EXPLICITLY drops the cause -- flagged like a missing `from`.
    # Deleting this branch kept every test green until round 3 (no self-test).
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    raise NpuIoctlError('x') from None\n", [(4, "NpuIoctlError")]),
    # missing `from`
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    raise NpuIoctlError('x')\n", [(4, "NpuIoctlError")]),
    # chained -- clean
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    raise NpuIoctlError('x') from exc\n", []),
])
def test_the_cause_chain_scan_pins_each_cause_form(src, expected):
    """Each cause form the scan must distinguish, parametrised so that
    deleting a branch of `unchained_taxonomy_wraps` (the `from None` arm was
    deletable with zero red tests, round-3 review) fails HERE, not only at
    the next review."""
    assert unchained_taxonomy_wraps(ast.parse(src)) == expected
