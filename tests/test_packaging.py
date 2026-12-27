"""Falsifiable guards for the four packaging findings of #97 (+ #115 review fixes).

All four were measured on 462ffea before the fix (issue #97):

  1. ``engine/backends.py`` imports ``huggingface_hub`` (snapshot_download, the
     bert384 weights fallback in ``_Bert384Adapter._resolve_weights`` -- NOT the
     Qwen path, which is the frozen ``serve/qwen_forward.find_weights``) but no
     dependency set declared it -- it resolved only transitively via
     ``transformers``. A transformers release that drops it would break weight
     download with no pin to blame. (#115 review: the dependency is declared
     UNVERSIONED -- the called API is stable since 0.x, so the earlier
     ``>=2.6`` floor was invented, and hub 2.x's own metadata needs
     Python>=3.10, which made the whole set unresolvable below 3.10. uv.lock
     records the per-interpreter fork resolution.)
  2. ``requires-python = ">=3.8"`` was a claim nothing verified -- and, as
     #115 review measured, FALSE: ``engine/cli.py``'s ``--compile`` flags use
     ``argparse.BooleanOptionalAction`` (3.9+) unconditionally, so
     ``xdna-embed --help`` raised AttributeError on 3.8 while the guard below
     stayed green (BooleanOptionalAction was not on its named-API list, and
     that check could not see nested annotations). The floor is now the honest
     >=3.9 and the guard re-aims on floor change, flags only what the DECLARED
     floor does not allow, and descends into nested annotation expressions.
  3. Both packages annotate their public surface but shipped no ``py.typed``,
     so consumers' type checkers were told to ignore those annotations.
  4. ``pyproject.toml`` ships ``serve`` as a top-level package AND
     ``engine/_frozen_seam.py`` inserts the serve/ *directory* at
     ``sys.path[0]`` (ADR-0002), so a bare ``import <name>`` whose name matches
     a serve/ module silently resolves to the frozen benchmark file. Live
     near-miss: ``serve/embed.py`` vs ``xdna_npu/embed.py``. ADR-0001 freezes
     serve/, so the hazard is guarded, not removed. (#115 review: the seam's
     allowlist is now IMPORTED from ``engine._frozen_seam.SEAM_IMPORTS`` --
     one home -- not restated here.)

Scope and honesty of the floor guard (finding 2): the claim is read from
``pyproject.toml`` so changing the floor re-aims the guard, then verified by
AST -- ``ast.parse(feature_version=<floor>)`` plus named checks for constructs
the 3.8 grammar/stdlib lack, EACH COMPARED AGAINST THE DECLARED FLOOR so a
raised floor legitimately un-flags what it allows: ``match`` (3.10), PEP 604
unions and builtin generics in runtime-evaluated annotation positions
(3.10/3.9 without ``__future__``, at any NESTING depth), ``tomllib``/
``zoneinfo``/``graphlib``, ``str.removeprefix``/``removesuffix``,
``asyncio.to_thread``, ``functools.cache``, ``argparse.BooleanOptionalAction``
(3.9+), dict ``|`` merge (3.9).
NOT checked, and why: runtime execution on the floor (no 3.8/3.9 interpreter
here, and the serve extra's wheels do not all publish 3.9 builds); 3.9+-only
*keyword arguments* to stdlib calls; ``typing.get_type_hints()``-style
evaluation of ``__future__``-stringified annotations (would need 3.10 --
nothing in the shipped packages calls it); tests/ and scripts/, which are dev
tooling outside the wheel (scripts/ needs tomllib itself, so it is NOT
3.8-safe by design and outside the floor claim stated in pyproject.toml);
serve/, which SHIPS but is frozen measurement provenance (ADR-0001) -- its
syntax floor can be neither claimed nor fixed here, so the scan covers every shipped module of
modules of engine/ + xdna_npu/ and says so.

The metadata tests read pyproject/uv.lock with ``tomllib`` (stdlib 3.11+) and,
on an older interpreter, skip with that stated reason via importorskip -- the
declared floor (3.9) is below 3.11, so there the guards skip rather than
error; the AST shadowing guard needs no metadata and runs anywhere. This
module itself targets the suite interpreter (3.12, the declared test
environment).
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet

from engine._frozen_seam import SEAM_IMPORTS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tomllib():
    """tomllib, or a skip that says why (metadata guards need a 3.11+ stdlib)."""
    return pytest.importorskip(
        "tomllib",
        reason="pyproject/uv.lock are TOML; tomllib is stdlib 3.11+ and the "
        "declared floor (3.9) is below that, so on a 3.9/3.10 interpreter "
        "these metadata guards skip with this stated reason",
    )


def _pyproject() -> dict:
    return _tomllib().loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

# The declared floor, read WITHOUT tomllib. tomllib is stdlib 3.11+, and the
# floor-band interpreters ARE 3.9/3.10, so a floor guard that reaches for
# _pyproject() SKIPS on exactly the interpreters whose claim it exists to
# verify (#115's rule: a guard that skips in the case it certifies certifies
# nothing). The regex read is PINNED against the tomllib read whenever tomllib
# exists, so the two readers cannot drift apart.
_FLOOR_RE = re.compile(r'^\s*requires-python\s*=\s*"([^"]+)"\s*$', re.MULTILINE)


def _declared_floor_str() -> str:
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = _FLOOR_RE.search(raw)
    assert m, (
        "no `requires-python = \"...\"` line in pyproject.toml: the floor claim "
        "has no home for these guards to read"
    )
    try:
        import tomllib
    except ImportError:
        # 3.9/3.10: the regex read is all that is available there, and it is
        # the read the floor guards depend on.
        return m.group(1)
    pinned = tomllib.loads(raw)["project"]["requires-python"]
    assert pinned == m.group(1), (
        f"pyproject's requires-python read TWO ways disagree: regex "
        f"{m.group(1)!r} vs tomllib {pinned!r} -- fix the regex before either "
        "reader is trusted"
    )
    return pinned


def _floor_tuple(floor_str: str) -> tuple[int, ...]:
    if not floor_str.startswith(">="):
        pytest.fail(
            f"requires-python {floor_str!r} is not the '>=X.Y' form these guards "
            "understand -- extend the guard or narrow the claim."
        )
    try:
        return tuple(int(x) for x in floor_str[2:].split("."))
    except ValueError:
        pytest.fail(f"requires-python {floor_str!r} is not a parseable version")


def _name_and_specifier(requirement: str) -> tuple[str, str]:
    """Requirement string -> (PEP 503 distribution name, specifier substring)."""
    m = re.match(r"[A-Za-z0-9._-]+", requirement)
    assert m is not None, f"unparseable requirement {requirement!r}"
    return m.group(0).lower().replace("_", "-"), requirement[m.end():].strip()


def _project_name(pyproject: dict) -> str:
    """PEP 503 name of this project, from its own pyproject."""
    return pyproject["project"]["name"].replace("_", "-").lower()


def _normalize(requirement: str) -> str:
    """Requirement string -> PEP 503 distribution name (specifiers, extras stripped)."""
    return _name_and_specifier(requirement)[0]


def _top_level_imports(tree: ast.Module) -> set[str]:
    """Absolute (level-0) top-level import names: ``import a.b`` -> ``a``."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".", 1)[0])
    return found


def _third_party_imports(pkg: str) -> set[str]:
    """Imports under pkg/ that are neither stdlib nor resolved inside this repo.

    Repo-resolved names: the two packages, ``serve`` (shipped), and every
    serve/ module name (reachable only through the documented seam -- the
    shadowing guard below polices *that*; this guard asks only whether a PyPI
    distribution is missing).
    """
    local = {"engine", "xdna_npu", "serve"}
    local.update(p.stem for p in (REPO_ROOT / "serve").glob("*.py"))
    for allowed in SEAM_IMPORTS.values():
        local.update(allowed)
    found = set()
    for f in sorted((REPO_ROOT / pkg).rglob("*.py")):
        found |= _top_level_imports(ast.parse(f.read_text(encoding="utf-8")))
    return {n for n in found if n not in sys.stdlib_module_names} - local


# ─── finding 1: every direct import is declared by the extra that owns it ──


def test_engine_third_party_imports_are_declared_in_the_serve_extra():
    """engine/ imports torch et al., so the serve extra owns its dependencies.

    The regression this pins: ``huggingface_hub`` was imported by
    engine/backends.py but declared nowhere -- present only because
    transformers happens to depend on it. Revert that one line in
    pyproject.toml and this fails with the import named.
    """
    declared = {
        _normalize(dep)
        for dep in _pyproject()["project"]["optional-dependencies"]["serve"]
    }
    missing = [n for n in _third_party_imports("engine") if _normalize(n) not in declared]
    assert not missing, (
        f"engine/ imports {missing} but the 'serve' extra does not declare "
        f"them (declared: {sorted(declared)}). A direct import must be named "
        "by the dependency set that owns it (#97: huggingface_hub rode in "
        "transitively via transformers)."
    )


def test_xdna_npu_imports_only_what_base_dependencies_declare():
    """xdna_npu must stay importable with no extras installed.

    pyproject declares ``dependencies = []`` with the comment "stdlib only
    (xdna-npu diagnostics)"; this is that comment made checkable. A new
    import here must either stay stdlib or add a base dependency -- adding
    the import alone fails this test.
    """
    base = _pyproject()["project"]["dependencies"]
    declared = {_normalize(dep) for dep in base}
    undeclared = {n for n in _third_party_imports("xdna_npu") if _normalize(n) not in declared}
    assert not undeclared, (
        f"xdna_npu/ imports {sorted(undeclared)} but base dependencies "
        f"(declared: {base or 'none -- stdlib-only'}) do not name them; the "
        "diagnostics package must keep working with no extras installed."
    )


# ─── finding 3: annotated packages ship as typed ───────────────────────────


def test_py_typed_markers_exist_for_both_annotated_packages():
    """PEP 561 marker on disk: without it type checkers ignore our annotations."""
    for pkg in ("engine", "xdna_npu"):
        marker = REPO_ROOT / pkg / "py.typed"
        assert marker.is_file(), (
            f"{marker} is missing: the {pkg}/ tree annotates its public "
            "surface, and without the PEP 561 marker every consumer's type "
            "checker silently ignores those annotations (#97 finding 3)."
        )


def test_setuptools_config_ships_the_py_typed_markers():
    """The package-data table keeps naming py.typed for both packages.

    Measured on the current toolchain the wheel ships the markers even WITHOUT
    this table (probed: include-package-data=false AND no table still yielded
    both markers -- recent setuptools auto-includes PEP 561 files), so the
    table is a FLOOR PIN, not load-bearing: it is the explicit declaration
    that setuptools versions within the declared >=61 build floor (which do
    not auto-include) rely on, and it keeps the inclusion immune to a default
    change. This test therefore pins the declaration's presence, not a claim
    that current builds need it. Probe split: deleting a marker file fails the
    on-disk and artifact tests; deleting this table fails this test only.
    """
    tool = _pyproject()["tool"]["setuptools"]
    assert {"engine", "xdna_npu"} <= set(tool["packages"]), tool["packages"]
    for pkg in ("engine", "xdna_npu"):
        assert "py.typed" in tool.get("package-data", {}).get(pkg, []), (
            f"[tool.setuptools.package-data] must name \"py.typed\" for "
            f"{pkg!r}: this table is the explicit setuptools>=61 floor pin "
            f"(the artifact test proves the marker ships) -- do not claim a "
            f"behaviour this declaration does not own (#97 finding 8)."
        )


def _build_wheel(outdir: Path, tree: Path) -> Path:
    """PEP 517-build the given tree into outdir; return the single wheel path.

    Two builders, no skip path: pip first (present in every CI invocation that
    installs this project, and it builds in an isolated env per
    build-system.requires, so the interpreter needs neither setuptools nor a
    warm cache -- --no-cache-dir keeps every byte of side effect under
    outdir/tmp), falling back to setuptools.build_meta.build_wheel for
    interpreters that have setuptools but no pip (this repo's local suite venv
    is uv-created, which does not seed pip -- measured). Both run with
    cwd=<tree>, a COPY of the repo, so build/ + *.egg-info residue lands in
    the copy and dies with tmp_path, never in the checkout (#111).
    """
    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "--version"],
        capture_output=True, text=True, timeout=60,
    )
    if pip_check.returncode == 0:
        cmd = [
            sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-cache-dir",
            "-w", str(outdir), str(tree),
        ]
        builder = "pip wheel (PEP 517 isolated build)"
    else:
        code = (
            "import sys, setuptools.build_meta as b\n"
            f"sys.stdout.write(b.build_wheel({str(outdir)!r}))\n"
        )
        cmd = [sys.executable, "-c", code]
        builder = "setuptools.build_meta.build_wheel (no pip in this interpreter)"
    proc = subprocess.run(cmd, cwd=str(tree), capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, f"{builder} failed:\n{proc.stdout}\n{proc.stderr}"
    wheels = list(outdir.glob("*.whl"))
    assert len(wheels) == 1, f"{builder} produced {len(wheels)} wheels: {wheels}"
    return wheels[0]


def test_built_wheel_ships_the_py_typed_markers(tmp_path):
    """The config claim is proven against the artifact: build a wheel, look inside.

    Builds THIS tree into tmp_path via _build_wheel (pip first, direct
    setuptools fallback -- see there; there is NO skip path, unlike the uv
    build this replaces: uv is absent on CI and job 151236319058 measured the
    old guard skipping as '1 skipped' -- a packaging guard that only runs
    where a specific binary happens to exist guards nothing). The tree is
    first copied to tmp_path, so the PEP 517 in-tree build leaves its build/
    and *.egg-info residue in the copy (#111), not in the checkout. CI runs
    the pip branch on every push; locally the setuptools branch serves the
    pip-less suite venv.
    """
    tree = tmp_path / "tree"
    shutil.copytree(
        REPO_ROOT, tree,
        ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "build", "*.egg-info", ".ruff_cache",
            ".pytest_cache", ".coverage",
        ),
    )
    outdir = tmp_path / "dist"
    outdir.mkdir()
    wheel = _build_wheel(outdir, tree)
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
    for pkg in ("engine", "xdna_npu"):
        assert f"{pkg}/py.typed" in names, (
            f"built wheel {wheel.name} does not ship {pkg}/py.typed "
            f"(#97 finding 3); wheel contains {len(names)} files"
        )


# ─── finding 2: the declared floor is a checkable claim ────────────────────

# Named constructs with the floor version that first provides them. Each check
# below fires only when the DECLARED floor is older than its version: raising
# the floor in pyproject.toml legitimately un-flags constructs the new floor
# allows (a floor-blind check would flag correct-at-floor code -- the mirror
# image of the defect that let the false >=3.8 stand). BooleanOptionalAction
# is here because it is exactly what falsified >=3.8 (engine/cli.py's three
# --compile flags) while this guard stayed green.
_NAMED_APIS: dict[tuple[str, str], tuple[int, int]] = {
    ("asyncio", "to_thread"): (3, 9),
    ("functools", "cache"): (3, 9),
    ("argparse", "BooleanOptionalAction"): (3, 9),
}
_STR_METHODS: dict[str, tuple[int, int]] = {
    "removeprefix": (3, 9),
    "removesuffix": (3, 9),
}
_STDLIB_IMPORTS: dict[str, tuple[int, int]] = {
    "tomllib": (3, 11),
    "zoneinfo": (3, 9),
    "graphlib": (3, 9),
}
_MATCH_MIN = (3, 10)
_PEP604_MIN = (3, 10)
_BUILTIN_GENERIC_MIN = (3, 9)
_DICT_MERGE_MIN = (3, 9)


def _v(version: tuple[int, ...]) -> str:
    return ".".join(str(p) for p in version)


def _runtime_annotation_offences(tree: ast.Module, floor: tuple[int, ...]) -> list[str]:
    """Runtime-evaluated annotations newer than the declared floor.

    With ``from __future__ import annotations`` every annotation is a string
    and none of this executes; without it, annotation expressions ARE
    evaluated at definition time: builtin generics (``list[str]``) need 3.9,
    PEP 604 unions (``int | None``) need 3.10. The walk DESCENDS into the
    annotation expression, so ``Optional[list[str]]`` is caught by its nested
    ``list[str]`` -- an outermost-only check is blind to exactly that (#115
    review: that is how the guard stayed green under a false floor claim).
    """
    has_future = any(
        isinstance(n, ast.ImportFrom) and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    if has_future:
        return []

    def is_pep604(node: ast.expr) -> bool:
        return isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)

    def is_builtin_generic(node: ast.expr) -> bool:
        return (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("list", "dict", "tuple", "set", "frozenset", "type")
        )

    found = []
    for node in ast.walk(tree):
        annotations = []
        if isinstance(node, ast.arg):
            annotations.append(node.annotation)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotations.append(node.returns)
        if isinstance(node, ast.AnnAssign):
            annotations.append(node.annotation)
        for ann in annotations:
            if ann is None:
                continue
            for sub in ast.walk(ann):
                if is_pep604(sub) and floor < _PEP604_MIN:
                    found.append(
                        f"line {node.lineno}: runtime annotation union needs >=3.10"
                    )
                elif is_builtin_generic(sub) and floor < _BUILTIN_GENERIC_MIN:
                    found.append(
                        f"line {node.lineno}: runtime builtin generic needs >=3.9"
                    )
    return found


def _dict_merge_offences(tree: ast.Module, floor: tuple[int, ...]) -> list[str]:
    """``dict | dict`` merge (3.9), flagged only on syntactically dict operands."""
    if floor >= _DICT_MERGE_MIN:
        return []

    def dictish(n: ast.expr) -> bool:
        return isinstance(n, ast.Dict) or (
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "dict"
        )

    return [
        f"line {node.lineno}: dict merge '|' needs >=3.9"
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)
        and (dictish(node.left) or dictish(node.right))
    ]


def _file_floor_violations(f: Path, floor: tuple[int, ...]) -> list[str]:
    """Every floor-band construct in ONE file, as `file:line needs >=X.Y`.

    ONE implementation on purpose: the shipped-package guard (#97 finding 2)
    and the dev-tree guard (#138) both call THIS -- a second copy of the walk
    is what drifts, and #138 exists precisely because the shipped guard's SCOPE
    did not cover tests/ + scripts/.
    """
    violations: list[str] = []
    rel = f.relative_to(REPO_ROOT).as_posix()
    src = f.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, feature_version=floor)
    except SyntaxError as err:
        return [f"{rel}:{err.lineno} SyntaxError at floor {_v(floor)}: {err.msg}"]

    # A stdlib import whose failure is HANDLED (`try: import tomllib` +
    # `except ImportError`) is a DELIBERATE version guard, not an unguarded
    # dependency: #115 established that skipping at the floor WITH a stated
    # reason is the correct shape, and this file's own metadata guards use
    # exactly that pattern. Exempted BY lineno; an import NOT inside such a
    # handler stays a violation.
    guarded_imports = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        for handler in node.handlers:
            caught = handler.type is None or any(
                isinstance(n, ast.Name)
                and n.id in ("ImportError", "ModuleNotFoundError")
                for n in ast.walk(handler))
            if caught:
                guarded_imports.update(
                    st.lineno for st in ast.walk(node)
                    if isinstance(st, (ast.Import, ast.ImportFrom)))
                break

    # `match` is 3.10 SYNTAX, so ast.parse(feature_version=floor) already
    # rejects it at a 3.9 floor; the check below is belt-and-braces, kept
    # because checks shift rather than vanish. ast.Match EXISTS only on 3.10+
    # and this scan RUNS on 3.9 (the floor), so the class is looked up with
    # getattr -- naming it made the guard die with AttributeError exactly
    # where it must run.
    _match_cls = getattr(ast, "Match", ())
    for node in ast.walk(tree):
        where = f"{rel}:{getattr(node, 'lineno', '?')}"
        if _match_cls and isinstance(node, _match_cls) and floor < _MATCH_MIN:
            violations.append(f"{where} match statement needs >=3.10")
        if (isinstance(node, (ast.Import, ast.ImportFrom))
                and node.lineno not in guarded_imports):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import) else [node.module or ""]
            )
            for mod in mods:
                root = mod.split(".", 1)[0]
                if root in _STDLIB_IMPORTS and floor < _STDLIB_IMPORTS[root]:
                    violations.append(
                        f"{where} import {mod} needs >={_v(_STDLIB_IMPORTS[root])}"
                    )
        if (
            isinstance(node, ast.ImportFrom)
            and node.module in {m for m, _a in _NAMED_APIS}
            and any(
                a.name in {an for am, an in _NAMED_APIS if am == node.module}
                for a in node.names)):
            worst = max(
                _NAMED_APIS[(node.module, a.name)]
                for a in node.names if (node.module, a.name) in _NAMED_APIS)
            if floor < worst:
                violations.append(
                    f"{where} from {node.module} import ... "
                    f"needs >={_v(worst)}")
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and (node.value.id, node.attr) in _NAMED_APIS
            and floor < _NAMED_APIS[(node.value.id, node.attr)]
        ):
            violations.append(
                f"{where} {node.value.id}.{node.attr} "
                f"needs >={_v(_NAMED_APIS[(node.value.id, node.attr)])}"
            )
        if (
            isinstance(node, ast.Attribute)
            and node.attr in _STR_METHODS
            and floor < _STR_METHODS[node.attr]
        ):
            violations.append(f"{where} str.{node.attr} needs >=3.9")
    violations.extend(f"{rel}:{o}" for o in _runtime_annotation_offences(tree, floor))
    violations.extend(f"{rel}:{o}" for o in _dict_merge_offences(tree, floor))
    return violations


def test_declared_python_floor_holds_for_the_shipped_packages():
    """Every scanned module parses at, and uses nothing newer than, the floor.

    Reads the claim from pyproject.toml so a floor change re-aims the guard;
    only the ">=X.Y" form is understood -- anything else fails loudly rather
    than being silently accepted. Scope: every module of engine/ +
    xdna_npu/ -- the packages this repo authors. serve/ SHIPS too (it is in
    the wheel), but ADR-0001 freezes it as measurement provenance: it may not
    be rewritten, so its syntax floor can be neither claimed nor fixed here;
    tests/ and scripts/ are dev tooling outside the wheel. The named checks
    are floor-aware (see _NAMED_APIS): a construct newer than 3.8 is a
    violation only when the declared floor does not allow it. See the module
    docstring for exactly what is and is not verified.
    """
    floor_str = _pyproject()["project"]["requires-python"]
    if not floor_str.startswith(">="):
        pytest.fail(
            f"requires-python {floor_str!r} is not the '>=X.Y' form this "
            "guard understands -- extend the guard or narrow the claim."
        )
    try:
        floor = tuple(int(p) for p in floor_str[2:].split("."))
    except ValueError:
        pytest.fail(f"requires-python {floor_str!r} is not a parseable version")

    files = sorted(p for pkg in ("engine", "xdna_npu")
                   for p in (REPO_ROOT / pkg).rglob("*.py"))
    violations = [v for f in files for v in _file_floor_violations(f, floor)]
    assert not violations, (
        f"{len(violations)} construct(s) in engine/ + xdna_npu/ exceed the "
        f"declared floor {floor_str} (#97 finding 2):\n" + "\n".join(violations)
    )


def test_the_declared_floor_holds_for_the_dev_tree_too():
    """#138: the SAME claim, for the code this project RUNS but does not ship.

    The guard above covers the wheel. The suite and CI's dev tooling sit OUTSIDE
    it, so a floor violation there was invisible: measured with a real 3.9
    interpreter (`uv run --python 3.9 ... pytest --collect-only tests`),
    collection ABORTED with 5 ERRORS -- an `int | None` in a def signature
    WITHOUT `from __future__ import annotations` is EVALUATED at definition
    time, and PEP 604 unions need 3.10. A test file that cannot be IMPORTED
    at the declared floor means `requires-python` was only ever HALF-verified:
    the shipped claim held while the project's own floor band did not collect
    -- the same class as the false `>=3.8` that #97 killed, and #115's lesson
    (a guard green while the claim it checks is false).

    Scanned: tests/*.py and scripts/*.py, ONE level -- the two homes the suite
    and CI import. NOT scanned, deliberately: `serve/` (which the wheel DOES
    ship) and `iron/` -- ADR-0001 freezes both as measurement provenance, so
    they can be neither rewritten to pass nor silently dropped from the claim;
    that gap is ADR-recorded, never hidden. The scan is the shipped guard's
    OWN function (`_file_floor_violations`), so the two guards cannot disagree
    about what a violation IS. The floor is read WITHOUT tomllib so this guard
    RUNS on 3.9/3.10 -- the interpreters whose claim it verifies.
    """
    floor_str = _declared_floor_str()
    floor = _floor_tuple(floor_str)

    files = sorted((REPO_ROOT / "tests").glob("*.py"))
    files += sorted((REPO_ROOT / "scripts").glob("*.py"))
    assert files, "no tests/*.py or scripts/*.py: this guard went vacuous"
    violations = [v for f in files for v in _file_floor_violations(f, floor)]
    assert not violations, (
        f"{len(violations)} construct(s) in tests/ + scripts/ exceed the declared "
        f"floor {floor_str} (#138): these files are IMPORTED by the suite and by "
        "CI, so on the floor interpreter they raise at import/collection time -- "
        "the floor claim then covers only the wheel. Add "
        "`from __future__ import annotations` (annotations become strings) or "
        "lower the construct; do NOT raise the floor unless that is the deliberate "
        "product decision, and never narrow this scan:\n" + "\n".join(violations)
    )


def test_the_dev_tree_floor_guard_bites_on_a_violation():
    """#138 falsifiability, in-process: the scan MUST catch a PEP 604 annotation
    AT the declared floor, and MUST NOT flag the same file where the floor ALLOWS
    it (a floor-blind check would flag code that is correct at the floor -- the
    mirror of the defect that let the false `>=3.8` stand).

    The probe file is written INSIDE the scanned glob and removed afterwards,
    so the violation message carries a real repo-relative name."""
    probe = REPO_ROOT / "tests" / "_floor_probe_tmp.py"
    probe.write_text("def f(x: int | None) -> str:\n    return repr(x)\n",
                     encoding="utf-8")
    try:
        at_floor = _file_floor_violations(probe, _floor_tuple(_declared_floor_str()))
        allowed = _file_floor_violations(probe, (3, 10))
    finally:
        probe.unlink()
    assert at_floor, (
        "the floor scan passed over a PEP 604 annotation AT the declared floor: "
        "a guard that cannot detect the drift it exists to catch"
    )
    assert any("needs >=3.10" in v for v in at_floor), at_floor
    assert "_floor_probe_tmp.py" in at_floor[0], at_floor
    assert not allowed, (
        f"the scan flags PEP 604 at a floor that allows it: {allowed} -- "
        "floor-awareness is what keeps this guard from crying wolf"
    )
# ─── finding 4: frozen serve/ names must never shadow production ───────────


def test_frozen_seam_inserts_this_checkouts_serve_dir_as_a_str():
    """Observable pins for the #96 pathlib rewrite of FROZEN_SERVE_DIR: a str
    (sys.path holds strings and the insert above is a string membership test),
    present in sys.path exactly once, pointing at THIS checkout's serve/
    (qwen_backend.py really sits there). Deliberately NOT pinned here: a byte
    comparison against a second, independently spelled ``__file__`` -- two
    spellings disagree on valid layouts (a checkout reached through a symlink
    vs its real path), so that pin would be a false-red hazard; non-resolution
    under a symlinked layout is pinned deterministically, on any machine, in
    test_frozen_seam_keeps_the_given_file_path_without_resolving_it below."""
    import sys
    from engine import _frozen_seam

    assert isinstance(_frozen_seam.FROZEN_SERVE_DIR, str), \
        type(_frozen_seam.FROZEN_SERVE_DIR)
    assert _frozen_seam.FROZEN_SERVE_DIR in sys.path    # importing it IS the insert
    assert sys.path.count(_frozen_seam.FROZEN_SERVE_DIR) == 1
    assert Path(_frozen_seam.FROZEN_SERVE_DIR, "qwen_backend.py").is_file(), \
        _frozen_seam.FROZEN_SERVE_DIR


def test_frozen_seam_keeps_the_given_file_path_without_resolving_it(tmp_path):
    """Deterministic pin of absolute()-over-resolve() AND over-abspath for
    FROZEN_SERVE_DIR (#96 review rounds 1-2): a synthetic layout is built
    instead of inheriting the machine's, which is symlink-free here and would
    keep every rewrite green. The seam's real source is exec'd in a fresh
    namespace whose ``__file__`` lives under a symlinked checkout path AND
    carries a ``..`` segment -- the shape a RUNTIME ``sys.path.insert(0,
    "<path>/../<path>")`` produces (PYTHONPATH entries are normalised at
    interpreter startup, so it is not reachable that way -- measured).
    FROZEN_SERVE_DIR must keep THAT string verbatim: no symlink resolution
    AND no normpath -- absolute() preserves the ``..`` (<link>/x/../serve),
    the old os.path dirname-of-dirname(abspath) form normpaths it away
    (<link>/serve), and resolve() also resolves the symlink (<real>/serve):
    three distinct strings, each mutation named. (importlib.reload is
    unusable for this: it re-finds the spec from disk, overriding any patched
    attribute -- measured. The exec runs the module body, whose sys.path
    insert of the nonexistent synthesized dir is undone in finally.)"""
    import sys
    from engine import _frozen_seam

    real = tmp_path / "real"
    (real / "engine").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    fake_file = str(link / "x" / ".." / "engine" / "_frozen_seam.py")
    source = Path(_frozen_seam.__file__).read_text(encoding="utf-8")
    namespace: dict = {"__name__": "engine._frozen_seam_probe", "__file__": fake_file}
    try:
        exec(compile(source, fake_file, "exec"), namespace)
        assert namespace["FROZEN_SERVE_DIR"] == str(link / "x" / ".." / "serve"), \
            f"seam resolved/normpathed the synthetic layout: {namespace['FROZEN_SERVE_DIR']}"
    finally:
        # drop the synthesized (nonexistent) dir the module body inserted.
        sys.path[:] = [p for p in sys.path if p != str(link / "x" / ".." / "serve")]
    # the real seam is untouched by the probe
    assert _frozen_seam.FROZEN_SERVE_DIR == str(Path(_frozen_seam.__file__).absolute().parents[1] / "serve")
    assert sys.path.count(_frozen_seam.FROZEN_SERVE_DIR) == 1


def test_no_production_module_bare_imports_a_frozen_serve_name():
    """Bare imports of serve/ module names are confined to the documented seam.

    engine/_frozen_seam.py puts the serve/ directory at sys.path[0] (ADR-0002,
    required because the frozen modules import each other by bare name), so a
    bare ``import embed`` anywhere in production would silently resolve to
    serve/embed.py -- the live near-miss with xdna_npu/embed.py. serve/ cannot
    be fixed (ADR-0001 freeze), so this guard fails the moment someone adds
    such an import. The allowlist comes from engine._frozen_seam.SEAM_IMPORTS
    (imported at module top -- one home; extending the seam means editing the
    constant, and this guard follows without changes). NOT covered: dynamic
    imports (importlib.import_module with a computed name) -- there are none
    in production today; the AST guard cannot see one that is added, only
    static imports.
    """
    frozen_names = {p.stem for p in (REPO_ROOT / "serve").glob("*.py")} - {"__init__"}
    frozen_names.update(p.name for p in (REPO_ROOT / "serve").iterdir() if p.is_dir())
    violations: list[str] = []
    for pkg in ("engine", "xdna_npu"):
        for f in sorted((REPO_ROOT / pkg).rglob("*.py")):
            rel = f.relative_to(REPO_ROOT).as_posix()
            allowed = SEAM_IMPORTS.get(rel, set())
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [a.name.split(".", 1)[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".", 1)[0]]
                for name in names:
                    if name in frozen_names and name not in allowed:
                        violations.append(
                            f"{rel}:{node.lineno} bare import of frozen name "
                            f"{name!r} -- resolves to serve/{name}.py once the "
                            "seam is active; use package-relative imports "
                            "(ADR-0001/0002)"
                        )
    assert not violations, (
        "production bare-imports a serve/ module name outside the documented "
        "seam (#97 finding 4):\n" + "\n".join(violations)
    )


# ─── #115 review: the dependency set must actually RESOLVE at the floor ────


def test_uv_lock_resolves_what_pyproject_declares():
    """The committed uv.lock is a fresh resolution of pyproject's requirements.

    Regression pinned: ``requires-python >=3.8`` together with
    ``huggingface_hub>=2.6`` (whose own metadata needs Python>=3.10) made the
    set UNSATISFIABLE -- ``uv lock --check`` reported "No solution found" --
    while the committed lock predated the conflict and nothing tested it.
    Two tiers, NO skip path (a pytest.skip hiding this invariant is exactly
    the failure mode that let the stale lock and the false floor through
    review):

    - Tier 1, authoritative where uv exists: ``uv lock --check`` re-resolves
      pyproject and fails on any drift (new dep, changed specifier, changed
      floor, yanked version).
    - Tier 2, structural, always runs: the lock's recorded requires-python
      must equal pyproject's, and every declared dependency must appear in
      the lock with a version satisfying its declared specifier. This is a
      real assertion, not a fallback gesture: it fails when a dependency is
      added or its specifier changed without ``uv lock`` regeneration. Its
      known blind spot (a version yanked from the index after locking) is
      stated here, not hidden -- CI has no uv (measured, job 151236319058),
      so tier 2 is what runs on every push.
    """
    pyproject = _pyproject()
    lock_path = REPO_ROOT / "uv.lock"
    assert lock_path.is_file(), (
        "uv.lock is missing: the dependency set has no committed resolution -- "
        "run `uv lock` and commit the result"
    )
    lock = _tomllib().loads(lock_path.read_text(encoding="utf-8"))

    declared_floor = pyproject["project"]["requires-python"].replace(" ", "")
    locked_floor = str(lock.get("requires-python", "")).replace(" ", "")
    assert locked_floor == declared_floor, (
        f"uv.lock requires-python {locked_floor!r} != pyproject's "
        f"{declared_floor!r}: the lock predates the declared floor -- "
        "regenerate with `uv lock`"
    )

    # The lock's OWN record of what the project declares, not a global grep.
    # A global `lock["package"]` scan passed BOTH of the round-1 blockers on
    # CI: re-introducing `huggingface_hub>=2.6` (the lock forks it to 0.36.2
    # for <3.10 and 2.6.0 for >=3.10) satisfied `any(...)`, and adding a
    # dependency that merely happens to appear as someone's transitive dep
    # (`requests`) was "found" in the lock. Both are invisible drift, and a
    # guard that passes on the drift it exists to catch is the defect class
    # this repo fights. So: the NAME SET must agree with pyproject, and EVERY
    # version the lock pinned for a declared dep must satisfy the declared
    # specifier -- not just one of them, because the lock may pin several
    # forks, one per supported Python, and an unsatisfiable fork IS the
    # unsatisfiable-project bug (#115 finding 2).
    declared_names = set()
    requirements = []
    for req in list(pyproject["project"].get("dependencies", [])):
        requirements.append(req)
    for extra in pyproject["project"].get("optional-dependencies", {}).values():
        requirements.extend(extra)
    for req in requirements:
        declared_names.add(_name_and_specifier(req)[0].replace("_", "-").lower())

    root = [pkg for pkg in lock.get("package", [])
            if pkg.get("name") == _project_name(pyproject)]
    assert root, "uv.lock has no entry for this project"
    locked_names = {pkg["name"] for pkg in
                    root[0].get("metadata", {}).get("requires-dist", [])}
    assert locked_names == declared_names, (
        "uv.lock records a different dependency set than pyproject declares: "
        f"lock-only {sorted(locked_names - declared_names)}, "
        f"declared-only {sorted(declared_names - locked_names)} -- "
        "regenerate with `uv lock`"
    )

    locked_versions: dict[str, set[str]] = {}
    for pkg in lock.get("package", []):
        if "version" in pkg:
            locked_versions.setdefault(pkg["name"], set()).add(pkg["version"])

    problems = []
    for req in requirements:
        name, spec = _name_and_specifier(req)
        key = name.replace("_", "-").lower()
        versions = locked_versions.get(key)
        if not versions:
            problems.append(f"{req}: not in uv.lock at all")
            continue
        if spec:
            bad = sorted(v for v in versions if v not in SpecifierSet(spec))
            if bad:
                problems.append(
                    f"{req}: the lock pins {sorted(versions)} but "
                    f"{bad} violates {spec!r} -- a fork of this dependency is "
                    f"unsolvable under the declared specifier (#115 finding 2)")
    assert not problems, (
        "uv.lock does not resolve what pyproject declares -- regenerate with "
        "`uv lock` (#115 finding 2):\n" + "\n".join(problems)
    )
    uv = shutil.which("uv")
    if uv is None:
        return  # tier 2 above is the assertion; CI never reaches past it
    proc = subprocess.run(
        [uv, "lock", "--check"], cwd=REPO_ROOT, capture_output=True, text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        "`uv lock --check` failed: the committed lock does not resolve "
        "pyproject's requirements:\n" + proc.stdout + "\n" + proc.stderr
    )


def test_no_stray_file_sits_at_the_repo_root():
    """#133: a tracked file literally named ``=2.6`` sat at the repo root since
    PR #115 -- created by an unquoted ``pip install ...>=2.6`` shell slip, which
    the shell read as ``> =2.6`` and turned into a redirect. Nothing noticed for
    four PRs: nothing lists the root, and the file is empty, so no test, no lint
    and no packaging check could see it.

    The SET of tracked root-level files is pinned exactly, so a future redirect
    slip (``>=``, ``>>``, a misquoted ``--index-url=``) cannot land unnoticed
    again. Pinned via ``git ls-files`` rather than a filesystem scan: a
    filesystem scan would fire on the residue every preflight makes
    (``build/``, ``dist/``, ``*.egg-info``, and ``.coverage`` -- which a
    coverage run CREATES while it runs), so the guard would cry wolf on correct
    code and get ignored. ``git ls-files`` reports tracked files only.

    Sets, not prose counts: the repo's rule is that a comment enumerating
    coupling goes stale on the next PR, so an allowlist here is checked against
    the tree, and adding a legitimate root file means editing this list as a
    visible, deliberate act.
    """
    git = shutil.which("git")
    if git is None or not (REPO_ROOT / ".git").exists():
        pytest.skip(
            "no git metadata for this checkout (a git-less interpreter, or an "
            "installed/sdist copy): the tracked-file set is unreadable. Not a "
            "silent skip on the suite's own path -- CI checks the repo out with "
            "actions/checkout@v7, so git and .git/ are both present there and "
            "this runs on every push."
        )
    proc = subprocess.run(
        [git, "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"`git ls-files` failed in {REPO_ROOT}: {proc.stderr}"
    )
    root_files = {p for p in proc.stdout.split("\0") if p and "/" not in p}
    # Deliberately an exact allowlist: adding a legitimate root file (e.g.
    # `.ci-conformance`, which the dev-workflow skill designates for switching
    # CI conformance to strict, or a Makefile) means editing this set as a
    # visible act, on the PR that adds it. The guard's job is the residue
    # shape -- a name that is a shell operator -- which no other check can see.
    expected = {".gitignore", "AGENTS.md", "CHANGELOG.md", "CONTEXT.md",
                "CONTRIBUTING.md", "LICENSE", "README.md", "RELEASING.md",
                "SECURITY.md", "install.sh", "pyproject.toml", "uv.lock"}
    assert root_files == expected, (
        f"repo-root tracked files drifted to {sorted(root_files)}: expected "
        f"{sorted(expected)}. Extra entries are usually shell redirect residue "
        f"(an unquoted `pip install pkg>=2.6` writes a file named `=2.6`) -- "
        f"delete them; if a root file is genuinely intended, add it here on "
        f"purpose and say why."
    )


def test_frozen_seam_needs_no_absolute_because_file_is_absolute():
    """#132: ``engine/_frozen_seam.py`` spells ``str(Path(__file__).parents[1]
    / "serve")`` with NO ``.absolute()``. The old comment justified
    ``absolute()`` with a branch where "a ``..`` segment reaches __file__";
    measured, the ``..`` IS reachable (a RUNTIME ``sys.path.insert`` --
    pinned by the neighbouring test) but the ``__file__`` reaching it is
    STILL ABSOLUTE: importlib absolutises ``__file__`` (measured on 3.12 AND
    on the declared 3.9 floor: a RELATIVE ``sys.path`` entry yields an
    absolute ``__file__``), so ``absolute()`` was dead weight and the
    essay's premise was wrong.

    Pin the PREMISE, not the spelling: run a fresh interpreter (module
    unimported) with a RELATIVE sys.path entry and assert the imported
    module's ``__file__`` is absolute. This is floor-sensitive in the right
    direction: on an interpreter that predates the absolutising, this goes
    RED and says restore ``.absolute()``. Measured: 3.8, 3.9 and 3.12 all
    absolutise, so no interpreter inside (or near) the declared range makes
    this fire today -- it pins the PREMISE so the claim stays checkable rather
    than prose, and the day it does fire the fix it names is the answer."""
    code = (
        "import sys; sys.path.insert(0, '.')\n"
        "import engine._frozen_seam as m\n"
        "print(m.__file__)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(REPO_ROOT),
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, (
        f"fresh-interpreter import of engine._frozen_seam failed "
        f"(rc={proc.returncode}):\n{proc.stderr}"
    )
    raw = proc.stdout.strip()
    assert raw and Path(raw).is_absolute(), (
        f"__file__ came back RELATIVE ({raw!r}) from a RELATIVE sys.path entry: "
        f"this interpreter does NOT absolutise __file__, so "
        f"engine/_frozen_seam.py MUST keep .absolute() -- restore it and "
        f"keep the no-symlink-resolution reasoning"
    )
    import engine._frozen_seam as _fs
    # Compared with NORMALISATION, not byte-for-byte: measured on the floor
    # interpreter, 3.9 absolutises a relative sys.path entry by PREPENDING the
    # cwd and PRESERVING the separator segment (`/repo/./engine/_frozen_seam.py`)
    # while 3.12 hands back the normalised form. A byte pin ACROSS interpreters
    # inside the declared band is therefore a false-red hazard -- the same reason
    # the sibling test refuses to compare two independently spelled __file__
    # values. normpath is SPELLING-ONLY (no filesystem access, no symlink
    # resolution), so it cannot mask the claim that matters, which is the
    # assertion above: __file__ IS ABSOLUTE.
    assert os.path.normpath(raw) == os.path.normpath(str(_fs.__file__)), (
        f"fresh interpreter disagrees with this process about WHICH FILE the seam "
        f"is: {raw!r} vs {str(_fs.__file__)!r}"
    )
