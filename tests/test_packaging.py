"""Falsifiable guards for the four packaging findings of #97.

All four were measured on 462ffea before the fix (issue #97):

  1. ``engine/backends.py`` imports ``huggingface_hub`` (snapshot_download, the
     Qwen weights fallback) but no dependency set declared it -- it resolved
     only transitively via ``transformers``. A transformers release that drops
     it would break weight download with no pin to blame.
  2. ``requires-python = ">=3.8"`` was a claim nothing verified: CI runs 3.12
     only, the container image 3.14, and the #69 BooleanOptionalAction break
     on 3.14 was exactly this class of unverified claim.
  3. Both packages annotate their public surface but shipped no ``py.typed``,
     so consumers' type checkers were told to ignore those annotations.
  4. ``pyproject.toml`` ships ``serve`` as a top-level package AND
     ``engine/_frozen_seam.py`` inserts the serve/ *directory* at
     ``sys.path[0]`` (ADR-0002), so a bare ``import <name>`` whose name matches
     a serve/ module silently resolves to the frozen benchmark file. Live
     near-miss: ``serve/embed.py`` vs ``xdna_npu/embed.py``. ADR-0001 freezes
     serve/, so the hazard is guarded, not removed.

Scope and honesty of the floor guard (finding 2): the claim is read from
``pyproject.toml`` so changing the floor re-aims the guard, then verified by
AST -- ``ast.parse(feature_version=<floor>)`` plus named checks for what the
3.8 grammar/stdlib lack: ``match`` (3.10), PEP 604 unions and builtin generics
in runtime-evaluated annotation positions (3.10/3.9 without ``__future__``),
``tomllib``/``zoneinfo``/``graphlib``, ``str.removeprefix``/``removesuffix``,
``asyncio.to_thread``, ``functools.cache``, dict ``|`` merge (3.11/3.9).
NOT checked, and why: runtime execution on the floor (no 3.8 interpreter here,
and the serve extra's wheels do not publish 3.8 builds); 3.9+-only *keyword
arguments* to stdlib calls; ``typing.get_type_hints()``-style evaluation of
``__future__``-stringified annotations (would need 3.10 -- nothing in the
shipped packages calls it); tests/ and scripts/, which are dev tooling outside
the wheel (scripts/ needs tomllib itself, so it is NOT 3.8-safe by design and
outside the floor claim stated in pyproject.toml).

The metadata tests read pyproject with ``tomllib`` (stdlib 3.11+) and, on an
older interpreter, are skipped with that stated reason -- the declared floor
(3.8) is below 3.11, so there the guards skip rather than silently pass; the
AST shadowing guard needs no metadata and runs anywhere. This module itself
targets the suite interpreter (3.12, the declared test environment).
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# The ONE documented coupling to the frozen tree (ADR-0002, documented in
# engine/_frozen_seam.py, whose docstring names exactly these five modules --
# four imported by production, fast_kernel only by the frozen files): the seam
# exists so these bare names resolve to serve/. Every other bare import of a
# serve/ module name in production is a shadowing bug waiting for a run.
SEAM_IMPORTS: dict[str, set[str]] = {
    "engine/backends.py": {"bf16_backend", "forward_bf16", "qwen_backend", "qwen_forward"},
}


def _pyproject() -> dict:
    import tomllib

    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _normalize(requirement: str) -> str:
    """Requirement string -> PEP 503 distribution name (specifiers, extras stripped)."""
    m = re.match(r"[A-Za-z0-9._-]+", requirement)
    assert m is not None, f"unparseable requirement {requirement!r}"
    return m.group(0).lower().replace("_", "-")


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
    """The package-data table must name py.typed for both packages.

    Measured on the current toolchain the wheel ships the markers even WITHOUT
    this table (probed: include-package-data=false AND no table still yielded
    both markers -- recent setuptools auto-includes PEP 561 files). The table
    is therefore not what makes inclusion happen today, but it pins the
    explicit declaration that setuptools versions within the declared >=61
    build floor (which do not auto-include) rely on, and keeps the inclusion
    immune to a default change. Probe split: deleting a marker file fails the
    on-disk and wheel tests; deleting this table fails this test only.
    """
    tool = _pyproject()["tool"]["setuptools"]
    assert {"engine", "xdna_npu"} <= set(tool["packages"]), tool["packages"]
    for pkg in ("engine", "xdna_npu"):
        assert "py.typed" in tool.get("package-data", {}).get(pkg, []), (
            f"[tool.setuptools.package-data] must include \"py.typed\" for "
            f"{pkg!r}: without it the wheel ships untyped (#97 finding 3)."
        )


def test_built_wheel_ships_the_py_typed_markers():
    """The config claim is proven against the artifact: build a wheel, look inside.

    Uses uv (the tool this repo builds with); the build is deliberately
    pointed at the home cache, not /tmp -- that is a quota-tight tmpfs on dev
    machines here, and the isolated build env plus the wheel belong on real
    disk. uv/setuptools leave build/ and *.egg-info residue at the repo root,
    which importable-metadata incidents (#111) taught us to clean immediately.
    If uv is unavailable the wheel cannot be inspected and the skip says so;
    the static half of the claim is test_setuptools_config_ships_the_py_typed_markers.
    """
    if shutil.which("uv") is None:
        pytest.skip(
            "uv not on PATH: wheel contents uninspectable here; the "
            "[tool.setuptools.package-data] config is still asserted statically"
        )
    build_root = Path.home() / ".cache" / "xdna-npu-toolkit-test-builds"
    build_root.mkdir(parents=True, exist_ok=True)
    outdir = Path(tempfile.mkdtemp(dir=build_root))
    try:
        env = dict(os.environ, TMPDIR=str(outdir))
        proc = subprocess.run(
            ["uv", "build", "--wheel", "-o", str(outdir), "."],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300,
        )
        assert proc.returncode == 0, f"uv build failed:\n{proc.stdout}\n{proc.stderr}"
        wheels = list(outdir.glob("*.whl"))
        assert len(wheels) == 1, wheels
        names = zipfile.ZipFile(wheels[0]).namelist()
        for pkg in ("engine", "xdna_npu"):
            assert f"{pkg}/py.typed" in names, (
                f"built wheel {wheels[0].name} does not ship {pkg}/py.typed "
                f"(#97 finding 3); wheel contains {len(names)} files"
            )
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
        shutil.rmtree(REPO_ROOT / "build", ignore_errors=True)
        for egg_info in REPO_ROOT.glob("*.egg-info"):
            shutil.rmtree(egg_info, ignore_errors=True)


# ─── finding 2: the declared floor is a checkable claim ────────────────────


def _runtime_annotation_offences(tree: ast.Module) -> list[str]:
    """Annotations a pre-3.10 interpreter would EVALUATE and choke on.

    With ``from __future__ import annotations`` every annotation is a string
    and none of this executes; without it, ``x: int | None = None`` and
    ``def f(s: list[str])`` raise TypeError at definition time on 3.8/3.9.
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
            if ann is not None and (is_pep604(ann) or is_builtin_generic(ann)):
                found.append(f"line {node.lineno}: runtime annotation needs 3.9/3.10")
    return found


def _dict_merge_offences(tree: ast.Module) -> list[str]:
    """``dict | dict`` merge (3.9), flagged only on syntactically dict operands."""
    def dictish(n: ast.expr) -> bool:
        return isinstance(n, ast.Dict) or (
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "dict"
        )

    return [
        f"line {node.lineno}: dict merge '|' needs 3.9"
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)
        and (dictish(node.left) or dictish(node.right))
    ]


def test_declared_python_floor_holds_for_the_shipped_packages():
    """Every shipped module parses at the floor pyproject declares.

    Reads the claim from pyproject.toml so a floor change re-aims the guard;
    only the ">=X.Y" form is understood -- anything else fails loudly rather
    than being silently accepted. Scope: engine/ + xdna_npu/ (the shipped
    packages; serve/ is frozen provenance, tests/ and scripts/ dev tooling).
    See the module docstring for exactly what is and is not verified.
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

    violations: list[str] = []
    for pkg in ("engine", "xdna_npu"):
        for f in sorted((REPO_ROOT / pkg).rglob("*.py")):
            rel = f.relative_to(REPO_ROOT).as_posix()
            src = f.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, feature_version=floor)
            except SyntaxError as err:
                violations.append(f"{rel}:{err.lineno} SyntaxError at floor {floor}: {err.msg}")
                continue
            for node in ast.walk(tree):
                where = f"{rel}:{getattr(node, 'lineno', '?')}"
                if isinstance(node, ast.Match):
                    violations.append(f"{where} match statement needs 3.10")
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = (
                        [a.name for a in node.names]
                        if isinstance(node, ast.Import) else [node.module or ""]
                    )
                    for mod in mods:
                        if mod.split(".", 1)[0] in ("tomllib", "zoneinfo", "graphlib"):
                            violations.append(f"{where} import {mod}: 3.9+/3.11+ stdlib")
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and (node.value.id, node.attr)
                    in (("asyncio", "to_thread"), ("functools", "cache"))
                ):
                    violations.append(f"{where} {node.value.id}.{node.attr} needs 3.9")
                if isinstance(node, ast.Attribute) and node.attr in (
                    "removeprefix", "removesuffix",
                ):
                    violations.append(f"{where} str.{node.attr} needs 3.9")
            violations.extend(f"{rel}:{o}" for o in _runtime_annotation_offences(tree))
            violations.extend(f"{rel}:{o}" for o in _dict_merge_offences(tree))

    assert not violations, (
        f"{len(violations)} construct(s) in engine/ + xdna_npu/ exceed the "
        f"declared floor {floor_str} (#97 finding 2):\n" + "\n".join(violations)
    )


# ─── finding 4: frozen serve/ names must never shadow production ───────────


def test_no_production_module_bare_imports_a_frozen_serve_name():
    """Bare imports of serve/ module names are confined to the documented seam.

    engine/_frozen_seam.py puts the serve/ directory at sys.path[0] (ADR-0002,
    required because the frozen modules import each other by bare name), so a
    bare ``import embed`` anywhere in production would silently resolve to
    serve/embed.py -- the live near-miss with xdna_npu/embed.py. serve/ cannot
    be fixed (ADR-0001 freeze), so this guard fails the moment someone adds
    such an import. NOT covered: dynamic imports (importlib.import_module with
    a computed name) -- there are none in production today; the AST guard
    cannot see one that is added, only static imports.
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
