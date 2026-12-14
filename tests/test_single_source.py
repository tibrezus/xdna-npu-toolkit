"""Falsifiable guards for facts that drifted because they had multiple homes (#94).

Measured before the fix: each duplicate copy was edited and all 154 tests
stayed green, proving nothing observed them.
  * release version 0.1.0  -- pyproject.toml + a literal in BOTH __init__.py
  * AMD wheel index URL    -- embed.AMD_INDEX + two inline copies in cli.py
  * XRT plugin path        -- validate.XRT_PLUGIN + one inline copy in validate.py

Why the guards are TEXTUAL rather than runtime: CPython interns short strings,
so a restated literal compares equal -- even `is`-equal -- to the original.
No runtime assertion can catch restatement; only "this value is a literal in
exactly one module" is an honest guard.

Why AST rather than raw text: a substring count over file text false-fails on a
comment or docstring that merely mentions a path, and requires a quote form to
be spelled out -- so a single-quoted restatement slipped past a double-quoted
scan. Parsing yields the literal's VALUE, quote-independent, comments excluded.

Two guard kinds, deliberately:
  * single-home scans over production sources (engine/, xdna_npu/)
  * REAL-VALUE pins -- the functional tests stub the consumers of these constants
    or redirect them at tmp paths, so nothing else pins the values: a wrong
    absolute URL or .so path keeps every test green while breaking every real
    host. This repo has been burned by exactly that gap.
"""

from __future__ import annotations

import ast
import importlib.metadata
from pathlib import Path

import pytest

import engine
import xdna_npu
from xdna_npu import embed, validate

REPO_ROOT = Path(__file__).resolve().parents[1]
# serve/ and iron/ are frozen measurement records (ADR-0001): their literals are
# part of the published record, not facts to deduplicate.
PRODUCTION_DIRS = (REPO_ROOT / "engine", REPO_ROOT / "xdna_npu")
DIST_NAME = "xdna-npu-toolkit"

AMD_INDEX_URL = "https://pypi.amd.com/ryzenai_llm/1.7.1/linux/simple/"
XRT_PLUGIN_PATH = "/usr/lib/libxrt_driver_xdna.so.2"
RELEASE_VERSION = "0.1.0"


def production_sources() -> list[Path]:
    return sorted(
        p
        for d in PRODUCTION_DIRS
        for p in d.rglob("*.py")
        if "__pycache__" not in p.parts
    )


def string_literals(path: Path) -> list[tuple[int, str]]:
    """(line, value) for every string LITERAL in the module.

    Comments and docstrings are excluded by construction -- they may name a
    path in prose without making it a second home -- and quote style is
    irrelevant because the parser gives the value.
    """
    out: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append((node.lineno, node.value))
    return out


def bindings_named(path: Path, name: str) -> list[tuple[int, str]]:
    """(line, kind) for every binding of `name`: "assign" (a value defined in
    THIS file -- a restatement) or "import" (the re-export, which is exactly
    what one-home means). Distinguishing them is what lets engine's
    `from xdna_npu import __version__` pass while a second
    `__version__ = ...` fails."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets: list[ast.expr] = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.target:
            targets = [node.target]
        else:
            targets = []
        for t in targets:
            if isinstance(t, ast.Name) and t.id == name:
                hits.append((node.lineno, "assign"))
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    hits.append((node.lineno, "import"))
    return hits


def modules_with_literal(value: str) -> list[tuple[Path, int]]:
    hits = []
    for path in production_sources():
        n = sum(1 for _ln, v in string_literals(path) if v == value)
        if n:
            hits.append((path, n))
    return hits


def modules_with_literal_prefix(prefix: str) -> list[tuple[Path, int]]:
    """Catches the realistic drift: a NEW literal that is a VARIANT of the fact
    (bumped wheel version path, bumped ABI soname) instead of bumping the home."""
    hits = []
    for path in production_sources():
        n = sum(1 for _ln, v in string_literals(path) if v.startswith(prefix))
        if n:
            hits.append((path, n))
    return hits


def modules_with_literal_containing(substring: str) -> list[tuple[Path, int]]:
    """Catches the OTHER realistic drift: the fact restated INSIDE a longer
    literal (help text, error hint). Neither exact equality nor a prefix scan
    sees "Place it under <path>/<name>/" -- only containment does."""
    hits = []
    for path in production_sources():
        n = sum(1 for _ln, v in string_literals(path) if substring in v)
        if n:
            hits.append((path, n))
    return hits


# ─── one home per fact ──────────────────────────────────────────────────────
def test_models_dir_and_override_name_have_exactly_one_home():
    """#103: the compiled-model directory was stated three times (the
    EmbedConfig default, the missing-model hint, the --model help text), all
    frozen to the same fixed path with no override. Now runner.py owns the
    default + the XDNA_MODELS_DIR name and cli.py derives its strings from
    them. Containment scan, not equality: a restatement hides inside longer
    help/hint literals."""
    home = REPO_ROOT / "xdna_npu" / "runner.py"
    assert modules_with_literal_containing("ryzen-ai-models") == [(home, 1)], (
        "the compiled-model directory must be a literal only in runner.py "
        "(default_models_dir); cli.py derives its help and hint text from it"
    )
    assert modules_with_literal_containing("XDNA_MODELS_DIR") == [(home, 1)], (
        "the env override name must be assigned only as runner.MODELS_DIR_ENV; "
        "cli.py interpolates it into help text rather than restating it"
    )

def test_amd_index_url_has_exactly_one_home():
    home = REPO_ROOT / "xdna_npu" / "embed.py"
    assert modules_with_literal(AMD_INDEX_URL) == [(home, 1)], (
        "the AMD wheel index URL must be a literal in embed.py alone; cli.py "
        "restated it twice before #94 and both copies drifted unnoticed"
    )
    assert modules_with_literal_prefix("https://pypi.amd.com/") == [(home, 1)], (
        "a second AMD index URL (e.g. a bumped ryzenai_llm version path) must "
        "not appear as a new inline literal -- bump the one home"
    )


def test_xrt_plugin_path_has_exactly_one_home():
    home = REPO_ROOT / "xdna_npu" / "validate.py"
    assert modules_with_literal(XRT_PLUGIN_PATH) == [(home, 1)], (
        "the plugin path must live only in validate.XRT_PLUGIN"
    )
    assert modules_with_literal_prefix("/usr/lib/libxrt_driver_xdna.so") == [(home, 1)], (
        "validate.py also restated the soname inside a FAIL message; it must "
        "derive from XRT_PLUGIN so an ABI bump cannot leave the message behind"
    )
    # The prefix scan alone is NOT enough (measured): restating just the BASENAME
    # -- validate.py's FAIL text "libxrt_driver_xdna.so.2 missing" -- carries no
    # "/usr/lib/" and passed it. The soname itself must appear as a literal NOWHERE
    # in production code: derive it with os.path.basename(XRT_PLUGIN).
    basename = XRT_PLUGIN_PATH.rsplit("/", 1)[-1]
    assert modules_with_literal_prefix(basename) == [], (
        f"the plugin soname {basename!r} must not be spelled as a literal anywhere; "
        "the comment at validate.py mentioning it is prose, and AST scanning "
        "excludes comments, so an empty list is achievable"
    )


def test_version_is_assigned_in_exactly_one_production_module():
    """Review finding 3: scanning for the CURRENT version string cannot see a
    module that assigns a DIFFERENT one -- `__version__ = "9.9.9"` in
    engine/__init__.py passes any "0.1.0" scan and the whole suite stays green
    while `xdna-embed --version` lies. The guard is on the BINDING, not the
    value."""
    assigned = {
        path: [ln for ln, kind in bindings_named(path, "__version__")
               if kind == "assign"]
        for path in production_sources()
    }
    homes = {p: ln for p, ln in assigned.items() if ln}
    assert list(homes) == [REPO_ROOT / "xdna_npu" / "__init__.py"], (
        f"__version__ must be ASSIGNED in exactly one module; found {homes}"
    )
    # That one binding must be a plain string constant, not a computed value:
    # otherwise "one home" hides a second source of truth behind an expression.
    home = REPO_ROOT / "xdna_npu" / "__init__.py"
    values = [
        n.value
        for n in ast.walk(ast.parse(home.read_text()))
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in n.targets)
    ]
    assert len(values) == 1 and isinstance(values[0], ast.Constant), values
    assert values[0].value == RELEASE_VERSION


def test_engine_reexports_rather_than_restates():
    bindings = bindings_named(REPO_ROOT / "engine" / "__init__.py", "__version__")
    assert bindings and all(kind == "import" for _ln, kind in bindings), (
        f"engine/__init__.py must IMPORT the version, never assign it: {bindings}"
    )
    assert engine.__version__ == xdna_npu.__version__


def test_pyproject_derives_the_version_without_a_literal():
    """pyproject.toml's [project] version was a THIRD copy of the fact; it is
    now dynamic (attr = xdna_npu.__version__), which setuptools>=61 -- already
    required by [build-system] -- supports.

    Read from the FILE, not from importlib.metadata: a metadata-only check SKIPS
    in a source checkout that was never pip-installed, and that is how this
    repo's suite is routinely run -- so the guard would certify nothing in
    exactly the case where the literal would have drifted.
    """
    tomllib = pytest.importorskip(
        "tomllib", reason="reading pyproject.toml needs Python 3.11+"
    )
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert "version" not in project, (
        "pyproject.toml must not restate the version -- it is dynamic off "
        "xdna_npu.__version__ (#94: three copies of one version string drifted)"
    )
    assert project.get("dynamic") == ["version"]
    dyn = data["tool"]["setuptools"]["dynamic"]
    assert dyn["version"] == {"attr": "xdna_npu.__version__"}, dyn


def residue_metadata_versions() -> list[tuple[Path, str | None]]:
    """(dir, version) for same-name `*.egg-info` residue in the repo root --
    the legacy dist layout `importlib.metadata` reads when the repo root is on
    sys.path (which it is: the suite runs from the checkout root). `version`
    is None when a metadata file exists without a Version header -- the same
    poison, just one that surfaces as a None version instead of a stale one."""
    out: list[tuple[Path, str | None]] = []
    stem = DIST_NAME.replace("-", "_")
    for d in sorted(REPO_ROOT.glob("*.egg-info")):
        if d.name[: -len(".egg-info")].replace("-", "_") != stem:
            continue
        for meta in ("PKG-INFO", "METADATA"):
            f = d / meta
            if not f.is_file():
                continue
            version: str | None = None
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("Version:"):
                    version = line.split(":", 1)[1].strip()
                    break
            out.append((d, version))
            break
    return out


def test_installed_metadata_agrees_when_present():
    """Secondary guard, explicitly skipped when the distribution is absent:
    an INSTALLED wheel must report the single literal's value, which proves the
    dynamic attr actually resolves at build time.

    Residue first (#111, measured): a `*.egg-info` left in the repo root by an
    in-tree build sits AHEAD of site-packages on sys.path, so the version()
    call below reads THE RESIDUE, not the install. A residue whose version
    disagrees with the working tree is stale -- this fails LOUDLY, naming the
    residue and the remedy, instead of failing (or silently agreeing) for a
    reason that has nothing to do with the diff. A FRESH residue -- CI's own
    in-tree `pip install .` leaves one, at the version it just built -- agrees
    and must stay green, so the guard keys on DISAGREEMENT, not existence:
    failing on mere existence would be red on every CI run.

    "Package not installed" without disagreeing residue is still a SKIP: that
    is a legitimate env shape (no wheel, no residue), not a dirty one.
    Remedy for the dirty shape: `rm -rf build *.egg-info`, re-run.
    """
    stale = [(d, v) for d, v in residue_metadata_versions() if v != xdna_npu.__version__]
    if stale:
        pytest.fail(
            "stale build residue in the repo root would answer the metadata "
            "read below, not the installed distribution -- the environment is "
            "dirty, this run says nothing about the diff. Remedy: "
            "`rm -rf build *.egg-info` and re-run. Residue found:\n  "
            + "\n  ".join(f"{d} (Version: {v})" for d, v in stale)
        )
    try:
        found = importlib.metadata.version(DIST_NAME)
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(f"{DIST_NAME} is not installed in this interpreter")
    assert found == xdna_npu.__version__


# ─── the real values, pinned (nothing else in the suite does) ──────────────


def test_amd_index_real_value_is_pinned():
    assert embed.AMD_INDEX == AMD_INDEX_URL, (
        "every other test redirects or stubs this; a wrong index URL would keep "
        "them green and break every host that runs `embed-setup`"
    )


def test_xrt_plugin_real_value_is_pinned():
    assert validate.XRT_PLUGIN == XRT_PLUGIN_PATH, (
        "the functional tests stub the probe that reads this path, so a wrong "
        "absolute path is otherwise invisible: every test green, every host broken"
    )
