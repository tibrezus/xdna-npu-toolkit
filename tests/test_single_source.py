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
import sys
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


NORM_DIST_NAME = DIST_NAME.replace("-", "_")


def _is_our_info_dir(name: str) -> bool:
    """True for a distribution-info dir of THIS project, versioned or not:
    both layouts importlib.metadata discovers from a sys.path entry, measured
    on 3.12: `<name>.egg-info`, `<name>-<ver>.egg-info`, `<name>.dist-info`,
    `<name>-<ver>.dist-info` (discovery scans the TOP LEVEL of an entry only,
    so nested build/ or .venv dirs are not a poison channel)."""
    for suffix in (".egg-info", ".dist-info"):
        if name.endswith(suffix):
            stem = name[: -len(suffix)].replace("-", "_")
            tail = stem[len(NORM_DIST_NAME) + 1 :]
            return stem == NORM_DIST_NAME or (
                stem.startswith(NORM_DIST_NAME + "_") and tail[:1].isdigit()
            )
    return False


def residue_metadata_versions(root: Path = REPO_ROOT) -> list[tuple[Path, str | None]]:
    """(dir, version) for every on-disk distribution-info dir of THIS project
    directly under `root` -- exactly the set `importlib.metadata` will discover
    if `root` lands on sys.path (which it does: the suite runs from the
    checkout root). Version is None when a metadata file exists without a
    Version header -- the same poison, surfacing as a None version.
    `test_residue_scan_matches_importlib_discovery` pins this scan against
    importlib's OWN discovery so the two cannot drift apart."""
    out: list[tuple[Path, str | None]] = []
    for d in sorted(root.glob("*.egg-info")) + sorted(root.glob("*.dist-info")):
        if not _is_our_info_dir(d.name):
            continue
        meta = next(
            (f for f in (d / n for n in ("PKG-INFO", "METADATA")) if f.is_file()),
            None,
        )
        if meta is None:
            continue  # without PKG-INFO/METADATA neither does importlib see it
        version: str | None = None
        for line in meta.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Version:"):
                version = line.split(":", 1)[1].strip()
                break
        out.append((d, version))
    return out


def assert_no_stale_residue(root: Path = REPO_ROOT) -> None:
    """The loud branch of the #111 guard, factored out so it is UNIT-TESTABLE:
    a first draft kept it inline in the test below and the review showed it
    had no coverage at all. A residue whose version disagrees with the working
    tree is stale -- it sits AHEAD of site-packages on sys.path, so any
    version() read would answer THE RESIDUE. Fails naming the directory and
    the version, with the remedy."""
    stale = [
        (d, v) for d, v in residue_metadata_versions(root) if v != xdna_npu.__version__
    ]
    if stale:
        pytest.fail(
            "stale distribution-info residue would answer metadata reads that "
            "put this tree on sys.path, not the installed distribution -- the "
            "environment is dirty, the run says nothing about the diff. "
            "Remedy: `rm -rf build *.egg-info *.dist-info` and re-run. "
            "Residue found:\n  "
            + "\n  ".join(f"{d} (Version: {v})" for d, v in stale)
        )


def installed_version_excluding_tree(root: Path = REPO_ROOT) -> str | None:
    """Version of the INSTALLED distribution, read with `root` REMOVED from
    sys.path. Without this, an agreeing in-tree residue shadows the wheel and
    the agreement assert certifies the residue, not the install -- exactly
    what CI's own in-tree `pip install .` leaves behind (measured: all four
    top-level info-dir layouts are discoverable). Uses importlib's own
    discovery over the remaining entries, so editable installs and repo-local
    venvs resolve through the machinery rather than a name guess."""
    entries = [e for e in sys.path if e and Path(e).resolve() != root]
    for d in importlib.metadata.distributions(path=entries):
        name = d.metadata.get("Name") or ""
        if name.replace("-", "_") == NORM_DIST_NAME:
            return d.version
    return None


def test_installed_metadata_agrees_when_present():
    """Secondary guard: an INSTALLED wheel must report the single literal's
    value, which proves the dynamic attr actually resolves at build time.

    Three outcomes, each measured (#111):
    * stale in-tree residue (any discoverable layout) -> FAIL via
      `assert_no_stale_residue`, naming dir + version + remedy. This branch
      protects LOCAL runs (a tree that saw `uv build` / `pip wheel`); it
      cannot fire on a clean CI checkout -- checkout@v4 cleans the workspace
      and the version CI installs agrees with the tree it just built.
    * the installed wheel is then certified by `installed_version_excluding_tree`,
      immune to masking by AGREEING in-tree residue -- THIS half carries in
      CI, where such residue always exists after the install steps above.
    * no installed distribution at all -> SKIP (legitimate env shape: no
      wheel, no residue -- not a dirty one).
    """
    assert_no_stale_residue()
    found = installed_version_excluding_tree()
    if found is None:
        pytest.skip(f"{DIST_NAME} is not installed in this interpreter")
    assert found == xdna_npu.__version__


def test_residue_scan_matches_importlib_discovery(tmp_path):
    """The scan must see EXACTLY what importlib.metadata would discover -- no
    more (false alarms on fine setups), no less (poison that slips through).
    Plants every candidate layout with a wrong version and pins the scan's
    findings to importlib's own discovery over the same root, so if discovery
    ever changes, this fails and forces the scan to follow -- the first
    draft's egg-info-only glob missed the versioned/dist-info layouts the
    review planted, and the guard failed as a bare version assert with no
    diagnostic."""
    for rel, meta in (
        ("xdna_npu_toolkit.egg-info", "PKG-INFO"),
        ("xdna_npu_toolkit-9.9.9.egg-info", "PKG-INFO"),
        ("xdna_npu_toolkit.dist-info", "METADATA"),
        ("xdna_npu_toolkit-9.9.9.dist-info", "METADATA"),
    ):
        d = tmp_path / rel
        d.mkdir()
        (d / meta).write_text(
            "Metadata-Version: 2.1\nName: xdna-npu-toolkit\nVersion: 9.9.9\n"
        )
    # NOT residue: a same-stem dir that is not a distribution-info layout at
    # all, and nested copies (build/, a repo-local venv) that top-level
    # discovery cannot see -- the scan must ignore them exactly as discovery
    # does.
    (tmp_path / "unrelated.egg-info").mkdir()
    for rel in (
        "build/lib/xdna_npu_toolkit-9.9.9.dist-info",
        ".venv/lib/site-packages/xdna_npu_toolkit-9.9.9.dist-info",
    ):
        d = tmp_path / rel
        d.mkdir(parents=True)
        (d / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: xdna-npu-toolkit\nVersion: 9.9.9\n"
        )

    scanned = sorted(str(p) for p, _v in residue_metadata_versions(tmp_path))
    discovered = sorted(
        str(d._path)
        for d in importlib.metadata.distributions(path=[str(tmp_path)])
        if (d.metadata.get("Name") or "").replace("-", "_") == NORM_DIST_NAME
    )
    assert scanned == discovered, (
        "the residue scan and importlib's discovery disagree -- one of them "
        f"is wrong about what is importable as metadata:\n  scan: {scanned}\n  "
        f"discovery: {discovered}"
    )
    assert scanned, "planted layouts were not discovered at all -- probe void"


def test_stale_residue_branch_names_directory_and_version(tmp_path):
    """Unit coverage for the loud branch itself: with stale residue planted,
    the guard must FAIL -- and the diagnostic must name the directory and the
    version, not leave the failure to a bare version assert downstream. This
    is what was missing when the branch lived inline: mutating the comparison
    changed no outcome the suite could see."""
    for rel, meta in (
        ("xdna_npu_toolkit-9.9.9.egg-info", "PKG-INFO"),
        ("xdna_npu_toolkit-9.9.9.dist-info", "METADATA"),
    ):
        d = tmp_path / rel
        d.mkdir()
        (d / meta).write_text(
            "Metadata-Version: 2.1\nName: xdna-npu-toolkit\nVersion: 9.9.9\n"
        )
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_no_stale_residue(tmp_path)
    message = str(excinfo.value)
    assert "9.9.9" in message and "rm -rf" in message
    for rel in ("xdna_npu_toolkit-9.9.9.egg-info", "xdna_npu_toolkit-9.9.9.dist-info"):
        assert rel in message, f"diagnostic does not name the residue dir {rel}"


def test_agreeing_residue_does_not_fail_the_guard(tmp_path):
    """CI's shape: residue at the version the tree just built AGREES and must
    sail through the loud branch (the wheel certification below reads the
    install with the tree removed from sys.path, so it is not masked)."""
    d = tmp_path / "xdna_npu_toolkit.egg-info"
    d.mkdir()
    (d / "PKG-INFO").write_text(
        f"Metadata-Version: 2.1\nName: xdna-npu-toolkit\n"
        f"Version: {xdna_npu.__version__}\n"
    )
    assert_no_stale_residue(tmp_path)  # must not raise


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
