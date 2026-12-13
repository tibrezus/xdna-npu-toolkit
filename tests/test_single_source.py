"""Falsifiable guards for the three facts that drifted because they had multiple homes (#94).

Measured before the fix (each DUPLICATE copy was edited and all 154 tests
stayed green, proving nothing observed them):

* release version ``0.1.0``   -- pyproject.toml + a literal in BOTH ``__init__``.py files
* AMD wheel index URL         -- ``embed.AMD_INDEX`` + two inline copies in cli.py
* XRT plugin path             -- ``validate.XRT_PLUGIN`` + one inline copy in validate.py

Two guard kinds, deliberately:

* The *textual* tests read the production SOURCES (engine/, xdna_npu/).
  Runtime checks (``is``, ``==``) cannot catch a restated literal: CPython
  interns short strings, so a second copy of ``"0.1.0"`` anywhere compares
  equal -- even identity-equal -- to the first, and no runtime assertion
  would ever notice. Only "this literal occurs exactly once in the sources"
  is an honest guard against restatement.

* The *value-pinning* tests assert the constants' REAL values. The functional
  tests stub the functions that consume these constants (``subprocess.run``,
  ``_xrt_plugin_present``, ``find_python312``) or redirect them at tmp paths,
  so nothing else pins them: a wrong absolute URL or ``.so`` path would keep
  every test green while breaking every real host. This repo has been burned
  by exactly that gap; these pins close it.
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import pytest

import engine
import xdna_npu
from xdna_npu import embed, validate

REPO_ROOT = Path(__file__).resolve().parents[1]
# serve/ and iron/ are frozen measurement records, never imported as sources.
PRODUCTION_DIRS = (REPO_ROOT / "engine", REPO_ROOT / "xdna_npu")
DIST_NAME = "xdna-npu-toolkit"  # the distribution named in pyproject.toml [project]

AMD_INDEX_URL = "https://pypi.amd.com/ryzenai_llm/1.7.1/linux/simple/"
XRT_PLUGIN_PATH = "/usr/lib/libxrt_driver_xdna.so.2"
RELEASE_VERSION = "0.1.0"


def modules_containing(literal: str) -> list[tuple[Path, int]]:
    """(path, occurrence-count) for every production source containing `literal`."""
    hits = []
    for path in sorted(p for d in PRODUCTION_DIRS for p in d.rglob("*.py")
                       if "__pycache__" not in p.parts):
        count = path.read_text(encoding="utf-8").count(literal)
        if count:
            hits.append((path, count))
    return hits


def test_amd_index_url_has_exactly_one_home():
    # Exact-literal count catches restating the SAME URL inline (the pre-#94
    # shape in cli.py). The prefix count catches restating a DIFFERENT AMD
    # index URL as a fresh literal (e.g. a bumped ryzenai_llm version path)
    # instead of bumping the one home in embed.py -- the realistic drift.
    assert modules_containing(AMD_INDEX_URL) == [
        (REPO_ROOT / "xdna_npu" / "embed.py", 1)], (
        "the AMD wheel index URL must live only in embed.AMD_INDEX; an inline "
        "copy (as cli.py had before #94) drifts silently from the constant"
    )
    assert modules_containing('"https://pypi.amd.com/') == [
        (REPO_ROOT / "xdna_npu" / "embed.py", 1)
    ]


def test_xrt_plugin_path_has_exactly_one_home():
    # Exact count for the current soname, prefix count so a restatement with
    # a bumped ABI suffix (.so.3) inline is caught too.
    assert modules_containing(XRT_PLUGIN_PATH) == [
        (REPO_ROOT / "xdna_npu" / "validate.py", 1)], (
        "the XRT plugin path must live only in validate.XRT_PLUGIN; an inline "
        "copy (as _xrt_plugin_present had before #94) drifts silently"
    )
    assert modules_containing('"/usr/lib/libxrt_driver_xdna.so') == [
        (REPO_ROOT / "xdna_npu" / "validate.py", 1)
    ]


def test_release_version_literal_has_exactly_one_home():
    # Count both quote forms so a re-statement in the other quote style is
    # still caught; quoted forms avoid substring hits like "10.1.0".
    hits = (modules_containing(f'"{RELEASE_VERSION}"')
            + modules_containing(f"'{RELEASE_VERSION}'"))
    assert hits == [(REPO_ROOT / "xdna_npu" / "__init__.py", 1)], (
        "the release version must be a literal in exactly one production "
        "module (xdna_npu/__init__.py, re-exported by engine); before #94 it "
        "was a literal in both __init__ files plus pyproject.toml"
    )


def test_amd_index_real_value_is_pinned():
    # Nothing else in the suite asserts this absolute value: the functional
    # tests stub probe_ep() wholesale, so a corrupted URL ships green.
    assert embed.AMD_INDEX == AMD_INDEX_URL


def test_xrt_plugin_real_value_is_pinned():
    # test_validate.py references XRT_PLUGIN only inside rendered detail
    # strings, so a wrong path (e.g. a distro renaming the soname) passed
    # every test while the real host check went dark. This pins the truth.
    assert validate.XRT_PLUGIN == XRT_PLUGIN_PATH


def test_both_entry_points_agree_with_the_packaging_metadata():
    try:
        dist_version = importlib.metadata.version(DIST_NAME)
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(
            f"'{DIST_NAME}' is not installed in this environment "
            "(pip install -e .), so importlib.metadata.version() has no "
            "build metadata to compare the __version__ literals against"
        )
    assert xdna_npu.__version__ == dist_version
    assert engine.__version__ == dist_version
