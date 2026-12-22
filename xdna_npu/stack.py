"""The AMD VitisAI stack facts -- ONE computation for "is it ready?" (#169).

Two consumers ask the question and they keep two DIFFERENT gates on purpose:

  - `embed.probe_ep` only needs `voe` to try instantiating the EP;
  - `runner.status()` / `runner.run_on_npu` need `ryzenai_dynamic_dispatch`
    and the custom-op library to run a pre-compiled model.

What was not deliberate (CONTEXT.md known coupling #3): the FACTS behind the
gates were computed in two places with two criteria, so `embed-check` could say
ready while `embed-status` said not installed -- and `ep_env(python)` re-probed
`site_packages_of` for a site its caller already had. `stack_facts()` computes
the fact set ONCE (one `site_packages_of` call); each caller names its gate
(`ep_probeable` vs `installed`).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .timeouts import PROBE_TIMEOUT

# Python that the AMD cp312 wheels require.
REQUIRED_PY = "3.12"


def find_python312() -> str | None:
    """Find a CPython 3.12 interpreter (system or uv-managed)."""
    if (3, 12) == (sys.version_info.major, sys.version_info.minor):
        return sys.executable
    # S607 (#96): resolve the system candidate ONCE via shutil.which, probe
    # AND return that absolute path. The old shape probed the bare
    # `python3.12` and returned it bare, re-racing $PATH on every downstream
    # invocation -- the interpreter that was validated and the one that
    # later ran could be different binaries. which() -> None is the
    # "candidate absent" arm the OSError catch used to surface (#101).
    system_py = shutil.which("python3.12")
    if system_py:
        try:
            out = subprocess.run([system_py, "--version"], capture_output=True,  # noqa: S603 -- argv[0]=shutil.which('python3.12') absolute (S607 pass) + a fixed --version probe
                                 text=True, timeout=PROBE_TIMEOUT)
            version = (out.stdout + out.stderr).strip().split(" ")[-1]
            if version.startswith("3.12"):
                return system_py
        except (OSError, subprocess.SubprocessError):
            # Missing binary (OSError) or a hung probe (SubprocessError) means
            # "this candidate does not exist usefully" -- the uv lookup below is
            # the degrade. A broken python3.12 that raises anything else is a bug
            # worth seeing (#101).
            pass
    # uv-managed
    uv = shutil.which("uv")
    if uv:
        try:
            # S607 (#96): `uv` was already resolved to an absolute path above
            # -- invoke THAT, not the bare name (which would re-race $PATH
            # and let a decoy `uv` answer for the real one).
            base = subprocess.run([uv, "python", "dir"],  # noqa: S603 -- argv[0]=shutil.which('uv') absolute (S607 pass) + fixed `python dir` subcommand
                                  capture_output=True, text=True, timeout=PROBE_TIMEOUT).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            # Missing uv (OSError) or a hung probe (SubprocessError) means
            # "no usable uv": fall through to the default search dir (#101).
            base = ""
        base = base or os.path.expanduser("~/.local/share/uv/python")  # noqa: PTH111  -- Path.home() raises in arbitrary-uid containers (no $HOME, uid absent from passwd); os.path keeps the literal `~` and the glob below finds nothing, the pre-#96 degrade (pinned in tests/test_embed.py)
        for p in sorted(str(p) for p in Path(base).glob("cpython-3.12*/bin/python3.12")):
            return p
    return None


def site_packages_of(python: str) -> str | None:
    try:
        out = subprocess.run([python, "-c", "import site;print(site.getsitepackages()[0])"],  # noqa: S603 -- argv[0]=the validated interpreter path (find_python312 output), fixed `-c` site-probe script
                             capture_output=True, text=True, timeout=PROBE_TIMEOUT).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None   # unprovable interpreter -> caller treats stack as absent


def lib_dirs(site: str) -> list[str]:
    """The directories that must be on LD_LIBRARY_PATH for the EP to load."""
    return [
        str(Path(site) / "voe" / "lib"),
        str(Path(site) / "onnxruntime" / "capi"),
        str(Path(site) / "ryzenai_dynamic_dispatch" / "lib"),
    ]


def ep_env(site: str) -> dict[str, str]:
    """Build the environment (LD_LIBRARY_PATH + DD_ROOT) needed for the EP.

    Takes the SITE, not the interpreter (#169): both callers already hold the
    site from `stack_facts()`, and taking `python` made each spawn
    `site_packages_of` a second time."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs(site) + [env.get("LD_LIBRARY_PATH", "")])
    env["DD_ROOT"] = str(Path(site) / "ryzenai_dynamic_dispatch")
    return env


def custom_op_lib(site: str) -> str:
    """Path of the compiled custom-op library a VitisAI session registers:
    <site-packages>/voe/lib/libcustom_op_library.so."""
    return str(Path(site) / "voe" / "lib" / "libcustom_op_library.so")


@dataclass(frozen=True)
class StackFacts:
    """Everything "is the AMD VitisAI stack installed?" needs, from ONE probe."""
    python: str | None
    site: str | None
    has_voe: bool
    has_dynamic_dispatch: bool
    has_custom_op_lib: bool
    custom_op_lib: str | None       # the path (None only when there is no site)

    @property
    def ep_probeable(self) -> bool:
        """probe_ep's gate: an EP session can be ATTEMPTED (`voe` present)."""
        return bool(self.site) and self.has_voe

    @property
    def installed(self) -> bool:
        """status()'s gate: a pre-compiled model can RUN (dynamic-dispatch
        kernels + the custom-op library present)."""
        return (bool(self.site) and self.has_dynamic_dispatch
                and self.has_custom_op_lib)


def stack_facts(python: str | None = None) -> StackFacts:
    """Probe the interpreter and its site-packages ONCE; both gates read this."""
    py = python or find_python312()
    site = site_packages_of(py) if py else None
    if not site:
        return StackFacts(python=py, site=None, has_voe=False,
                          has_dynamic_dispatch=False, has_custom_op_lib=False,
                          custom_op_lib=None)
    cop = custom_op_lib(site)
    return StackFacts(
        python=py, site=site,
        has_voe=(Path(site) / "voe").is_dir(),
        has_dynamic_dispatch=(Path(site) / "ryzenai_dynamic_dispatch").is_dir(),
        has_custom_op_lib=Path(cop).exists(),
        custom_op_lib=cop,
    )
