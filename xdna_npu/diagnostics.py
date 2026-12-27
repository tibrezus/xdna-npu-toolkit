"""Redacted diagnostics bundle for bug reports (#211).

`xdna diagnostics [--output FILE]` (and `xdna-npu diagnostics`) prints one
JSON document suitable for attaching to an issue. It collects only machine
facts the toolkit already diagnoses plus an allowlist of `XDNA_*` settings, then
redacts the user's home directory, username, hostname and credential-shaped
values before serialising. No environment is dumped wholesale.
"""
from __future__ import annotations

import json
import os
import platform
import re
import socket
import sys
import time
from pathlib import Path

from . import __version__
from .machine import machine_report
from .runner import MODELS_DIR_ENV

SCHEMA = "xdna-npu-diagnostics/1"
SAFE_ENV_VARS = (
    "XDNA_HOME", "XDNA_GEMM_ROOT", "XDNA_TORCH_COMPILE",
    "XDNA_EMBED_MODEL", "XDNA_EMBED_BACKEND", "XDNA_EMBED_HOST",
    "XDNA_EMBED_PORT", "XDNA_EMBED_MODELS", "XDNA_EMBED_LOG_LEVEL",
    "XDNA_EMBED_LOG_FORMAT", MODELS_DIR_ENV,
)
SAFE_ENV_VARS = tuple(dict.fromkeys(SAFE_ENV_VARS))
_TOKEN_RE = re.compile(
    r"(?i)((?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|"
    r"password)\s*[=:]\s*)([^\s,'\"]+)")


def _default_home() -> str:
    try:
        return str(Path.home())
    except (RuntimeError, KeyError):
        return os.environ.get("HOME", "")


def _default_username() -> str:
    return os.environ.get("USER") or os.environ.get("LOGNAME") or ""


def _default_hostname() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return ""


def redact_text(text: str, home: str = "", username: str = "",
                hostname: str = "") -> str:
    """Redact personal paths/names and credential-shaped assignments."""
    if not isinstance(text, str):
        return text
    if home:
        for variant in {home, home.rstrip("/")}:
            if variant:
                text = text.replace(variant, "~")
    if username and len(username) >= 2:
        text = re.sub(
            rf"(?<![\w.-]){re.escape(username)}(?![\w.-])", "<user>", text)
    if hostname and len(hostname) >= 2:
        text = text.replace(hostname, "<hostname>")
    return _TOKEN_RE.sub(r"\1<redacted>", text)


def redact_obj(obj, home: str = "", username: str = "",
               hostname: str = ""):
    if isinstance(obj, dict):
        return {key: redact_obj(value, home, username, hostname)
                for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(value, home, username, hostname) for value in obj]
    if isinstance(obj, str):
        return redact_text(obj, home, username, hostname)
    return obj


def distro_info(path: str = "/etc/os-release") -> dict:
    """Read the identifying fields of os-release (empty dict when absent)."""
    out = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    allowed = {"ID", "VERSION_ID", "PRETTY_NAME"}
    for line in lines:
        key, sep, value = line.partition("=")
        if sep and key in allowed:
            out[key.lower()] = value.strip().strip('"')
    return out


def build_bundle(machine=None, env=None, home: str | None = None,
                 username: str | None = None, hostname: str | None = None,
                 now: str | None = None,
                 os_release: str = "/etc/os-release") -> dict:
    """Build the redacted bundle; injectable inputs keep it testable offline."""
    environ = os.environ if env is None else env
    home = _default_home() if home is None else home
    username = _default_username() if username is None else username
    hostname = _default_hostname() if hostname is None else hostname
    machine_doc = machine if machine is not None else machine_report()
    if hasattr(machine_doc, "to_dict"):
        machine_doc = machine_doc.to_dict()
    env_doc = {name: environ[name] for name in SAFE_ENV_VARS if name in environ}
    bundle = {
        "schema": SCHEMA,
        "tool_version": __version__,
        "generated_at": now or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "distro": distro_info(os_release),
        "machine": machine_doc,
        "env": env_doc,
        "redaction": {
            "home": "~",
            "user": "<user>",
            "hostname": "<hostname>",
            "secrets": "<redacted>",
        },
    }
    return redact_obj(bundle, home, username, hostname)


def render_bundle(bundle: dict) -> str:
    return json.dumps(bundle, indent=2, sort_keys=True) + "\n"


def cmd_diagnostics(args) -> int:
    text = render_bundle(build_bundle())
    if args.output:
        try:
            Path(args.output).write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write diagnostics bundle to {args.output}: {exc}",
                  file=sys.stderr)
            return 1
        print(f"wrote {args.output}")
        return 0
    print(text, end="")
    return 0
