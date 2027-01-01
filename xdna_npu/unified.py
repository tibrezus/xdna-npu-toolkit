"""Unified `xdna` CLI surface (#210).

`xdna` is the one primary entry point for diagnostics and the embedding engine;
`xdna-npu` and `xdna-embed` remain compatibility aliases with unchanged
behaviour.  This module is stdlib-only and lazy-imports `engine` only for the
engine subcommands, so a base `pip install xdna-npu-toolkit` can run
`xdna doctor` without the `[serve]` extra.

Global options (`--json`, `--verbose`, `--quiet`, `--yes`, `--config`,
`--no-config`, `--cache-dir`) are accepted before or after the subcommand.
Configuration precedence is: command flags > environment (`XDNA_EMBED_*` and
the legacy cache variables) > the JSON config file
(`$XDG_CONFIG_HOME/xdna/config.json`, or `--config FILE`) > XDG defaults.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from . import __version__

# Stable exit codes (#210).
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3
EXIT_CONFIG = 4

# Engine CLI reads these as defaults, so flags > env > config > XDG defaults
# holds naturally at argparse time (explicit flags override the parsed default).
ENV_KEYS = {
    "model": "XDNA_EMBED_MODEL",
    "backend": "XDNA_EMBED_BACKEND",
    "host": "XDNA_EMBED_HOST",
    "port": "XDNA_EMBED_PORT",
    "models": "XDNA_EMBED_MODELS",
    "log_level": "XDNA_EMBED_LOG_LEVEL",
    "log_format": "XDNA_EMBED_LOG_FORMAT",
}
# Kept in sync with engine/backends.py and engine/server.py by tests; declared
# here because importing engine would pull in numpy/torch for diagnostics-only
# commands.
VALID_BACKENDS = ("auto", "cpu", "gpu", "npu")
VALID_LOG_LEVELS = ("debug", "info", "warning", "error")
VALID_LOG_FORMATS = ("text", "json")
CONFIG_KEYS = (
    "model", "backend", "host", "port", "models", "cache_dir",
    "log_level", "log_format", "torch_compile", "verbose", "quiet",
)

# Recommended one alias per shipped model family (#210).
RECOMMENDED_MODELS = {"bert384": "minilm", "qwen": "qwen3-0.6b"}

DIAGNOSTIC_COMMANDS = (
    "doctor", "detect", "validate", "setup", "enable", "probe", "status",
    "embed-check", "embed-setup", "embed-status", "embed-export", "embed-run",
    "diagnostics",
)
# unified name -> engine.cli subcommand (serve is the primary name for server)
ENGINE_COMMANDS = {
    "embed": "embed",
    "serve": "server",
    "server": "server",
    "bench": "bench",
    "compile": "compile",
    "list": "list",
    "info": "info",
    "models": "models",
    "prepare": "prepare",
    "model-doctor": "doctor",
    "selftest": "selftest",
    "rerank": "rerank",
}
UNIFIED_COMMANDS = {
    "doctor": ("diagnostics", "full diagnostic + feasibility verdict"),
    "detect": ("diagnostics", "NPU hardware detection"),
    "validate": ("diagnostics", "stack checks (driver/fw/XRT/memlock)"),
    "setup": ("diagnostics", "guided enablement plan + verified fixes"),
    "enable": ("diagnostics", "apply memlock + power-mode fixes (needs root)"),
    "probe": ("diagnostics", "live probes + recorded capability facts"),
    "status": ("diagnostics", "one-line machine-readable status"),
    "embed-check": ("diagnostics", "probe the AMD VitisAI EP on the XDNA 1 NPU"),
    "embed-setup": ("diagnostics", "install the AMD VitisAI stack for embeddings"),
    "embed-status": ("diagnostics", "embedding runner readiness"),
    "embed-export": ("diagnostics", "export a HF embedding model to ONNX"),
    "embed-run": ("diagnostics", "run an embedding model (NPU compiled or CPU)"),
    "diagnostics": ("diagnostics", "redacted support bundle (JSON) for bug reports"),
    "embed": ("engine", "embed text(s) and print/store vectors"),
    "serve": ("engine", "OpenAI-compatible /v1/embeddings + /v1/rerank server"),
    "bench": ("engine", "benchmark backends across batch sizes"),
    "compile": ("engine", "compile bf16 NPU GEMM kernels for a BERT-class encoder"),
    "list": ("engine", "show models + which have NPU kernels"),
    "info": ("engine", "show NPU device + backend status"),
    "models": ("engine", "show model weights/kernels readiness"),
    "prepare": ("engine", "download/verify model weights and kernels"),
    "model-doctor": ("engine", "diagnose device stack vs model artifacts"),
    "selftest": ("engine", "tiny CPU-vs-NPU correctness/latency check"),
    "rerank": ("engine", "cross-encoder reranking (Qwen3-Reranker-0.6B)"),
}
JSON_COMMANDS = frozenset({
    "doctor", "detect", "validate", "setup", "probe", "diagnostics",
    "bench", "models", "prepare", "model-doctor", "selftest",
})
# Compatibility entry points stay on their existing parsers; tests pin these
# lists against the two parsers so a new legacy command cannot drift unnoticed.
LEGACY_COMMANDS = {
    "xdna-npu": ("doctor", "detect", "validate", "setup", "enable",
                 "embed-check", "embed-setup", "embed-status",
                 "embed-export", "embed-run", "probe", "status", "diagnostics"),
    "xdna-embed": ("embed", "server", "bench", "compile", "list", "info",
                   "models", "prepare", "doctor", "selftest", "rerank"),
}
GLOBAL_OPTIONS = (
    ("-V, --version", "print the xdna version"),
    ("--json", "machine-readable output (where supported) and JSON errors"),
    ("--verbose", "print resolved config sources to stderr"),
    ("--quiet", "suppress non-error unified messages"),
    ("--yes", "apply actions without prompting (xdna setup)"),
    ("--config FILE", "use FILE as the JSON config"),
    ("--no-config", "ignore config files"),
    ("--cache-dir DIR", "override the model/kernel cache root (XDNA_HOME)"),
)


@dataclass(frozen=True)
class UnifiedProblem:
    """A structured unified-CLI error (value object, not an exception --
    ADR-0005 keeps production exception classes in xdna_npu/errors.py)."""
    exit_code: int
    kind: str
    message: str
    remediation: str


def _problem(exit_code: int, kind: str, message: str,
             remediation: str) -> UnifiedProblem:
    return UnifiedProblem(exit_code, kind, message, remediation)


def format_help() -> str:
    """The unified help text (stdlib-only; `xdna --help` on a base install)."""
    lines = [
        "usage: xdna <command> [options]",
        "",
        "Unified xdna-npu-toolkit CLI. The legacy `xdna-npu` and `xdna-embed`",
        "commands remain available as compatibility aliases.",
        "",
        "Diagnostics:",
    ]
    for name, (group, desc) in UNIFIED_COMMANDS.items():
        if group == "diagnostics":
            lines.append(f"  {name:<14} {desc}")
    lines.append("")
    lines.append("Engine:")
    for name, (group, desc) in UNIFIED_COMMANDS.items():
        if group == "engine":
            lines.append(f"  {name:<14} {desc}")
    lines.append("")
    lines.append("Global options (accepted before or after the subcommand):")
    for flag, desc in GLOBAL_OPTIONS:
        lines.append(f"  {flag:<20} {desc}")
    lines.extend([
        "",
        "Configuration precedence: flags > environment (XDNA_EMBED_*) >",
        "  $XDG_CONFIG_HOME/xdna/config.json (or --config FILE) > XDG defaults.",
        "  Legacy cache variables XDNA_HOME / XDNA_GEMM_ROOT / XDG_CACHE_HOME",
        "  remain supported; model/kernel cache default is $XDG_CACHE_HOME/xdna-npu.",
        "Recommended model alias per family: " + ", ".join(
            f"{family} -> {alias}" for family, alias in RECOMMENDED_MODELS.items()),
        "Exit codes: 0 ok, 1 command failure, 2 usage, 3 optional dependency",
        "  unavailable, 4 configuration error.",
        "Legacy entry points: xdna-npu <command>, xdna-embed <command>.",
    ])
    return "\n".join(lines)


def parse_global_args(argv: list[str]):
    """Extract unified global options from argv, returning (opts, rest, problem).

    Global flags are accepted before or after the subcommand; `--` stops the
    scan so positional text beginning with `-` is preserved for the subcommand.
    """
    opts = {
        "version": False, "json": False, "verbose": False, "quiet": False,
        "yes": False, "config": None, "no_config": False, "cache_dir": None,
    }
    rest: list[str] = []
    i = 0
    stop = False
    while i < len(argv):
        arg = argv[i]
        if stop:
            rest.append(arg)
            i += 1
            continue
        if arg == "--":
            stop = True
            rest.append(arg)
            i += 1
            continue
        if arg in ("-V", "--version"):
            opts["version"] = True
        elif arg == "--json":
            opts["json"] = True
        elif arg == "--verbose":
            opts["verbose"] = True
            opts["quiet"] = False
        elif arg == "--quiet":
            opts["quiet"] = True
            opts["verbose"] = False
        elif arg == "--yes":
            opts["yes"] = True
        elif arg == "--no-config":
            opts["no_config"] = True
        elif arg in ("--config", "--cache-dir") or arg.startswith(
                ("--config=", "--cache-dir=")):
            if "=" in arg:
                flag, value = arg.split("=", 1)
            else:
                flag = arg
                if i + 1 >= len(argv):
                    return None, None, _problem(
                        EXIT_USAGE, "usage_error", f"{flag} requires a value",
                        f"Pass {flag} <value>; run `xdna --help` for global options.")
                i += 1
                value = argv[i]
            if not value:
                return None, None, _problem(
                    EXIT_USAGE, "usage_error", f"{flag} requires a non-empty value",
                    f"Pass {flag} <value>; run `xdna --help` for global options.")
            opts["config" if flag == "--config" else "cache_dir"] = value
        else:
            rest.append(arg)
        i += 1
    if opts["config"] is not None and opts["no_config"]:
        return None, None, _problem(
            EXIT_USAGE, "usage_error",
            "--config and --no-config cannot be used together",
            "Choose one of --config FILE or --no-config.")
    return opts, rest, None


def config_file_path(opts: dict, env: dict) -> Path | None:
    """Resolve the config file path (``None`` when --no-config)."""
    if opts.get("no_config"):
        return None
    if opts.get("config"):
        return Path(opts["config"]).expanduser()
    xdg = (env.get("XDG_CONFIG_HOME") or "").strip()
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path("~/.config").expanduser()
    return base / "xdna" / "config.json"


def _validate_port(value, source: str):
    if isinstance(value, bool):
        return None, "port must be an integer between 1 and 65535"
    try:
        port = int(str(value).strip()) if not isinstance(value, int) else value
    except (TypeError, ValueError):
        return None, f"{source} port {value!r} is not an integer"
    if not 1 <= port <= 65535:
        return None, f"{source} port {port} is outside 1..65535"
    return port, None


def _validate_models(value, source: str):
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None, f"{source} models is empty"
        items = [item.strip() for item in text.split(",")]
        if any(not item for item in items):
            return None, f"{source} models contains an empty alias"
        return ",".join(items), None
    if isinstance(value, list) and value and all(
            isinstance(item, str) and item.strip() for item in value):
        return ",".join(item.strip() for item in value), None
    return None, f"{source} models must be a comma-separated string or a non-empty list of strings"


def _validate_config_value(key: str, value):
    if key in ("model", "host", "cache_dir"):
        if not isinstance(value, str) or not value.strip():
            return None, f"config key {key!r} must be a non-empty string"
        return value.strip(), None
    if key == "backend":
        if value not in VALID_BACKENDS:
            return None, f"config key 'backend' must be one of {list(VALID_BACKENDS)}"
        return value, None
    if key == "port":
        return _validate_port(value, "config")
    if key == "models":
        return _validate_models(value, "config")
    if key == "log_level":
        if value not in VALID_LOG_LEVELS:
            return None, f"config key 'log_level' must be one of {list(VALID_LOG_LEVELS)}"
        return value, None
    if key == "log_format":
        if value not in VALID_LOG_FORMATS:
            return None, f"config key 'log_format' must be one of {list(VALID_LOG_FORMATS)}"
        return value, None
    if key in ("torch_compile", "verbose", "quiet"):
        if not isinstance(value, bool):
            return None, f"config key {key!r} must be a boolean"
        return value, None
    return None, f"unknown config key {key!r}"


def load_config_file(path: Path | None, explicit: bool) -> tuple[dict, UnifiedProblem | None]:
    """Read + validate the JSON config (missing default file -> empty dict)."""
    if path is None:
        return {}, None
    if not path.exists():
        if explicit:
            return {}, _problem(
                EXIT_CONFIG, "config_error", f"config file not found: {path}",
                "Create the file, pass an existing --config FILE, or use --no-config.")
        return {}, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return {}, _problem(
            EXIT_CONFIG, "config_error", f"cannot read config file {path}: {exc}",
            "Check the file permissions/path or use --no-config.")
    except ValueError as exc:
        return {}, _problem(
            EXIT_CONFIG, "config_error", f"config file {path} is not valid JSON: {exc}",
            "Fix the JSON syntax or use --no-config.")
    if not isinstance(raw, dict):
        return {}, _problem(
            EXIT_CONFIG, "config_error", f"config file {path} must contain a JSON object",
            "Use a top-level object of key/value pairs.")
    normalized: dict = {}
    for key, value in raw.items():
        if key not in CONFIG_KEYS:
            return {}, _problem(
                EXIT_CONFIG, "config_error",
                f"unknown config key {key!r} in {path}",
                f"Allowed keys: {', '.join(CONFIG_KEYS)}.")
        clean, err = _validate_config_value(key, value)
        if err:
            return {}, _problem(EXIT_CONFIG, "config_error", f"{path}: {err}",
                                f"Allowed values for {key!r} are documented in docs/cli.md.")
        normalized[key] = clean
    if normalized.get("verbose") and normalized.get("quiet"):
        return {}, _problem(
            EXIT_CONFIG, "config_error", f"{path}: 'verbose' and 'quiet' cannot both be true",
            "Enable at most one of verbose/quiet.")
    return normalized, None


def _env_value(env: dict, key: str):
    raw = env.get(ENV_KEYS[key])
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def resolve_settings(opts: dict, env: dict, config: dict):
    """Resolve effective settings and their sources in precedence order.

    Returns ``(settings, problem)`` where settings has ``values`` and
    ``sources`` dicts (plus trace-friendly keys). Flags are represented here by
    the unified global ``--cache-dir``; subcommand flags (`-m`, `-b`, `--host`,
    ``--port``, `--log-level`, `--log-format`) override the parser defaults
    derived from these resolved env values.
    """
    values: dict = {}
    sources: dict = {}
    for key in ("model", "backend", "host", "port", "models",
                "log_level", "log_format"):
        raw = _env_value(env, key)
        if raw is not None:
            if key == "backend" and raw not in VALID_BACKENDS:
                return None, _problem(
                    EXIT_CONFIG, "config_error",
                    f"invalid {ENV_KEYS[key]}={raw!r}",
                    f"Set {ENV_KEYS[key]} to one of {list(VALID_BACKENDS)}.")
            if key == "log_level" and raw not in VALID_LOG_LEVELS:
                return None, _problem(
                    EXIT_CONFIG, "config_error",
                    f"invalid {ENV_KEYS[key]}={raw!r}",
                    f"Set {ENV_KEYS[key]} to one of {list(VALID_LOG_LEVELS)}.")
            if key == "log_format" and raw not in VALID_LOG_FORMATS:
                return None, _problem(
                    EXIT_CONFIG, "config_error",
                    f"invalid {ENV_KEYS[key]}={raw!r}",
                    f"Set {ENV_KEYS[key]} to one of {list(VALID_LOG_FORMATS)}.")
            if key == "port":
                clean, err = _validate_port(raw, ENV_KEYS[key])
                if err:
                    return None, _problem(EXIT_CONFIG, "config_error", err,
                                          f"Set {ENV_KEYS[key]} to an integer 1..65535.")
                values[key] = clean
            elif key == "models":
                clean, err = _validate_models(raw, ENV_KEYS[key])
                if err:
                    return None, _problem(EXIT_CONFIG, "config_error", err,
                                          f"Set {ENV_KEYS[key]} to a comma-separated alias list.")
                values[key] = clean
            else:
                values[key] = raw
            sources[key] = "env"
        elif key in config:
            values[key] = config[key]
            sources[key] = "config"
        else:
            values[key] = None
            sources[key] = "default"

    if opts.get("cache_dir"):
        values["cache_dir"] = str(Path(opts["cache_dir"].strip()).expanduser())
        sources["cache_dir"] = "flag"
    elif env.get("XDNA_HOME"):
        values["cache_dir"] = env["XDNA_HOME"]
        sources["cache_dir"] = "env"
    else:
        xdg = (env.get("XDG_CACHE_HOME") or "").strip()
        if xdg and Path(xdg).is_absolute():
            values["cache_dir"] = os.path.join(xdg, "xdna-npu")  # noqa: PTH118 -- XDG path join mirrors engine/models.py (os.path string boundary)
            sources["cache_dir"] = "env"
        elif "cache_dir" in config:
            values["cache_dir"] = config["cache_dir"]
            sources["cache_dir"] = "config"
        else:
            values["cache_dir"] = None
            sources["cache_dir"] = "default"

    if env.get("XDNA_TORCH_COMPILE"):
        values["torch_compile"] = True
        sources["torch_compile"] = "env"
    elif "torch_compile" in config:
        values["torch_compile"] = config["torch_compile"]
        sources["torch_compile"] = "config"
    else:
        values["torch_compile"] = None
        sources["torch_compile"] = "default"

    if opts.get("verbose"):
        verbose, quiet, source = True, False, "flag"
    elif opts.get("quiet"):
        verbose, quiet, source = False, True, "flag"
    elif config.get("verbose") or config.get("quiet"):
        verbose = bool(config.get("verbose"))
        quiet = bool(config.get("quiet"))
        source = "config"
    else:
        verbose, quiet, source = False, False, "default"
    values["verbose"], values["quiet"] = verbose, quiet
    sources["verbose"] = sources["quiet"] = source
    return {"values": values, "sources": sources}, None


def apply_settings(settings: dict, env: dict) -> None:
    """Export resolved settings into ``env`` for the lazy engine import.

    Existing environment variables are never overwritten except by an explicit
    ``--cache-dir`` flag (flags > environment); an absent config value leaves
    the existing XDG default untouched. The diagnostics runner's models-dir
    override is deliberately not touched here.
    """
    values, sources = settings["values"], settings["sources"]
    for key, env_name in ENV_KEYS.items():
        value = values.get(key)
        if value is not None:
            env[env_name] = str(value)
    cache_source = sources.get("cache_dir")
    if cache_source == "flag":
        env["XDNA_HOME"] = values["cache_dir"]
    elif cache_source == "config":
        xdg = (env.get("XDG_CACHE_HOME") or "").strip()
        if not env.get("XDNA_HOME") and not (xdg and Path(xdg).is_absolute()):
            env["XDNA_HOME"] = values["cache_dir"]
    if sources.get("torch_compile") == "config" and values["torch_compile"] is True:
        if not env.get("XDNA_TORCH_COMPILE"):
            env["XDNA_TORCH_COMPILE"] = "1"


def config_trace(settings: dict, path: Path | None, disabled: bool) -> list[str]:
    """Verbose-only config-resolution trace lines (stderr)."""
    where = "(disabled)" if disabled else str(path)
    lines = [f"[xdna] config file: {where}"]
    values, sources = settings["values"], settings["sources"]
    for key in ("model", "backend", "host", "port", "models", "cache_dir",
                "log_level", "log_format", "torch_compile", "verbose", "quiet"):
        lines.append(f"[xdna] {key}={values.get(key)!r} ({sources.get(key, 'default')})")
    return lines


def _emit_problem(problem: UnifiedProblem, as_json: bool) -> int:
    if as_json:
        doc = {"error": {
            "type": problem.kind,
            "message": problem.message,
            "remediation": problem.remediation,
            "exit_code": problem.exit_code,
        }}
        print(json.dumps(doc), file=sys.stderr)
    else:
        print(f"error: {problem.message}", file=sys.stderr)
        if problem.remediation:
            print(f"remediation: {problem.remediation}", file=sys.stderr)
    return problem.exit_code


def _dispatch_diagnostic(command: str, args: list[str], as_json: bool) -> int:
    from . import cli as diagnostic_cli
    sub_argv = [command] + list(args)
    if as_json:
        sub_argv.append("--json")
    try:
        rc = diagnostic_cli.main(sub_argv)
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    return rc if isinstance(rc, int) else 0


def _dispatch_engine(command: str, args: list[str], as_json: bool) -> int:
    try:
        from engine import cli as engine_cli
    except ImportError as exc:
        problem = UnifiedProblem(
            EXIT_UNAVAILABLE, "dependency_unavailable",
            f"the engine subcommand '{command}' needs the [serve] extra: {exc}",
            "Install it with: pip install 'xdna-npu-toolkit[serve]'")
        return _emit_problem(problem, as_json)
    mapped = ENGINE_COMMANDS[command]
    sub_argv = [mapped] + list(args)
    if as_json:
        sub_argv.append("--json")
    try:
        rc = engine_cli.main(sub_argv)
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    return rc if isinstance(rc, int) else 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    opts, rest, problem = parse_global_args(raw)
    as_json = bool(opts and opts.get("json")) if opts else "--json" in raw
    if problem is not None:
        return _emit_problem(problem, as_json)
    if opts["version"]:
        if as_json:
            print(json.dumps({"name": "xdna", "version": __version__}))
        else:
            print(f"xdna {__version__}")
        return EXIT_OK
    if not rest:
        return _emit_problem(
            UnifiedProblem(EXIT_USAGE, "usage_error", "missing command",
                           "Run `xdna --help` for the unified command list."),
            as_json)
    if rest[0] in ("--help", "-h", "help"):
        print(format_help())
        return EXIT_OK
    command, args = rest[0], rest[1:]
    if command not in UNIFIED_COMMANDS and command not in ENGINE_COMMANDS:
        return _emit_problem(
            UnifiedProblem(
                EXIT_USAGE, "usage_error", f"unknown command '{command}'",
                "Run `xdna --help`; diagnostics and engine commands are listed there."),
            as_json)
    explicit_config = opts["config"] is not None
    path = config_file_path(opts, os.environ)
    config, problem = load_config_file(path, explicit=explicit_config)
    if problem is not None:
        return _emit_problem(problem, as_json)
    settings, problem = resolve_settings(opts, os.environ, config)
    if problem is not None:
        return _emit_problem(problem, as_json)
    apply_settings(settings, os.environ)
    values = settings["values"]
    if values["verbose"] and not values["quiet"]:
        for line in config_trace(settings, path, opts["no_config"]):
            print(line, file=sys.stderr)
    if as_json and command not in JSON_COMMANDS:
        return _emit_problem(
            UnifiedProblem(
                EXIT_USAGE, "json_unsupported",
                f"--json is not supported for '{command}'",
                "Omit --json; structured output is available for: "
                + ", ".join(sorted(JSON_COMMANDS)) + "."),
            as_json)
    if command == "setup" and opts["yes"] and "--yes" not in args:
        args = list(args) + ["--yes"]
    if command in DIAGNOSTIC_COMMANDS:
        return _dispatch_diagnostic(command, args, as_json)
    return _dispatch_engine(command, args, as_json)


if __name__ == "__main__":
    raise SystemExit(main())
