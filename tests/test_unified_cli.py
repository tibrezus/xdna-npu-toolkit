"""#210: unified `xdna` CLI surface, config precedence, errors and compatibility."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from engine import cli as engine_cli
from xdna_npu import __version__, cli as diagnostic_cli, unified

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for name in ("XDNA_EMBED_MODEL", "XDNA_EMBED_BACKEND", "XDNA_EMBED_HOST",
                 "XDNA_EMBED_PORT", "XDNA_EMBED_MODELS", "XDNA_EMBED_LOG_LEVEL",
                 "XDNA_EMBED_LOG_FORMAT", "XDNA_HOME", "XDG_CACHE_HOME",
                 "XDNA_TORCH_COMPILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "no-config"))


def _subcommands(parser: argparse.ArgumentParser) -> tuple:
    action = next(a for a in parser._actions
                  if isinstance(a, argparse._SubParsersAction))
    return tuple(action.choices)


# ─── basic surface / global flags ────────────────────────────────────────────

def test_version_help_and_no_command(capsys):
    assert unified.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"xdna {__version__}"
    assert unified.main(["--json", "--version"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "name": "xdna", "version": __version__}
    assert unified.main(["-V"]) == 0
    assert capsys.readouterr().out.strip() == f"xdna {__version__}"

    assert unified.main(["--help"]) == 0
    help_text = capsys.readouterr().out
    assert help_text.startswith("usage: xdna")
    for needle in ("doctor", "models", "serve", "embed", "--json",
                   "XDNA_EMBED_", "bert384 -> minilm", "qwen -> qwen3-0.6b",
                   "Exit codes: 0 ok", "xdna-npu", "xdna-embed"):
        assert needle in help_text, needle
    assert unified.main(["help"]) == 0
    assert capsys.readouterr().out.startswith("usage: xdna")

    assert unified.main([]) == unified.EXIT_USAGE
    err = capsys.readouterr().err
    assert "error: missing command" in err and "remediation:" in err


def test_unknown_command_is_structured_json_error(capsys):
    assert unified.main(["nope"]) == unified.EXIT_USAGE
    assert "unknown command 'nope'" in capsys.readouterr().err
    assert unified.main(["--json", "nope"]) == unified.EXIT_USAGE
    doc = json.loads(capsys.readouterr().err)
    assert doc["error"]["type"] == "usage_error"
    assert doc["error"]["exit_code"] == unified.EXIT_USAGE
    assert "xdna --help" in doc["error"]["remediation"]


def test_global_flags_are_accepted_before_or_after_the_subcommand(monkeypatch,
                                                                  capsys):
    seen = []

    def fake_main(argv):
        seen.append(list(argv))
        return 0

    monkeypatch.setattr(diagnostic_cli, "main", fake_main)
    assert unified.main(["doctor", "--json"]) == 0
    assert unified.main(["--json", "doctor"]) == 0
    assert seen == [["doctor", "--json"], ["doctor", "--json"]]
    capsys.readouterr()

    assert unified.main(["setup", "--yes"]) == 0
    assert unified.main(["--yes", "setup"]) == 0
    assert seen[-2:] == [["setup", "--yes"], ["setup", "--yes"]]

    # --yes is accepted globally as a no-op for non-setup commands
    assert unified.main(["detect", "--yes"]) == 0
    assert seen[-1] == ["detect"]

    # --verbose/--quiet are global and never forwarded
    assert unified.main(["doctor", "--verbose"]) == 0
    err = capsys.readouterr().err
    assert "[xdna] config file:" in err and "model=" in err
    assert seen[-1] == ["doctor"]
    assert unified.main(["--quiet", "doctor"]) == 0
    assert "[xdna] config file:" not in capsys.readouterr().err
    # last of verbose/quiet wins, config trace suppressed
    assert unified.main(["--verbose", "--quiet", "doctor"]) == 0
    assert "[xdna] config file:" not in capsys.readouterr().err
    assert unified.main(["--quiet", "--verbose", "doctor"]) == 0
    assert "[xdna] config file:" in capsys.readouterr().err


def test_double_dash_stops_global_flag_extraction():
    opts, rest, problem = unified.parse_global_args(["embed", "--", "--json"])
    assert problem is None and opts["json"] is False
    assert rest == ["embed", "--", "--json"]
    opts, rest, problem = unified.parse_global_args(
        ["--json", "--config=/tmp/cfg.json", "--cache-dir", "/tmp/cache", "doctor"])
    assert problem is None
    assert opts["json"] is True
    assert opts["config"] == "/tmp/cfg.json"
    assert opts["cache_dir"] == "/tmp/cache"
    assert rest == ["doctor"]


def test_missing_global_flag_value_and_conflicting_config_flags(capsys):
    for argv in (["--config"], ["--cache-dir"], ["--config="],
                 ["--cache-dir="]):
        rc = unified.main(argv)
        assert rc == unified.EXIT_USAGE, argv
        assert "requires" in capsys.readouterr().err
    rc = unified.main(["--json", "--config"])
    assert rc == unified.EXIT_USAGE
    doc = json.loads(capsys.readouterr().err)
    assert doc["error"]["type"] == "usage_error"
    rc = unified.main(["--config", "x.json", "--no-config"])
    assert rc == unified.EXIT_USAGE
    err = capsys.readouterr().err
    assert "--config and --no-config cannot be used together" in err


def test_json_on_unsupported_command_returns_structured_usage_error(
        monkeypatch, capsys):
    called = []
    monkeypatch.setattr(diagnostic_cli, "main", lambda argv: called.append(argv) or 0)
    rc = unified.main(["--json", "enable"])
    assert rc == unified.EXIT_USAGE
    assert called == []
    doc = json.loads(capsys.readouterr().err)
    assert doc["error"]["type"] == "json_unsupported"
    assert "models" in doc["error"]["remediation"]
    assert "enable" in doc["error"]["message"]


# ─── dispatch (diagnostics + lazy engine) ───────────────────────────────────

def test_engine_dispatch_maps_unified_names_and_json(monkeypatch, capsys):
    seen = []

    def fake_engine_main(argv):
        seen.append(list(argv))
        if argv and argv[0] == "models":
            raise SystemExit(0)
        return 7

    monkeypatch.setattr(engine_cli, "main", fake_engine_main)
    assert unified.main(["serve", "-m", "minilm"]) == 7
    assert unified.main(["server", "-m", "minilm"]) == 7
    assert seen[-2:] == [["server", "-m", "minilm"],
                         ["server", "-m", "minilm"]]
    assert unified.main(["--json", "models"]) == 0
    assert seen[-1] == ["models", "--json"]
    assert unified.main(["model-doctor", "--json"]) == 7
    assert seen[-1] == ["doctor", "--json"]
    assert unified.main(["--yes", "embed", "hello", "world"]) == 7
    assert seen[-1] == ["embed", "hello", "world"]
    capsys.readouterr()


def test_diagnostic_dispatch_catches_system_exit_and_appends_json(monkeypatch):
    seen = []

    def fake_main(argv):
        seen.append(list(argv))
        raise SystemExit(3)

    monkeypatch.setattr(diagnostic_cli, "main", fake_main)
    assert unified._dispatch_diagnostic("doctor", [], as_json=True) == 3
    assert seen == [["doctor", "--json"]]


def test_engine_import_error_is_a_structured_unavailable_error(monkeypatch, capsys):
    import engine
    monkeypatch.delattr(engine, "cli", raising=False)
    monkeypatch.setitem(sys.modules, "engine.cli", None)
    rc = unified.main(["models"])
    assert rc == unified.EXIT_UNAVAILABLE
    err = capsys.readouterr().err
    assert "error:" in err and "remediation:" in err
    assert "xdna-npu-toolkit[serve]" in err
    rc = unified.main(["--json", "models"])
    assert rc == unified.EXIT_UNAVAILABLE
    doc = json.loads(capsys.readouterr().err)
    assert doc["error"]["type"] == "dependency_unavailable"
    assert doc["error"]["exit_code"] == unified.EXIT_UNAVAILABLE


# ─── configuration file, environment and flags precedence ───────────────────

def _write_config(tmp_path: Path, obj) -> Path:
    path = tmp_path / "config.json"
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj),
                    encoding="utf-8")
    return path


def test_config_file_is_loaded_and_validated(tmp_path):
    path = _write_config(tmp_path, {
        "model": "cfg-model", "backend": "cpu", "host": "0.0.0.0",
        "port": 9100, "models": ["minilm", "bge-small"],
        "cache_dir": str(tmp_path / "cache"), "log_level": "debug",
        "log_format": "json", "torch_compile": True, "verbose": True,
    })
    cfg, problem = unified.load_config_file(path, explicit=True)
    assert problem is None
    assert cfg["model"] == "cfg-model"
    assert cfg["models"] == "minilm,bge-small"
    assert cfg["port"] == 9100 and cfg["torch_compile"] is True
    # missing default (non-explicit) is empty, missing explicit is an error
    assert unified.load_config_file(tmp_path / "absent.json", False) == ({}, None)
    _, problem = unified.load_config_file(tmp_path / "absent.json", True)
    assert problem.exit_code == unified.EXIT_CONFIG
    assert problem.kind == "config_error"
    assert unified.load_config_file(None, False) == ({}, None)


@pytest.mark.parametrize("raw,fragment", [
    ("{not json", "not valid JSON"),
    ("[]", "JSON object"),
    ({"unknown": 1}, "unknown config key"),
    ({"backend": "tpu"}, "backend"),
    ({"port": 70000}, "outside 1..65535"),
    ({"port": True}, "port must be an integer"),
    ({"models": []}, "models must be"),
    ({"log_level": "loud"}, "log_level"),
    ({"log_format": "xml"}, "log_format"),
    ({"cache_dir": ""}, "non-empty string"),
    ({"torch_compile": "yes"}, "boolean"),
    ({"verbose": True, "quiet": True}, "cannot both be true"),
])
def test_invalid_config_files_are_structured_errors(tmp_path, capsys, raw, fragment):
    path = _write_config(tmp_path, raw)
    rc = unified.main(["--json", "--config", str(path), "doctor"])
    assert rc == unified.EXIT_CONFIG
    doc = json.loads(capsys.readouterr().err)
    assert doc["error"]["type"] == "config_error"
    assert fragment in doc["error"]["message"], doc


def test_resolution_precedes_flags_env_config_defaults(tmp_path):
    cache_cfg = str(tmp_path / "cfg-cache")
    path = _write_config(tmp_path, {
        "model": "cfg-model", "backend": "cpu", "host": "0.0.0.0",
        "port": 9100, "models": "minilm", "cache_dir": cache_cfg,
        "log_level": "debug", "log_format": "json", "torch_compile": True,
    })
    cfg, problem = unified.load_config_file(path, explicit=True)
    assert problem is None
    opts = {"cache_dir": None, "verbose": False, "quiet": False,
            "config": str(path), "no_config": False}
    env = {}
    settings, problem = unified.resolve_settings(opts, env, cfg)
    assert problem is None
    values, sources = settings["values"], settings["sources"]
    assert values["model"] == "cfg-model" and sources["model"] == "config"
    assert values["backend"] == "cpu" and values["port"] == 9100
    assert values["cache_dir"] == cache_cfg and sources["cache_dir"] == "config"
    assert values["torch_compile"] is True and sources["torch_compile"] == "config"

    env = {
        "XDNA_EMBED_MODEL": " env-model ",
        "XDNA_EMBED_PORT": "9200",
        "XDNA_EMBED_BACKEND": "gpu",
        "XDNA_HOME": str(tmp_path / "env-cache"),
        "XDNA_TORCH_COMPILE": "1",
    }
    settings, problem = unified.resolve_settings(opts, env, cfg)
    assert problem is None
    values, sources = settings["values"], settings["sources"]
    assert values["model"] == "env-model" and sources["model"] == "env"
    assert values["backend"] == "gpu" and values["port"] == 9200
    assert values["host"] == "0.0.0.0" and sources["host"] == "config"
    assert values["cache_dir"] == str(tmp_path / "env-cache")
    assert sources["cache_dir"] == "env"
    assert values["torch_compile"] is True and sources["torch_compile"] == "env"

    flag_opts = dict(opts, cache_dir=str(tmp_path / "flag-cache"))
    settings, problem = unified.resolve_settings(flag_opts, env, cfg)
    assert problem is None
    assert settings["values"]["cache_dir"] == str(tmp_path / "flag-cache")
    assert settings["sources"]["cache_dir"] == "flag"

    # XDG_CACHE_HOME (absolute) outranks config; a relative one is ignored.
    xdg_env = {"XDG_CACHE_HOME": str(tmp_path / "xdg")}
    settings, _ = unified.resolve_settings(opts, xdg_env, cfg)
    assert settings["values"]["cache_dir"] == str(Path(tmp_path / "xdg") / "xdna-npu")
    assert settings["sources"]["cache_dir"] == "env"
    rel_env = {"XDG_CACHE_HOME": "relative/cache"}
    settings, _ = unified.resolve_settings(opts, rel_env, cfg)
    assert settings["values"]["cache_dir"] == cache_cfg
    assert settings["sources"]["cache_dir"] == "config"


@pytest.mark.parametrize("env,key", [
    ({"XDNA_EMBED_BACKEND": "mps"}, "XDNA_EMBED_BACKEND"),
    ({"XDNA_EMBED_LOG_LEVEL": "loud"}, "XDNA_EMBED_LOG_LEVEL"),
    ({"XDNA_EMBED_LOG_FORMAT": "xml"}, "XDNA_EMBED_LOG_FORMAT"),
    ({"XDNA_EMBED_PORT": "not-a-port"}, "XDNA_EMBED_PORT"),
    ({"XDNA_EMBED_PORT": "99999"}, "XDNA_EMBED_PORT"),
    ({"XDNA_EMBED_MODELS": ","}, "XDNA_EMBED_MODELS"),
])
def test_invalid_environment_values_are_structured_errors(monkeypatch, capsys,
                                                          env, key):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    rc = unified.main(["--json", "doctor"])
    assert rc == unified.EXIT_CONFIG
    doc = json.loads(capsys.readouterr().err)
    assert doc["error"]["type"] == "config_error"
    assert key in doc["error"]["message"]


def test_apply_settings_exports_config_without_overwriting_env(tmp_path):
    cfg = {"model": "cfg-model", "backend": "cpu", "host": "0.0.0.0",
           "port": 9100, "models": "minilm", "cache_dir": str(tmp_path / "cfg-cache"),
           "log_level": "debug", "log_format": "json", "torch_compile": True}
    opts = {"cache_dir": None}
    settings, _ = unified.resolve_settings(opts, {}, cfg)
    env = {}
    unified.apply_settings(settings, env)
    assert env["XDNA_EMBED_MODEL"] == "cfg-model"
    assert env["XDNA_EMBED_BACKEND"] == "cpu"
    assert env["XDNA_EMBED_HOST"] == "0.0.0.0"
    assert env["XDNA_EMBED_PORT"] == "9100"
    assert env["XDNA_EMBED_MODELS"] == "minilm"
    assert env["XDNA_EMBED_LOG_LEVEL"] == "debug"
    assert env["XDNA_EMBED_LOG_FORMAT"] == "json"
    assert env["XDNA_HOME"] == str(tmp_path / "cfg-cache")
    assert env["XDNA_TORCH_COMPILE"] == "1"
    # Existing environment is never overwritten by config ...
    env2 = {"XDNA_EMBED_MODEL": "env-model", "XDNA_HOME": "/env/cache",
            "XDNA_TORCH_COMPILE": "0"}
    settings2, _ = unified.resolve_settings(opts, env2, cfg)
    unified.apply_settings(settings2, env2)
    assert env2["XDNA_EMBED_MODEL"] == "env-model"
    assert env2["XDNA_HOME"] == "/env/cache"
    assert env2["XDNA_TORCH_COMPILE"] == "0"
    # ... except an explicit --cache-dir flag (flags > environment).
    flag_opts = {"cache_dir": str(tmp_path / "flag-cache")}
    settings3, _ = unified.resolve_settings(flag_opts, env2, cfg)
    unified.apply_settings(settings3, env2)
    assert env2["XDNA_HOME"] == str(tmp_path / "flag-cache")


def test_engine_parser_defaults_come_from_env_and_flags_override(monkeypatch):
    monkeypatch.setenv("XDNA_EMBED_MODEL", "env-model")
    monkeypatch.setenv("XDNA_EMBED_BACKEND", "cpu")
    monkeypatch.setenv("XDNA_EMBED_HOST", "0.0.0.0")
    monkeypatch.setenv("XDNA_EMBED_PORT", "9300")
    monkeypatch.setenv("XDNA_EMBED_MODELS", "minilm,bge-small")
    monkeypatch.setenv("XDNA_EMBED_LOG_LEVEL", "warning")
    monkeypatch.setenv("XDNA_EMBED_LOG_FORMAT", "json")
    parser = engine_cli.build_parser()
    server = parser.parse_args(["server"])
    assert (server.model, server.backend, server.host, server.port) == (
        "env-model", "cpu", "0.0.0.0", 9300)
    assert server.models == "minilm,bge-small"
    assert (server.log_level, server.log_format) == ("warning", "json")
    embed = parser.parse_args(["embed"])
    assert (embed.model, embed.backend) == ("env-model", "cpu")
    bench = parser.parse_args(["bench"])
    assert (bench.model, bench.backend) == ("env-model", "cpu")
    override = parser.parse_args([
        "server", "-m", "flag-model", "-b", "npu", "--host", "127.0.0.1",
        "--port", "8081", "--models", "other", "--log-level", "debug",
        "--log-format", "text"])
    assert (override.model, override.backend, override.host, override.port) == (
        "flag-model", "npu", "127.0.0.1", 8081)
    assert override.models == "other"
    assert (override.log_level, override.log_format) == ("debug", "text")
    # invalid environment values fall back to the command defaults
    monkeypatch.setenv("XDNA_EMBED_BACKEND", "mps")
    monkeypatch.setenv("XDNA_EMBED_PORT", "nope")
    monkeypatch.setenv("XDNA_EMBED_LOG_LEVEL", "loud")
    monkeypatch.setenv("XDNA_EMBED_LOG_FORMAT", "xml")
    parser = engine_cli.build_parser()
    fallback = parser.parse_args(["server"])
    assert fallback.backend == "auto" and fallback.port == 8080
    assert fallback.log_level == "info" and fallback.log_format == "text"


def test_configured_main_returns_config_errors_json(monkeypatch, capsys, tmp_path):
    bad = _write_config(tmp_path, {"backend": "nope"})
    assert unified.main(["--json", "--config", str(bad), "doctor"]) == unified.EXIT_CONFIG
    doc = json.loads(capsys.readouterr().err)
    assert doc["error"]["type"] == "config_error"
    # --no-config ignores a bad default file
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "xdna").mkdir()
    (tmp_path / "xdna" / "config.json").write_text("{broken", encoding="utf-8")
    seen = []
    monkeypatch.setattr(diagnostic_cli, "main", lambda argv: seen.append(argv) or 0)
    assert unified.main(["--no-config", "doctor"]) == 0
    assert seen == [["doctor"]]


# ─── compatibility and drift pins ───────────────────────────────────────────

def test_legacy_commands_and_version_strings_stay_unchanged(capsys):
    assert diagnostic_cli.build_parser().prog == "xdna-npu"
    assert engine_cli.build_parser().prog == "xdna-embed"
    with pytest.raises(SystemExit) as exc:
        diagnostic_cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"xdna-npu {__version__}"
    with pytest.raises(SystemExit) as exc:
        engine_cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"xdna-embed {__version__}"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for entry in ('xdna = "xdna_npu.unified:main"',
                  'xdna-npu = "xdna_npu.cli:main"',
                  'xdna-embed = "engine.cli:main"'):
        assert entry in pyproject


def test_unified_metadata_matches_the_real_parsers():
    from engine import server as engine_server
    from engine import backends as engine_backends
    assert set(unified.VALID_BACKENDS) == set(engine_backends.BACKENDS)
    assert set(unified.VALID_LOG_LEVELS) == set(engine_server.LOG_LEVELS)
    assert tuple(unified.VALID_LOG_FORMATS) == tuple(engine_server.LOG_FORMATS)
    assert unified.LEGACY_COMMANDS["xdna-npu"] == _subcommands(
        diagnostic_cli.build_parser())
    assert unified.LEGACY_COMMANDS["xdna-embed"] == _subcommands(
        engine_cli.build_parser())
    assert set(unified.UNIFIED_COMMANDS) == set(
        unified.DIAGNOSTIC_COMMANDS) | {
        name for name in unified.ENGINE_COMMANDS
        if name != "server"}
    # every JSON-capable command really accepts --json on its parser
    for name in sorted(unified.JSON_COMMANDS):
        if name in unified.LEGACY_COMMANDS["xdna-npu"]:
            diagnostic_cli.build_parser().parse_args([name, "--json"])
        else:
            mapped = unified.ENGINE_COMMANDS[name]
            argv = [mapped, "--json"]
            if mapped == "prepare":
                argv = [mapped, "minilm", "--json"]
            engine_cli.build_parser().parse_args(argv)
