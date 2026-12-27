"""#211: task-oriented docs map + quick-start snippet drift/smoke checks."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

from engine import cli as engine_cli
from xdna_npu import __version__, cli as diagnostic_cli, unified

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
QUICKSTART = ROOT / "docs" / "quickstart.md"
PAGES = (
    "install.md", "quickstart.md", "deployment.md", "troubleshooting.md",
    "api-reference.md", "compatibility.md", "background.md", "cli.md",
    "README.md",
)


def _shell_lines(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    in_block = False
    lang = ""
    buf = ""
    block_lang = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_block:
                in_block = True
                lang = stripped[3:].strip()
            else:
                if buf:
                    yield block_lang, buf
                    buf = ""
                in_block = False
            continue
        if not in_block or lang not in ("bash", "sh", "shell"):
            continue
        block_lang = lang
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
            continue
        if buf:
            buf += line
            yield block_lang, buf
            buf = ""
        elif stripped:
            yield lang, line


def _validate_command(argv: list[str]) -> None:
    tokens = list(argv)
    while tokens and "=" in tokens[0] and not tokens[0].startswith("-"):
        tokens.pop(0)
    if not tokens:
        return
    if tokens[0] == "sudo":
        tokens = tokens[1:]
    if not tokens:
        return
    if tokens[0] == "python3" and len(tokens) >= 3 and tokens[1] == "-m" \
            and tokens[2] == "xdna_npu.unified":
        _validate_unified(tokens[3:])
        return
    if tokens[0] == "xdna":
        _validate_unified(tokens[1:])
    elif tokens[0] == "xdna-npu":
        diagnostic_cli.build_parser().parse_args(tokens[1:])
    elif tokens[0] == "xdna-embed":
        engine_cli.build_parser().parse_args(tokens[1:])


def _validate_unified(raw: list[str]) -> None:
    opts, rest, problem = unified.parse_global_args(raw)
    assert problem is None, (raw, problem)
    if opts["version"] or not rest or rest[0] in ("help", "--help", "-h"):
        return
    command, args = rest[0], rest[1:]
    assert command in unified.UNIFIED_COMMANDS or command in unified.ENGINE_COMMANDS, (
        raw, command)
    if opts["json"]:
        assert command in unified.JSON_COMMANDS, raw
    if command in unified.DIAGNOSTIC_COMMANDS:
        diagnostic_cli.build_parser().parse_args([command, *args])
    else:
        mapped = unified.ENGINE_COMMANDS[command]
        engine_cli.build_parser().parse_args([mapped, *args])


def test_quickstart_commands_parse_against_the_real_cli_parsers():
    checked = 0
    sources = (README, QUICKSTART, ROOT / "docs" / "install.md",
               ROOT / "docs" / "troubleshooting.md")
    for source in sources:
        for _lang, line in _shell_lines(source):
            try:
                tokens = shlex.split(line, comments=True)
            except ValueError:
                continue
            if not tokens:
                continue
            first = tokens[0]
            if first not in ("xdna", "xdna-npu", "xdna-embed", "sudo", "python3"):
                continue
            try:
                _validate_command(tokens)
            except SystemExit as exc:
                raise AssertionError(
                    f"quick-start command drifted in {source.name}: {line!r}") from exc
            if first != "python3":
                checked += 1
    assert checked >= 10, f"too few quick-start commands checked ({checked})"
    # The explicit key snippets must be present in quickstart.md.
    qs = QUICKSTART.read_text(encoding="utf-8")
    for needle in ("xdna setup", "xdna doctor --json",
                   "xdna diagnostics --output diagnostics.json",
                   "xdna models", "xdna prepare minilm",
                   "xdna embed -m minilm -b npu", "xdna serve -m minilm",
                   "/health?deep=1", f"xdna-embed:{__version__}"):
        assert needle in qs, needle


def test_readme_top_has_three_copy_paste_quick_starts_and_links():
    text = README.read_text(encoding="utf-8")
    d = text.index("### Diagnostics")
    e = text.index("### Embeddings")
    s = text.index("### Serving")
    assert d < e < s
    what = text.index("## What it does")
    assert s < what, "quick starts must precede the feature table/background"
    for needle in ("### Diagnostics", "### Embeddings", "### Serving",
                   "pipx install xdna-npu-toolkit",
                   "pipx install 'xdna-npu-toolkit[serve]'",
                   "xdna diagnostics --output diagnostics.json",
                   "ghcr.io/tibrezus/xdna-embed:",
                   "docs/install.md", "docs/quickstart.md",
                   "docs/deployment.md", "docs/troubleshooting.md",
                   "docs/api-reference.md", "docs/compatibility.md",
                   "docs/background.md", "docs/README.md",
                   "docs/openapi.yaml", "docs/cli.md"):
        assert needle in text, needle
    for page in PAGES:
        assert (ROOT / "docs" / page).is_file(), page


def test_docs_map_and_support_template_exist_and_background_moved():
    index = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    for page in ("install.md", "quickstart.md", "deployment.md",
                 "troubleshooting.md", "api-reference.md",
                 "compatibility.md", "background.md", "cli.md"):
        assert page in index, page
    bg = (ROOT / "docs" / "background.md").read_text(encoding="utf-8")
    assert "spatial dataflow accelerator" in bg
    assert "FastFlowLM" in bg and "Radeon 780M" in bg
    assert "Measurement history" in bg
    readme = README.read_text(encoding="utf-8")
    assert "four proprietary layers" not in readme, (
        "the long LLM feasibility essay should live in docs/background.md")
    assert (ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.md").is_file()


def test_quickstart_smoke_runs_the_unified_cli_help_and_version():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    for args in (["--version"], ["--help"]):
        proc = subprocess.run(
            [sys.executable, "-m", "xdna_npu.unified", *args],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(
        [sys.executable, "-m", "xdna_npu.unified", "--version"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert proc.stdout.strip() == f"xdna {__version__}"
    proc = subprocess.run(
        [sys.executable, "-m", "xdna_npu.unified", "diagnostics", "--help"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "usage: xdna-npu diagnostics" in proc.stdout
