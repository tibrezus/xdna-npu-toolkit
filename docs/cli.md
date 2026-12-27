# `xdna` CLI

`xdna` is the unified primary CLI for diagnostics and the embedding engine.
The existing `xdna-npu` and `xdna-embed` commands are unchanged compatibility
aliases; both continue to work exactly as before.

```bash
xdna doctor                     # hardware diagnostics + feasibility verdict
xdna setup --dry-run            # guided enablement plan (no changes)
xdna probe --json               # live probes + recorded capability facts
xdna models                     # model weights/kernels readiness
xdna prepare minilm             # download/verify weights + published kernels
xdna embed -m minilm -b npu "a dog runs"
xdna serve -m minilm -b npu --port 8080
xdna bench -m minilm -b all
xdna model-doctor               # device stack vs model-artifact diagnosis
```

The engine must be installed for `embed`, `serve`, `models`, `prepare`,
`bench`, `compile`, `list`, `info`, `model-doctor` and `selftest`:

```bash
pipx install 'xdna-npu-toolkit[serve]'
```

If the `[serve]` extra is absent, an engine subcommand exits with code `3` and
prints a remediation message instead of a traceback. Diagnostics commands work
with the dependency-free base install.

## Commands

Diagnostics: `doctor`, `detect`, `validate`, `setup`, `enable`, `probe`,
`status`, `embed-check`, `embed-setup`, `embed-status`, `embed-export`,
`embed-run`.

Engine: `embed`, `serve` (alias `server`), `bench`, `compile`, `list`, `info`,
`models`, `prepare`, `model-doctor`, `selftest`.

`xdna model-doctor` maps to the engine's `doctor` (device-stack/model-artifact
diagnosis); `xdna doctor` remains the hardware/feasibility diagnostic.

## Global options

Accepted before or after the subcommand:

| Option | Meaning |
|---|---|
| `-V`, `--version` | print `xdna <version>` (with `--json`: `{"name":"xdna","version":...}`) |
| `--json` | machine-readable output where the command supports it; unified errors are JSON objects |
| `--verbose` | print resolved configuration settings and their sources to stderr |
| `--quiet` | suppress non-error unified messages |
| `--yes` | apply actions without prompting (`xdna setup`) |
| `--config FILE` | use FILE as the JSON configuration |
| `--no-config` | ignore all configuration files |
| `--cache-dir DIR` | override the model/kernel cache root (exported as `XDNA_HOME`) |

`--` stops global-option parsing so positional text beginning with `-` reaches
the subcommand unchanged.

### JSON output and exit codes

| Exit code | Meaning |
|---|---|
| `0` | success |
| `1` | command failure (diagnostic FAIL, failed setup, etc.) |
| `2` | usage error (unknown command, bad global flag, unsupported `--json`) |
| `3` | optional dependency unavailable (engine `[serve]` extra missing) |
| `4` | configuration error (bad config file or invalid environment value) |

Unified errors go to stderr as `error: ...` + `remediation: ...`; with `--json`
they are one JSON object:
`{"error":{"type":...,"message":...,"remediation":...,"exit_code":...}}`.
Structured JSON output is supported by `doctor`, `detect`, `validate`, `setup`,
`probe`, `bench`, `models`, `prepare`, `model-doctor`, and `selftest`.
`--json` on a command without structured output exits `2` with a JSON error
that lists the supported commands.

## Configuration precedence

**Flags > environment (`XDNA_EMBED_*` / legacy variables) > config file > XDG
defaults.**

The default config file is `$XDG_CONFIG_HOME/xdna/config.json` (falling back to
`~/.config/xdna/config.json` when `XDG_CONFIG_HOME` is empty or relative); use
`--config FILE` to select another path or `--no-config` to ignore it. The file
is a JSON object with any of these keys:

```json
{
  "model": "minilm",
  "backend": "npu",
  "host": "127.0.0.1",
  "port": 8080,
  "models": "minilm",
  "cache_dir": "~/.cache/xdna-npu",
  "log_level": "info",
  "log_format": "json",
  "torch_compile": false,
  "verbose": false,
  "quiet": false
}
```

- `model`, `backend`, `host`, `port`, `models`, `log_level`, `log_format`
  provide defaults for the engine CLI (`serve`/`embed`/`bench`); explicit
  flags on those commands (`-m`, `-b`, `--host`, `--port`, `--models`,
  `--log-level`, `--log-format`) override both environment and config.
- `cache_dir` maps to the legacy `XDNA_HOME` cache root; an existing
  `XDNA_HOME` or an absolute `XDG_CACHE_HOME` in the environment wins over the
  config (only `--cache-dir` outranks the environment). With no setting, the
  XDG default `$XDG_CACHE_HOME/xdna-npu` (usually `~/.cache/xdna-npu`) is used.
- `torch_compile: true` sets `XDNA_TORCH_COMPILE=1` unless the environment
  already sets it; explicit `--compile`/`--no-compile` flags still win.
- Environment overrides (`XDNA_EMBED_*`) remain compatible with the systemd and
  compose presets in `docs/deployment.md`: `XDNA_EMBED_MODEL`,
  `XDNA_EMBED_BACKEND`, `XDNA_EMBED_HOST`, `XDNA_EMBED_PORT`,
  `XDNA_EMBED_MODELS`, `XDNA_EMBED_LOG_LEVEL`, `XDNA_EMBED_LOG_FORMAT`.
  Legacy `XDNA_HOME`, `XDNA_GEMM_ROOT`, `XDNA_TORCH_COMPILE`,
  `XDG_CACHE_HOME` and `XDNA_MODELS_DIR` keep their existing meanings
  (ADR-0003).

## Recommended model aliases

Use one recommended alias per shipped family as the default deployment choice
(`bert384 -> minilm`, `qwen -> qwen3-0.6b`):

| family | recommended alias | notes |
|---|---|---|
| `bert384` | `minilm` | any BERT-384 alias (`bge-small`, `e5-small`, …) shares the compiled kernels |
| `qwen` | `qwen3-0.6b` | last-token pooling, own compiled kernel family |

Custom BERT-class encoders compiled with `xdna compile <hf-id>` become their
own compiled family; keep its alias stable in config.

## Legacy entry points

`xdna-npu` and `xdna-embed` are installed alongside `xdna` and are unchanged.
Their `--version` strings remain `xdna-npu <version>` and
`xdna-embed <version>`. Use them in existing scripts; new documentation and
examples should use `xdna`.

## Shell completions and man pages

Generated completion scripts and man pages are committed:

- `completions/xdna.bash`, `completions/xdna.zsh`, `completions/xdna.fish`
- `docs/man/xdna.1`, `docs/man/xdna-npu.1`, `docs/man/xdna-embed.1`

Install them from a source checkout:

```bash
# bash
mkdir -p ~/.local/share/bash-completion/completions
cp completions/xdna.bash ~/.local/share/bash-completion/completions/xdna
# zsh
mkdir -p ~/.zsh/completions
cp completions/xdna.zsh ~/.zsh/completions/_xdna
# fish
mkdir -p ~/.config/fish/completions
cp completions/xdna.fish ~/.config/fish/completions/xdna.fish
# man pages
sudo cp docs/man/xdna.1 /usr/local/share/man/man1/
```

They are regenerated from `xdna_npu/unified.py` with
`python scripts/gen_cli_docs.py`; `python scripts/gen_cli_docs.py --check`
(also run by `tests/test_cli_docs.py`) fails on drift.
