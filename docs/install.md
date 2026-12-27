# Install

`xdna-npu-toolkit` ships a dependency-free diagnostics CLI (`xdna` / legacy
`xdna-npu`) and an optional embedding engine (`[serve]`, invoked via `xdna
embed|serve|models|…` or legacy `xdna-embed`).

## Recommended: PyPI in an isolated environment

```bash
# diagnostics only (stdlib-only at runtime)
pipx install xdna-npu-toolkit

# diagnostics + embedding engine
pipx install 'xdna-npu-toolkit[serve]'

xdna --version
```

`uv tool install` works the same way. Python `>=3.9` is the declared floor
(CI also runs the suite on 3.9); for NPU inference you also need `pyxrt`
(from the Arch `xrt` package) and the `mlir-aie` / `llvm-aie` toolchain — the
published container carries the pinned matched set (see
[deployment.md](deployment.md)).

## Released-artifact installer

`install.sh` downloads the pinned PyPI wheel, verifies its SHA-256 from the
PyPI metadata, creates an isolated venv, and writes `xdna`, `xdna-npu` and
`xdna-embed` shims under `--prefix DIR/bin` (default
`~/.local/share/xdna-npu-toolkit`):

```bash
curl -fsSL https://raw.githubusercontent.com/tibrezus/xdna-npu-toolkit/main/install.sh | bash
# options: --version v0.1.0  --with-engine  --prefix DIR  --uninstall  --dev
```

## Package managers and containers

- **Debian package** — `python3 packaging/deb/build_deb.py` writes
  `dist/xdna-npu-toolkit_<version>_all.deb` (stdlib builder; depends on
  `python3` and `python3-numpy`).
- **AUR** — `packaging/aur/PKGBUILD` builds the wheel and installs it via
  `python -m installer`; `serve` extras are listed as optdepends.
- **Diagnostics container** — `containers/cli/Dockerfile`; smoke with
  `docker compose -f containers/cli/docker-compose.yml run --rm cli probe`.
- **Official NPU stack / serving images** —
  `ghcr.io/tibrezus/xdna-npu-stack:<version>` and
  `ghcr.io/tibrezus/xdna-embed:<version>` (pinned XRT stack, provenance/SBOM);
  copy-paste runbook: [`containers/npu-stack/README.md`](../containers/npu-stack/README.md).

## Development checkout

```bash
git clone https://github.com/tibrezus/xdna-npu-toolkit
cd xdna-npu-toolkit
python3 -m xdna_npu.unified setup
```

For the engine in a checkout: `pip install -e '.[serve]'`, then `xdna models`.
Host requirements: an AMD XDNA NPU with the `amdxdna` kernel driver
(mainline >= 6.11, best on 7.x), `/dev/accel/accel0`, and unlimited memlock
(`xdna setup` diagnoses/fixes memlock and power mode). The compatibility
matrix is in [`compatibility.md`](compatibility.md).

See also: [quickstart.md](quickstart.md), [cli.md](cli.md),
[troubleshooting.md](troubleshooting.md).
