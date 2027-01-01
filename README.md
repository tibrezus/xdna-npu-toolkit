# xdna-npu-toolkit

**Detect, validate, enable and assess the AMD XDNA NPU on Linux — and embed text
with it.** The diagnostics are dependency-free (stdlib Python ≥3.9 — the
project's declared floor; on 3.8 the engine CLI dies at `argparse
.BooleanOptionalAction`). The bundled
engine needs `pip install '.[serve]'`, plus `pyxrt` and the `mlir-aie`
(IRON) wheels to run on the NPU itself. The unified `xdna` command is the
primary CLI; `xdna-npu` and `xdna-embed` remain compatibility aliases (see
[`docs/cli.md`](docs/cli.md)).

This toolkit answers the question every Ryzen-AI laptop owner eventually asks:
*"Can I run LLMs on my NPU on Linux?"* It gives a **machine-specific, evidence-based
verdict** by reading the live AIE tile-array geometry straight from the `amdxdna`
driver — and it fixes the two common blockers that keep a stock NPU from being usable
at all (the memlock limit and the NPU power mode).

It does **not** run LLMs. On XDNA 1 (Phoenix / Hawk Point, e.g. the Ryzen 7 7840HS) no
open tool *can* — see [Why can't I run LLMs on my XDNA 1 NPU?](#why-cant-i-run-llms-on-my-xdna-1-npu)
below. This toolkit is the honest, working layer *underneath* that: it gets the NPU
fully enabled and tells you exactly what is and isn't possible on your silicon.

## Quick starts

One copy-paste path per intent; deeper task pages are linked below each block.

### Diagnostics

```bash
pipx install xdna-npu-toolkit
xdna setup
xdna doctor --json
xdna diagnostics --output diagnostics.json
```

`xdna setup` plans/fixes memlock and power mode (asks before root; `--dry-run`,
`--yes`, `--json`). `xdna diagnostics` writes the redacted support bundle for
[bug reports](.github/ISSUE_TEMPLATE/bug_report.md). See
[install.md](docs/install.md) and [troubleshooting.md](docs/troubleshooting.md).

### Embeddings

```bash
pipx install 'xdna-npu-toolkit[serve]'
xdna models
xdna prepare minilm
xdna embed -m minilm -b npu "a dog runs in the park"
```

Recommended alias per family: `bert384 -> minilm`, `qwen -> qwen3-0.6b`. See
[quickstart.md](docs/quickstart.md), [cli.md](docs/cli.md) and
[engine/README.md](engine/README.md).

### Serving

```bash
docker volume create xdna-npu-cache
docker run --rm -v xdna-npu-cache:/cache \
  ghcr.io/tibrezus/xdna-embed:0.1.0 xdna-embed prepare minilm
docker run --rm -p 127.0.0.1:8080:8080 \
  --device /dev/accel/accel0 --ulimit memlock=-1:-1 \
  -v xdna-npu-cache:/cache \
  ghcr.io/tibrezus/xdna-embed:0.1.0
curl -fsS 'http://127.0.0.1:8080/health?deep=1'
```

Local install: `xdna serve -m minilm -b npu --port 8080`. Systemd/compose
profiles, reverse-proxy TLS/auth, readiness (`/readyz`) and monitoring are in
[deployment.md](docs/deployment.md); the HTTP contract is
[api-reference.md](docs/api-reference.md) / [openapi.yaml](docs/openapi.yaml).

More: [docs/README.md](docs/README.md) (docs map),
[compatibility.md](docs/compatibility.md) (supported distro/kernel/XRT/Python/
mlir-aie/firmware/XDNA matrix), [background.md](docs/background.md) (LLM
feasibility and measurement-history pointers), and the
[wiki](https://github.com/tibrezus/xdna-npu-toolkit/wiki).

---

## What it does

| Command | What it does | Needs root? |
|---|---|---|
| `xdna doctor` | Full hardware detection + stack validation + feasibility verdict (the main command) | no |
| `xdna detect` | NPU hardware detection (PCI, driver, firmware, live AIE cols/rows) | no |
| `xdna validate` | Stack checks (kernel driver, device node, firmware, XRT, plugin, memlock) | no |
| `xdna setup` | Guided enablement: plans required fixes, asks before root, verifies the result (`--dry-run`, `--yes`, `--json`) | only if fixes needed |
| `xdna enable` | Install the memlock drop-in + set NPU power mode to performance | **yes** |
| `xdna embed-check` | Probe whether the AMD VitisAI EP initializes on the XDNA 1 NPU | no |
| `xdna embed-setup` | Install the AMD VitisAI stack (onnxruntime-vitisai, voe, dynamic-dispatch) | no |
| `xdna embed-status` | Embedding-runner readiness (NPU stack + custom-op lib) | no |
| `xdna embed-export` | Export a HF embedding model to ONNX (CPU reference path) | no |
| `xdna embed-run` | Run an embedding model (NPU compiled, or CPU reference) | no |
| `xdna probe` | Live probes for this box (device/AIE/firmware/memlock) + recorded capability facts for the detected generation; `--json` says what could not run and why. Matrix: [`docs/capability-matrix.md`](docs/capability-matrix.md) | no |
| Kernel library | Measured kernels (shape, dtype, rate, cos, record evidence) + pinned xclbin artifacts: [`docs/kernel-library.md`](docs/kernel-library.md) | no |
| `xdna status` | One-line machine-readable status | no |

The legacy `xdna-npu` commands remain aliases with unchanged behaviour. The
**engine** commands (`xdna embed`, `xdna serve`, `xdna models`, `xdna prepare`,
`xdna bench`, …) are the other half of the unified surface — see
[Run embeddings with `xdna`](#run-embeddings-with-xdna) below.

`doctor`, `detect`, `validate` and `status` issue the `DRM_IOCTL_AMDXDNA_GET_INFO`
ioctl directly to `/dev/accel/accelN` to read the **live** AIE metadata (columns,
rows, AIE generation) and firmware version. This is a *metadata-only* query — it does
not allocate DMA buffers — so it works for any user with access to the device node,
with no raised memlock limit and no root.

## Installation

Install the released package from PyPI in an isolated environment:

```bash
pipx install xdna-npu-toolkit   # or: uv tool install xdna-npu-toolkit
xdna setup
```

`xdna setup` detects the NPU, prints the exact remediation plan (memlock
drop-in, power mode, or a container recommendation for a mismatched XRT stack),
asks before any root action, and verifies the post-state (`--dry-run` to inspect
the plan without changing anything, `--yes` for automation, `--json` for
machine-readable output). `xdna-npu setup` remains the compatibility alias.

For the embedding engine:

```bash
pipx install 'xdna-npu-toolkit[serve]'
xdna models
```

Or use the released-artifact installer (installs the pinned PyPI wheel into an
isolated venv under `~/.local/share/xdna-npu-toolkit` and writes `xdna`,
`xdna-npu` and `xdna-embed` shims):

```bash
curl -fsSL https://raw.githubusercontent.com/tibrezus/xdna-npu-toolkit/main/install.sh | bash
# options: --version v0.1.0  --with-engine  --prefix DIR  --uninstall  --dev
```

For **development only**, clone the source and run it directly:

```bash
git clone https://github.com/tibrezus/xdna-npu-toolkit
cd xdna-npu-toolkit
python3 -m xdna_npu.unified setup
```

### Packaging (`.deb`, AUR, end-user container)

Three distribution artifacts live under `packaging/` and `containers/`, each
installing the same three console scripts (`xdna`, `xdna-npu`, `xdna-embed`)
declared in `pyproject.toml`:

- **`.deb`** — `python3 packaging/deb/build_deb.py` writes
  `dist/xdna-npu-toolkit_<version>_all.deb` with stdlib only (no dpkg-deb
  needed to build). Depends `python3` + `python3-numpy`; the full embedding
  extra is a pip/optdepends concern (`pip install 'xdna-npu-toolkit[serve]'`).
- **AUR** — `packaging/aur/PKGBUILD` (builds the wheel, installs via
  `python -m installer`, lists the `serve` extras as optdepends).
- **End-user container** — `containers/cli/Dockerfile` (+ compose): diagnostics
  by default, `--build-arg EXTRAS='[serve]'` adds the embedding engine.
  `docker compose -f containers/cli/docker-compose.yml run --rm cli probe`.
- **Official NPU stack / serving images** — the release workflow publishes
  `ghcr.io/<owner>/xdna-npu-stack:<version>` and
  `ghcr.io/<owner>/xdna-embed:<version>` with the pinned XRT stack and
  provenance/SBOM. Pull them instead of building locally:
  [`containers/npu-stack/README.md`](containers/npu-stack/README.md) covers
  cache preparation, `/dev/accel` + memlock requirements, and the local-build
  contributor path.

`tests/test_packaging_artifacts.py` builds the `.deb`, parses it back, and
smokes both extracted console scripts (`--help`) on every CI run; the PKGBUILD
and container files are checked against the same single version/package/script
homes.

**Releases** are tag-driven: pushing `vX.Y.Z` runs
[`release.yml`](.github/workflows/release.yml), which validates the tag against
`xdna_npu.__version__`, builds and attests the sdist/wheel/`.deb` +
`SHA256SUMS`, publishes to PyPI via Trusted Publishing, creates the GitHub
Release, and pushes `ghcr.io/<owner>/xdna-npu-cli`, `xdna-npu-stack` and
`xdna-embed` with OCI provenance, SBOM and immutable version/digest references.
See [`RELEASING.md`](RELEASING.md) for the one-time PyPI/Environment setup,
cutting a release, verification commands, and rollback. Project governance:
[`CHANGELOG.md`](CHANGELOG.md) (release notes, verified for every tag),
[`SECURITY.md`](SECURITY.md) (reporting + scheduled pip-audit/Trivy scanning),
and [`CONTRIBUTING.md`](CONTRIBUTING.md) (branch-based workflow and local checks).

## Example output

On a **Ryzen 7 7840HS** (XDNA 1, Phoenix) after `sudo xdna enable`:

```
── NPU hardware ────────────────────────────────────────────────
  PCI address     : 0000:c9:00.1
  Vendor:Device   : 0x1022:0x1502
  Driver          : amdxdna
  Device node     : /dev/accel/accel0
  Codename        : Phoenix / Hawk Point
  XDNA generation : XDNA 1
  AIE family      : AIE-ML (AIE2)
  AIE array (live): 5 cols x 6 rows, col_size=504, AIE v1.1
  Firmware (live) : 1.5.5.391

── Stack validation ────────────────────────────────────────────
  ✓ [PASS] kernel driver 'amdxdna' bound
  ✓ [PASS] device node accessible
  ✓ [PASS] NPU firmware loaded (1.5.5.391)
  ✓ [PASS] XRT userspace runtime
  ✓ [PASS] XRT amdxdna plugin
  ✓ [PASS] memlock (RLIMIT_MEMLOCK): unlimited

── LLM feasibility verdict ─────────────────────────────────────
  LLMs NOT FEASIBLE on this NPU (XDNA 1, 5 cols)
  This NPU has only 5 AIE columns (AIE-ML (AIE2), XDNA 1, ~10 TOPS). Every public LLM
  runtime (FastFlowLM, Lemonade 10) ships overlays compiled for XDNA 2 (8 columns,
  AIE2P) and hard-requires them; there is no open AIE overlay compiler and no
  redistributable Phoenix overlay. ...
```

JSON is available for all read-only commands (`--json`), and `status` is one line:

```
npu=/dev/accel/accel0 gen=XDNA 1 cols=5 fw=1.5.5.391 llm_capable=no
```

### What changes on XDNA 2 (Strix / AIE2P)

- **Diagnostics**: `xdna-npu detect/validate/doctor/probe` read the same ioctl
  on XDNA 2 (8 columns, AIE2P, device id `0x17f0`); the feasibility verdict
  flips to **LLM-CAPABLE (XDNA 2)** and names the turnkey path — FastFlowLM /
  Lemonade overlays compiled for this 8-column geometry. Caveat: that path is
  their overlay runtime; the overlay compiler is not open and this toolkit's
  shipped kernels target AIE2 (XDNA 1), not AIE2P.
- **Kernels**: `xdna-embed info` prints the kernel target and flags a
  mismatch; a family compiled for one generation is refused on the other with
  `StackNotReadyError` before any device call. `xdna-embed compile <model>
  --target aie2p` builds kernels for AIE2P (argv- and manifest-verified; not yet
  device-verified — no XDNA 2 host in this repo's measurement corpus).
- **Capability matrix**: the recorded `docs/capability-matrix.md` rows are
  XDNA 1 measurements; XDNA 2 rows will be added when measured.

## Why can't I run LLMs on my XDNA 1 NPU?

The XDNA NPU is a **spatial dataflow accelerator**, not a programmable GPU;
LLM overlays from FastFlowLM/Lemonade target XDNA 2 (8 columns, AIE2P), while
XDNA 1 Phoenix has 5 AIE-ML columns. The full feasibility analysis and the
integrated-GPU (ROCm/HIP) fallback live in
[background.md](docs/background.md); measurement history is linked there too.

## Run embeddings with `xdna`

The engine mirrors `llama.cpp`'s surface for sentence embedders
([engine/README.md](engine/README.md)); `xdna-embed <command>` remains the
unchanged compatibility alias. Run the engine through the unified CLI:

```bash
pip install 'xdna-npu-toolkit[serve]'
xdna models                         # weights/kernels readiness + exact next command
xdna prepare minilm                 # download/verify weights + published kernels
xdna model-doctor                   # device stack vs model-artifact diagnosis
xdna list                           # registered models + which have NPU kernels
xdna compile google-bert/bert-base-uncased   # build bf16 NPU kernels for a BERT-class encoder
xdna embed -m minilm -b npu "a dog runs"
xdna embed -m qwen3-0.6b -b cpu --input corpus.txt --output vecs.npy -f numpy
xdna serve -m minilm -b auto --port 8080   # OpenAI /v1/embeddings + /v1/rerank
xdna bench -m minilm -b all
xdna bench -m minilm -b gpu --compile       # fused CUDA-graph forward (0.65 vs 1.04 ms/text at b64)
xdna bench -m minilm -b gpu --no-compile    # pin eager even if XDNA_TORCH_COMPILE is set globally
xdna selftest -m minilm             # tiny CPU-vs-NPU cosine/latency check
```

`xdna models --json` is the machine-readable readiness report; `prepare`
is idempotent and verifies artifact SHA-256 digests; `xdna model-doctor` exits
0 when healthy, 1 on device-stack failures, 2 on missing model artifacts.
The `xdna-embed` equivalents (`xdna-embed models`, `xdna-embed doctor`,
`xdna-embed server`, …) keep working. One recommended model alias per shipped
family: `bert384 -> minilm`, `qwen -> qwen3-0.6b`; see
[`docs/cli.md`](docs/cli.md) for config precedence, global flags, exit codes,
shell completions and man pages.

Production deployment presets are documented in
[`docs/deployment.md`](docs/deployment.md): systemd units, compose profiles
(`embed`/`diagnostics`/`cpu`/`gpu`), reverse-proxy TLS/auth patterns,
`/health` liveness vs `/readyz` readiness, structured JSON logging, the
OpenAPI 3.1 schema at [`docs/openapi.yaml`](docs/openapi.yaml), and a
Prometheus scrape config + Grafana dashboard under `deploy/monitoring/`.

`--compile` / `--no-compile` (on `embed`, `server`, `bench`) select the accelerator's
fused `torch.compile` forward: ~1.6x at batch >= 8, at a one-off 8.1 s cold compile, so
it is opt-in and `--no-compile` overrides a global `XDNA_TORCH_COMPILE=1`. `GET /v1/models`
reports the mode it is running in. See [engine/README.md](engine/README.md).

Backends: `npu` (registered models with compiled bf16 GEMM kernels — the
published bert384 family and qwen3-0.6b, plus any BERT-class encoder compiled
with `xdna-embed compile <hf-id>`), `cpu` (torch CPU bf16, **any** HuggingFace
model), `gpu` (the integrated Radeon through torch's ROCm/HIP build — also
**any** HF model, no compiled kernels needed), `auto` (calibrates every
candidate this machine can run and picks the measured winner — it assumes
nothing).

**Measured verdict on XDNA 1 (Phoenix), same precision (bf16):** throughput ranks
the **accelerator > CPU > NPU** — MiniLM 0.96 ms/text on the iGPU vs 1.34 CPU vs
3.03 NPU at batch 64 (CPU vs NPU 2.3× at MiniLM scale, Qwen3-0.6B 1.88×; the
separate bf16 benchmark in [serve/BENCHMARK.md](serve/BENCHMARK.md) reports
2.72× from its 1.23 vs 3.34 ms/text pair).
The NPU path is correct (bf16 cosine ≥ 0.998 vs CPU on the fixed
`engine.evalprobe` probe set — family floor 0.99816, measured; 0.9995-class on
the easy bench texts, probe-set dependent — see the measured table in
[engine/README.md](engine/README.md)) and is useful for offload/power,
not for speed, on this silicon. Numbers and method:
[wiki Benchmarks](https://github.com/tibrezus/xdna-npu-toolkit/wiki/Benchmarks).

## What about embeddings / CNNs / transformers (not LLMs)?

**This is a different — and more positive — story than LLMs.** Smaller models
(BERT/MiniLM/E5/GTE-class embeddings, ResNet/YOLO vision) are exactly what AMD's
VitisAI stack was built for, and that stack *does* support Phoenix.

`xdna-npu embed-check` probes it live. On a Ryzen 7 7840HS:

```
── AMD VitisAI Execution Provider probe (XDNA 1) ───────────────
  ✓ EP listed by onnxruntime : True
  ✓ EP initializes on NPU   : True
  providers                   : VitisAIExecutionProvider, CPUExecutionProvider
  at-runtime compile available: False (deployment-only build)
```

i.e. **the NPU execution provider initializes on XDNA 1**. Unlike LLMs (whose
runtimes reject Phoenix outright), transformer/CNN inference is *runtime-
supported* on XDNA 1 on Linux. The whole public runtime stack —
`onnxruntime-vitisai`, `voe` (with `4x4`/Phoenix kernels), `ryzenai-dynamic-
dispatch`, `ryzenai-onnx-utils` — installs from AMD's public pip index
(`pypi.amd.com`) with **no account gate**, and the voe compiler code branches
explicitly on `device in ["phx", "stx"]`.

The one remaining gate is *model compilation*. The publicly-installable Linux
wheels are a **deployment-only** build: they *run* a pre-compiled model but emit
`Model compilation is not supported in a deployment only installation` if you
ask them to compile an ONNX graph to the NPU at runtime. The full compiler ships
only inside AMD's account-gated Ryzen AI Software installer. So:

- **The VitisAI compiled-model gate still applies to `xdna-npu embed-run`**:
  AMD's own HF zoo has no Phoenix embedding model (the lone
  `amd/NPU-Nomic-embed-text-v1.5-ryzen-strix-cpp` is Strix/XDNA2-only).
- **A second, fully open path now exists**: Strategy A composes the forward from
  IRON/Peano primitives and compiles bf16 GEMMs for Phoenix on Linux with no
  account gate — that is what `xdna-embed -b npu` runs. Published kernels:
  [mrtib/phoenix-npu1-iron-kernels](https://huggingface.co/mrtib/phoenix-npu1-iron-kernels).
- **To compile your own** embedding ONNX *through the VitisAI flow*, you still
  need AMD's installer (see #9, Strategy B).

To set up the stack:

```bash
uv python install 3.12          # the AMD wheels are cp312
xdna-npu embed-setup            # installs the AMD wheels, then probes the EP
xdna-npu embed-check            # re-probe anytime
```

## Requirements

- An AMD XDNA NPU and the `amdxdna` kernel driver (mainline since 6.11; best on 7.x).
- For the XRT / power-mode checks: the `xrt` and `xrt-plugin-amdxdna` packages.
  On Arch: `sudo pacman -S xrt xrt-plugin-amdxdna`.
- `linux-firmware` (provides `/lib/firmware/amdnpu/<devid>_00/`).
- For `xdna-npu embed-*`: Python 3.12 (the AMD `pypi.amd.com` wheels are cp312).
- For `xdna-embed -b npu`: `pip install '.[serve]'` plus `pyxrt` (Arch `xrt`
  package) and the `mlir-aie` / `llvm-aie` wheels — see
  [iron/bootstrap.sh](iron/bootstrap.sh). Weights and compiled kernels default to
  the XDG cache (`$XDG_CACHE_HOME/xdna-npu`, usually `~/.cache/xdna-npu`); a legacy
  `XDNA_HOME` or `XDNA_GEMM_ROOT` override still resolves to the old tree.
  `xdna-embed prepare <model>` fetches the pinned published families into it.

### When the host XRT stack is broken (no root needed)

`xrt` and `xrt-plugin-amdxdna` are separate packages, and after an `xrt` upgrade
the two can share the `.2` ABI filename tag while being built against different
cores — XRT then dlopen-fails the plugin and **no** device can be opened even
though every file is present. `xdna-npu doctor` reports that as a FAIL naming both
versions. The same mismatch blocks device-bound work in this repo, and it does
not have to be fixed on the host:

```bash
# Use the published matched stack (no local build):
docker run --rm --device /dev/accel/accel0 --ulimit memlock=-1:-1 \
  ghcr.io/tibrezus/xdna-npu-stack:0.1.0 xdna-npu doctor

# Or the local contributor path:
docker build -f containers/npu-stack/Dockerfile --target runtime \
  -t xdna-npu-stack:local .
./containers/npu-stack/run.sh python -m engine bench -m minilm -b npu
./containers/npu-stack/run.sh python -m pytest -q tests
```

The image owns a *consistent* XRT core + amdxdna plugin + `pyxrt` + boost set
(pinned by `BUILDINFO` build dates, since the same version from a newer build
carries a different boost and fails to load). Only the `amdxdna` kernel module
and `/dev/accel/accel0` stay host-side — the node is world-writable, so no
privileged container and no host writes are involved. The published images run
as non-root UID 65534 and store weights/kernels in the `xdna-npu-cache` named
volume (`/cache`, XDG default). See
[`containers/npu-stack/README.md`](containers/npu-stack/README.md) for the
copy-paste embedding-server runbook and digest references. Requires Docker and
unlimited `memlock`.

## Project layout

```
xdna_npu/                  the `xdna-npu` diagnostic CLI (stdlib only)
  ioctl.py      ctypes mirror of the amdxdna GET_INFO ioctl (AIE metadata + fw version)
  detect.py     PCI/sysfs NPU detection + XDNA-generation mapping
  validate.py   stack checks (driver/node/fw/XRT/plugin/memlock)
  verdict.py    column-count -> feasibility verdict + iGPU fallback path
  enable.py     memlock limits.d drop-in + NPU power mode (root)
  embed.py      AMD VitisAI EP setup + live probe (proves EP initializes on XDNA 1)
  runner.py     embedding runner: VitisAI NPU path + CPU reference path
  export_model.py  HF -> ONNX export for the CPU reference path
  errors.py     shared error taxonomy (stack-not-ready vs device-refused)
  timeouts.py   one home for cross-module subprocess bounds
  machine.py    one-pass doctor report + its JSON document
  stack.py      AMD VitisAI stack facts + the two readiness gates
  capabilities.py  recorded XDNA 1 capability facts + matrix generator
  kernels.py    measured kernel manifest + library generator
  probe.py      live probes + recorded capability facts
  ansi.py       shared colour vocabulary for both CLIs
  cli.py        argparse front-end
  diagnostics.py  redacted support bundle for bug reports
  compatibility.py  evidence-checked compatibility matrix
  unified.py    unified `xdna` CLI dispatcher + config precedence
engine/                   the `xdna-embed` engine: backends, registry, CLI, HTTP server
containers/               published NPU-stack/serving images + local build paths
serve/                  serving experiments + benchmarks (see BENCHMARK.md caveat: #24)
iron/                    open-source IRON/Peano kernels: designs/, builds/, results/
scripts/enable-npu.sh    standalone shell enablement (no Python needed)
tests/                   hardware-independent tests (the CI suite)
```

Design context for the two production packages (`xdna_npu/`, `engine/`) is in
[CONTEXT.md](CONTEXT.md) — module inventory, shared vocabulary, documented coupling —
with decisions recorded in [docs/adr/](docs/adr/README.md). `serve/` and `iron/`
are **frozen measurement records** (ADR-0001): they are evidence, not library code,
and are not refactored. See [ADR-0001](docs/adr/0001-frozen-measurement-records.md).

## License

MIT — see [LICENSE](LICENSE).

This project is independent and not affiliated with AMD. "Ryzen" and "XDNA" are
trademarks of Advanced Micro Devices, Inc.
