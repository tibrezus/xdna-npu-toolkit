# CONTEXT

Domain vocabulary and module map for the two **production** packages. Written
to be the thing a reviewer judges "is this coupling documented?" against, and
to stop the same refactor being proposed twice. Facts here carry a `file:line`
so they can be re-checked; prose without a location is a claim, not a fact.

`serve/` and `iron/` are **frozen measurement records** — see
[ADR-0001](docs/adr/0001-frozen-measurement-records.md). They are not production
surface and are deliberately not inventoried here beyond their coupling.

## The two packages, and why they are two

| package | job | entry point |
|---|---|---|
| `xdna_npu` | *can this machine run NPU workloads, and how do I reach it?* Detection, enablement, validation, the raw device interface, and reference CPU/onnx execution. No torch at import time. | `xdna-npu` → `xdna_npu.cli:main` |
| `engine` | *run the workload*: an embedding server over compiled NPU kernels. Imports torch. | `xdna-embed` → `engine.cli:main` |

The split is a real one, not a directory preference: `xdna_npu` must be importable
and useful on a host with **no** working XRT stack and no torch (that is the
"no root needed" path in README.md), while `engine` is meaningless without both.
`engine` is the consumer of `xdna_npu`'s answers, and today it largely is not
(see #82 under #80).

## Module inventory (production only)

Depth verdict = how much behaviour a caller gets per name it must know.

| module | LOC | public surface | depth |
|---|---|---|---|
| `engine/models.py` | 197 | `ModelSpec`, `REGISTRY`, `resolve`, `all_specs`, `XDNA_HOME`, `gemms_root` | **deep** — data in, data out; `resolve` falls through to compiled-family manifests (#175); `XDNA_HOME` defaults to the XDG cache with legacy override (#207); the #222 bert384 adds are validated against their configs at prepare; granite-embedding-125m is CPU-only by measured design (roberta position offset + BPE tokenizer, #224), and the #224 bert-768-3072 members (arctic-embed-m, bge-base) live in the compiled family manifest, not here |
| `engine/compile.py` | 644 | `BertGeometry`, `GemmShape`, `geometry_from_config`, `validate_registered_geometry`, `ADAPTER_FAMILIES`, `find_toolchain`, `build_kernels`, `write_manifest`, `read_manifest`, `compiled_specs`, `compile_model` | deep — the model compiler: config shapes -> whole_array/Peano/aiecc build -> family manifest under the gemms root (#175); `target` aie2/aie2p recorded and validated in the manifest (#179); `validate_registered_geometry` checks a registered model's downloaded config.json against the family its adapter serves — the registry is a claim, the config is the evidence (#222); #227: `feed_forward_type=geglu` doubles ffn1 and names a distinct family, `max_seq` is per-entry manifest state (any seq dividing the compiled M; kernels are strict in M only), and the alibi config flag must agree with the compiled entry |
| `engine/npu_bert.py` | 586 | `ManifestGemms`, `build_model`, `forward`, `compiled_family`, `_normalize_clip_layout` | deep — the manifest-driven GEMM backend + the generic BERT encoder forward for compiled families; reaches the frozen kernel runner through `backends.open_npu_kernel` (#175); #225 flags carried per model entry: causal masking, quickgelu, pre-LN order, final LayerNorm, optional token_type/embedding-LN, the `text_projection` head, and the CLIP key-map normalizer; #227 adds the jina-v2 geglu key-map (zero synthesized `gated_layers` bias), the ALiBi distance bias (slopes cached per S, optional position embeddings) and the geglu gated split; #233 adds the CLIP vision tower: `vision_model.` prefix strip, patch-embed conv unfolded to GEMM rows (host fp32 projection), cls-token pooling at the family seq with a masked tail — measured kernel-bound (per-layer trace in engine/README.md) |
| `engine/backends.py` | 657 | `EmbedBackend`, `make_backend`, `BACKENDS`, `pool`, `npu_available`, `gpu_available`, `gpu_name`, `compile_requested`, `embed_in_batches`, `open_npu_kernel`, `NpuModelAdapter`, `_NPU_FAMILIES`, `kernel_target_of`, `require_kernel_target` | deep, but it is also the **only** file that couples to `serve/` (ADR-0002); the family seam is `ModelSpec -> (tokenizer, forward)` (#166), `_family_for` resolves a compiled family's manifest after the static families (#175), and `require_kernel_target` refuses a family built for another NPU generation before loading (#179); `embed_in_batches` derives the batch from the spec's seq (`M // max_seq`, #227) so a seq-2048 model runs batch 2 on the same xclbins |
| `engine/auto.py` | 153 | `AutoBackend`, `chosen` | deep — the calibrator policy (candidate list, probe timing, keep/drop pool, runtime fallback) over the data-plane backends; reaches them through the `backends` module attribute so test stubs stay the seam (#166) |
| `engine/npu_geometry.py` | 114 | `NPU_COMPILED_M`, `NPU_MAX_SEQ`, `NPU_BATCH`, `check_npu_geometry`, `HOST_KERNEL_TARGET`, `KERNEL_TARGETS`, `kernel_target_problem`, `machine_generation`, `kernel_target_status` | deep — the published bf16 xclbin geometry, its device-free registry check (#81, #166), and the kernel-target-vs-NPU-generation gate: aie2 = AIE-ML/XDNA 1, aie2p = AIE2P/XDNA 2 (#179); an unknown generation refuses nothing — a mismatch needs a known generation; #227 relaxed the seq equality to the divisibility rule (batch = M // seq, per-entry manifest state) |
| `engine/server.py` | 498 | `serve()`, `ServerLog`, `BatchWorker`, `BatchOutcome`, `EnginePool`, `make_handler` | deep — `Metrics`, the micro-batch worker and the pool behind one call, plus structured text/JSON logging and the shared `/health?deep=1`/`/readyz` probe (#209); the HTTP handler is a thin adapter (the request contract is `engine/embeddings.py`, #167) |
| `engine/reranker.py` | 301 | `SEQ`, `BATCH`, `DEFAULT_INSTRUCTION`, `pair_ids`, `pad_batch`, `hidden_last`, `yes_no_scores`, `CrossEncoderScorer`, `npu_scorer`, `cpu_scorer`, `is_cross_encoder` | deep — the cross-encoder head over the qwen GEMM family (#223): pinned chat prompt, token-level document budgeting at seq 512 x batch 8 (= compiled M=4096), decoder-to-last-hidden forward (the second qwen loop, npu_bert precedent), tied lm-head yes/no scoring on CPU; equivalence + batching-invariance pinned device-free in tests/test_reranker.py |
| `engine/embeddings.py` | 386 | `Limits`, `EmbeddingsRequest`, `RerankRequest`, `ApiProblem`, `parse_request`, `parse_rerank_request`, `handle_embeddings`, `handle_rerank` | deep — the POST /v1/embeddings and POST /v1/rerank contracts (validation → pool → submit → shape) behind one call each, testable without a socket (#167, #176); a registered cross-encoder takes the bounded-catch `_handle_cross_encoder` branch (#223) while `_execute` holds the module's only two catch-alls |
| `engine/cli.py` | 613 | `main`, `build_parser` | **shallow** by design: one `cmd_*` per subcommand, surface ≈ implementation; `XDNA_EMBED_*` environment defaults feed the parser and explicit flags override them (#210) |
| `engine/prometheus.py` | 54 | `prometheus_text(snapshot, loaded_workers)` | deep — the Prometheus exposition renderer over the SAME `Metrics.snapshot()` the JSON `/metrics` uses (a formatter, not a second store); `/metrics` negotiates text via `?format=prometheus` or `Accept: text/plain` (#178) |
| `engine/provision.py` | 688 | `ExpectedFile`, `ArtifactSpec`, `KERNEL_ARTIFACTS`, `HuggingFaceStore`, `verify_file`, `find_weights_path`, `model_status`, `models_report`, `prepare_model`, `doctor_report`, `selftest_report` | deep — model/kernel provisioning + engine diagnostics (#207); XDG cache defaults with legacy overrides, SHA-256 verification, idempotent prepare, doctor separates device-stack from model-artifact failures |
| `engine/evalprobe.py` | 138 | `PROBES`, `MIN_COS`, `eval_model`, `main` | deep — the fixed-probe-set NPU-vs-CPU correctness ritual (#222): ten deterministic probes through both backends, `make` injectable for tests; the 0.998 default bar is the measured family floor truncated down, with provenance in the source and the measured table in engine/README.md |
| `engine/bench.py` | 253 | `BenchRow`, `measure`, `run_subprocess`, `render_row`, `rows_to_json`, `rows_from_json`, `cosine`, `verify_cos`, `report` | deep — the benchmark row value (now carrying samples + min/median/max spread, compiled flag, verify_cos_min), its one renderer, the per-backend measurement, the JSON child protocol (#168) and the `xdna-embed-bench/1` report document + `--verify` cos vs CPU (#180) |
| `xdna_npu/errors.py` | 48 | `XdnaToolkitError`, `StackNotReadyError`, `DeviceOperationError` | deep — the exception taxonomy (#101): one base, two categories the CLI distinguishes (machine-missing vs device-refused), stdlib-only so `ioctl.py` can subclass on the no-torch path; shape pinned by `tests/test_errors.py` |
| `xdna_npu/detect.py` | 222 | `detect()` → `NpuDevice` | mixed — the result dataclass has 13 fields (`detect.py:58-72`), several of which leak driver internals the caller cannot act on (`pci_address`, `sysfs_path`, `ioctl_error`) |
| `xdna_npu/ioctl.py` | 221 | `query_aie_metadata`, `query_firmware_version`, `find_device_node`, `AieInfo`, `FirmwareVersion`, `NpuIoctlError` | deep — ctypes struct mirrors + `_IOC` math hidden behind three calls |
| `xdna_npu/timeouts.py` | 49 | `PROBE_TIMEOUT`, `MODEL_RUN_TIMEOUT`, `COMPILE_TIMEOUT` | deep — the "how long may a probe/run take" policy in one place (#99, ADR-0004) |
| `xdna_npu/validate.py` | 309 | `validate_stack(dev)` → `list[Check]`, `Status`, `memlock_check`, `memlock_dropin_installed`, `MEMLOCK_PASS_BYTES`, `MEMLOCK_DROPIN` | deep — the memlock assessment has ONE home here (#165); a drop-in present while this session's limit is still low is the re-login case (#177) |
| `xdna_npu/machine.py` | 73 | `MachineReport`, `machine_report`, `device_dict`, `check_dict`, `verdict_dict` | deep — one detection pass for `doctor`, plus its JSON document (#165) |
| `xdna_npu/onboarding.py` | 306 | `SetupAction`, `SetupBlocker`, `SetupPlan`, `SetupResult`, `build_setup_plan`, `setup_plan`, `apply_setup` | deep — `xdna-npu setup`'s plan/apply/verify loop over `machine_report` + `enable`; refuses to mutate a blocked machine, prompts before root, re-reads to verify (#205) |
| `xdna_npu/verdict.py` | 203 | `assess(dev)` → `Verdict` | deep — the XDNA 2 verdict names the overlay runtime path (FastFlowLM/Lemonade) and its caveat: self-compiled AIE2 kernels do not target AIE2P (#179) |
| `xdna_npu/enable.py` | 225 | `enable`, `set_power_mode`, `install_memlock_limits`, `current_power_mode`, `POWER_MODE_TARGET` | deep |
| `xdna_npu/embed.py` | 238 | `probe_ep`, `EpProbe`, `marker_payload`, `MARKER_*`, `AMD_PKGS`, `AMD_INDEX` | moderate — the EP probe + the subprocess marker protocol's one home; the interpreter/site-packages probes moved to `xdna_npu/stack.py` (#169) and are re-exported here |
| `xdna_npu/stack.py` | 148 | `StackFacts`, `stack_facts`, `find_python312`, `site_packages_of`, `lib_dirs`, `ep_env`, `custom_op_lib` | deep — ONE fact set for "is the AMD VitisAI stack ready?" with the two named gates (`ep_probeable` / `installed`); `ep_env(site)` takes the site its caller already probed (#169) |
| `xdna_npu/runner.py` | 530 | `run_on_npu`, `run_on_cpu`, `EmbedConfig`, `EmbedResult`, `MODELS_DIR_ENV`, `default_models_dir` | moderate — generated-subprocess script strings (golden-pinned byte-identical); `EmbedResult.io` carries the model-I/O diagnostics the scripts' markers feed; `cpu_python_with_transformers` is public and used across modules (#84) |
| `xdna_npu/cli.py` | 464 | `main`, `build_parser` | **shallow** by design, same as `engine/cli.py` |
| `xdna_npu/diagnostics.py` | 151 | `SCHEMA`, `SAFE_ENV_VARS`, `redact_text`, `redact_obj`, `distro_info`, `build_bundle`, `render_bundle`, `cmd_diagnostics` | deep — the redacted support bundle (#211): allowlisted env + machine report, recursive home/user/host/token redaction, JSON renderer for `xdna diagnostics`/`xdna-npu diagnostics` |
| `xdna_npu/unified.py` | 598 | `main`, `format_help`, `UnifiedProblem`, `ENV_KEYS`, `CONFIG_KEYS`, `RECOMMENDED_MODELS`, `parse_global_args`, `load_config_file`, `resolve_settings`, `apply_settings` | deep — the unified `xdna` surface (#210): global flags (`--json/--verbose/--quiet/--yes/--config/--no-config/--cache-dir`), lazy dispatch to the diagnostics or engine parsers, structured errors/exit codes, and flags > environment > config file > XDG configuration resolution; stdlib-only
| `xdna_npu/capabilities.py` | 77 | `Capability`, `CAPABILITIES`, `render_matrix` | deep — the recorded XDNA 1 capability facts; every entry carries the exact evidence line its frozen record must still contain, and `render_matrix` is the one source of `docs/capability-matrix.md` (#177) |
| `xdna_npu/compatibility.py` | 155 | `CompatibilityRow`, `COMPATIBILITY`, `check_evidence`, `render_matrix` | deep — evidence-backed compatibility matrix (#211): every row names exact source/test needles; `render_matrix` is the one source of `docs/compatibility.md` |
| `xdna_npu/kernels.py` | 314 | `KernelRecord`, `ArtifactRecord`, `KERNELS`, `ARTIFACTS`, `PUBLISHED`, `manifest`, `render_library`, `check_evidence`, `verify_artifacts` | deep — the measured kernel-library manifest (#21): shape/dtype/rate/cos per kernel with the exact evidence substring its frozen record must contain; artifacts pinned by sha256/size from the committed `engine/compile.py` build; `render_library`/`manifest_json` are the one source of `docs/kernel-library.md` + `docs/kernel-manifest.json` |
| `xdna_npu/probe.py` | 118 | `ProbeResult`, `ProbeReport`, `probe_report` | deep — `xdna-npu probe`: live device/memlock probes with reasons plus the recorded capability rows for the detected generation; never blends the two (`source` is `live` or the record path) (#177) |
| `xdna_npu/ansi.py` | 40 | `c`, `use_color`, `GREEN`…`RESET` | deep — the ONE colour home for both CLIs (#98): `(text, code)` order, escape bytes and TTY gate exist only here |
| `xdna_npu/export_model.py` | 65 | `export_to_onnx` | deep for its size |

Test coverage: `xdna_npu/{cli,enable,detect}.py` are fully covered by
`tests/test_cli.py`, `tests/test_runner_enable.py` and `tests/test_detect.py`;
`ioctl.py` and `runner.py` have dedicated tests with only device-bound branches
unexercised, and `export_model.py` remains the lowest-coverage module (its
subprocess path is stubbed at the CLI boundary). No production module is now
"untested entirely" (#86).

## Vocabulary

Terms with a precise meaning in this repo. Where two packages use different words
for one thing, that is recorded, not smoothed over.

- **stack-not-ready vs device-refused** — the two failure categories the toolkit distinguishes, one home since #101: `xdna_npu/errors.py#XdnaToolkitError` roots the taxonomy; `StackNotReadyError` is *this machine is missing something* (missing `xrt-smi`, no CPython 3.12 with the AMD stack, no accelerator visible to torch) — what `doctor`/`status`/`enable` diagnose; `DeviceOperationError` is *the device or driver refused the operation* (refused SET_STATE, failing GET_INFO ioctl, `ioctl.NpuIoctlError` as its leaf) — what `validate` reports. Design/config errors (`check_npu_geometry`, "adapter not implemented", unknown pooling) are deliberately OUTSIDE the taxonomy and stay `RuntimeError`/`ValueError` so no degrade path can swallow them (ADR-0005). Every remaining broad `except Exception` in production carries a `blind:` why-marker, enforced by `tests/test_errors.py`.
- **compiled M** — the tile-row count baked into an `.xclbin` at design time. The
  engine pads a batch to `BATCH × seq`; the kernel knows the truth. One home since
  #81: `engine/npu_geometry.py` `NPU_COMPILED_M` / `NPU_MAX_SEQ` / `NPU_BATCH`, read by
  the NPU backend/batching driver, `engine/server.py` `DEFAULT_MAX_BATCH` and
  `engine/cli.py --max-batch`; moved out of `engine/backends.py` in #166.
  `check_npu_geometry()` asserts the registry against it, device-free, so CI catches a
  spec that cannot run instead of a device assert far from the cause. The compiled value
  itself is provenance in the frozen backends (`serve/qwen_backend.py:8` shape table,
  `serve/bf16_backend.py#ROOTS`), pinned by a test because it describes artifacts,
  not preference. This duplication class produced the retracted "rebuilt qkv is 3.5×
  slower" claim — see `iron/results/qwen-kernel-rebuild-attempt.md`.
  The 4B-class GEMM-stack question is closed NO-GO by measurement in
  `iron/results/qwen3-4b-class-feasibility.md` (#229): the whole_array emitter's
  column-tile ceiling refuses a 4B FFN width outright, and the shapes that do
  compile bind at 0.53-1.20 TFLOP/s kernel throughput (208 rows/s full-pass
  bound), not at the DMA band.
- **compiled family** — the unit of NPU kernel sharing (#175): a
  `bert-<hidden>-<intermediate>` shape family whose four bf16 GEMM xclbins live
  under the gemms root (`engine/models.py#gemms_root`) together with one
  `manifest.json`. The manifest is the compiler/runtime contract: family-level
  kernel records (`shapes`) and per-model entries (`models`: alias, hf_id,
  pooling, n_heads, n_layers). Models that share the four GEMM shapes share one
  compiled family (MiniLM/BGE-small/E5-small are the published `bert384` instance);
  `xdna-embed compile` produces one, `engine/npu_bert.py#compiled_family` runs it,
  and `models.resolve`/`list` read it beside the static `REGISTRY`. Not the same
  thing as the frozen `bert384` adapter, which is the published measurement path.
- **hw_context** — the per-kernel-execution handle obtained from the driver. Not
  interchangeable with "the device". The widely-repeated claim that XDNA 1 allows
  *four* simultaneous contexts is **false as a capacity claim**: 24 distinct
  xclbins and 96 context objects were measured registering and holding at once
  (`iron/results/npu-capability-coverage.md`). What is real is that execution is
  **serialised** — 4 concurrent Qwen GEMMs took 102.6 ms against 103.8 ms serial
  (no overlap). A separate 7-concurrent-kernel run failed at the 7th with
  `DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed`, which is a different,
  still-unexplored boundary.
- **AIE cols** — the accelerator's parallel execution columns, read from the driver
  via ioctl (`xdna_npu/ioctl.py`). 5 on this machine's XDNA 1. `verdict.py#MIN_COLS_FOR_LLM`
  encodes the policy consequence: the 8-column floor for an LLM verdict.
- **frozen** — a file that is a measurement record: it documents what was true at a
  SHA, so editing it destroys the record (ADR-0001). CI enforces the difference
  with a weaker rule set: `.github/workflows/ci.yml:20-21` runs full ruff on
  `engine` and only `--select F` on `iron serve`.
- **seam** (to `serve/`) — the mechanism by which production imports frozen code.
  One mechanism, one location (ADR-0002).
- **epilogue** — an elementwise op fused onto a GEMM's output. Dialect-level
  fusion (`aie.mm() + aie.max()`) is refused by XDNA 1 lowering with error 4203;
  **kernel-source** fusion (one C++ body, cf. `aie_kernels/aie2/conv2dk1.cc`) is
  supported. These are different questions and the repo conflated them once.
- **vector op** — an elementwise/reduction kernel in `programming_examples/ml/`.
  "Runs on XDNA 1" means *compiles a kernel object, builds an xclbin, executes on
  device, matches a reference numerically*. Resolving a `programming_examples`
  `.py` resolves **MLIR only** and proves nothing about hardware. Measured truth
  at AIE2: rope ✓, silu ✓, layernorm compiles but link-fails
  (`undefined symbol: sqrtf`), rms_norm does not compile. See
  `iron/results/npu-capability-coverage.md`.
- **reference / verify** — a claim of correctness needs a per-shape numeric
  comparison against an independent computation, not "it ran". Upstream `test.cpp`
  verifiers hardcode `gamma=1.0f, beta=0.0f, theta=10000.0f` and their signatures
  take no weight tensor (`rms_norm(input, output, cols)`), so they verify the
  *non-affine* op. Qwen's norms are affine (measured: `layers.0.post_attention_layernorm.weight`
  spans −1.49…1.07), so a passing upstream verifier does not establish the kernel
  is Qwen's op.
- **marker protocol** — how a generated script (`python -c`, assembled at
  runtime) reports to its parent: single-line `<MARKER> <payload>` markers on
  stdout/stderr. ONE home: the `MARKER_*` constants and the delimiter-required
  `marker_payload` matcher (`xdna_npu/embed.py#marker_payload`); the generated
  writers and both parent parsers (`runner._parse_embed_run`, `embed.probe_ep`)
  are built from them, never restated. The linkage has no hand-maintained list:
  `tests/test_marker_protocol.py#_markers_read_by` reads each parser's marker
  vocabulary from the ``marker_payload`` calls in the parser's own AST and each
  writer's emissions from the generated script's string constants, both
  directions, so a restated literal on either side fails. Wire spellings are frozen (temp scripts already on
  disk, recorded runs). The desync contract is loud by design: a clean exit
  with no embedding marker is a writer/reader-mismatch error; a marker present
  but with an unusable payload (empty, non-JSON, non-list, non-numeric) is a
  diagnosed error, never a quiet dim-0 success — that rule TIGHTENED under the
  #110 review, where the old seen-but-malformed-stays-quiet behaviour returned
  `error=""` (the #95 defect through a second door); an inconclusive EP probe
  (zero markers) says so in `EpProbe.messages`.

- **machine report** — the value `xdna_npu/machine.py#machine_report` returns:
  one `detect()` pass plus the `validate_stack` checks and `assess` verdict for
  that same device. `xdna-npu doctor` renders it (text, or ONE JSON document
  with `device`/`checks`/`verdict`); the commands are renderers, not composers
  of other commands (#165).

- **stack facts** — the value `xdna_npu/stack.py#stack_facts` returns: one probe
  of the 3.12 interpreter and its site-packages, then the booleans the two
  consumers gate on (`ep_probeable` for the EP probe, `installed` for running a
  compiled model). The gates stay different; the facts have ONE home (#169).

## Config vocabulary (one concept, two dialects)

Deliberately *not* unified — the frozen side cannot be edited (ADR-0001) — but
named here so an operator is not guessing which one a given component reads.

production (`engine/`, `xdna_npu/`): `XDNA_HOME` (`engine/models.py#XDNA_HOME`, read at
import, default `$XDG_CACHE_HOME/xdna-npu` or `~/.cache/xdna-npu`, legacy override wins),
`XDG_CACHE_HOME` (`engine/models.py#_default_xdna_home`), `XDNA_GEMM_ROOT`
(`engine/models.py#gemms_root`, read at call time; the compiled-family root,
default `$XDNA_HOME/iron/gemms` — same name the frozen backend honours),
`XDNA_SYSTEM_SITE` (`engine/backends.py#XDNA_SYSTEM_SITE`),
`XDNA_DISABLE_GPU` (`engine/backends.py#XDNA_DISABLE_GPU`), `XDNA_TORCH_COMPILE`
(`engine/backends.py#compile_requested`), `XDNA_WEIGHTS_<ALIAS>` (`engine/backends.py#_resolve_weights`),
`XDNA_MODELS_DIR` (`xdna_npu/runner.py#MODELS_DIR_ENV`, or `--models-dir`, default
`~/.local/share/ryzen-ai-models` — where `xdna-npu embed-run` looks for compiled
models; read at **construction**, not import, and a BLANK value falls through to
the next source — so an unset shell variable cannot redirect the lookup to CWD),
and the unified CLI's engine defaults `XDNA_EMBED_MODEL`, `XDNA_EMBED_BACKEND`,
`XDNA_EMBED_HOST`, `XDNA_EMBED_PORT`, `XDNA_EMBED_MODELS`,
`XDNA_EMBED_LOG_LEVEL`, `XDNA_EMBED_LOG_FORMAT` read by
`engine/cli.py#build_parser` (#210; a JSON config file at
`$XDG_CONFIG_HOME/xdna/config.json` or `--config FILE` supplies fallback values,
with flags > environment > config > XDG defaults; `xdna_npu/unified.py`).
`engine/provision.py` and `engine/backends.py#_resolve_qwen_weights` additionally
alias the frozen weight variables `QWEN_WEIGHTS`, `XDNA_QWEN_ROOT` and `HF_HOME`
and use `XDNA_HOME`/`XDNA_GEMM_ROOT` for the provisioned cache (#207).

frozen (`serve/`): `XDNA_GEMM_ROOT`, `MINILM_GEMM_DIR`, `MINILM_WEIGHTS`,
`QWEN_WEIGHTS`, `HF_HOME`, `XDNA_QWEN_ROOT`, `XDNA_HOME`.

Overlap: `XDNA_HOME`, `XDNA_GEMM_ROOT`, `QWEN_WEIGHTS`, `XDNA_QWEN_ROOT` and
`HF_HOME` are read by both production and frozen code; production maps the XDG
default onto the frozen path globals at `engine/backends.py#_sync_frozen_bf16_paths`
without rewriting frozen files, and weight resolution therefore still exists
twice (`engine/backends.py#_resolve_weights` / `#_resolve_qwen_weights` and the
frozen `qwen_forward.find_weights`) — see ADR-0002 and ADR-0003 (#207).

## Known coupling (must be documented before merge)

1. `engine` -> frozen `serve/`: one mechanism, one site. `engine/_frozen_seam.py`
   puts the frozen tree on `sys.path`; `engine/backends.py` imports it in its import
   block and is the only place allowed to; the same module maps the production XDG
   root onto the frozen path globals at the lazy import (#207). Five lazy import statements resolving
   nine names depend on it (`bf16_backend`, `forward_bf16` x2, `qwen_backend`,
   `qwen_forward` x4 names, plus `fast_kernel` inside `backends.open_npu_kernel`
   since #175 — the compiled-family runtime constructs its kernels there, not
   by importing the runner itself);
   `tests/test_engine.py` declares the dependency at the use site because a bare
   `import qwen_forward` fails in a fresh interpreter (measured). The seam resolves
   from a source checkout *and* an installed wheel (both measured); `sys.path`
   position 0 is what makes the local tree win when both exist. **Shadowing
   hazard, currently dormant:** `insert(0)` means a later bare `import X` matching
   a `serve/` module name gets the frozen file - checked, no stdlib collisions
   and no such import today; the live near-miss is `serve/embed.py` vs
   `xdna_npu/embed.py`, so use package-relative imports. See ADR-0002.

2. `engine` depends on `xdna_npu` for device discovery: `engine/backends.py` imports
   `xdna_npu.ioctl` and reaches `find_device_node()` **through the module attribute**
   (not a bound import) so the upstream function stays a real seam. Legal because
   `xdna_npu` never imports `engine` (no cycle) and `xdna_npu.ioctl` is stdlib-only
   (~13 ms). Availability means readable AND writeable — the driver refuses an
   unreadable node, so "the node exists" is not the same question.

   A SECOND, narrower reason for the same direction (#94): `engine/__init__.py`
   re-exports `from xdna_npu import __version__`, so `import engine` now executes
   `xdna_npu/__init__.py`. Checked: no cycle (`xdna_npu` imports nothing from `engine`),
   and `xdna_npu/__init__.py` is docstring + one assignment + `__all__`, so the cost is
   nil. This is deliberate: the release version has ONE home, `pyproject.toml` derives
   it dynamically (`[tool.setuptools.dynamic] version = {attr = ...}`), and a test
   asserts no production module ASSIGNS `__version__` except that one -- a value scan
   cannot catch a re-export of a DIFFERENT version, a binding scan can.

   Another same-direction reason (#98): `engine/cli.py` and `xdna_npu/cli.py` import
   the colour vocabulary from `xdna_npu/ansi.py` (`c` plus the escape constants; both
   keep the local name `_c` as a thin alias for call-site readability). Before #98 two
   private `_c` helpers existed with OPPOSITE parameter orders (engine `(code, text)`,
   xdna_npu `(text, color)`), both params `str`, so a swapped call site type-checked and
   rendered garbage. The TTY gate is preserved verbatim (`sys.stdout.isatty()` only —
   no NO_COLOR/TERM handling ever existed; unifying the vocabulary is not non-tty-safety,
   that follow-up would need its own issue). `ansi.py` is stdlib-only; no cycle (still:
   `xdna_npu` imports nothing from `engine`), and `tests/test_ansi.py` pins the order,
   the single home (AST scan) and the shared function identity.
3. "Is the AMD VitisAI stack installed?" has **two gates on ONE fact set**
   (#169): `xdna_npu/stack.py#stack_facts` computes the facts once
   (`python`, `site`, `has_voe`, `has_dynamic_dispatch`, `has_custom_op_lib`,
   `custom_op_lib`) and the two consumers read NAMED gates —
   `embed.probe_ep` needs `ep_probeable` (`voe` present; one actionable message),
   `runner.status()` / `runner.run_on_npu` need `installed`
   (`ryzenai_dynamic_dispatch` + the custom-op lib). The gates differ ON PURPOSE
   (a `voe`-only site is probeable but cannot run a compiled model); what was
   drift before #169 was two implementations of the FACTS — `embed-check` could
   say ready while `embed-status` said not installed. `ep_env(site)` now takes
   the site the caller already has, so neither path spawns `site_packages_of`
   twice. The dead `is_stack_installed` (all three dirs) was deleted under #84.
4. The compiled-M belief was coupling to a build artifact that nothing checked —
   resolved in #81 by deriving it once and asserting the registry against it
   device-free (`check_npu_geometry`). Note the frozen backends already failed *loudly*
   on a geometry mismatch (`serve/qwen_backend.py:50` assert, `serve/bf16_backend.py:42-44`
   KeyError -- line numbers are STABLE there because those files are frozen
   records per ADR-0001, unlike engine/ and xdna_npu/ where they drift);
   what was missing was a check that runs without hardware.
5. Timeout policy has one home for every bound with MORE THAN ONE consumer:
   `xdna_npu/timeouts.py` (`PROBE_TIMEOUT`, `COMPILE_TIMEOUT`, `MODEL_RUN_TIMEOUT`;
   ADR-0004). Inside `xdna_npu`, `enable`, `validate`, `verdict`, `stack` and
   `runner` import it — plain intra-package imports. Across the boundary,
   `engine/compile.py` imports `COMPILE_TIMEOUT` and `engine/bench.py` imports
   `MODEL_RUN_TIMEOUT`, legal for the same reasons (no reverse import;
   `xdna_npu.timeouts` is stdlib-only). Listed by SET, not by ordinal — the
   direct `engine -> xdna_npu` edges, each with its reason, are:
   `engine/__init__.py`'s `xdna_npu.__version__` re-export (item 2, #94),
   `engine/backends.py`'s `xdna_npu.ioctl` (item 2),
   `engine/backends.py`'s `xdna_npu.errors` (`StackNotReadyError`, item 6, #101),
   `engine/bench.py`'s `xdna_npu.timeouts` (`MODEL_RUN_TIMEOUT`, this item),
   `engine/cli.py`'s `xdna_npu.ansi` (item 2, #98),
   `engine/cli.py`'s `xdna_npu.errors` (`XdnaToolkitError`, item 6, #101),
   `engine/cli.py`'s `xdna_npu.validate` (`Status`, `memlock_check`: the memlock
   verdict `info` prints is validate's own, #165),
   `engine/provision.py`'s `xdna_npu.errors` (`StackNotReadyError`,
   `XdnaToolkitError`) and `xdna_npu.validate` (`Status`, `memlock_check` for
   `xdna-embed doctor`, #207),
   `engine/compile.py`'s `xdna_npu.errors` (`StackNotReadyError`, item 6, #101),
   `engine/compile.py`'s `xdna_npu.timeouts` (`COMPILE_TIMEOUT`, this item),
   and `engine/npu_geometry.py`'s lazy `xdna_npu.detect` (`detect().xdna_gen` for
   the kernel-target gate, #179). An ordinal for
   that list went stale the moment #98 added an edge, and again when #101
   added two — which is why it is written as a set. Single-site bounds
   stay local (`IMPORT_PROBE_TIMEOUT` in `runner.py`, `INSTALL_TIMEOUT` in
   `xdna_npu/embed.py`, the EP probe's 240, `export_model.py`'s 600): centralising a
   fact with no second consumer is indirection, not de-duplication.
   Per-tool bounds were rejected deliberately (#99 review): `pacman -Q`,
   `lspci`, `rocminfo`, `xrt-smi` are one operation class — read-only
   inventory probes whose expiry diagnosis names the tool — so the bound is
   one fact, not five. The semantic changes the bounds introduced — a pacman
   timeout reads as WARN (could-not-conclude), never FAIL ("not installed");
   a hung rocminfo suppresses the gfx1100 marketing-name guess — are
   ADR-0004, not folklore in a PR body.
6. The exception taxonomy has ONE home, `xdna_npu/errors.py`, and `engine`
   extends it rather than defining its own classes (#101): `engine/backends.py`
   raises `StackNotReadyError` for the two machine-missing backends (no
   accelerator, no usable node) and imports it from `xdna_npu.errors` -- the
   already-legal engine → xdna_npu direction (no cycle; errors.py is stdlib-only,
   cheaper than the ioctl import backends already pays). The taxonomy must stay
   stdlib-only because `xdna_npu/ioctl.py` subclasses `DeviceOperationError` on
   the no-torch path; a torch import in errors.py would break `xdna-npu detect`
   on a bare host. `NpuIoctlError` stays DEFINED in ioctl.py next to its raisers
   (its ctypes call sites are the only raisers), so the class hierarchy is rooted
   in errors.py without a second import path for the leaf. Catch contracts,
   per boundary, as the code has them: `enable`'s power step catches
   `(OSError, XdnaToolkitError)` (`xdna_npu/enable.py#XdnaToolkitError`);
   `cmd_embed_export` catches `(XdnaToolkitError, OSError,
   subprocess.SubprocessError)` (`xdna_npu/cli.py#SubprocessError`); and
   `engine/cli.py`'s backend dispatch catches `XdnaToolkitError` alone
   (`engine/cli.py#XdnaToolkitError`) — a plain RuntimeError there is a bug
   and propagates. The eight remaining broad `except Exception` sites are
   deliberate and carry the `blind:` why-marker (`tests/test_errors.py`
   enforces it). See ADR-0005.
