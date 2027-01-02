# xdna-embed — a llama.cpp-style embedding engine for the AMD XDNA NPU

A command-line embedding inference engine that runs sentence-embedding models on
the **AMD XDNA1 NPU** (Phoenix, Ryzen 7 7840HS) via the open-source IRON/PEANO
toolchain, with a CPU fallback that works for **any** HuggingFace model. Think
`llama-embedding` / `llama-server --embedding`, but for the NPU.

The primary surface is the unified `xdna` CLI (`xdna embed`, `xdna serve`,
`xdna models`, `xdna model-doctor`, `xdna bench`, …); `xdna-embed` remains the
unchanged compatibility alias (see [`docs/cli.md`](../docs/cli.md)).

```bash
# discover/prepare/verify (weights + compiled kernels)
xdna models
xdna prepare minilm
xdna model-doctor
xdna selftest -m minilm

# one-shot embeddings
xdna embed -m minilm -b npu "a dog runs in the park"
xdna embed -m qwen3-0.6b -b cpu --input corpus.txt --output vecs.npy -f numpy

# OpenAI-compatible HTTP server
xdna serve -m minilm -b auto --port 8080
curl -X POST http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"minilm","input":["a dog runs","a puppy sprints"]}'

# compile a BERT-class encoder for the NPU (config -> kernels -> manifest)
xdna compile google-bert/bert-base-uncased

# benchmark / inspect
xdna bench -m minilm -b all
xdna bench -m minilm -b gpu --compile   # fused CUDA-graph forward (see "Compile mode")
xdna bench -m minilm -b all --json --verify   # one machine-readable report + cos vs cpu
xdna list              # which models have compiled NPU kernels
xdna info              # NPU device + backend status
```

Legacy equivalents: `xdna-embed models`, `xdna-embed prepare`, `xdna-embed doctor`,
`xdna-embed embed`, `xdna-embed server`, `xdna-embed bench`, … .

## Subcommands

| command  | like llama.cpp's           | what it does                                        |
|----------|----------------------------|-----------------------------------------------------|
| `embed`  | `llama-embedding`          | embed text(s); compact / json / numpy output        |
| `server` | `llama-server --embedding` | OpenAI-compatible `/v1/embeddings` + `/v1/models`   |
| `bench`  | `llama-bench`              | min-of-K timing across backends & batch sizes       |
| `compile`| —                          | compile bf16 GEMM kernels for a BERT-class encoder  |
| `list`   | —                          | registered models + which run on the NPU            |
| `info`   | —                          | NPU device, perms, memlock, compiled models         |
| `models` | —                          | weights/kernels/target readiness + next command     |
| `prepare`| —                          | download/verify weights + published kernels         |
| `doctor` | —                          | device-stack vs model-artifact diagnosis            |
| `selftest`| —                         | tiny CPU-vs-NPU cosine/latency smoke check          |

## Models

Registered models with NPU support (compiled bf16 GEMM kernels):

| alias | model | dim | pooling | NPU |
|---|---|---|---|---|
| `minilm` | all-MiniLM-L6-v2 | 384 | mean | bert384 |
| `bge-small` | BAAI/bge-small-en-v1.5 | 384 | cls | bert384 |
| `e5-small` | intfloat/e5-small-v2 | 384 | mean | bert384 |
| `minilm-l12` | all-MiniLM-L12-v2 | 384 | mean | bert384 |
| `multilingual-e5-small` | intfloat/multilingual-e5-small | 384 | mean | bert384 |
| `gte-small` | thenlper/gte-small | 384 | mean | bert384 |
| `arctic-embed-s` | snowflake-arctic-embed-s | 384 | cls | bert384 |
| `multi-qa-minilm` | multi-qa-MiniLM-L6-cos-v1 | 384 | mean | bert384 |
| `paraphrase-minilm-l12` | paraphrase-MiniLM-L12-v2 | 384 | mean | bert384 |
| `qwen3-0.6b` | Qwen3-Embedding-0.6B | 1024 | last_token | qwen |
| `qwen3-reranker` | Qwen3-Reranker-0.6B | 1 (score) | rerank | qwen-rerank |

**The bert-768-3072 family (#224).** `arctic-embed-m` and `bge-base` are
members of a compiled 768/3072 family — they live in the family manifest
(`$XDNA_GEMM_ROOT/bert-768-3072/manifest.json`), not in the static registry;
`xdna models`/`resolve` pick them up from the gemms root (#175). Recreate the
family from any bert-base-shaped model (fresh device compile, ~4 xclbins):

```
docker run --device /dev/accel/accel0 --ulimit memlock=-1:-1 \
  -e MLIR_AIE=... -e PEANO_INSTALL_DIR=... -e MLIR_AIE_DIR=... \
  IMAGE xdna-embed compile Snowflake/snowflake-arctic-embed-m \
        --alias arctic-embed-m --pooling cls
```

Measured on the XDNA 1 device with the freshly compiled family (same probe
set and protocol as the table above): **arctic-embed-m min 0.998945 / mean
0.999229; bge-base min 0.997622 / mean 0.998585** — this family's measured
floor is 0.9976, so run `python -m engine.evalprobe -m arctic-embed-m,bge-base
--min-cos 0.997` for it (the default 0.998 bar is the bert384 family's
floor; families measure their own).

**jina-embeddings-v2-base via ALiBi + GeGLU (#227).** `jina-v2-base` is a
compiled member of its own `bert-768-6144` family: the config's
`feed_forward_type=geglu` doubles the ffn1 output width (gated half + non-gated
half), and `position_embedding_type=alibi` replaces position embeddings with
the bidirectional distance bias `-slope_h * |i - j|` on the attention scores
(the exact jina slope formula, cached per seq). `max_seq` is per-entry
manifest state — jina compiles with `--max-seq 2048` (batch = 4096 // 2048 =
2 texts per forward); the kernels stay the strict M=4096 whole_array
artifacts. The checkpoint normalizer maps jina's `mlp.gated_layers` / `mlp.wo`
/ `mlp.layernorm` keys onto the BERT layout and synthesizes the zero bias the
gated head does not ship. Compile: `xdna-embed compile
jinaai/jina-embeddings-v2-base-en --alias jina-v2-base --max-seq 2048`.
`engine/npu_geometry.check_npu_geometry` now accepts any seq that divides the
compiled M (the == 64 equality was the #227 blocker); a non-dividing seq
still refuses with the same diagnostic style.

Measured on the XDNA 1 device against the OFFICIAL jina modeling code
(trust_remote_code, fp32, CPU) on a 10-probe set spanning 12-1625 tokens
(batch 2 at the compiled seq 2048): **min 0.995712 / mean 0.997025** — the
cosine degrades gently with length (0.9979 short, 0.9957 at 1625 tokens) as
the ALiBi distance bias amplifies bf16 score rounding at long range. This
family's floor is **0.995** (`--min-cos 0.995`; the default 0.998 bar is the
bert384 family's).

**granite-embedding-125m is CPU-only by measured design (#224).** It is a
roberta: position embeddings are offset by `padding_idx=2` and the tokenizer
is BPE — neither is modeled by the generic BERT forward, so registering it
for the NPU would compute wrong embeddings silently. It is registered with
`npu=None` (exact CPU path) until the forward grows a position-offset rule.

**CLIP text embeddings (#225).** `clip-text` is a compiled member of the
`bert-512-2048` family (8 heads, causal attention, quickgelu, pre-LN blocks,
`text_projection` head after EOS pooling) — the generic compiled-family
forward carries these per-model flags from the family manifest, and the
checkpoint normalizer maps CLIP's key names onto the BERT layout. Measured on
the XDNA 1 device (same probe set; reference = transformers fp32
`get_text_features`): **min 0.991623 / mean 0.996806** — this family's floor
is 0.991 (`--min-cos 0.991`). The vision tower is a separate tracked issue
(pre-LN ViT with a conv patch-embed that must be unfolded into M=4096 GEMM
rows on the host).

**CLIP vision tower (#233).** `clip-vision` rides the #224 `bert-768-3072`
family (no new xclbins): the patch-embed conv unfolds to [B*49, 3072] rows on
the host and projects in fp32 (measured: the whole_array kernel's bf16
accumulation over K=3072 on RAW PIXEL inputs costs ~0.45% per row — cos 0.9955
vs CPU bf16 — which the encoder amplifies; as preprocessing it is one 49x3072
fp32 matmul), cls_embedding becomes token 0, the 50-token tower pads to the
family seq 64 with the tail masked, and the 12-layer encoder runs on the NPU.
Measured vs transformers fp32 (9 synthetic probes, batch 64 at seq 64):
**min 0.878843 / mean 0.908112** — and the first PER-LAYER trace of this
kernel generation's error: token cosine vs the bf16 host mirror decays
0.9978 (L0) -> 0.9885 -> 0.9722 -> 0.9395 -> 0.9053 -> 0.8909 (L5) as each
layer's GEMM error compounds in the residual stream. The #224 text path hid
the same noise under mean pooling (averaging 512 tokens); cls pooling exposes
it. The vision floor is therefore KERNEL-BOUND (the #28 class): `--min-cos
0.878` documents today's ceiling until the kernel-precision work lands.

**Reranking (#223).** `qwen3-reranker` is a CROSS-ENCODER: the same base
model and compiled kernels as the embedding model, but it scores each
(query, document) pair directly — P("yes") at the final position of the
pinned chat prompt (8 pairs x 512 tokens fill the compiled M=4096; the tail
chunk is padded with masked discard rows). It is not an embedder: every
embed path refuses it (`POST /v1/rerank` and `xdna-embed rerank` are the
interfaces), and the server picks cross-encoder scoring automatically when
the requested model is one (`xdna_meta.scoring` reports
`cross-encoder` / `cross-encoder-cpu` vs the embedder fallback
`bi-encoder`). CPU reranking runs the transformers fp32 reference and is
exact.

**Measured NPU-vs-CPU reranker agreement — kernel-bound, recorded
honestly.** On the dev box (Ryzen 7 7840HS, fw 1.5.5.391, the qwen artifact
set at `~/source/NPU/iron/gemms/qwen-gemms-bf16`), over 12 graded
(query, document) pairs, NPU vs transformers-fp32: Spearman **0.965**,
binary agreement **9/12**, max pair diff **0.554**. The pairs that flip sit
in the sigmoid's steep region, and the cause is NOT the reranker head:

- a raw kernel A/B (one [4096,1024]×[1024,4096] bf16 GEMM vs numpy fp32)
  measures **3.1e-2 mean relative error** — ~8× bf16 rounding — on the
  on-disk qwen artifacts (the unproven set of #28);
- the same error bounds the EXISTING embedding path on this box (engine NPU
  vs engine CPU embeddings: cos 0.780–0.808 per text today);
- the engine decoder loop is bit-identical to the frozen
  `serve/qwen_forward.py` decoder (layer-by-layer max|A−B| = 0.0, measured
  in-container), and transformers bf16-vs-fp32 is 0.99996 on the same
  input.

So the numeric bar "Spearman ≥ 0.99" from #223's acceptance criteria is
kernel-bound until the qwen artifacts are rebuilt and A/B-gated (#28,
[evidence comment](https://github.com/tibrezus/xdna-npu-toolkit/issues/28#issuecomment-8292616052)).
Until then the NPU reranker path ships as *structurally complete, numerically
bounded by the artifact set*, and the CPU path ships exact. `xdna-embed
rerank -b cpu` is the reference-quality path today.

**The nine bert384 models share ONE set of compiled GEMM kernels** (identical
shapes: qkv 384→1152, o 384→384, ffn1 384→1536, ffn2 1536→384) and a
process-wide singleton backend — so minilm + bge + e5 + the three #176 models
+ the three #222 adds all run on the NPU on **one** context set. Layer count is
inferred from each model's weights; pooling comes from the `ModelSpec` (or
compiled-family manifest), not the checkpoint. Arbitrary HuggingFace ids also
work on CPU.

**Registry entries are checked against their own weights (#222).** Since #222,
`prepare` validates each NPU-registered model's downloaded `config.json`
against what its adapter can actually run
(`engine/compile.py#validate_registered_geometry`: architecture, hidden size,
FFN width, the frozen 12-head pin at hidden 384, compiled seq) — a registry
entry that claims a shape its config contradicts is a prepare error with a
remediation command, never a silent embed of garbage. `config_checked` in the
prepare report says whether the check ran.

**Measured NPU-vs-CPU correctness (fixed probe set, #222).**
`python -m engine.evalprobe -m <aliases>` embeds ten deterministic probes
through both backends and compares. Measured on the XDNA 1 device (Ryzen 7
7840HS, firmware 1.5.5.391, runtime image built from this tree, bf16 GEMM
family bert-384-1536, M=4096), CPU reference = torch bf16 (the same reference
`bench --verify` uses; an fp32 reference lands within 2.1e-4 of every number
below, so the deviation is the NPU bf16 path, not reference noise):

| alias | min cos | mean cos |
|---|---|---|
| `minilm` (control) | 0.998195 | 0.999281 |
| `arctic-embed-s` | 0.999391 | 0.999604 |
| `multi-qa-minilm` | 0.998338 | 0.999206 |
| `paraphrase-minilm-l12` | 0.998163 | 0.998740 |

The family floor on this probe set is **0.99816**, which is where the default
`--min-cos` bar (0.998, floor truncated down) comes from. The incumbent minilm
sits at 0.9982 on the same probes — the bar is the family's measured floor,
not an aspiration (the historical “cos 0.9995 vs CPU” was measured on the
easier `VERIFY_TEXTS`; that set scores 0.9987–0.9995 here, probe-set
dependence stated, both recorded). New registry models must clear the bar
through `python -m engine.evalprobe` inside the NPU container.

## Backends (`-b`)

| backend    | runs on                          | scope                                 |
|------------|------------------------------------|---------------------------------------|
| `npu`      | XDNA1 NPU (IRON bf16 GEMMs)      | **registered, compiled models only** |
| `cpu`      | torch CPU bf16                  | **any HuggingFace model**            |
| `gpu`      | accelerator (Radeon iGPU via torch's ROCm/HIP build, or a discrete GPU) | **any HuggingFace model** |
| `auto`      | whichever measures fastest      | calibrates every candidate this machine can run, per model |

`gpu` is #25's pragmatic path: on a Ryzen AI laptop the integrated Radeon is
reachable through torch's HIP build (`python-pytorch` with ROCm on Arch) and
needs **no** per-shape compiled kernels, so unlike `npu` it runs any model.
`auto` considers `cpu` always, plus `gpu` when `torch.cuda.is_available()` and
`npu` when the model has compiled kernels and the device exists; it measures
all of them, keeps only those within 5x of the winner (device backends hold
scarce resources — amdxdna serialises kernel execution, GPU VRAM), and falls back through the
remaining pool if a device fails mid-process. Set `XDNA_DISABLE_GPU=1` to pin
the accelerator off for A/B runs.

**The NPU is not a universal JIT.** Unlike llama.cpp's GGUF loader, running a
model on the NPU requires bf16 GEMM xclbins compiled for that model's exact
Linear shapes. Context count is **not** the obstacle — this box holds 24
distinct xclbins and 96 `hw_context` objects at once (measured, see
`iron/results/npu-capability-coverage.md`); what amdxdna *does* do is serialise
kernel execution, so extra contexts buy no overlap.
All six `bert384` aliases and `qwen3-0.6b` are compiled and ready. For a BERT-class encoder,
`xdna-embed compile <hf-id>` does the whole job: it reads the model's
`config.json`, derives the four Linear shapes (qkv fused, o, ffn1, ffn2),
compiles the bf16 GEMM xclbins with whole_array + Peano + aiecc, and writes a
family manifest under the gemms root. `xdna-embed list` then shows the model as
NPU-ready and `embed -b npu`/`server -b npu` can run it (see "Compile a model"
below). A family that needs a custom forward (like `qwen3-0.6b`, a decoder with
RMSNorm/GQA/SwiGLU) still supplies one family factory in `engine/backends.py`
returning `(tokenizer, forward)` and registers it in `_NPU_FAMILIES` (see
`_qwen_family`), plus a `ModelSpec` in `engine/models.py`.

## Compile a model

```bash
xdna-embed compile BAAI/bge-base-en-v1.5            # or a local model directory
xdna-embed compile google-bert/bert-base-uncased --pooling cls --alias bert-cls
```

The compiler needs the IRON/AIE toolchain the build scripts use:
`aiecc` on `PATH`, `PEANO_INSTALL_DIR` (llvm-aie), `MLIR_AIE` (the mlir-aie
checkout with `whole_array.py`, default `$XDNA_HOME/iron/mlir-aie/v132`),
`MLIR_AIE_DIR` (the mlir_aie wheel with `include/aie_api`), and the `aie`
Python package importable. A missing piece is a one-line `error:` naming what
to set -- nothing is run.

What it does:

1. **Shape extraction** — `config.json` -> the four BERT Linear (K, N) shapes.
   The model must be a BERT-class encoder (`bert`, `roberta`, `xlm-roberta`,
   `camembert`, `electra`), with `hidden_size`/`intermediate_size` divisible by
   the whole_array tiles (`k=64`, `4 cols x n=32`) and
   `max_position_embeddings >= 64` (the compiled seq length). Unsupported
   configs fail before any tool runs.
2. **Build** — emit MLIR with `whole_array.py` (`--dev npu --dtype_in bf16
   --dtype_out bf16 -M 4096 -m 64 -k 64 -n 32 --n-aie-cols 4`), compile
   `aie_kernels/aie2/mm.cc` with Peano at the tile dims read back from the
   emitted design, link with `aiecc`. Every step is bounded (`COMPILE_TIMEOUT`).
3. **Manifest** — `<gemms root>/bert-<hidden>-<intermediate>/manifest.json`
   records the kernel files (+ sizes/sha256) and the model entry (alias, hf_id,
   pooling, n_heads, n_layers). The gemms root is `$XDNA_GEMM_ROOT` or
   `$XDNA_HOME/iron/gemms`.
4. **Registration** — `xdna-embed list` and `-m <alias>` read the manifests:
   the model is NPU-ready in the next process with no edit to the static
   registry. Models that share the four GEMM shapes share one compiled family
   (a second model with the same shapes reuses the kernels).

Verification on a machine with the NPU is a device-bound gate: compile, then
compare `embed -b npu` with `embed -b cpu` (`cos > 0.99`). Measured on XDNA 1:
MiniLM recompiled as a new family `cos = 0.9993` (min over 4 texts),
`BAAI/bge-base-en-v1.5` at 768 dim `cos = 0.9980` — see
`iron/results/model-compiler-device-gate.md`.

## The honest performance picture (this machine)

`xdna-embed bench -m minilm -b all` (batch 64, bf16, venv `torch+cpu`):

```
backend     batch   ms/text  ms/batch   dim
cpu             64     1.34       87.6   384
npu             64     3.03      193.6   384
auto->cpu       64     1.26       80.9   384   <- no accelerator in that env
gpu             64     0.96       61.5   384   <- eager, with a HIP torch build (#25)
```

Every measured row now records its sampling discipline: `samples` (iterations),
`min_ms_per_batch` / `median_ms_per_batch` / `max_ms_per_batch`, and the
`compiled` flag. `--json` turns the whole run into ONE document with schema
`xdna-embed-bench/1` (`model`, `request`, `notes`, `rows`); `--verify` adds
`verify_cos_min` — the minimum cosine between the backend and the CPU reference
across a 4-text smoke batch — and the report's `notes` carry the honesty
conventions (one session only, no cross-session ms comparisons, `+compiled` rows
are not comparable with eager rows). A ready-made issue template
(`.github/ISSUE_TEMPLATE/benchmark-report.md`) accepts the pasted document
without hand-editing.

**Activation epilogue fusion was measured and NOT adopted** (#176):
on the FFN1 shape (M=4096, K=384, N=1536, 64x64x32 tile) a GELU/SiLU epilogue
fused into the last k-tile of the bf16 GEMM costs +37 % on the kernel alone,
and against the engine's actual path (unfused GEMM + host GELU) the GELU
variant is +0.7 % slower (within the spread); SiLU wins by 21.7 % against the
host path, but the shipped BERT family uses GELU and the Qwen3-Embedding-0.6B
path (SiLU/SwiGLU) is frozen provenance with different GEMM shapes (ADR-0001),
so this BERT-shape kernel cannot be adopted there.
See `iron/results/fused-epilogue-measurements.md`.

The `gpu` row is the **eager** forward from an earlier run; under `--compile` the same
backend measures **0.65 ms/text at batch 64** (see "Compile mode" below), so 0.65 is
this machine's best accelerator figure, not 0.96.

Ranking on this machine, same precision: **accelerator > CPU bf16 > NPU1** —
`gpu` ~0.96 ms/text at batch 64 vs `cpu` 1.34 (≈1.4x) vs `npu` 3.03. Raw-GEMM
measurements put the accelerator ~2.9x over CPU bf16; the end-to-end figure is
smaller because the non-GEMM glue (layernorm/softmax/pooling) is unchanged.
Accuracy: `cos(gpu, cpu) = 0.99997` on MiniLM and `0.9998` on Qwen3-0.6B
(last-token pooling), i.e. the accelerator path is numerically equivalent to
CPU bf16, not a different quantisation. See the
[Benchmarks wiki page](https://github.com/tibrezus/xdna-npu-toolkit/wiki/Benchmarks)).
`auto` measures this itself and picks the winner. The NPU remains valuable for
**power efficiency / CPU offload** — use `-b npu` explicitly when you want to
free the CPU or run on battery, even if wall-clock is slower.

> **Gotcha that cost real debugging time:** the Arch system `torch` (in
> `/usr/lib/python3.14/site-packages`, where `pyxrt` also lives) is ~5× slower
> than the venv's `torch+cpu`. If you put that dir on `PYTHONPATH` to reach
> `pyxrt`, Python loads the slow system torch and everything crawls. The engine
> avoids this by importing the venv torch *first*, then appending the system
> path for `pyxrt`. **Do not set `PYTHONPATH=/usr/lib/python3.14/site-packages`.**

## Compile mode (`--compile` / `--no-compile`)

The accelerator's eager forward launches ~160 tiny kernels per forward.
`torch.compile(model, mode="reduce-overhead")` replays CUDA graphs and collapses
them (PR #51, MiniLM on this machine):

| batch | eager ms/text | compiled ms/text |
|-------|---------------|------------------|
| 32    | 1.09          | **0.69**         |
| 64    | 1.04          | **0.65**         |

batch=1 is unchanged. Accuracy holds per shape: worst-case per-token
`cos(eager, compiled) = 0.999896` across b1…b64 (the dynamic batch dim replays safely
for 2, 3, 4, 8, 16, 32, 64).

**Opt-in, because the cold compile costs 8.1 s** — pay it once on a long-lived server
or a benchmark, never for a one-shot embed. Precedence, highest first:

| setting                     | effect                                                |
|-----------------------------|-----------------------------------------------------|
| `--compile`                 | on for that process, whatever the environment says  |
| `--no-compile`              | **off**, overriding the env gate                      |
| env `XDNA_TORCH_COMPILE=1`  | on — what a deployment pins globally              |
| neither                   | off — the default                                          |

The flags exist on `embed`, `server` and `bench`; `bench` tags compiled rows **`+compiled`
so one table cannot mix modes. `GET /v1/models` reports the mode per model, and the
server banner prints `forward : compiled (~8s cold)`. `npu` ignores the mode: its
forward is hand-dispatched kernels, nothing for Inductor to capture, so the field is
informational there.

## Hardened server (`xdna-embed server`)

OpenAI-compatible, production-minded:

- **Thread-safe + micro-batching**: each (model, backend) runs on a SINGLE
  worker thread. HTTP handlers enqueue and block on a future. The worker
  coalesces concurrent requests into one `embed()` call (up to `--max-batch`
  texts within `--batch-window-ms`). A burst of single-query RAG lookups becomes
  one batch-64 NPU forward instead of N padded ones.
- **NPU serialisation**: a global lock guards all NPU inference (the device has
  pooled BOs + runs one batch at a time), so multiple model workers sharing the
  singleton backend can't race.
- **Endpoints**: `POST /v1/embeddings` (with `dimensions`, `encoding_format`),
  `POST /v1/rerank` (bi-encoder cosine: `query` + `documents`, optional `top_n`
  and `return_documents`; the query and all documents go through one worker
  submission and results come back sorted by `relevance_score`),
  `GET /v1/models` (NPU flags + the `compiled` forward mode), `GET /health`
  (liveness), `GET /health?deep=1` (deep probe), `GET /readyz` (readiness),
  `GET /metrics` (JSON by default; Prometheus exposition text with
  `?format=prometheus` or `Accept: text/plain` — see below).
- **Structured logging**: `--log-level debug|info|warning|error` and
  `--log-format text|json`; JSON mode emits one object per line (`ts`, `level`,
  `event`, plus fields). Deployment presets (systemd, compose profiles, reverse
  proxy TLS/auth, OpenAPI 3.1, Prometheus/Grafana) live in
  [`docs/deployment.md`](../docs/deployment.md) and
  [`docs/openapi.yaml`](../docs/openapi.yaml).
- **Validation**: input count/length limits → proper OpenAI error codes.
- **Graceful shutdown**: SIGTERM/SIGINT drain workers + close the socket.
- **Multi-model warmup** (`--models a,b,c`): each listed alias is loaded on the
  server's backend at startup (so the first routed request does not pay the
  load/kernel cost); a warmup failure stops the server instead of returning
  503s.

Micro-batch win (measured): 20 concurrent single-text requests coalesce into
ONE batch — 230 ms total on NPU vs ~4.3 s unbatched (18× throughput for
concurrent single-query load).

```bash
xdna-embed server -m minilm -b npu --port 8080 \
  --max-batch 64 --batch-window-ms 5 --models minilm,bge-small
```

### Prometheus metrics

`GET /metrics` keeps its JSON document for existing clients and answers
Prometheus text exposition format (0.0.4) when asked by query
(`/metrics?format=prometheus`) or content negotiation (`Accept: text/plain`).
Both formats are rendered from the SAME `Metrics.snapshot()`, so the numbers
cannot disagree. Series: `xdna_embed_requests_total`, `xdna_embed_texts_total`,
`xdna_embed_errors_total`, `xdna_embed_batches_total` (counters) and
`xdna_embed_avg_batch_size`, `xdna_embed_avg_inference_ms`,
`xdna_embed_loaded_workers` (gauges). Example scrape config:

```yaml
scrape_configs:
  - job_name: xdna-embed
    static_configs:
      - targets: ["127.0.0.1:8080"]
```

### Ready-made deployment + RAG example

`containers/serve/docker-compose.yml` runs `xdna-embed server` from the
published serving image (`ghcr.io/tibrezus/xdna-embed:<version>`, device
`/dev/accel/accel0`, `memlock=-1`, cache volume `xdna-npu-cache:/cache`,
`--models minilm`) with a healthcheck against `/health?deep=1`. Prepare the
model/kernel cache once, then start the `embed` profile (profiles for
`diagnostics`, `cpu` and `gpu` are also in the same file):

```bash
docker volume create xdna-npu-cache
docker run --rm -v xdna-npu-cache:/cache \
  ghcr.io/tibrezus/xdna-embed:0.1.0 xdna-embed prepare minilm
docker compose -f containers/serve/docker-compose.yml --profile embed up -d
curl -s 'http://127.0.0.1:8080/health?deep=1'
```

For offline/contributor builds, build the local targets from
`containers/npu-stack/Dockerfile` and set `XDNA_EMBED_IMAGE=xdna-embed:local`;
see [`containers/npu-stack/README.md`](../containers/npu-stack/README.md).

Minimal embed → index → query loop (stdlib only; run against the server above):

```python
import json, urllib.request

def embed(texts):
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/embeddings",
        data=json.dumps({"model": "minilm", "input": texts}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return [d["embedding"] for d in json.loads(r.read())["data"]]

docs = ["a dog runs in the park", "the stock market fell", "a puppy sprints"]
vecs = embed(docs)
(q,) = embed(["a puppy runs outside"])
best = max(range(len(docs)), key=lambda i: sum(a * b for a, b in zip(q, vecs[i])))
print(docs[best])          # -> "a dog runs in the park" / "a puppy sprints"
```

For the top-k ordering instead of argmax, `POST /v1/rerank` does it server-side.

### Client compatibility

The official `openai` Python client works against `base_url=.../v1` (pinned by
`tests/test_openai_client.py` — a real `openai.OpenAI` round-trip against a real
HTTP server, no network):

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
r = client.embeddings.create(model="minilm", input=["hello", "world"])
vecs = [d.embedding for d in r.data]
```

LangChain and llama-index embed both via their OpenAI-compatible embeddings
classes (point `base_url` at `http://host:8080/v1` and `api_key` at any
non-empty string; pass `model="minilm"` or another listed alias). They rely only
on `POST /v1/embeddings` and `/v1/models`; the rerank endpoint is Cohere/Jina
shaped (`query` + `documents` → `results[].index/relevance_score`), so their
Cohere rerank wrappers work with the same `base_url` (minus the Cohere `id` /
`meta` envelope fields).

## Setup

The engine needs the IRON env (Python 3.14 venv with torch, transformers,
mlir-aie, ml_dtypes) and the NPU stack (`xrt` + `xrt-plugin-amdxdna`, memlock
unlimited — run under a login shell so `pam_limits` applies).

```bash
./containers/npu-stack/run.sh python -m engine info
# or, with an existing env active:
xdna-embed info     # confirm: NPU device present, memlock OK, models ready
```

Install (editable, no deps — runtime deps come from the IRON env):
```bash
uv pip install -e . --no-deps
```

Weights: BERT-384 aliases use `XDNA_WEIGHTS_<ALIAS>` or
`$XDNA_HOME/weights/<alias>/`, falling back to the HF cache; Qwen3-0.6B uses
`$QWEN_WEIGHTS` -> `$XDNA_HOME/weights/qwen3-0.6b` -> the HF cache. Compiled
GEMM families live under `$XDNA_GEMM_ROOT` or `$XDNA_HOME/iron/gemms/` (see
"Compile a model" above). `XDNA_HOME` defaults to the XDG cache
(`$XDG_CACHE_HOME/xdna-npu`, usually `~/.cache/xdna-npu`); legacy `XDNA_HOME` /
`XDNA_GEMM_ROOT` overrides still resolve to the old paths. `xdna-embed models`
reports each model's weights/kernels/target status, `prepare` downloads and
verifies the pinned published families, `doctor` separates device-stack
failures (exit 1) from missing model artifacts (exit 2), and `selftest` runs a
small CPU-vs-NPU cosine/latency check.

## Files

```
engine/
  cli.py        argparse subcommands + llama.cpp-style banner/timings
  backends.py   the data plane: Cpu/Gpu/NpuBackend, NpuModelAdapter + _NPU_FAMILIES, batching
  _frozen_seam.py  the one explicit serve/ import seam (ADR-0002)
  compile.py    xdna-embed compile: shape extraction, IRON GEMM build, family manifest
  npu_bert.py   compiled-family runtime: manifest GEMMs + the generic BERT forward
  auto.py       AutoBackend (calibrate + keep/drop pool + fallback)
  npu_geometry.py  the published bf16 xclbin geometry (NPU_COMPILED_M / BATCH)
  embeddings.py the POST /v1/embeddings + /v1/rerank contracts (validation/pool/shape)
  prometheus.py Prometheus exposition renderer over the same Metrics snapshot
  bench.py      benchmark rows, JSON child protocol, cosine verification + report
  server.py     stdlib HTTP server: micro-batch worker, pool, thin handler
  provision.py  model/kernel status + prepare + doctor + selftest (#207)
  models.py     ModelSpec registry (alias, hf_id, dim, pooling, npu adapter), all_specs + gemms_root
```
