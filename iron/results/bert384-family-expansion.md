# bert384 family expansion + `POST /v1/rerank` — device gate (#176)

The device-bound half of #176. All runs in `containers/npu-stack`
(`xdna-npu-stack:46`, XDNA 1 Phoenix, fw 1.5.5.391) against the published
MiniLM bf16 GEMM kernels (`$XDNA_HOME/iron/gemms/minilm-gemms-bf16-M4096`)
because all six static `bert384` aliases have the SAME four GEMM shapes
(qkvfused 384→1152, o 384→384, ffn1 384→1536, ffn2 1536→384) — no new xclbin
was built for any of them; the family is shape-defined and the frozen
`serve/forward_bf16.py` infers layer count / pooling from weights + spec.

## New aliases — NPU vs CPU cos (4-text smoke batch)

| alias | hf id | pooling | cos min | cos per text |
|---|---|---|---|---|
| `minilm-l12` | sentence-transformers/all-MiniLM-L12-v2 | mean | **0.999060** | 0.999236, 0.999315, 0.999060, 0.999435 |
| `multilingual-e5-small` | intfloat/multilingual-e5-small | mean | **0.999714** | 0.999714, 0.999715, 0.999825, 0.999814 |
| `gte-small` | thenlper/gte-small | mean | **0.999349** | 0.999692, 0.999789, 0.999653, 0.999349 |

All three configs are BERT 384/1536, 12 heads, 12 layers. Weights were fetched
from the HF hub into the container (no `XDNA_WEIGHTS_*` override); `list` shows
all three with adapter `bert384`; `bench -m gte-small -b npu --sizes 1,8`
produces rows (360.9 ms/text at batch 1, 46.1 ms/text at batch 8, dim 384).
No performance claim is made beyond row presence — #156 discipline (do not
compare wall times across sessions) applies.

## `POST /v1/rerank` end-to-end on the NPU

`EnginePool("minilm", "npu", 8, 0.0)` + real HTTP server, query
"a dog runs in the park" against three documents, `top_n=2`,
`return_documents=true`:

```
status 200  order [(2, 0.664741), (1, 0.417785)]
texts ['a dog is running', 'a puppy sprints through the grass']
meta {'backend': 'npu', 'batch_size': 4, 'wall_ms': 186.72, 'dim': 384}
```

`batch_size 4` is `[query, *documents]` in ONE worker submission — the query
and documents share one padded forward, which is why rerank costs about one
embed batch rather than N+1.

Device-bound like the existing kernel gates; CI pins the contract in
`tests/test_embeddings_api.py` (validation table, scoring, tie order, clamp,
error mapping) and the HTTP smoke in `tests/test_engine.py`.
