"""engine/reranker.py — the cross-encoder on the qwen family (#223).

Device-free throughout: the decoder-equivalence pins run a tiny fake model
through a numpy matmul "NPU", the scoring math uses stubbed logits, and the
endpoint/CLI tests inject scorer factories. The real-device measurement this
module enables is recorded in engine/README.md.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from engine import cli as engine_cli
from engine import embeddings, models, reranker
from xdna_npu.errors import StackNotReadyError

SPEC = models.REGISTRY["qwen3-reranker"]


# ─── prompt protocol (pinned against the model card) ────────────────────────

def test_prompt_matches_the_model_card_verbatim():
    p = reranker.full_prompt("Given a query, retrieve relevant passages",
                             "what feeds the funnel?",
                             "Eight AIE columns feed one funnel.")
    assert p == (
        '<|im_start|>system\n'
        'Judge whether the Document meets the requirements based on the Query '
        'and the Instruct provided below. Note that the answer can only be '
        '"yes" or "no".<|im_end|>\n'
        '<|im_start|>user\n'
        '<Instruct>: Given a query, retrieve relevant passages\n'
        '<Query>: what feeds the funnel?\n'
        '<Document>: Eight AIE columns feed one funnel.<|im_end|>\n'
        '<|im_start|>assistant\n'
        '<think>\n\n</think>\n\n'
    )
    assert reranker.DOC_TAIL.endswith("</think>\n\n")


# ─── token budgeting ────────────────────────────────────────────────────────

class _FakeTok:
    """One token per character of the input — lengths are trivially checkable."""

    def __init__(self):
        self.pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [7 + (ord(c) % 9) for c in text]}

    def convert_tokens_to_ids(self, token):
        return {"yes": 939, "no": 944}[token]


def test_pair_ids_truncates_the_document_and_keeps_the_tail():
    tok = _FakeTok()
    head = reranker.prompt_head("inst", "q")
    tail = reranker.DOC_TAIL
    doc = "x" * 10_000
    ids = reranker.pair_ids(tok, "inst", "q", doc, seq=512)
    assert len(ids) == 512
    assert ids[:len(head)] == tok(head)["input_ids"]
    assert ids[len(ids) - len(tail):] == tok(tail)["input_ids"]


def test_pair_ids_passes_short_documents_through_untouched():
    tok = _FakeTok()
    doc = "short document"
    ids = reranker.pair_ids(tok, "inst", "q", doc, seq=512)
    head = reranker.prompt_head("inst", "q")
    doc_ids = tok(doc)["input_ids"]
    assert ids[:len(head)] == tok(head)["input_ids"]
    assert ids[len(head):len(head) + len(doc_ids)] == doc_ids
    assert len(ids) < 512


def test_pair_ids_refuses_an_over_budget_query():
    with pytest.raises(ValueError, match="no room for a document"):
        reranker.pair_ids(_FakeTok(), "i" * 600, "q", "doc", seq=512)


def test_pad_batch_right_pads_and_masks():
    ids, mask = reranker.pad_batch([[5, 6, 7], [8]], seq=6, pad_id=99)
    assert ids.tolist() == [[5, 6, 7, 99, 99, 99], [8, 99, 99, 99, 99, 99]]
    assert mask.tolist() == [[1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]]


# ─── decoder equivalence (tiny fake model, fake NPU) ────────────────────────

@pytest.fixture()
def tiny_qwen(monkeypatch):
    """A 1-layer, H=8 qwen model assembled with the frozen callables.

    `build_model` hardcodes the production splits (2048/1024/1024), so the
    fixture builds the layer dict itself but through the SAME Linear/_Fused
    Linear classes and dtype flow — what the equivalence test needs.
    """
    import qwen_forward
    from ml_dtypes import bfloat16

    def _w(*shape):
        rng = np.random.default_rng(11)
        return (rng.normal(size=shape) * 0.05).astype(bfloat16)

    def fake_run(A, WT):
        return (A.astype(np.float32) @ WT.astype(np.float32)).astype(bfloat16)

    eps = qwen_forward.EPS
    meta = {"H": 8, "NL": 1, "NQ": 2, "NKV": 1, "HD": 4,
            "EPS": eps, "THETA": qwen_forward.THETA}
    qkv = np.concatenate([_w(8, 8), _w(4, 8), _w(4, 8)], 0)   # [16, 8]
    gu = np.concatenate([_w(8, 8), _w(8, 8)], 0)              # [16, 8]
    model = {
        "embed": torch.from_numpy(_w(16, 8).astype(np.float32)).bfloat16(),
        "final_ln": torch.from_numpy(_w(8).astype(np.float32)).bfloat16(),
        "layers": [{
            "qkv": qwen_forward._FusedLinear(qkv, fake_run, [8, 4, 4]),
            "o": qwen_forward.Linear(_w(8, 8), fake_run),
            "gate_up": qwen_forward._FusedLinear(gu, fake_run, [8, 8]),
            "down": qwen_forward.Linear(_w(8, 8), fake_run),
            "in_ln": torch.from_numpy(_w(8).astype(np.float32)).bfloat16(),
            "post_ln": torch.from_numpy(_w(8).astype(np.float32)).bfloat16(),
            "q_norm": torch.from_numpy(_w(4).astype(np.float32)).bfloat16(),
            "k_norm": torch.from_numpy(_w(4).astype(np.float32)).bfloat16(),
        }],
    }
    return model, meta, fake_run


def test_hidden_last_matches_an_independent_torch_reference(tiny_qwen):
    """The same weights through a straight torch decoder (fp32) written here
    from the architecture spec, not from either implementation."""
    model, meta, run = tiny_qwen
    ids = np.array([[1, 2, 3, 4, 5, 6]])
    mask = np.array([[1, 1, 1, 1, 1, 1]])
    got = reranker.hidden_last(model, ids, mask, run, meta).float()

    eps, theta, hd = meta["EPS"], meta["THETA"], meta["HD"]
    nq, nkv = meta["NQ"], meta["NKV"]
    seq = ids.shape[1]
    ly = model["layers"][0]

    def w32(t):
        # numpy [K, N] weight -> torch [N, K] fp32 (the Linear orientation)
        return torch.from_numpy(np.ascontiguousarray(t.T.astype(np.float32)))

    def lin(x, wt):
        # mirror fake_run: fp32 matmul, output rounded to bf16
        return torch.nn.functional.linear(x.float(), w32(wt)).bfloat16()

    def norm(x, w):
        o = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()
        return o.to(x.dtype)

    cosv, sinv = reranker._rope_cos_sin(seq, theta, hd)
    cos_f = cosv[None, :, None, :]
    sin_f = sinv[None, :, None, :]

    def rope(t):
        # frozen dtype flow: bf16 t * fp32 cos promotes to fp32, no cast back
        t1 = t[..., :t.shape[-1] // 2]
        t2 = t[..., t.shape[-1] // 2:]
        rot = torch.cat([-t2, t1], -1)
        return t * torch.cat([cos_f, cos_f], -1) \
            + rot * torch.cat([sin_f, sin_f], -1)

    res = model["embed"][torch.from_numpy(ids)]
    x = norm(res, ly["in_ln"])
    qkv = lin(x, ly["qkv"].WT)
    k_dim = nkv * hd
    q, k, v = torch.split(qkv, [nq * hd, k_dim, k_dim], -1)
    q = q.reshape(1, seq, nq, hd)
    k = k.reshape(1, seq, nkv, hd)
    v = v.reshape(1, seq, nkv, hd)
    q = norm(q, ly["q_norm"])
    k = norm(k, ly["k_norm"])
    q = rope(q)
    k = rope(k)
    q = q.permute(0, 2, 1, 3)
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)
    k = k.repeat_interleave(nq // nkv, 1)
    v = v.repeat_interleave(nq // nkv, 1)
    scores = (q.float() @ k.float().transpose(-2, -1)) / float(np.sqrt(hd))
    causal = torch.triu(torch.full((seq, seq), -1e4, dtype=torch.bfloat16), diagonal=1)
    attn = torch.softmax(scores + causal, -1).to(torch.bfloat16)
    ctx = (attn @ v).permute(0, 2, 1, 3).reshape(1, seq, nq * hd)
    res = res + lin(ctx, ly["o"].WT)
    h2 = norm(res, ly["post_ln"])
    gu = lin(h2, ly["gate_up"].WT)
    gate, up = torch.split(gu, [8, 8], -1)
    res = res + lin(torch.nn.functional.silu(gate) * up, ly["down"].WT)
    x = norm(res, model["final_ln"])
    ref = x[0, -1]
    cos = torch.nn.functional.cosine_similarity(got[0].float(), ref.float(), dim=0)
    assert float(cos) > 0.999, f"decoder diverged from reference: cos={float(cos)}"


def test_padded_row_scores_like_the_row_alone(tiny_qwen):
    """Batching-invariance: right padding must not move ANY row's last-token
    hidden state — the short row too, or a dropped padding mask term would
    let it attend the pad region behind it (the regression this pins)."""
    model, meta, run = tiny_qwen
    tok = _FakeTok()
    row = reranker.pair_ids(tok, "inst", "q", "a document about funnels",
                            seq=512)
    short = row[:40]
    ids_b, mask_b = reranker.pad_batch([row, short], 512, tok.pad_token_id)
    hb = reranker.hidden_last(model, ids_b, mask_b, run, meta)
    for i, r in ((0, row), (1, short)):
        ids_a, mask_a = reranker.pad_batch([r], 512, tok.pad_token_id)
        ha = reranker.hidden_last(model, ids_a, mask_a, run, meta)
        cos = torch.nn.functional.cosine_similarity(ha[0].float(),
                                                    hb[i].float(), dim=0)
        assert float(cos) > 0.999, f"row {i} moved under batching: cos={cos}"


# ─── score math ──────────────────────────────────────────────────────────────

def test_yes_no_scores_softmax_over_the_pair(monkeypatch):
    model = {"embed": torch.tensor([[1.0, 0.0], [0.0, 1.0]]).bfloat16()}
    h = torch.tensor([[3.0, 1.0], [1.0, 3.0]]).bfloat16()
    monkeypatch.setattr(reranker, "hidden_last", lambda *a, **k: h)
    meta = {"H": 2, "NL": 0, "NQ": 1, "NKV": 1, "HD": 2, "EPS": 1e-6,
            "THETA": 1e6}
    ids = np.ones((2, 4), dtype=np.int64)
    mask = np.ones((2, 4), dtype=np.int64)
    scores = reranker.yes_no_scores(model, ids, mask, None, meta,
                                    yes_id=1, no_id=0)
    # logits [no=3, yes=1] -> P(yes)=sigmoid(-2); row 1 flips the pair
    expected_lo = 1.0 / (1.0 + np.exp(np.float32(2.0)))  # sigmoid(-2)
    assert scores[0] == pytest.approx(expected_lo, abs=1e-4)
    assert scores[1] == pytest.approx(1.0 - expected_lo, abs=1e-4)
    assert scores.dtype == np.float32


# ─── the scorer object ───────────────────────────────────────────────────────

def test_scorer_chunks_fill_the_compiled_m(monkeypatch):
    """Every forward must fill the compiled M exactly (qwen_backend asserts):
    short tail chunks are padded with fully-masked discard rows (#223)."""
    tok = _FakeTok()
    calls = []

    def fake_scores(model, ids, mask, run, meta, yes_id, no_id):
        calls.append((ids.shape, mask.sum(1).tolist()))
        # 0.5 for real rows, 0.0 for the discard padding — the slice-back
        # below must drop every padded value
        return np.asarray(mask.sum(1) > 0, dtype=np.float32)

    monkeypatch.setattr(reranker, "yes_no_scores", fake_scores)
    sc = reranker.CrossEncoderScorer(SPEC, tok, model=None, run=None,
                                     meta={}, device="cpu")
    docs = [f"doc {i}" for i in range(5)]
    out = sc.score("query", docs, batch=2)
    assert out.shape == (5,)
    assert [c[0] for c in calls] == [(2, 512), (2, 512), (2, 512)]
    assert calls[0][1] == calls[1][1]        # both rows real in full chunks
    assert calls[2][1][-1] == 0              # tail chunk: last row fully masked
    assert calls[2][1][0] > 0                # ...but the real row survives
    # results sliced back to the real rows only — no 0.0 from the pad row
    assert out.tolist() == [1.0] * 5  # real rows keep their score, pad dropped


def test_scorer_npu_path_holds_the_npu_lock(monkeypatch):
    from engine import backends
    tok = _FakeTok()
    entered = []

    class _Lock:
        def __enter__(self):
            entered.append("lock")
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(backends, "_NPU_LOCK", _Lock(), raising=False)
    monkeypatch.setattr(reranker, "yes_no_scores",
                        lambda *a, **k: np.ones(1, np.float32))
    sc = reranker.CrossEncoderScorer(SPEC, tok, None, None, {}, device="npu")
    sc.score("q", ["d"])
    assert entered == ["lock"]  # the stub replaced the real lock and WAS taken


# ─── registry / adapter facts ───────────────────────────────────────────────

def test_reranker_registry_entry():
    assert (SPEC.hf_id, SPEC.dim, SPEC.max_seq, SPEC.pooling, SPEC.normalize,
            SPEC.npu) == ("Qwen/Qwen3-Reranker-0.6B", 1, 512, "rerank",
                          False, "qwen-rerank")


def test_cross_encoder_marker_and_adapter_map():
    from engine.compile import ADAPTER_FAMILIES
    assert reranker.is_cross_encoder(SPEC)
    assert not reranker.is_cross_encoder(models.REGISTRY["minilm"])
    assert ADAPTER_FAMILIES["qwen-rerank"] is None  # decoder: load-time checks


def test_embed_paths_refuse_a_cross_encoder():
    from engine.backends import make_backend
    with pytest.raises(RuntimeError, match="not an embedder"):
        make_backend("npu", SPEC)
    with pytest.raises(RuntimeError, match="not an embedder"):
        make_backend("cpu", SPEC)


# ─── POST /v1/rerank contract ───────────────────────────────────────────────

class _FakePool:
    default_alias = "minilm"
    default_backend = "cpu"

    def get(self, alias, backend):
        raise AssertionError("bi-encoder pool must not load for a cross-encoder")


def _stub_cpu_scorer(monkeypatch, scores, error=None):
    def factory(spec):
        def score(query, documents, instruction=reranker.DEFAULT_INSTRUCTION):
            if error is not None:
                raise error
            return np.asarray(scores[:len(documents)], dtype=np.float32)
        return score
    monkeypatch.setattr(reranker, "cpu_scorer", factory)


def test_handle_rerank_cross_encoder_orders_and_shapes(monkeypatch):
    _stub_cpu_scorer(monkeypatch, [0.3, 0.9, 0.5])
    body = {"model": "qwen3-reranker", "query": "funnel",
            "documents": ["a", "b", "c"], "backend": "cpu",
            "return_documents": True}
    status, payload = embeddings.handle_rerank(body, _FakePool(), embeddings.Limits())
    assert status == 200
    assert payload["model"] == "qwen3-reranker"
    assert [r["index"] for r in payload["results"]] == [1, 2, 0]
    assert payload["results"][0]["document"]["text"] == "b"
    assert payload["xdna_meta"]["scoring"] == "cross-encoder-cpu"
    assert payload["xdna_meta"]["dim"] == 1


def test_handle_rerank_cross_encoder_top_n_and_no_docs_field(monkeypatch):
    _stub_cpu_scorer(monkeypatch, [0.3, 0.9, 0.5])
    body = {"model": "qwen3-reranker", "query": "funnel",
            "documents": ["a", "b", "c"], "backend": "cpu", "top_n": 2}
    status, payload = embeddings.handle_rerank(body, _FakePool(), embeddings.Limits())
    assert status == 200
    assert len(payload["results"]) == 2
    assert "document" not in payload["results"][0]


def test_handle_rerank_cross_encoder_maps_the_taxonomy(monkeypatch):
    _stub_cpu_scorer(monkeypatch, [], error=StackNotReadyError("no device"))
    body = {"model": "qwen3-reranker", "query": "q",
            "documents": ["a"], "backend": "cpu"}
    status, payload = embeddings.handle_rerank(body, _FakePool(), embeddings.Limits())
    assert status == 503 and payload["error"]["type"] == "service_unavailable"

    _stub_cpu_scorer(monkeypatch, [], error=ValueError("no room for a document"))
    status, payload = embeddings.handle_rerank(body, _FakePool(), embeddings.Limits())
    assert status == 400 and payload["error"]["type"] == "invalid_request_error"

    _stub_cpu_scorer(monkeypatch, [], error=RuntimeError("kernel exploded"))
    status, payload = embeddings.handle_rerank(body, _FakePool(), embeddings.Limits())
    assert status == 500 and payload["error"]["type"] == "inference_error"


def test_handle_rerank_bi_encoder_meta_names_the_scoring(monkeypatch):
    """The cosine path keeps working and now states what it is."""
    body = {"model": "minilm", "query": "q", "documents": ["a"]}
    status, payload = embeddings.handle_rerank(
        body, _EmbedPoolStub(), embeddings.Limits())
    assert status == 200
    assert payload["xdna_meta"]["scoring"] == "bi-encoder"


class _EmbedPoolStub:
    default_alias = "minilm"
    default_backend = "cpu"

    class _Worker:
        backend_name = "cpu"

        def submit(self, texts):
            o = type("O", (), {})()
            o.vecs = np.array([[1.0, 0.0], [1.0, 0.5]], dtype=np.float32)
            o.batch_size = 2
            o.wall_ms = 1.0
            return o

    def get(self, alias, backend):
        return self._Worker(), models.REGISTRY["minilm"]


# ─── CLI ────────────────────────────────────────────────────────────────────

def test_cli_rerank_happy_json_and_text(monkeypatch, capsys):
    def factory(spec):
        return lambda query, documents, instruction=reranker.DEFAULT_INSTRUCTION: \
            np.array([0.2, 0.8], dtype=np.float32)
    monkeypatch.setattr(reranker, "npu_scorer", factory)
    argv = ["rerank", "--query", "funnel", "doc one", "doc two", "--json"]
    with pytest.raises(SystemExit) as ei:
        engine_cli.main(argv)
    assert ei.value.code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["results"][0]["index"] == 1
    assert out["model"] == "qwen3-reranker"

    argv = ["rerank", "--query", "funnel", "doc one", "doc two", "--top-n", "1"]
    with pytest.raises(SystemExit) as ei:
        engine_cli.main(argv)
    assert ei.value.code == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines()
             if ln.strip()]
    assert len(lines) == 1 and "doc two" in lines[0]


def test_cli_rerank_refuses_an_embedder_and_maps_errors(monkeypatch, capsys):
    with pytest.raises(SystemExit) as ei:
        engine_cli.main(["rerank", "--query", "q", "d", "-m", "minilm"])
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "is an embedder" in err and "qwen3-reranker" in err

    def boom(spec):
        raise StackNotReadyError("no device")
    monkeypatch.setattr(reranker, "npu_scorer", boom)
    with pytest.raises(SystemExit) as ei:
        engine_cli.main(["rerank", "--query", "q", "d"])
    assert ei.value.code == 1


# ─── provisioning ───────────────────────────────────────────────────────────

def test_prepare_weight_files_follow_the_family(monkeypatch):
    from engine import provision
    from engine.compile import ADAPTER_FAMILIES
    assert provision._weight_files_for(SPEC) == provision.QWEN_WEIGHT_FILES
    assert provision._weight_files_for(models.REGISTRY["minilm"]) == \
        provision.WEIGHT_FILES
    assert {"vocab.json", "merges.txt"} <= set(provision.QWEN_WEIGHT_FILES)
    assert "vocab.txt" not in provision.QWEN_WEIGHT_FILES
    assert ADAPTER_FAMILIES.get("qwen-rerank", "?") is None


def test_qwen_rerank_shares_the_kernel_artifacts_and_roots(monkeypatch, tmp_path):
    from engine import provision
    assert provision.KERNEL_ARTIFACTS["qwen-rerank"] is provision.KERNEL_ARTIFACTS["qwen"]
    monkeypatch.setenv("XDNA_QWEN_ROOT", str(tmp_path / "qwen-gemms"))
    root = provision._kernel_root(SPEC)
    assert root == tmp_path / "qwen-gemms"
    w = tmp_path / "w"
    w.mkdir()
    (w / "model.safetensors").write_bytes(b"w")
    monkeypatch.setenv("QWEN_WEIGHTS", str(w / "model.safetensors"))
    assert provision.find_weights_path(SPEC) == w


# ─── wiring: the two scorer factories + seam branches ───────────────────────

def test_enc_ids_normalises_attribute_and_nested_forms():
    class _AttrEnc:
        input_ids = [[5, 6]]

    assert reranker._enc_ids(_AttrEnc()) == [5, 6]
    assert reranker._enc_ids({"input_ids": [[7, 8]]}) == [7, 8]
    assert reranker._enc_ids({"input_ids": [9]}) == [9]


def test_scorer_name_is_the_device():
    sc = reranker.CrossEncoderScorer(SPEC, _FakeTok(), None, None, {},
                                     device="cpu")
    assert sc.name == "cpu"


def test_npu_scorer_wires_the_shared_engine(monkeypatch):
    from engine import backends
    sent = {}

    def fake_engine(spec):
        sent["spec"] = spec
        return (_FakeTok(), "model", {"H": 8}, "run")

    monkeypatch.setattr(backends, "qwen_rerank_engine", fake_engine)
    sc = reranker.npu_scorer(SPEC)
    assert sent["spec"] is SPEC
    assert isinstance(sc, reranker.CrossEncoderScorer)
    assert sc.device == "npu" and sc.model == "model" and sc.run == "run"
    assert sc.yes_id == 939 and sc.no_id == 944 and sc.pad_id == 0


def test_cpu_scorer_runs_the_transformers_reference(monkeypatch):
    """The reference scorer, wired end-to-end over stubbed transformers: the
    same prompt + yes/no protocol, logits at the mask's last position."""
    import torch
    import transformers

    class _Tok(_FakeTok):
        pad_token_id = 0

    captured = {}

    class _FakeModel:
        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            captured["ids"] = input_ids
            captured["mask"] = attention_mask
            b, s = input_ids.shape
            # deterministic logits: yes grows with the row's real-token count
            rows = attention_mask.sum(1)
            logits = torch.zeros(b, s, 1000)
            logits[:, :, 939] = rows.float()[:, None]        # yes id
            logits[:, :, 944] = rows.float()[:, None] + 1.0  # no id wins by 1
            return type("O", (), {"logits": logits})()

    monkeypatch.setattr(transformers, "AutoTokenizer",
                        type("T", (), {"from_pretrained": staticmethod(
                            lambda *a, **k: _Tok())}))
    monkeypatch.setattr(transformers, "AutoModelForCausalLM",
                        type("M", (), {"from_pretrained": staticmethod(
                            lambda *a, **k: _FakeModel())}))
    score = reranker.cpu_scorer(SPEC)
    out = score("query", ["doc one", "doc two"])
    assert out.shape == (2,)
    # no-logit wins by exactly 1 -> P(yes) = sigmoid(-1), strictly in (0, 1)
    assert ((out > 0) & (out < 1)).all()
    assert out[0] == out[1]  # same-length docs -> same score
    assert out[0] == pytest.approx(1.0 / (1.0 + np.exp(np.float32(1.0))),
                                   abs=1e-5)


def test_shared_qwen_strips_the_model_prefix_and_refuses_junk(monkeypatch):
    """The checkpoint-layout seam (#223): model.-prefixed keys are stripped;
    neither layout is a loud RuntimeError."""
    import sys
    import types

    from engine import backends

    def _install(weights):
        qb = types.ModuleType("qwen_backend")

        class QwenBf16Backend:
            def run(self, A, WT):
                return A @ WT
        qb.QwenBf16Backend = QwenBf16Backend
        qb.ROOT = "old"
        qf = types.ModuleType("qwen_forward")
        qf.forward = lambda *a: None
        qf.load_model = lambda sp, run: ("model", sp)
        qf.load_weights = lambda sp: weights
        qf.build_model = lambda raw, run: ("model", raw)
        qf.H, qf.NL, qf.NQ, qf.NKV, qf.HD = 8, 1, 2, 1, 4
        qf.EPS, qf.THETA = 1e-6, 1e6
        monkeypatch.setitem(sys.modules, "qwen_backend", qb)
        monkeypatch.setitem(sys.modules, "qwen_forward", qf)
        import transformers
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                            lambda x: "tok")
        monkeypatch.setattr(backends, "_resolve_qwen_weights",
                            lambda spec: "/qw/model.safetensors")

    backends._QWEN_SHARED.clear()
    _install({"layers.0.self_attn.q_proj.weight": 1})
    s = backends._shared_qwen(SPEC)
    assert s.weights == {"layers.0.self_attn.q_proj.weight": 1}
    assert s.meta["H"] == 8
    tok2, model2, meta2, run2 = backends.qwen_rerank_engine(SPEC)
    assert (tok2, model2, meta2) == ("tok", ("model", s.weights), s.meta)
    assert run2 == s.npu.run

    backends._QWEN_SHARED.clear()
    _install({"unrelated": 1})
    with pytest.raises(RuntimeError, match="neither bare nor model.-prefixed"):
        backends._shared_qwen(SPEC)
    backends._QWEN_SHARED.clear()


def test_cli_rerank_cpu_backend_and_remaining_error_maps(monkeypatch, capsys):
    def cpu_factory(spec):
        return lambda query, documents, instruction=reranker.DEFAULT_INSTRUCTION: \
            np.array([0.7] * len(documents), dtype=np.float32)
    monkeypatch.setattr(reranker, "cpu_scorer", cpu_factory)
    with pytest.raises(SystemExit) as ei:
        engine_cli.main(["rerank", "--query", "q", "d1", "d2", "-b", "cpu"])
    assert ei.value.code == 0
    assert "cpu" in capsys.readouterr().err

    def value_error(spec):
        def score(*a, **k):
            raise ValueError("no room for a document")
        return score
    monkeypatch.setattr(reranker, "npu_scorer", value_error)
    with pytest.raises(SystemExit) as ei:
        engine_cli.main(["rerank", "--query", "q", "d"])
    assert ei.value.code == 2

    def runtime_error(spec):
        def score(*a, **k):
            raise RuntimeError("kernel exploded")
        return score
    monkeypatch.setattr(reranker, "npu_scorer", runtime_error)
    with pytest.raises(SystemExit) as ei:
        engine_cli.main(["rerank", "--query", "q", "d"])
    assert ei.value.code == 1


def test_handle_rerank_maps_import_and_os_errors_to_503(monkeypatch):
    body = {"model": "qwen3-reranker", "query": "q",
            "documents": ["a"], "backend": "cpu"}
    for exc in (ImportError("no pyxrt"), OSError("weights vanished")):
        def factory(spec, exc=exc):
            def score(*a, **k):
                raise exc
            return score
        monkeypatch.setattr(reranker, "cpu_scorer", factory)
        status, payload = embeddings.handle_rerank(body, _FakePool(),
                                                   embeddings.Limits())
        assert status == 503, exc
        assert payload["error"]["type"] == "service_unavailable"


def test_handle_rerank_npu_scorer_import_error_maps_503(monkeypatch):
    """The npu factory raising ImportError (no pyxrt) is the env 503 too."""
    body = {"model": "qwen3-reranker", "query": "q",
            "documents": ["a"], "backend": "npu"}

    def factory(spec):
        raise ImportError("no pyxrt")
    monkeypatch.setattr(reranker, "npu_scorer", factory)
    status, payload = embeddings.handle_rerank(body, _FakePool(),
                                               embeddings.Limits())
    assert status == 503


def test_handle_rerank_cross_encoder_npu_branch(monkeypatch):
    """(#227 coverage) the non-cpu backend takes the npu scorer + label."""
    def factory(spec):
        def score(query, documents, instruction=reranker.DEFAULT_INSTRUCTION):
            return np.asarray([0.1, 0.8, 0.4][:len(documents)], dtype=np.float32)
        return score
    monkeypatch.setattr(reranker, "npu_scorer", factory)
    body = {"model": "qwen3-reranker", "query": "q",
            "documents": ["a", "b", "c"], "backend": "npu"}
    status, payload = embeddings.handle_rerank(body, _FakePool(), embeddings.Limits())
    assert status == 200
    assert payload["xdna_meta"]["scoring"] == "cross-encoder"
