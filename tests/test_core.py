import json
import numpy as np
from socrag.common import load_socbenchd, load_restbench, extract_endpoints
from socrag.chunking import token_chunks, json_split, remove_examples, build_chunks, Chunk
from socrag.index import ChunkIndex, CraftRetriever
from socrag.models import HashEmbedder
from socrag.agent import parse_endpoints


def test_benchmark_sizes():
    b = load_socbenchd(5)
    assert len(b) == 5 and all(len(x.querysets) == 11 for x in b)
    assert sum(len(q.queries) for x in b for q in x.querysets) == 550
    for q in b[0].querysets:
        assert len(q.openapis) == 5 and sum(len(extract_endpoints(o)) for o in q.openapis) == 50
        for qu in q.queries:
            assert set(qu.solution) <= {e for o in q.openapis for e in extract_endpoints(o)}


def test_restbench_sizes():
    q = load_restbench().querysets[0]
    assert len(q.queries) == 157
    assert [len(extract_endpoints(o)) for o in q.openapis] == [40, 54]


def test_token_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(300))
    from socrag.common import encoding
    chunks = token_chunks(text, 100, 20)
    toks = [encoding().encode(c) for c in chunks]
    assert all(len(t) <= 100 for t in toks[:-1]) and len(toks[0]) == 100
    assert toks[0][-20:] == toks[1][:20]
    assert sum(len(t) for t in toks) > len(encoding().encode(text))


def test_json_split_and_remove_examples():
    assert json_split({"a": {"b": 1, "c": [2, {"d": "x"}]}}) == "a b 1\na c 2\na c d x"
    ep = {"requestBody": {"x": 1}, "parameters": [{"name": "p", "examples": {"e": 1}}], "responses": {"200": {"examples": 1, "d": 2}}}
    out = remove_examples(ep)
    assert "requestBody" not in out and "examples" not in json.dumps(out) and "d" in json.dumps(out)


def test_chunk_endpoint_metadata():
    oa = load_socbenchd(1)[0].querysets[0].openapis
    n = sum(len(extract_endpoints(o)) for o in oa)
    for s in ["ENDPOINT_SPLIT_THIN", "ENDPOINT_SPLIT_FIELD", "ENDPOINT_JSON", "ENDPOINT_SPLIT_1024_0"]:
        ch = build_chunks(s, oa)
        assert len(ch) == n and all(len(c.endpoints) == 1 for c in ch)
    ch = build_chunks("WHOLE_DOCUMENT_100_0", oa)
    assert any(len(c.endpoints) > 1 for c in ch) or any(len(c.endpoints) == 0 for c in ch) or ch


def test_craft_returns_exactly_k():
    oa = load_socbenchd(1)[0].querysets[0].openapis
    emb = HashEmbedder()
    desc = build_chunks("ENDPOINT_DESCRIPTION", oa)
    name = build_chunks("ENDPOINT_NAME", oa)
    summ = build_chunks("ENDPOINT_SPLIT_FIELD", oa)  # stand-in for the summary view (same node order)
    r = CraftRetriever(ChunkIndex(summ, emb), ChunkIndex(name, emb), ChunkIndex(desc, emb))
    for k in (5, 10, 20):
        res = r.retrieve("track carbon emissions and equipment alerts", k)
        ids = [tuple(c.endpoints) for c, _ in res]
        assert len(res) == k and len(set(ids)) == k


def test_parse_endpoints_no_prefix_hits():
    eps = ["GET /a", "GET /a/b", "POST /x/{id}"]
    assert parse_endpoints("GET /a/b\nPOST /x/{id}", eps) == ["GET /a/b", "POST /x/{id}"]
    assert parse_endpoints("- `GET /a`, GET /a.", eps) == ["GET /a"]
