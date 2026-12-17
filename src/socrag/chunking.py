"""OpenAPI chunking strategies (paper Sec. III-B, Table I).

A strategy = splitting method (no split / endpoint split / JSON split) + refinement
(token chunking / remove examples / relevant fields / JSON-split token chunking / summary / query).
Every chunk has: `content` (returned to the user), `embed_text` (what gets embedded; may differ
from content, e.g. an LLM summary) and `endpoints` (['VERB /path', ...] it relates to, for scoring).
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

from . import prompts
from .common import encoding, extract_endpoints


@dataclass
class Chunk:
    content: str
    embed_text: str
    endpoints: list = field(default_factory=list)


# ---------------------------------------------------------------- splitting helpers
def endpoint_nodes(openapi: str):
    """Endpoint split: one node per described endpoint."""
    spec = json.loads(openapi)
    info = spec.get("info", {})
    for path, content in spec["paths"].items():
        for verb, ep in content.items():
            v = str(verb).lower()
            if v.startswith("x") or v == "parameters" or not isinstance(ep, dict):
                continue
            yield {
                "verb": verb.upper(),
                "path": path,
                "endpoint": ep,
                "title": info.get("title", ""),
                "service_description": info.get("description", ""),
            }


def endpoint_text(node: dict, ep=None) -> str:
    ep = node["endpoint"] if ep is None else ep
    return f"Endpoint: {node['verb']} {node['path']}\nSpecification:\n{json.dumps(ep)}"


def json_split(obj) -> str:
    """LlamaIndex-style JSONNodeParser: DFS over leaves, each leaf -> one 'key key ... value' line."""
    lines = []

    def dfs(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                dfs(v, path + [k])
        elif isinstance(o, list):
            for v in o:
                dfs(v, path)
        else:
            lines.append(" ".join(path + [str(o)]))

    dfs(obj, [])
    return "\n".join(lines)


def token_chunks(text: str, size: int, overlap: int) -> list:
    """Fixed-size token windows of `size` tokens; consecutive windows share `overlap` tokens."""
    assert size > 0 and overlap >= 0 and 2 * overlap < size
    enc = encoding()
    toks = enc.encode(text)
    out, start = [], 0
    while start < len(toks):
        out.append(enc.decode(toks[start:start + size]))
        if start + size >= len(toks):
            break
        start += size - overlap
    return out


def remove_examples(ep):
    """'remove example': drop requestBody (top level) and every 'examples' field recursively."""
    ep = copy.deepcopy(ep)
    ep.pop("requestBody", None)

    def rec(o):
        if isinstance(o, dict):
            for v in o.values():
                rec(v)
            o.pop("examples", None)
        elif isinstance(o, list):
            for v in o:
                rec(v)

    rec(ep)
    return ep


# ---------------------------------------------------------------- strategies
def _doc_endpoints(openapi, text):
    return [e for e in extract_endpoints(openapi) if e.split(" ", 1)[1] in text]


def _whole_document(size, overlap, use_json):
    def build(openapis, llm=None):
        chunks = []
        for oa in openapis:
            text = json_split(json.loads(oa)) if use_json else oa
            for c in token_chunks(text, size, overlap):
                chunks.append(Chunk(c, c, _doc_endpoints(oa, c)))
        return chunks
    return build


def _endpoint_based(refine):
    """refine(node, llm_answer) -> (content, embed_text); llm strategies pass `llm_prompt`."""
    def build(openapis, llm=None):
        nodes = [n for oa in openapis for n in endpoint_nodes(oa)]
        return [Chunk(*refine(n), [f"{n['verb']} {n['path']}"]) for n in nodes]
    return build


def _token_refine(size, overlap):
    # 'endpoint split + token chunking' with size 1024 -> in practice one chunk per endpoint.
    def build(openapis, llm=None):
        out = []
        for oa in openapis:
            for n in endpoint_nodes(oa):
                for c in token_chunks(endpoint_text(n), size, overlap):
                    out.append(Chunk(c, c, [f"{n['verb']} {n['path']}"]))
        return out
    return build


def _thin(n):
    t = endpoint_text(n, remove_examples(n["endpoint"]))
    return t, t


def _field(n):
    # content = full endpoint; embedding = relevant fields only (title, service desc., verb+path, endpoint desc.)
    fields = (
        f"Title: {n['title']}\nService description: {n['service_description']}\n"
        f"Endpoint: {n['verb']} {n['path']}\nEndpoint description: {n['endpoint'].get('description', '')}"
    )
    return endpoint_text(n), fields


def _endpoint_json(n):
    t = json_split(n["endpoint"])
    return t, t


def _llm_based(prompt_tpl):
    def build(openapis, llm):
        nodes = [n for oa in openapis for n in endpoint_nodes(oa)]
        answers = llm.chat_many([prompt_tpl.format(endpoint=json.dumps(n["endpoint"])) for n in nodes])
        return [Chunk(endpoint_text(n), a, [f"{n['verb']} {n['path']}"]) for n, a in zip(nodes, answers)]
    return build


# helper views used only by CRAFT (multi-view matching)
_description_view = _endpoint_based(lambda n: (endpoint_text(n), n["endpoint"].get("description", "")))
_name_view = _endpoint_based(lambda n: (endpoint_text(n), n["path"]))

STRATEGIES = {}
for _s in (100, 150, 200):
    for _l in (0, 20):
        STRATEGIES[f"WHOLE_DOCUMENT_{_s}_{_l}"] = _whole_document(_s, _l, False)
        STRATEGIES[f"JSON_{_s}_{_l}"] = _whole_document(_s, _l, True)
STRATEGIES.update(
    {
        "ENDPOINT_SPLIT_1024_0": _token_refine(1024, 0),
        "ENDPOINT_SPLIT_1024_20": _token_refine(1024, 20),
        "ENDPOINT_SPLIT_THIN": _endpoint_based(_thin),
        "ENDPOINT_SPLIT_FIELD": _endpoint_based(_field),
        "ENDPOINT_JSON": _endpoint_based(_endpoint_json),
        "QUERY_EXTRACTION": _llm_based(prompts.QUERY),
        "SUMMARY": _llm_based(prompts.SUMMARY),
        "ENDPOINT_DESCRIPTION": _description_view,
        "ENDPOINT_NAME": _name_view,
        # "CRAFT" is a retrieval-time combination of SUMMARY + ENDPOINT_NAME + ENDPOINT_DESCRIPTION (see index.py)
    }
)

# The nine Table-I strategies for endpoint-split plus the whole-document / JSON families used in the paper.
ENDPOINT_SPLIT_STRATEGIES = [
    "ENDPOINT_SPLIT_1024_0",
    "ENDPOINT_SPLIT_1024_20",
    "ENDPOINT_SPLIT_THIN",
    "ENDPOINT_SPLIT_FIELD",
    "ENDPOINT_JSON",
    "QUERY_EXTRACTION",
    "SUMMARY",
    "CRAFT",
]
NON_ENDPOINT_STRATEGIES = [k for k in STRATEGIES if k.startswith(("WHOLE_DOCUMENT", "JSON_"))]


def build_chunks(strategy: str, openapis: list, llm=None) -> list:
    return STRATEGIES[strategy](openapis, llm)
