"""Discovery Agent (paper Sec. III-A, Fig. 2 and IV-A).

An LLM tool-calling agent with two tools:
  1. endpoint_summary(query)  -> RAG over chunks whose content *and* embedding are "VERB /path: <LLM summary>"
                                 (top-k per call; k in {20, all}); used for each decomposed sub-task.
  2. get_endpoint_details(endpoint) -> full OpenAPI endpoint spec, fetched on demand.
The agent decomposes the query, calls tool 1 per sub-task, filters, and returns the list of
required endpoints ("VERB PATH", one per line). It does NOT invoke the endpoints.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import prompts
from .chunking import Chunk, endpoint_nodes, build_chunks
from .common import extract_endpoints
from .index import ChunkIndex

MAX_STEPS = 25  # safety cap on tool-call rounds


def build_summary_chunks(openapis, llm):
    """Chunks for the agent's RAG tool: content == embed text == '<VERB> <path>: <summary>'."""
    base = build_chunks("SUMMARY", openapis, llm)  # embed_text is the LLM summary, endpoints=[ 'VERB /path' ]
    out = []
    for c in base:
        text = f"{c.endpoints[0]}: {c.embed_text}"
        out.append(Chunk(text, text, c.endpoints))
    return out


def endpoint_lookup(openapis) -> dict:
    d = {}
    for oa in openapis:
        for n in endpoint_nodes(oa):
            d[f"{n['verb']} {n['path']}"] = json.dumps(n["endpoint"])
    return d


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "endpoint_summary",
            "description": "Gathers and provides concise summaries of service endpoints matching a (sub-)task description.",
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string", "description": "Natural language description of the (sub-)task to find endpoints for."}},
                "required": ["input"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_endpoint_details",
            "description": "Returns the OpenAPI endpoint specification for a specific endpoint.",
            "parameters": {
                "type": "object",
                "properties": {"endpoint": {"type": "string", "description": "The endpoint, formatted like '<verb> <path>', e.g., GET /weather"}},
                "required": ["endpoint"],
            },
        },
    },
]


@dataclass
class AgentResult:
    response: str
    endpoints: list
    prompt_tokens: int
    completion_tokens: int


def parse_endpoints(response: str, all_endpoints: list) -> list:
    """Endpoints from the catalogue that are named in the answer (exact token match, no prefix hits)."""
    found = []
    for ep in all_endpoints:
        if re.search(re.escape(ep) + r"(?=$|[\s,;:`'\")\]*]|\.(?:\s|$))", response):
            found.append(ep)
    return found


class DiscoveryAgent:
    def __init__(self, openapis: list, embedder, client, model: str, llm, top_k):
        """top_k: int (e.g. 20) or 'all' (the tool then always returns every endpoint)."""
        self.openapis = openapis
        self.client, self.model = client, model
        self.all_endpoints = [e for oa in openapis for e in extract_endpoints(oa)]
        self.index = ChunkIndex(build_summary_chunks(openapis, llm), embedder)
        self.details = endpoint_lookup(openapis)
        self.top_k = len(self.all_endpoints) if top_k == "all" else int(top_k)

    def _call_tool(self, name, args):
        if name == "endpoint_summary":
            hits = self.index.search(args.get("input", ""), self.top_k)
            return "\n".join(c.content for _, c, _ in hits)
        if name == "get_endpoint_details":
            ep = args.get("endpoint", "")
            return self.details.get(ep, f"The endpoint {ep} does not exist!")
        return f"Unknown tool {name}"

    def query(self, task: str) -> AgentResult:
        messages = [{"role": "user", "content": prompts.AGENT_TASK.format(task=task)}]
        pt = ct = 0
        text = ""
        for _ in range(MAX_STEPS):
            r = self.client.chat.completions.create(model=self.model, messages=messages, tools=TOOLS)
            pt += r.usage.prompt_tokens
            ct += r.usage.completion_tokens
            msg = r.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                text = msg.content or ""
                break
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": self._call_tool(call.function.name, args)}
                )
        return AgentResult(text, parse_endpoints(text, self.all_endpoints), pt, ct)
