import json
from types import SimpleNamespace as NS
from socrag.common import load_socbenchd
from socrag.models import HashEmbedder
from socrag.agent import DiscoveryAgent
from socrag.evaluate import run_agent, run_rag
from socrag.index import make_retriever


class FakeLLM:
    model = "fake"
    def chat_many(self, prompts):
        return [p.split('"description": "')[1][:80] if '"description": "' in p else "summary" for p in prompts]
    def chat(self, p): return self.chat_many([p])[0]


class FakeClient:
    """Calls endpoint_summary once, then answers with the first two returned endpoints."""
    def __init__(self): self.chat = NS(completions=self); self.n = 0
    def create(self, model, messages, tools):
        usage = NS(prompt_tokens=10, completion_tokens=5)
        if messages[-1]["role"] == "user":
            call = NS(id="1", function=NS(name="endpoint_summary", arguments=json.dumps({"input": "alerts"})))
            msg = NS(tool_calls=[call], content=None, model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "endpoint_summary", "arguments": "{\"input\": \"alerts\"}"}}]})
        else:
            lines = messages[-1]["content"].splitlines()[:2]
            eps = "\n".join(l.split(":")[0] for l in lines)
            msg = NS(tool_calls=None, content=eps, model_dump=lambda exclude_none=True: {"role": "assistant", "content": eps})
        return NS(usage=usage, choices=[NS(message=msg)])


def test_summary_rag_and_agent_offline():
    qs = load_socbenchd(1)[0].querysets[0]
    emb, llm = HashEmbedder(), FakeLLM()
    for s in ("SUMMARY", "QUERY_EXTRACTION", "CRAFT"):
        r = run_rag(qs, make_retriever(s, qs.openapis, emb, llm), [5, 20])
        assert set(r) == {5, 20} and 0 <= r[5]["measurements"]["recall"] <= 1
    ag = DiscoveryAgent(qs.openapis, emb, FakeClient(), "fake", llm, 20)
    res = run_agent(qs, ag)
    assert res["measurements"]["token"]["total"] == 30
    assert all(len(e["retrieved"]) == 2 for e in res["entries"])
    assert DiscoveryAgent(qs.openapis, emb, FakeClient(), "fake", llm, "all").top_k == 50
