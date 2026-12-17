# SOCBench / OpenAPI-RAG replication

Re-implementation of Pesl et al., *Retrieval-Augmented Generation for Service Discovery: Chunking Strategies and
Benchmarking* (IEEE TSC 2026). Data (SOCBench-D instances, RestBench, prompt templates) come from the authors'
MIT-licensed repo https://github.com/IAAS/SOCBench (see LICENSE.upstream). Code is a from-scratch implementation
(plain OpenAI + FAISS, no LlamaIndex).

| Paper | Code |
|---|---|
| OpenAPI RAG, chunk DB, top-k retrieval (Fig. 1) | `src/socrag/index.py` |
| 9 chunking strategies (Table I) | `src/socrag/chunking.py` |
| CRAFT multi-view retrieval (exactly k) | `src/socrag/index.py::CraftRetriever` |
| Discovery Agent (Fig. 2) | `src/socrag/agent.py` |
| SOCBench-D generator (Alg. 1+2) | `src/socrag/benchgen.py` |
| Experiments (recall/precision, tokens) | `src/socrag/evaluate.py` |
| Cross-domain avg, Pareto, stability, Friedman | `src/socrag/analysis.py` |

```
python3 -m venv .venv && .venv/bin/pip install openai numpy faiss-cpu tiktoken openapi-spec-validator scipy scikit-learn pandas pytest
# for bge / nvidia embedders also: sentence-transformers torch einops
export PYTHONPATH=src OPENAI_API_KEY=...
python -m pytest tests                                   # offline unit tests
python -m socrag.evaluate --embedder oai --ks 5 10 20     # all strategies, SOCBench-D (5 inst.) + RestBench
python -m socrag.evaluate --embedder oai --agent --ks 20 all
python -m socrag.analysis --benchmark socbenchd
python -m socrag.benchgen --out data/generated --instances 1   # regenerate a benchmark instance
```
`--embedder hash` is an offline stand-in for smoke tests only; it is not a paper embedding model.

## Notes / deviations
- CRAFT follows the paper text (endpoint kept if in >= 2 of the 3 result sets, exactly k results).
- RestBench uses all 94 endpoints (40 + 54); endpoints without a `description` are kept.
- Agent tool-calling is a plain OpenAI function-calling loop (cap 25 rounds); agent LLM = gpt-4o-2024-11-20.
- Embeddings use cosine (normalised inner product); LLM summaries/queries and embeddings are cached in `data/cache`.

## Free / local run with Ollama (no OpenAI key)
```
# install Ollama from https://ollama.com, then:
ollama pull llama3.1            # chat model (must support tool calling for --agent)
ollama pull nomic-embed-text    # embedding model
export PYTHONPATH=src
export SOCRAG_BASE_URL=http://localhost:11434/v1
export SOCRAG_LLM=llama3.1
export SOCRAG_EMBED_MODEL=nomic-embed-text
python -m socrag.evaluate --embedder ollama --instances 1 --domains energy --benchmarks socbenchd --strategies SUMMARY ENDPOINT_SPLIT_THIN --ks 5 10 20
python -m socrag.evaluate --embedder ollama --agent --instances 1 --domains energy --benchmarks socbenchd --ks 20 all
```
`SOCRAG_BASE_URL` works for any OpenAI-compatible server (set `SOCRAG_API_KEY` if it needs one). Results with
small local models will differ from the paper (gpt-4o + OpenAI/NV-Embed embeddings).
