"""Run the OpenAPI-RAG / Discovery-Agent experiments (paper Sec. IV-C..F) and write result files.

  python -m socrag.evaluate --embedder bge --strategies SUMMARY ENDPOINT_SPLIT_THIN --ks 5 10 20
  python -m socrag.evaluate --embedder oai --agent --ks 20 all
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .chunking import ENDPOINT_SPLIT_STRATEGIES, NON_ENDPOINT_STRATEGIES, STRATEGIES
from .common import ROOT, Benchmark, Queryset, count_tokens, extract_endpoints, load_restbench, load_socbenchd

RESULTS = ROOT / "results"


def score(retrieved: set, solution: list):
    tp = len(retrieved & set(solution))
    return tp, len(retrieved), len(solution)


def measurements(tp, total, sol, n_queries, tokens):
    recall = tp / sol if sol else math.nan
    precision = tp / total if total else math.nan
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else math.nan
    return {"recall": recall, "precision": precision, "f1": f1, "token": tokens / n_queries}


def run_rag(queryset: Queryset, retriever, ks):
    """Retrieve top-k chunks per query, collect the endpoints they relate to, score vs. the solution."""
    out = {}
    for k in ks:
        tp = total = sol = tokens = 0
        entries = []
        for q in queryset.queries:
            hits = retriever.retrieve(q.query, k)
            eps = {}
            for chunk, score_ in hits:
                for e in chunk.endpoints:
                    eps[e] = max(eps.get(e, -1e9), score_)
            a, b, c = score(set(eps), q.solution)
            tp, total, sol = tp + a, total + b, sol + c
            t = sum(count_tokens(ch.content) for ch, _ in hits)
            tokens += t
            entries.append(
                {"query": q.query, "solution": q.solution, "retrieved": sorted(eps), "recall": a / c,
                 "precision": a / b if b else None, "token": t,
                 "chunk_tokens": [count_tokens(ch.content) for ch, _ in hits]}
            )
        out[k] = {"name": queryset.name, "measurements": measurements(tp, total, sol, len(queryset.queries), tokens),
                  "entries": entries}
    return out


def run_agent(queryset: Queryset, agent):
    tp = total = sol = ptok = ctok = 0
    entries = []
    for q in queryset.queries:
        r = agent.query(q.query)
        a, b, c = score(set(r.endpoints), q.solution)
        tp, total, sol = tp + a, total + b, sol + c
        ptok += r.prompt_tokens
        ctok += r.completion_tokens
        entries.append({"query": q.query, "solution": q.solution, "retrieved": r.endpoints, "recall": a / c,
                        "precision": a / b if b else None, "response": r.response,
                        "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens})
    m = measurements(tp, total, sol, len(queryset.queries), ptok + ctok)
    m["token"] = {"prompt": ptok / len(queryset.queries), "completion": ctok / len(queryset.queries),
                  "total": (ptok + ctok) / len(queryset.queries)}
    return {"name": queryset.name, "measurements": m, "entries": entries}


def write(bench_name, embedder_name, strategy_path, k, results):
    d = RESULTS / bench_name / embedder_name / strategy_path
    d.mkdir(parents=True, exist_ok=True)
    (d / f"results_{k}.json").write_text(json.dumps(results, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="bge", choices=["oai", "bge", "nvidia", "ollama", "hash"])
    ap.add_argument("--benchmarks", nargs="+", default=["socbenchd", "restbench"])
    ap.add_argument("--instances", type=int, default=5, help="number of SOCBench-D instances")
    ap.add_argument("--domains", nargs="*", help="restrict SOCBench-D to these domain names")
    ap.add_argument("--strategies", nargs="+", default=None,
                    help="default: all endpoint-split strategies + whole-document/JSON families")
    ap.add_argument("--ks", nargs="+", default=["5", "10", "20"])
    ap.add_argument("--agent", action="store_true", help="run the Discovery Agent instead of plain RAG")
    ap.add_argument("--llm", default=None)
    args = ap.parse_args(argv)

    from .models import LLM, LLM_MODEL, get_embedder

    embedder = get_embedder(args.embedder)
    needs_llm = args.agent or any(s in ("SUMMARY", "QUERY_EXTRACTION", "CRAFT") for s in (args.strategies or ["SUMMARY"]))
    llm = LLM(args.llm or LLM_MODEL) if needs_llm else None
    strategies = args.strategies or (ENDPOINT_SPLIT_STRATEGIES + NON_ENDPOINT_STRATEGIES)
    ks = [k if k == "all" else int(k) for k in args.ks]

    benches = []
    if "socbenchd" in args.benchmarks:
        benches += load_socbenchd(args.instances)
    if "restbench" in args.benchmarks:
        benches.append(load_restbench())

    for bench in benches:
        qsets = [q for q in bench.querysets if not args.domains or q.name in args.domains]
        if args.agent:
            from .agent import DiscoveryAgent
            for k in ks:
                res = [run_agent(qs, DiscoveryAgent(qs.openapis, embedder, llm.client, llm.model, llm, k)) for qs in qsets]
                write(bench.name, embedder.name, "agent", k, {"name": bench.name, "results": res})
            continue
        from .index import make_retriever
        for s in strategies:
            per_k = {k: [] for k in ks}
            for qs in qsets:
                r = make_retriever(s, qs.openapis, embedder, llm)
                out = run_rag(qs, r, [k for k in ks if k != "all"])
                for k, v in out.items():
                    per_k[k].append(v)
            for k, res in per_k.items():
                if res:
                    write(bench.name, embedder.name, s.lower(), k, {"name": bench.name, "results": res})
            print(f"done {bench.name} {s}")


if __name__ == "__main__":
    main()
