"""Shared helpers: benchmark data model/loading, endpoint extraction, token counting."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

_ENC = None


def encoding():
    """Token counting uses the gpt-4o tokenizer (paper, Sec. IV-D)."""
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.encoding_for_model("gpt-4o")
    return _ENC


def count_tokens(text: str) -> int:
    return len(encoding().encode(text))


@dataclass
class Query:
    query: str
    solution: list


@dataclass
class Queryset:
    """One domain (SOCBench-D) or the whole RestBench: queries + the OpenAPIs to search."""
    name: str
    queries: list
    openapis: list  # JSON strings


@dataclass
class Benchmark:
    name: str
    querysets: list = field(default_factory=list)


def extract_endpoints(openapi: str) -> list:
    """All 'VERB /path' endpoints (RestBench: 40 Spotify + 54 TMDB, matching the paper)."""
    spec = json.loads(openapi)
    out = []
    for path, content in spec["paths"].items():
        for verb, ep in content.items():
            v = str(verb).lower()
            if v.startswith("x") or v == "parameters" or not isinstance(ep, dict):
                continue
            out.append(f"{verb.upper()} {path}")
    return out


def load_socbenchd(count: int = 5, root: Path = None) -> list:
    """Load the released SOCBench-D instances (5 instances x 11 domains x 10 queries)."""
    # accept data/socbenchd/socbenchd_N (default) or data/socbenchd_N
    if root is None:
        root = DATA / "socbenchd" if (DATA / "socbenchd").exists() else DATA
    benchmarks = []
    for i in range(1, count + 1):
        inst = root / f"socbenchd_{i}"
        bench = Benchmark(name=f"socbenchd_{i}")
        for dom in sorted(p for p in inst.iterdir() if p.is_dir()):
            queries = json.loads((dom / "queries.json").read_text())["queries"]
            openapis = []
            for svc in sorted(p for p in dom.iterdir() if p.is_dir()):
                openapis.append((svc / "openapi.json").read_text())
            bench.querysets.append(
                Queryset(
                    name=dom.name.split("-", 1)[1],
                    queries=[Query(q["query"], list(dict.fromkeys(q["endpoints"]))) for q in queries],
                    openapis=openapis,
                )
            )
        benchmarks.append(bench)
    return benchmarks


def load_restbench(root: Path = DATA / "restbench") -> Benchmark:
    """RestBench: Spotify (40 endpoints, 57 queries) + TMDB (54 endpoints, 100 queries) as one queryset."""
    queries = []
    for name in ("spotify", "tmdb"):
        for q in json.loads((root / f"{name}.json").read_text()):
            queries.append(Query(q["query"], list(dict.fromkeys(q["solution"]))))
    openapis = [(root / "spotify_oas.json").read_text(), (root / "tmdb_oas.json").read_text()]
    return Benchmark(name="restbench", querysets=[Queryset("restbench", queries, openapis)])
