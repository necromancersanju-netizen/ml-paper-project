"""Result analysis (paper Sec. IV-C/D): cross-domain average, Pareto front, stability, Friedman test, token counts.

  python -m socrag.analysis --benchmark socbenchd      # or: restbench
Reads results/<benchmark>/<embedder>/<strategy>/results_<k>.json, writes results/analysis_<benchmark>_*.csv
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

from .common import ROOT

RESULTS = ROOT / "results"


def load(benchmark: str) -> pd.DataFrame:
    """One row per (instance, domain, embedder, strategy, k). SOCBench-D globs all benchmark instances."""
    rows = []
    for f in RESULTS.glob(f"{benchmark}*/*/*/results_*.json"):
        inst, emb, strat = f.parts[-4], f.parts[-3], f.parts[-2]
        k = f.stem.split("_")[1]
        data = json.loads(f.read_text())
        for r in data["results"]:
            m = r["measurements"]
            toks = [t for e in r["entries"] for t in e.get("chunk_tokens", [])]
            rows.append(dict(instance=inst, domain=r["name"], embedder=emb, strategy=strat, k=k,
                             recall=m["recall"], precision=m["precision"],
                             tokens=(m["token"] if not isinstance(m["token"], dict) else m["token"]["total"]),
                             chunk_tokens=float(np.mean(toks)) if toks else np.nan))
    return pd.DataFrame(rows)


def cross_domain_average(df: pd.DataFrame) -> pd.DataFrame:
    """Candidate c=(m,k,s): metric averaged over all domains (each domain weighted equally)."""
    g = df.groupby(["embedder", "k", "strategy"])
    out = g.agg(recall=("recall", "mean"), precision=("precision", "mean"),
                recall_std=("recall", "std"), tokens=("tokens", "mean"), chunk_tokens=("chunk_tokens", "mean")).reset_index()
    out["recall_cv"] = out["recall_std"] / out["recall"]
    return out


def pareto_front(avg: pd.DataFrame) -> pd.DataFrame:
    """Candidates not dominated in (recall up, precision up)."""
    keep = []
    for i, a in avg.iterrows():
        dom = ((avg.recall >= a.recall) & (avg.precision >= a.precision) &
               ((avg.recall > a.recall) | (avg.precision > a.precision))).any()
        if not dom:
            keep.append(i)
    return avg.loc[keep].sort_values("recall")


def friedman(df: pd.DataFrame, metric="recall", alpha=0.05) -> pd.DataFrame:
    """Friedman test over chunking strategies, per (embedder, k) and per domain / across domains."""
    rows = []
    for (emb, k), sub in df.groupby(["embedder", "k"]):
        piv = sub.pivot_table(index=["instance", "domain"], columns="strategy", values=metric).dropna(axis=1).dropna()
        if piv.shape[1] < 3 or piv.shape[0] < 2:
            continue
        stat, p = friedmanchisquare(*[piv[c].values for c in piv.columns])
        rows.append(dict(embedder=emb, k=k, scope="all domains", p=p, significant=p < alpha))
        for dom, dsub in sub.groupby("domain"):
            pd_ = dsub.pivot_table(index="instance", columns="strategy", values=metric).dropna(axis=1).dropna()
            if pd_.shape[1] >= 3 and pd_.shape[0] >= 2:
                _, p = friedmanchisquare(*[pd_[c].values for c in pd_.columns])
                rows.append(dict(embedder=emb, k=k, scope=dom, p=p, significant=p < alpha))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="socbenchd")
    a = ap.parse_args()
    df = load(a.benchmark)
    if df.empty:
        raise SystemExit("no results found - run socrag.evaluate first")
    avg = cross_domain_average(df)
    avg.to_csv(RESULTS / f"analysis_{a.benchmark}_cross_domain.csv", index=False)
    pareto_front(avg[avg.k != "all"]).to_csv(RESULTS / f"analysis_{a.benchmark}_pareto.csv", index=False)
    friedman(df[df.k != "all"]).to_csv(RESULTS / f"analysis_{a.benchmark}_friedman.csv", index=False)
    print(avg.sort_values("recall", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
