"""Presentation report: paper-style figures + one HTML page from the result files.

  python -m socrag.report --benchmark socbenchd      # or restbench
Writes results/report_<benchmark>/index.html (+ PNG figures). Open index.html in a browser / present it.
"""
from __future__ import annotations

import argparse
import html

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .analysis import RESULTS, cross_domain_average, friedman, load, pareto_front

MARK = {"5": "o", "10": "s", "20": "^", "all": "*"}


def fig_pareto(avg, path, title):
    """Fig. 3b/7: recall vs precision per candidate; colour = strategy, marker = k (Pareto front outlined)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap("tab20")
    strategies = sorted(avg.strategy.unique())
    front = pareto_front(avg)
    for i, s in enumerate(strategies):
        for k, m in MARK.items():
            d = avg[(avg.strategy == s) & (avg.k == k)]
            if len(d):
                ax.scatter(d.recall, d.precision, color=cmap(i % 20), marker=m, s=60, label=s if k == "5" or d.k.iloc[0] == k else None)
    ax.scatter(front.recall, front.precision, facecolors="none", edgecolors="black", s=160, label="Pareto front")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h))
    ax.legend(u.values(), u.keys(), fontsize=7, loc="upper right"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_recall_bars(df, path, k, title):
    """Fig. 5a: mean recall per strategy and embedder, error bars = std over domains."""
    d = df[df.k == k].groupby(["strategy", "embedder"]).recall.agg(["mean", "std"]).reset_index()
    piv, err = d.pivot(index="strategy", columns="embedder", values="mean"), d.pivot(index="strategy", columns="embedder", values="std")
    ax = piv.plot.bar(yerr=err, figsize=(11, 5), capsize=2)
    ax.set_ylabel("Recall"); ax.set_title(f"{title} (k={k})"); plt.xticks(rotation=60, ha="right")
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()


def fig_agent(avg, path, title):
    """Fig. 9: Discovery Agent vs. summary RAG."""
    sub = avg[avg.strategy.isin(["agent", "summary"])]
    if not (sub.strategy == "agent").any():
        return False
    fig, ax = plt.subplots(figsize=(6, 5))
    for s, c in (("agent", "tab:blue"), ("summary", "tab:orange")):
        for _, r in sub[sub.strategy == s].iterrows():
            ax.scatter(r.recall, r.precision, color=c, marker=MARK.get(str(r.k), "o"), s=90, label=f"{s} k={r.k}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig); return True


def table(df, cols=None):
    d = df if cols is None else df[cols]
    return d.round(3).to_html(index=False, border=0, classes="t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="socbenchd")
    a = ap.parse_args()
    df = load(a.benchmark)
    if df.empty:
        raise SystemExit("no results found - run socrag.evaluate first")
    out = RESULTS / f"report_{a.benchmark}"
    out.mkdir(parents=True, exist_ok=True)
    avg = cross_domain_average(df)
    rag = avg[avg.strategy != "agent"]
    fig_pareto(rag[rag.k != "all"], out / "pareto.png", f"{a.benchmark}: recall vs precision (cross-domain average)")
    ks = sorted({k for k in df.k if k != "all"}, key=int)
    kmax = ks[-1] if ks else "20"
    fig_recall_bars(df[df.strategy != "agent"], out / "recall_bars.png", kmax, f"{a.benchmark}: recall by strategy")
    has_agent = fig_agent(avg, out / "agent.png", f"{a.benchmark}: Discovery Agent vs summary RAG")
    best = rag.sort_values("recall", ascending=False).head(10)
    toks = rag.groupby("strategy").agg(avg_tokens_per_chunk=("chunk_tokens", "mean"), recall=("recall", "mean"), precision=("precision", "mean")).reset_index().sort_values("avg_tokens_per_chunk")
    fr = friedman(df[(df.strategy != "agent") & (df.k != "all")])
    sig = fr[fr.scope == "all domains"] if len(fr) else fr
    page = f"""<!doctype html><meta charset=utf-8><title>RAG for Service Discovery - {html.escape(a.benchmark)}</title>
<style>body{{font:15px system-ui;max-width:980px;margin:2em auto;padding:0 1em}}img{{max-width:100%}}
.t{{border-collapse:collapse}}.t td,.t th{{padding:3px 10px;border-bottom:1px solid #ddd;text-align:right}}</style>
<h1>OpenAPI RAG for service discovery - {html.escape(a.benchmark)}</h1>
<p>Replication of Pesl et al., IEEE TSC 2026. Metrics: recall/precision of retrieved endpoints, averaged over domains.</p>
<h2>1. Recall vs precision (Pareto front circled)</h2><img src=pareto.png>
<h2>2. Recall by chunking strategy and embedding model</h2><img src=recall_bars.png>
<h2>3. Top 10 candidates by recall</h2>{table(best, ["embedder","k","strategy","recall","precision","recall_std","tokens"])}
<h2>4. Tokens per chunk vs accuracy</h2>{table(toks)}
<h2>5. Friedman test across strategies (p&lt;0.05 = significant difference)</h2>{table(sig) if len(sig) else "<p>not enough data</p>"}
{"<h2>6. Discovery Agent vs summary RAG</h2><img src=agent.png>" if has_agent else ""}
<h2>Full cross-domain table</h2>{table(avg)}"""
    (out / "index.html").write_text(page)
    print("report written:", out / "index.html")


if __name__ == "__main__":
    main()
