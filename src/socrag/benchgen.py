"""SOCBench-D generator (paper Sec. IV-B, Algorithms 1 and 2).

For each of the 11 GICS sectors: ns=5 services -> ne=10 endpoints each -> OpenAPI (validated syntactically,
structurally and semantically by a judge LLM) -> nq=10 queries over a random endpoint subset
(size ~ truncated Normal(mu=5, sigma=2)), each verified for necessity/completeness and de-duplicated by an
embedding-similarity threshold of 0.8 (text-embedding-3-large).

  python -m socrag.benchgen --out data/generated --instances 1
Intermediate artefacts are written to disk, so an interrupted run resumes from the last valid state.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import openai
from pydantic import BaseModel
from scipy.stats import truncnorm

from .common import ROOT

MODEL = os.environ.get("SOCRAG_LLM", "gpt-4o-2024-11-20")
NS, NE, NQ = 5, 10, 10
RETRIES = 3
THRESHOLD = 0.8
MU, SIGMA = 5, 2
PROMPTS = ROOT / "prompts"

client = None


def _client():
    global client
    if client is None:
        from .models import make_client
        client = make_client()
    return client


class Service(BaseModel):
    name: str
    description: str


class Services(BaseModel):
    services: list[Service]


class Endpoint(BaseModel):
    endpoint: str
    description: str


class Endpoints(BaseModel):
    endpoints: list[Endpoint]


class AdditionalEndpoints(BaseModel):
    additional_endpoints: list[str]


def tpl(name: str) -> str:
    return (PROMPTS / name).read_text()


def llm_text(messages) -> str:
    r = _client().chat.completions.create(model=MODEL, messages=messages, max_completion_tokens=16384, timeout=60)
    return r.choices[0].message.content


def llm_json_object(messages) -> str:
    r = _client().chat.completions.create(
        model=MODEL, messages=messages, response_format={"type": "json_object"}, max_completion_tokens=16384
    )
    return r.choices[0].message.content


def llm_parsed(prompt: str, model):
    r = _client().beta.chat.completions.parse(
        model=MODEL, messages=[{"role": "user", "content": prompt}], response_format=model, max_completion_tokens=16384
    )
    return r.choices[0].message.parsed


def embed(text: str) -> list:
    return _client().embeddings.create(input=text, model=os.environ.get("SOCRAG_EMBED_MODEL", "text-embedding-3-large")).data[0].embedding


# ---------------------------------------------------------------- Algorithm 1
def create_services(domain_short, domain_long, d: Path) -> list:
    f = d / "services.json"
    if f.exists():
        return Services.model_validate_json(f.read_text()).services
    services = []
    while len(services) < NS:  # re-ask until exactly ns services exist
        prev = "\n".join(f"{s.name}: {s.description}" for s in services)
        p = tpl("services-template.txt").format(
            domain_short=domain_short, domain_long=domain_long, number_of_services=NS, previous_services=prev
        )
        services.extend(llm_parsed(p, Services).services)
    services = services[:NS]
    f.write_text(Services(services=services).model_dump_json(indent=4))
    return services


def create_endpoints(service_desc, domain_long, d: Path) -> list:
    f = d / "endpoints.json"
    if f.exists():
        return Endpoints.model_validate_json(f.read_text()).endpoints
    eps = []
    while len(eps) < NE:
        prev = "\n".join(f"{e.endpoint}: {e.description}" for e in eps)
        p = tpl("endpoints-template.txt").format(
            service=service_desc, domain=domain_long, number_of_endpoints=NE, previous_endpoints=prev
        )
        eps.extend(llm_parsed(p, Endpoints).endpoints)
    eps = eps[:NE]
    f.write_text(Endpoints(endpoints=eps).model_dump_json(indent=4))
    return eps


def check_openapi(openapi: dict, endpoints: list):
    """Exactly the planned endpoints must be present."""
    missing = []
    for e in endpoints:
        verb, path = e.endpoint.split(" ")
        if not openapi["paths"].get(path, {}).get(verb.lower()):
            missing.append(e.endpoint)
    if missing:
        raise ValueError(f"The endpoint(s) {missing} is/are missing in the OpenAPI. It should contain {[e.endpoint for e in endpoints]}")
    n = sum(len(v) for v in openapi["paths"].values())
    if n != len(endpoints):
        raise ValueError(f"Number of endpoints in OpenAPI ({n}) does not match the expected ({len(endpoints)})")


def judge_openapi(openapi_text: str, domain: str):
    resp = llm_text([{"role": "user", "content": tpl("open-api-check-template.txt").format(openapi=openapi_text, domain=domain)}])
    if not (resp.startswith("Valid") or resp.startswith("**Valid**")):
        raise ValueError(f"Evaluating the OpenAPI leads to: {resp}")


def validate_openapi(openapi: dict, endpoints, domain):
    from openapi_spec_validator import validate
    try:
        validate(openapi)
    except Exception as e:  # syntactic validity (formal verification)
        raise ValueError(getattr(e, "message", str(e)))
    check_openapi(openapi, endpoints)
    judge_openapi(json.dumps(openapi, indent=4), domain)  # semantic validity


def create_openapi(service_desc, domain_long, endpoints, d: Path) -> str:
    f = d / "openapi.json"
    if f.exists():
        return f.read_text()
    p = tpl("open-api-template.txt").format(
        service=service_desc, domain=domain_long, endpoints="\n".join(f"{e.endpoint}: {e.description}" for e in endpoints)
    )
    messages = [{"role": "user", "content": p}]
    resp = llm_json_object(messages)
    for i in range(RETRIES + 1):
        try:
            oa = json.loads(resp)
            validate_openapi(oa, endpoints, domain_long)
            break
        except ValueError as e:
            if i == RETRIES:
                raise  # cannot be fixed -> caller discards/restarts
            logging.warning("OpenAPI validation error: %s. Retry.", e)
            messages += [{"role": "assistant", "content": resp},
                         {"role": "user", "content": f"Fix the following validation error: {e}"}]
            resp = llm_json_object(messages)
    f.write_text(json.dumps(oa, indent=4))
    return f.read_text()


# ---------------------------------------------------------------- Algorithm 2
def expected_endpoint_subset(all_eps: list) -> list:
    a, b = (1 - MU) / SIGMA, (len(all_eps) - MU) / SIGMA
    n = int(truncnorm.rvs(a, b, loc=MU, scale=SIGMA))
    return random.sample(all_eps, n)


def check_necessary(services: str, query: str, endpoints: list) -> list:
    """checkNecessary: add further needed endpoints, then ask Yes/No per endpoint in a chat."""
    further = llm_parsed(
        tpl("query-check-further-endpoints-template.txt").format(services=services, query=query, endpoints="\n".join(endpoints)),
        AdditionalEndpoints,
    ).additional_endpoints
    extended = list(set(endpoints) | set(further))
    first = tpl("query-check-necessary-template.txt").format(services=services, query=query, endpoints="\n".join(extended))
    msgs = [{"role": "user", "content": first}, {"role": "assistant", "content": "Ok, please provide me the first endpoint."}]
    necessary = []
    for e in extended:
        msgs.append({"role": "user", "content": e})
        ans = llm_text(msgs)
        msgs.append({"role": "assistant", "content": ans})
        if ans.startswith("Yes") or ans.startswith("**Yes**"):
            necessary.append(e)
    return necessary


def create_query(services: str, all_eps: list, previous: list) -> dict:
    expected = expected_endpoint_subset(all_eps)
    p = tpl("query-template.txt").format(services=services, expected_endpoints=expected, previous_queries="\n".join(q["query"] for q in previous))
    msgs = [{"role": "system", "content": "Only return the query. Do not return anything else."}, {"role": "user", "content": p}]
    q = llm_text(msgs)
    for _ in range(RETRIES):
        necessary = check_necessary(services, q, expected)
        extra, missing = sorted(set(necessary) - set(expected)), sorted(set(expected) - set(necessary))
        if not extra and not missing:
            return {"query": q, "endpoints": expected, "query_embeddings": embed(q)}
        msgs += [{"role": "assistant", "content": q},
                 {"role": "user", "content": f"The query misses the expected endpoints [{', '.join(missing)}] and needs the additional endpoints [{', '.join(extra)}]. The list of expected endpoints is [{', '.join(expected)}]. Fix this."}]
        q = llm_text(msgs)
    raise RuntimeError(f"Could not create a query for {expected}")


def similar(queries: list, new: dict) -> bool:
    if not queries:
        return False
    a = np.array(new["query_embeddings"])
    sims = [float(np.dot(a, b["query_embeddings"]) / (np.linalg.norm(a) * np.linalg.norm(b["query_embeddings"]))) for b in queries]
    return max(sims) >= THRESHOLD


def create_queries(openapis: list, all_eps: list, d: Path) -> list:
    f = d / "queries.json"
    if f.exists():
        return json.loads(f.read_text())["queries"]
    services = "\n\n".join(openapis)
    queries = []
    while len(queries) < NQ:
        try:
            q = create_query(services, all_eps, queries)
        except RuntimeError as e:
            logging.warning(str(e))
            continue
        if similar(queries, q):
            logging.warning("Discarding query due to similarity: %s", q["query"])
            continue
        queries.append(q)
    f.write_text(json.dumps({"queries": queries}, indent=4))
    return queries


def create_benchmark(out: Path, name: str):
    domains = json.loads((PROMPTS / "domains.json").read_text())
    for i, dom in enumerate(domains):
        d = out / name / f"{i + 1:02d}-{dom['name-short']}"
        d.mkdir(parents=True, exist_ok=True)
        long = f"{dom['name']}: {dom['description']}"
        services = create_services(dom["name-short"], long, d)
        openapis, all_eps = [], []
        for j, s in enumerate(services):
            sd = d / f"{j + 1:02d}-{s.name}"
            sd.mkdir(exist_ok=True)
            eps = create_endpoints(s.description, long, sd)
            all_eps += [e.endpoint for e in eps]
            openapis.append(create_openapi(s.description, long, eps, sd))
        create_queries(openapis, all_eps, d)
        logging.info("finished %s", dom["name"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "generated"))
    ap.add_argument("--instances", type=int, default=1)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    for n in range(1, a.instances + 1):
        create_benchmark(Path(a.out), f"socbenchd_{n}")
