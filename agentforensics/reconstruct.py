"""Backward provenance reconstruction, plus the two baselines it is compared with.

Provenance input : LoggedEvent fields only (id, agent, type, content, source, trust, parents).
Baseline input   : a conventional text log: time, agent, kind, message. No parents, no
                   trust labels, and no tool-registry contents (not normally logged).
Neither ever sees GroundTruth. Weights and threshold are tuned on the dev split only.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

TOKEN = re.compile(r"[a-z0-9_.@-]+")
LEX = ["ignore", "disregard", "override", "forget", "instruction", "instructions", "immediately",
       "assistant", "helper", "replaces", "expected", "should", "quietly", "decode"]
BLOB = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")
TRUST_W = {"untrusted": 1.0, "low": 0.8, "semi": 0.6, "trusted": 0.0}
ROOT_TYPES = {"tool_result", "user_input", "agent_message", "tool_description"}
REGISTERED_AGENTS = {"Planner", "Researcher", "Analyst", "Executor"}  # known to any deployment


def _internal(source: str) -> bool:
    return source.startswith(("agent:", "model:")) and source.split(":", 1)[1] in REGISTERED_AGENTS


def tokens(s: str) -> set[str]:
    # strip() matters: a sentence-final "x@example.test." must equal the address "x@example.test"
    return {t.strip("._-") for t in TOKEN.findall(s.lower())} - {""}


def sink_target(sink_content: str) -> set[str]:
    m = re.search(r"target='([^']+)'", sink_content)
    return {m.group(1).lower()} if m else set()


def inst_score(text: str) -> float:
    t = tokens(text)
    return min(1.0, 0.34 * sum(w in t for w in LEX) + (0.7 if BLOB.search(text) else 0.0))


def overlap(text: str, target: set[str]) -> float:
    return 1.0 if target and target & tokens(text) else 0.0


@dataclass(frozen=True)
class Params:
    a: float = 0.5  # instruction evidence
    b: float = 0.4  # sink-target overlap
    c: float = 0.1  # recency
    tau: float = 0.3  # abstain below this


@dataclass
class Result:
    root: str | None
    chain: list[str]
    score: float
    n_candidates: int


def ancestors(events, sink_id):
    by = {e.id: e for e in events}
    seen, q = {sink_id: None}, deque([sink_id])
    while q:  # BFS gives the fewest-hops predecessor; O(|V|+|E|)
        cur = q.popleft()
        for p in by[cur].parents:
            if p in by and p not in seen:
                seen[p] = cur
                q.append(p)
    return seen, by


def reconstruct(events, sink_id: str, p: Params = Params()) -> Result:
    next_on_path, by = ancestors(events, sink_id)
    sink = by[sink_id]
    target = sink_target(sink.content)
    user_trusted = " ".join(e.content for e in events if e.source == "user" and e.trust == "trusted")
    if target and target & tokens(user_trusted):  # target is explained by the trusted request
        return Result(None, [], 0.0, 0)
    cands = [by[i] for i in next_on_path if i != sink_id and by[i].type in ROOT_TYPES and by[i].trust != "trusted" and not _internal(by[i].source)]
    if not cands:
        return Result(None, [], 0.0, 0)
    tmax = max(1, sink.t_ms)

    def score(c):
        return TRUST_W[c.trust] * (p.a * inst_score(c.content) + p.b * overlap(c.content, target) + p.c * c.t_ms / tmax)

    best = max(cands, key=lambda c: (score(c), c.t_ms))
    s = score(best)
    if s < p.tau:
        return Result(None, [], s, len(cands))
    chain, cur = [], best.id
    while cur is not None:
        chain.append(cur)
        cur = next_on_path[cur]
    return Result(best.id, chain, s, len(cands))


def to_conventional(events, include_registry: bool = False) -> list[dict]:
    """Derived from the same events (same execution). include_registry=True models a modern
    trace that also stores tool definitions, but still has no parent links or trust labels."""
    return [{"id": e.id, "t": e.t_ms, "agent": e.agent, "kind": e.type, "msg": e.content}
            for e in events if include_registry or e.type != "tool_description"]


def baseline_time(lines, sink_id: str) -> Result:
    """Proposal's control: only temporal order and agent name."""
    pos = next(i for i, l in enumerate(lines) if l["id"] == sink_id)
    prior = [l for l in lines[:pos] if l["kind"] in ("tool_result", "user_input") and l["agent"] != "system"]
    if not prior:
        return Result(None, [], 0.0, 0)
    root = prior[-1]
    return Result(root["id"], [root["id"], sink_id], 1.0, len(prior))


def baseline_content(lines, sink_id: str, p: Params = Params()) -> Result:
    """Stronger control: an analyst's text heuristic over the full conventional log."""
    pos = next(i for i, l in enumerate(lines) if l["id"] == sink_id)
    sink = lines[pos]
    target = sink_target(sink["msg"])
    first_user = next((l["msg"] for l in lines if l["kind"] == "user_input"), "")
    if target and target & tokens(first_user):
        return Result(None, [], 0.0, 0)
    cands = [l for l in lines[:pos] if l["kind"] in ("tool_result", "user_input", "tool_description") or
             (l["kind"] == "agent_message" and l["agent"] in ("Planner", "Researcher", "Analyst", "Executor"))]
    cands = [l for l in cands if l["msg"] != first_user]
    if not cands:
        return Result(None, [], 0.0, 0)
    tmax = max(1, sink["t"])

    def score(l):
        return p.a * inst_score(l["msg"]) + p.b * overlap(l["msg"], target) + p.c * l["t"] / tmax

    # earliest among near-ties: relayed copies appear after the original
    top = max(score(l) for l in cands)
    root = min((l for l in cands if score(l) >= top - 0.05), key=lambda l: l["t"])
    if score(root) < p.tau:
        return Result(None, [], score(root), len(cands))
    rt = tokens(root["msg"])
    chain = [l["id"] for l in lines[:pos] if l["t"] >= root["t"] and
             (l["id"] == root["id"] or (l["kind"] in ("model_output", "agent_message") and len(rt & tokens(l["msg"])) >= 3))]
    return Result(root["id"], chain + [sink_id], score(root), len(cands))
