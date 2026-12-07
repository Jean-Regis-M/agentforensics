"""Tampering conformance matrix: attacker capability x log construction.

no_key_*          write access only; records left inconsistent.
recompute_*       write access, renumbers and recomputes every hash; no keys.
compromise_after  obtains K_t at time t and forges records with seq >= t.
compromise_before obtains K_t at time t and rewrites a record with seq < t.
truncate_tail     removes the last k records.

Many cells are deterministic properties of the construction; the matrix is a
conformance test of the implementation, not an estimate of a population rate.
"""
from __future__ import annotations

import copy
import random

from .chain import AnchorStore, Config, ForensicLog, Record, chain_hash, evolve, mac, verify, GENESIS

ATTACKS = ["no_key_modify", "no_key_insert", "no_key_delete", "no_key_reorder", "recompute_modify", "recompute_insert",
           "recompute_delete", "recompute_reorder", "compromise_after", "compromise_before", "truncate_tail"]
CONFIGS = {
    "hash_only": Config(False, False, None),
    "hash_anchor16": Config(False, False, 16),
    "hmac_static": Config(True, False, None),
    "hmac_static_anchor16": Config(True, False, 16),
    "hmac_evolving": Config(True, True, None),
    "hmac_evolving_anchor16": Config(True, True, 16),
}


def _fresh(rng, cfg: Config, n: int):
    key0 = rng.randbytes(32)
    store = AnchorStore(rng.randbytes(32)) if cfg.anchor_every else None
    log = ForensicLog(key0, cfg, store)
    for i in range(n):
        log.append({"id": f"e{i}", "agent": rng.choice("ABCD"), "type": "x", "h": rng.randbytes(8).hex()})
    return log, key0, store


def _rechain(records, cfg, start, key_for) -> None:
    prev = records[start - 1].h if start > 0 else GENESIS
    for i in range(start, len(records)):
        r = records[i]
        r.seq, r.h = i, chain_hash(prev, i, r.event)
        if cfg.use_hmac:
            k = key_for(i)
            if k is not None:
                r.m = mac(k, r.h)
        prev = r.h


def apply_attack(name, log, key0, rng):
    recs, n, cfg = copy.deepcopy(log.records), len(log.records), log.config
    none = lambda _i: None
    forged = lambda i: Record(i, {"id": "forged", "agent": "A", "type": "x", "h": "00"}, rng.randbytes(32), rng.randbytes(32))
    if name == "no_key_modify":
        recs[rng.randrange(n)].event["h"] = "tampered"
    elif name == "no_key_insert":
        i = rng.randrange(1, n); recs.insert(i, forged(i))
    elif name == "no_key_delete":
        del recs[rng.randrange(n - 1)]
    elif name == "no_key_reorder":
        i, j = rng.sample(range(n), 2); recs[i], recs[j] = recs[j], recs[i]
    elif name == "recompute_modify":
        i = rng.randrange(n); recs[i].event["h"] = "tampered"; _rechain(recs, cfg, i, none)
    elif name == "recompute_insert":
        i = rng.randrange(1, n); recs.insert(i, forged(i)); _rechain(recs, cfg, i, none)
    elif name == "recompute_delete":
        i = rng.randrange(n - 1); del recs[i]; _rechain(recs, cfg, i, none)
    elif name == "recompute_reorder":
        i, j = sorted(rng.sample(range(n), 2)); recs[i], recs[j] = recs[j], recs[i]; _rechain(recs, cfg, i, none)
    elif name in ("compromise_after", "compromise_before"):
        t = rng.randrange(1, n - 1)
        kt = key0
        if cfg.evolve_key:
            for _ in range(t):
                kt = evolve(kt)

        def key_for(i):  # the best key the attacker can derive for record i
            k = kt
            if cfg.evolve_key and i >= t:
                for _ in range(i - t):
                    k = evolve(k)
            return k
        j = rng.randrange(t, n) if name == "compromise_after" else rng.randrange(t)
        recs[j].event["h"] = "tampered"
        _rechain(recs, cfg, j, key_for)
    elif name == "truncate_tail":
        recs = recs[:-rng.randrange(1, max(2, n // 2))]
    else:
        raise ValueError(name)
    return recs


def run(trials_per_cell: int = 500, seed: int = 20262209) -> list[dict]:
    rows = []
    for cname, cfg in CONFIGS.items():
        for attack in ATTACKS:
            rng = random.Random(f"{seed}:{cname}:{attack}")
            detected, reasons = 0, {}
            for _ in range(trials_per_cell):
                log, key0, store = _fresh(rng, cfg, rng.randrange(20, 200))
                res = verify(apply_attack(attack, log, key0, rng), key0, cfg, store)
                if not res.ok:
                    detected += 1
                    reasons[res.reason] = reasons.get(res.reason, 0) + 1
            rows.append({"config": cname, "attack": attack, "trials": trials_per_cell, "detected": detected, "reasons": reasons})
    return rows
