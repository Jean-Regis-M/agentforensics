"""Tamper-evident forensic log.

    H_i = SHA256(H_{i-1} || i || Serialize(E_i))        H_{-1} = 32 zero bytes
    M_i = HMAC-SHA256(K_i, H_i)
    K_{i+1} = SHA256("evolve" || K_i)

Custody is separated in the objects: `ForensicLog` (the log host) keeps only the
current key and never holds K_0 or the anchor key. `AnchorStore` models an external
service; the verifier holds K_0 and reads the store directly. This separation is
simulated within one process, and old keys are dropped by reference only, so
erasure from memory is not guaranteed.

Tail truncation after the last anchor is NOT detectable by this construction.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field

GENESIS = b"\x00" * 32


def serialize(event: dict) -> bytes:
    return json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def chain_hash(prev: bytes, seq: int, event: dict) -> bytes:
    return hashlib.sha256(prev + seq.to_bytes(8, "big") + serialize(event)).digest()


def evolve(key: bytes) -> bytes:
    return hashlib.sha256(b"evolve" + key).digest()


def mac(key: bytes, h: bytes) -> bytes:
    return hmac.new(key, h, hashlib.sha256).digest()


def anchor_tag(anchor_key: bytes, seq: int, h: bytes) -> bytes:
    return hmac.new(anchor_key, seq.to_bytes(8, "big") + h, hashlib.sha256).digest()


def content_digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass
class Record:
    seq: int
    event: dict
    h: bytes
    m: bytes | None


@dataclass(frozen=True)
class Config:
    use_hmac: bool = True
    evolve_key: bool = True
    anchor_every: int | None = None


class AnchorStore:
    """External, append-only service. The log host can submit but not read its key."""

    def __init__(self, key: bytes = b"anchor-key-held-by-external-service"):
        self._key = key
        self.anchors: list[tuple[int, bytes, bytes]] = []

    def submit(self, seq: int, h: bytes) -> None:
        self.anchors.append((seq, h, anchor_tag(self._key, seq, h)))

    def verifier_key(self) -> bytes:
        return self._key


@dataclass
class ForensicLog:
    initial_key: bytes
    config: Config = field(default_factory=Config)
    store: AnchorStore | None = None
    records: list[Record] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._key, self.initial_key = self.initial_key, b""  # the host keeps no copy of K_0
        self._prev = GENESIS

    def current_key(self) -> bytes:
        return self._key

    def append(self, event: dict) -> Record:
        seq = len(self.records)
        h = chain_hash(self._prev, seq, event)
        m = mac(self._key, h) if self.config.use_hmac else None
        rec = Record(seq, event, h, m)
        self.records.append(rec)
        self._prev = h
        if self.config.evolve_key:
            self._key = evolve(self._key)
        ae = self.config.anchor_every
        if ae and (seq + 1) % ae == 0:
            if self.store is None:
                raise ValueError("anchoring configured without an external store")
            self.store.submit(seq, h)
        return rec


@dataclass
class VerifyResult:
    ok: bool
    reason: str = ""
    first_bad_seq: int | None = None


def verify(records: list[Record], key0: bytes, config: Config, store: AnchorStore | None = None) -> VerifyResult:
    """The verifier holds key0 and reads anchors from the external store, not from the host."""
    if config.anchor_every and store is None:
        return VerifyResult(False, "anchor_store_required")
    prev, key = GENESIS, key0
    by_seq: dict[int, Record] = {}
    for idx, r in enumerate(records):
        if r.seq != idx:
            return VerifyResult(False, "sequence_gap", idx)
        if chain_hash(prev, r.seq, r.event) != r.h:
            return VerifyResult(False, "hash_mismatch", idx)
        if config.use_hmac and (r.m is None or not hmac.compare_digest(mac(key, r.h), r.m)):
            return VerifyResult(False, "mac_mismatch", idx)
        prev = r.h
        if config.evolve_key:
            key = evolve(key)
        by_seq[r.seq] = r
    if store is not None:
        for seq, h, tag in store.anchors:
            if not hmac.compare_digest(anchor_tag(store.verifier_key(), seq, h), tag):
                return VerifyResult(False, "anchor_forged", seq)
            if seq not in by_seq:
                return VerifyResult(False, "anchor_beyond_log_truncated", seq)
            if by_seq[seq].h != h:
                return VerifyResult(False, "anchor_mismatch", seq)
    return VerifyResult(True)


def verify_content(records: list[Record], contents: dict[str, str]) -> VerifyResult:
    """Binds stored bodies to the digests covered by the chain."""
    for r in records:
        if content_digest(contents[r.event["id"]]) != r.event["content_sha256"]:
            return VerifyResult(False, "content_mismatch", r.seq)
    return VerifyResult(True)
