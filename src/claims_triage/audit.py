"""Tamper-evident audit chain over the per-case audit log.

Every node appends a plain string to the audit log. On its own that log
could be edited after the fact and nobody could tell. This module
hash-chains the entries: each entry's hash covers its index, its text
and the previous entry's hash, so changing, deleting or reordering any
entry breaks every hash after it. ``verify_audit_chain`` recomputes
the chain and compares, which is what a reviewer or an auditor would
run against a stored log.

This is tamper evidence, not tamper proofing. It detects edits to a
log whose chain head was recorded somewhere trusted (the human gate
payload and the final state both carry it). It does not stop someone
who controls the whole store from recomputing a fresh chain, and it is
not a signature: there is no key, by design, because the demo must run
with no secrets configured.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEntry:
    index: int
    event: str
    previous_hash: str
    entry_hash: str


def _entry_hash(index: int, event: str, previous_hash: str) -> str:
    payload = f"{index}\n{previous_hash}\n{event}".encode()
    return hashlib.sha256(payload).hexdigest()


def build_audit_chain(events: list[str] | tuple[str, ...]) -> tuple[AuditEntry, ...]:
    """Hash-chain audit events in order. Same events, same chain."""
    entries: list[AuditEntry] = []
    previous = GENESIS_HASH
    for index, event in enumerate(events):
        entry_hash = _entry_hash(index, event, previous)
        entries.append(
            AuditEntry(
                index=index,
                event=event,
                previous_hash=previous,
                entry_hash=entry_hash,
            )
        )
        previous = entry_hash
    return tuple(entries)


def audit_chain_head(events: list[str] | tuple[str, ...]) -> str:
    """The head hash for a log, or the genesis hash when it is empty."""
    chain = build_audit_chain(events)
    return chain[-1].entry_hash if chain else GENESIS_HASH


def verify_audit_chain(
    events: list[str] | tuple[str, ...],
    chain: tuple[AuditEntry, ...] | list[AuditEntry],
) -> bool:
    """True only if the chain matches the events exactly, in order."""
    return build_audit_chain(events) == tuple(chain)
