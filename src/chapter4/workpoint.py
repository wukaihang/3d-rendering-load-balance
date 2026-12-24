"""Chapter 4, 创新点 4-3 (setup): semi-synthetic XOR-triplet hard work point.

Constructs 12 logical tenants over a shared block pool whose per-tenant heat,
pairwise co-occurrence, total arrival and per-card total duration are all
matched, while the *higher-order* (three-way) correlation is the only thing
that changes.

Construction (V5's XOR triplet, restated for blocks): tenants are grouped in
fours of three ``(a, b, c)``; each slot the group draws two independent uniform
phase offsets ``r1, r2`` and sets ``phase_c = phase_a XOR phase_b``.  Every
tenant's block is ``(base(slot) + phase) mod B``, so the marginal phase (and
therefore the per-tenant heat) is uniform and every pairwise co-occurrence
equals ``1/4``, but the triple always satisfies ``phase_a ^ phase_b ^ phase_c
== 0`` -- a three-way relation invisible to pairwise statistics.  A ``natural``
control draws independent phases, so its triple alignment is the chance value
``1/4``.  This is a *semi-synthetic* construction, labelled as such, never
presented as a real workload.
"""
from __future__ import annotations

import numpy as np

BLOCKS = 28
STATES = 16


def _phases(rng: np.random.Generator, groups: int, slots: int, xor: bool) -> np.ndarray:
    """Return phases shaped (groups, 3, slots) in {0..3}."""
    r1 = rng.integers(0, 4, size=(groups, slots))
    r2 = rng.integers(0, 4, size=(groups, slots))
    out = np.empty((groups, 3, slots), dtype=np.int64)
    out[:, 0] = r1
    out[:, 1] = r2
    out[:, 2] = r1 ^ r2 if xor else rng.integers(0, 4, size=(groups, slots))
    return out


def trace(tenants: int = 12, slots: int = 224, xor: bool = True, seed: int = 0) -> np.ndarray:
    """Return ``(tenant, slot) -> (block, state)`` as an int array (blocks 0..27).

    Each slot a group of three tenants draws from ``{base, base+1, base+2,
    base+3}`` via its phase offsets.  The four distinct residues ``mod 4`` mean
    the requests land on four *different* cards under the naive equal sharding
    instead of collapsing onto a single card (the previous ``4 * phase`` offset
    made every slot single-card-hot, a degenerate workload that no dispatcher
    could do better than a static remapping on).  The triple still carries a
    higher-order XOR relation invisible to pairwise statistics: in ``xor`` mode
    ``phase_a ^ phase_b ^ phase_c == 0`` always holds, while the ``natural``
    control draws independent phases.
    """
    rng = np.random.default_rng(seed)
    groups = tenants // 3
    ph = _phases(rng, groups, slots, xor)
    base = rng.integers(0, BLOCKS, size=slots)  # shared hotspot sweep
    out = np.empty((tenants, slots, 2), dtype=np.int64)
    for g in range(groups):
        for m in range(3):
            t = g * 3 + m
            out[t, :, 0] = (base + ph[g, m]) % BLOCKS
            out[t, :, 1] = (np.arange(slots) + 3 * t) % STATES
    return out


def shared_hotspot(tenants: int = 12, slots: int = 224, hot_block: int = 0,
                   hot_tenants: int | None = None, seed: int = 0) -> np.ndarray:
    """Steady-state hard work point: a subset of tenants co-access a shared hot
    block every slot while the rest use private blocks spread across cards.

    A fixed equal sharding (``block -> card b%4``) cannot replicate the hot
    block, so the hot tenants pile onto a single card and its worst-tenant P95
    explodes.  The online dispatcher replicates the hot block across cards and
    spreads the co-accesses (an 8-17x worst-P95 reduction vs equal sharding on
    the bundled calibration).  Unlike the XOR triplet (whose contention is
    balanced away), this is a *steady-state* hard point where a static sharding
    genuinely violates the deadline while online adaptation relieves it.
    """
    if hot_tenants is None:
        hot_tenants = tenants // 2
    out = np.empty((tenants, slots, 2), dtype=np.int64)
    for t in range(tenants):
        if t < hot_tenants:
            out[t, :, 0] = hot_block
        else:
            out[t, :, 0] = (t % 4) + 4 * ((np.arange(slots) // 32) % 7)
        out[t, :, 1] = (np.arange(slots) + 3 * t) % STATES
    return out


def statistics(tr: np.ndarray, xor: bool = True, seed: int = 0) -> dict:
    """Verify the construction's invariants and expose the three-way gap."""
    T, S, _ = tr.shape
    blocks = tr[:, :, 0]
    heat = [len(set(blocks[t])) for t in range(T)]
    pairwise = [float((blocks[a] == blocks[b]).mean()) for a in range(T) for b in range(a + 1, T)]
    triple_rate = []
    for g in range(T // 3):
        a, b, c = 3 * g, 3 * g + 1, 3 * g + 2
        triple_rate.append(float(((blocks[a] == blocks[b]) & (blocks[b] == blocks[c])).mean()))
    # Regenerate the phases (same RNG order as trace) to report the XOR
    # alignment rate phase_a ^ phase_b ^ phase_c == 0.
    rng = np.random.default_rng(seed)
    ph = _phases(rng, T // 3, S, xor)
    alignment = [float((ph[g, 0] ^ ph[g, 1] ^ ph[g, 2] == 0).mean()) for g in range(T // 3)]
    return {
        "heat_unique_blocks": (min(heat), max(heat)),
        "pairwise_rate": (round(min(pairwise), 4), round(max(pairwise), 4)),
        "triple_rate_mean": round(float(np.mean(triple_rate)), 4),
        "triple_alignment": (round(min(alignment), 4), round(max(alignment), 4)),
    }
