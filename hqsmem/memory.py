"""Smart memory (SMem) bank: simplified MuSMem update rule without the
information-gain term.

For a memory bank M_{t-1} of one object and the current object descriptor z_t
(HQ-SMem Eqs. 3-7 with the MuSMem Eq. 12/14 corrections):

    Rel(z_j, z_t) = cos(z_j, z_t)                          (Eq. 3 / 10)
    Fr(z_j)       = 1 / (t - j)                            (Eq. 4 / 11)
    S(z_j)        = Rel(z_j, z_t) * (1 - gamma * Fr(z_j))  (Eq. 12, no dL term)
    z_del         = argmax_j S(z_j) over non-protected j   (Eq. 13)
    M_t = M_{t-1} \\ {z_del} u {z_t}   if Rel(z_del, z_t) >= rho   ("replace")
          M_{t-1} u {z_t}              otherwise                   ("append")

with gamma = 0.2 and rho = 0.5. The bank is bounded: ``capacity`` counts the
protected reference frame. When the bank is full and the new frame is novel
(Rel < rho), the removal candidate z_del is evicted before appending
("evict_append"). The reference (first-frame) entry is never a candidate.

Every decision is returned as a dict ``{"action", "entry_id",
"evicted_entry_id"}`` that the tracker applies verbatim to its per-object K/V
feature memory (see ``hqsmem.kv``), so both stay aligned entry-for-entry.
"""

from dataclasses import dataclass

import numpy as np

# Applied actions change the bank (and must be mirrored in the K/V memory).
APPLIED_ACTIONS = ("append", "replace", "evict_append")
# No-op outcomes.
NOOP_ACTIONS = ("invalid_descriptor", "protected_capacity")


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.size != b.size:
        raise ValueError("memory descriptors must have the same dimensions")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


@dataclass
class MemoryEntry:
    entry_id: int
    source_frame: int
    descriptor: np.ndarray
    protected: bool = False
    mask: np.ndarray = None


class MemoryBank:
    """Per-object appearance-memory bank implementing simple SMem."""

    def __init__(self, capacity=10, similarity_threshold=0.50, freshness_weight=0.20):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = int(capacity)
        self.similarity_threshold = float(similarity_threshold)
        self.freshness_weight = float(freshness_weight)
        self.entries = []
        self.next_entry_id = 1

    def reset(self):
        self.entries = []
        self.next_entry_id = 1

    def protect_initial(self, frame_index, descriptor, mask=None):
        """Start the bank with the protected reference frame (entry id 1)."""
        self.reset()
        entry = self._new_entry(frame_index, self._normalized(descriptor), mask,
                                protected=True)
        self.entries.append(entry)
        return entry.entry_id

    @property
    def entry_ids(self):
        return [entry.entry_id for entry in self.entries]

    @staticmethod
    def _normalized(descriptor):
        descriptor = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(descriptor))
        if norm == 0.0 or not np.isfinite(norm):
            return descriptor
        return descriptor / norm

    def _new_entry(self, frame_index, descriptor, mask, protected=False):
        entry = MemoryEntry(
            entry_id=self.next_entry_id,
            source_frame=int(frame_index),
            descriptor=descriptor,
            protected=protected,
            mask=None if mask is None else np.array(mask, copy=True),
        )
        self.next_entry_id += 1
        return entry

    def _freshness(self, frame_index, entry):
        return 1.0 / max(1, int(frame_index) - entry.source_frame)

    def removal_scores(self, frame_index, descriptor):
        """Rank non-protected entries by removal score S (highest first).

        Returns tuples ``(score, relevance, entry)``. Ties are broken towards
        the oldest entry, then the lowest entry id.
        """
        descriptor = self._normalized(descriptor)
        scored = []
        for entry in self.entries:
            if entry.protected:
                continue
            relevance = cosine_similarity(entry.descriptor, descriptor)
            freshness = self._freshness(frame_index, entry)
            score = relevance * (1.0 - self.freshness_weight * freshness)
            scored.append((score, relevance, entry))
        scored.sort(key=lambda item: (-item[0], item[2].source_frame, item[2].entry_id))
        return scored

    def decide(self, frame_index, descriptor, mask=None):
        """Apply one SMem update and return the decision dict."""
        descriptor = self._normalized(descriptor)
        norm = float(np.linalg.norm(descriptor))
        if norm == 0.0 or not np.isfinite(norm):
            return {"action": "invalid_descriptor", "entry_id": None,
                    "evicted_entry_id": None}

        ranked = self.removal_scores(frame_index, descriptor)
        if ranked:
            _, relevance, candidate = ranked[0]
            if relevance >= self.similarity_threshold:
                # Replace z_del by z_t in place (the entry id is kept so the
                # tracker overwrites the same K/V slot).
                candidate.source_frame = int(frame_index)
                candidate.descriptor = descriptor
                candidate.mask = None if mask is None else np.array(mask, copy=True)
                return {"action": "replace", "entry_id": candidate.entry_id,
                        "evicted_entry_id": None}

        evicted_entry_id = None
        if len(self.entries) >= self.capacity:
            if not ranked:
                return {"action": "protected_capacity", "entry_id": None,
                        "evicted_entry_id": None}
            candidate = ranked[0][2]
            evicted_entry_id = candidate.entry_id
            self.entries.remove(candidate)

        entry = self._new_entry(frame_index, descriptor, mask)
        self.entries.append(entry)
        action = "append" if evicted_entry_id is None else "evict_append"
        return {"action": action, "entry_id": entry.entry_id,
                "evicted_entry_id": evicted_entry_id}

    def update(self, frame_index, descriptor, mask=None):
        """Backwards-compatible wrapper returning ``(action, entry_id)``."""
        decision = self.decide(frame_index, descriptor, mask)
        return decision["action"], decision["entry_id"]


class SmartMemory:
    """Object-partitioned collection of SMem banks (object id -> bank)."""

    def __init__(self, capacity=10, similarity_threshold=0.50, freshness_weight=0.20):
        self.capacity = capacity
        self.similarity_threshold = similarity_threshold
        self.freshness_weight = freshness_weight
        self.banks = {}

    def reset(self):
        self.banks = {}

    def bank(self, object_id):
        if object_id not in self.banks:
            self.banks[object_id] = MemoryBank(
                capacity=self.capacity,
                similarity_threshold=self.similarity_threshold,
                freshness_weight=self.freshness_weight,
            )
        return self.banks[object_id]
