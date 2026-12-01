"""Mirror SMem decisions onto the tracker's per-object K/V feature memory.

The DMAOT engine keeps, per object, a list of per-frame K/V feature entries
(``object_memories[idx]``) and, added by this project, a parallel list of entry
ids (``object_memory_ids[idx]``). This module is pure Python (no torch) so the
decision logic can be unit-tested without the tracker; the engine imports it
lazily only on the SMem path.
"""

# Entry id of the protected first-frame (reference) K/V entry. MemoryBank's
# first entry id is also 1, so ``MemoryBank.protect_initial`` lines up with it.
REFERENCE_ENTRY_ID = 1


def apply_memory_decision(entries, entry_ids, new_entry, decision,
                          protected_entry_ids=()):
    """Apply one SMem decision to the aligned per-object feature-frame lists.

    ``entries`` and ``entry_ids`` are mutated in place. Returns True if the
    K/V memory changed. Raises if the decision cannot be matched to the K/V
    memory, rather than silently letting the two banks diverge.
    """
    if len(entries) != len(entry_ids):
        raise ValueError("memory entries and entry IDs must remain aligned")

    action = decision["action"]
    entry_id = decision["entry_id"]
    evicted_entry_id = decision.get("evicted_entry_id")

    if action in ("invalid_descriptor", "protected_capacity"):
        return False

    if action == "replace":
        if entry_id in protected_entry_ids:
            raise RuntimeError("SMem attempted to replace a protected reference K/V entry")
        try:
            index = entry_ids.index(entry_id)
        except ValueError as exc:
            raise RuntimeError(
                f"SMem replacement references missing K/V entry {entry_id}"
            ) from exc
        entries[index] = new_entry
        return True

    if action == "evict_append":
        if evicted_entry_id in protected_entry_ids:
            raise RuntimeError("SMem attempted to evict a protected reference K/V entry")
        try:
            index = entry_ids.index(evicted_entry_id)
        except ValueError as exc:
            raise RuntimeError(
                f"SMem eviction references missing K/V entry {evicted_entry_id}"
            ) from exc
        del entries[index]
        del entry_ids[index]
    elif action != "append":
        raise ValueError(f"unsupported SMem memory action: {action}")

    if entry_id in entry_ids:
        raise RuntimeError(f"SMem attempted to duplicate K/V entry {entry_id}")
    # Newest first, matching DMAOT's ordering of long-term memories.
    entries.insert(0, new_entry)
    entry_ids.insert(0, entry_id)
    return True
