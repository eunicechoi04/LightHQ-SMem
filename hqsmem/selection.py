"""Proposal selection (DINO gate, IoU gate) and overlap resolution."""

import numpy as np


def mask_iou(mask_a, mask_b):
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("IoU masks must have the same spatial shape")
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return intersection / union if union else 0.0


def tight_bounding_box(mask):
    """Inclusive pixel box ``[x_min, y_min, x_max, y_max]`` or None if empty."""
    mask = np.asarray(mask, dtype=bool)
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return [int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])]


def select_candidate(coarse_mask, candidates, coarse_descriptor, candidate_descriptors,
                     threshold=0.80, invalid_descriptor_reason="invalid_descriptor"):
    """DINO gate (HQ-SMem Eqs. 8-9).

    Picks the proposal whose descriptor is most cosine-similar to the
    tracker-mask descriptor and accepts it only if that similarity is
    strictly greater than ``threshold``; otherwise keeps the tracker mask.
    Ties between proposals go to the lowest proposal index. Returns
    ``(mask, best_similarity, reason)``.
    """
    coarse_descriptor = np.asarray(coarse_descriptor, dtype=np.float32).reshape(-1)
    coarse_norm = float(np.linalg.norm(coarse_descriptor))
    if coarse_norm == 0.0:
        return coarse_mask, 0.0, "invalid_descriptor"

    best_index = None
    best_similarity = -1.0
    for index, descriptor in enumerate(candidate_descriptors):
        if descriptor is None:
            continue
        descriptor = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(descriptor))
        if descriptor.size != coarse_descriptor.size or norm == 0.0:
            continue
        similarity = float(
            np.dot(coarse_descriptor, descriptor) /
            (coarse_norm * norm)
        )
        if similarity > best_similarity:
            best_similarity = similarity
            best_index = index

    if best_index is None:
        return coarse_mask, 0.0, invalid_descriptor_reason
    if not best_similarity > threshold:
        return coarse_mask, best_similarity, "below_threshold"
    return candidates[best_index], best_similarity, "accepted"


def select_iou_candidate(coarse_mask, candidates, threshold=0.59):
    best_index = None
    best_iou = -1.0
    for index, candidate in enumerate(candidates):
        iou = mask_iou(coarse_mask, candidate)
        if iou > best_iou:
            best_iou = iou
            best_index = index
    if best_index is None or best_iou < threshold:
        return coarse_mask, best_iou, "below_iou_threshold"
    return candidates[best_index], best_iou, "accepted"


def resolve_overlaps(coarse_labels, refined_masks, probabilities=None):
    """Merge per-object masks into one label map.

    Pixels claimed by exactly one object go to it. Contested pixels go to the
    tracker's (coarse) owner if that owner is among the claimants; otherwise to
    the claimant with the highest tracker probability (ties -> lowest id), or
    the lowest claimant id if no probabilities are available. Pixels claimed
    by nobody become background.

    ``probabilities`` is ``(C, H, W)`` / ``(1, C, H, W)`` with channel = object
    id, or a zero-argument callable returning it (evaluated only if needed).
    """
    coarse_labels = np.asarray(coarse_labels)
    resolved = np.zeros(coarse_labels.shape, dtype=coarse_labels.dtype)
    if len(refined_masks) == 0:
        return resolved

    object_ids = sorted(refined_masks)
    stacked = np.stack([np.asarray(refined_masks[i], dtype=bool) for i in object_ids])
    if stacked.shape[1:] != coarse_labels.shape:
        raise ValueError("refined masks must match the coarse label-map shape")

    claim_count = stacked.sum(axis=0, dtype=np.int32)
    single = claim_count == 1
    ids = np.asarray(object_ids, dtype=np.int64)
    # Exactly-one claimant: argmax over the stacked boolean axis finds it.
    if single.any():
        owner_index = stacked[:, single].argmax(axis=0)
        resolved[single] = ids[owner_index].astype(resolved.dtype)

    contested = claim_count > 1
    if not contested.any():
        return resolved

    claims = stacked[:, contested]                      # (K, P)
    coarse_owner = coarse_labels[contested].astype(np.int64)  # (P,)
    owner_claims = claims & (ids[:, None] == coarse_owner[None, :])
    owner_wins = owner_claims.any(axis=0)
    winners = np.where(owner_wins, coarse_owner, 0)

    remaining = ~owner_wins
    if remaining.any():
        if callable(probabilities):
            probabilities = probabilities()
        probabilities = None if probabilities is None else np.asarray(probabilities)
        if probabilities is not None:
            if probabilities.ndim == 4:
                probabilities = probabilities[0]
            if probabilities.ndim != 3 or probabilities.shape[1:] != coarse_labels.shape:
                probabilities = None
        rem_claims = claims[:, remaining]               # (K, R)
        if probabilities is not None:
            ys, xs = np.nonzero(contested)
            ys, xs = ys[remaining], xs[remaining]
            # Claimants whose id has no probability channel rank below every
            # real probability but above non-claimants.
            floor = -np.finfo(np.float64).max
            scores = np.full(rem_claims.shape, -np.inf, dtype=np.float64)
            for k, object_id in enumerate(object_ids):
                if object_id < probabilities.shape[0]:
                    values = probabilities[object_id, ys, xs].astype(np.float64)
                else:
                    values = np.full(ys.shape, floor)
                scores[k] = np.where(rem_claims[k], values, -np.inf)
            # argmax returns the first maximum -> lowest id on ties.
            winners[remaining] = ids[scores.argmax(axis=0)]
        else:
            # First claimant in ascending id order = min(competing).
            winners[remaining] = ids[rem_claims.argmax(axis=0)]

    resolved[contested] = winners.astype(resolved.dtype)
    return resolved
