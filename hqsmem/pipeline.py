"""Framework-neutral per-frame HQ-SMem lifecycle (exactly one commit per frame).

Per frame t (``process_frame``):
  1. tracker prediction y_t (coarse label map) is given;
  2. DINOv2 encodes x_t (if due);
  3. the refiner proposes masks for each object's tight box; the DINO gate
     keeps the proposal most similar to the tracker mask if similarity >=
     threshold (HQ-SMem Eqs. 8-9);
  4. per-object masks are merged (overlap resolution) -> y^HQ_t (the output);
  5. teacher forcing: y^HQ_t is the mask committed to tracker memory (Eq. 10);
  6. on memory frames, SMem decides per object (MuSMem Eq. 12-14) and returns
     the decisions for the tracker to mirror on its K/V memory.

The tracker, refiner and appearance encoder are duck-typed so the logic can
be tested with fakes. Neural work happens only inside those components.
"""

from dataclasses import dataclass, field

import numpy as np

from .memory import APPLIED_ACTIONS, SmartMemory
from .scheduler import FrameScheduler
from .selection import (resolve_overlaps, select_candidate, select_iou_candidate,
                        tight_bounding_box)

# Histogram of best-proposal cosine similarities: 0.01-wide bins over [-1, 1].
SIMILARITY_BIN_EDGES = np.round(np.linspace(-1.0, 1.0, 201), 2)


@dataclass
class FrameDiagnostics:
    frame_index: int
    dino_calls: int
    memory_writes: int
    refinement_acceptances: int
    reasons: dict
    memory_decisions: dict
    best_similarities: dict = field(default_factory=dict)


def _pool_many(encoder, masks):
    if not masks:
        return []
    pool_many = getattr(encoder, "pool_many", None)
    if pool_many is not None:
        return pool_many(masks)
    return [encoder.pool(mask) for mask in masks]


def _predict_batch(segmenter, boxes):
    batch = getattr(segmenter, "predict_candidates_batch", None)
    if batch is not None:
        return batch(boxes)
    return [segmenter.predict_candidates(box) for box in boxes]


def _quantiles(values):
    """Min-over-objects tracker confidence per frame: count + quantiles (cheap, JSON)."""
    if not values:
        return {"frames": 0}
    v = np.sort(np.asarray(values, dtype=np.float64))
    q = lambda p: float(v[min(len(v) - 1, int(p * (len(v) - 1)))])  # noqa: E731
    return {"frames": int(len(v)), "min": float(v[0]), "p05": q(0.05), "p25": q(0.25),
            "p50": q(0.5), "p75": q(0.75), "max": float(v[-1]),
            "frac_below": {str(t): float((v < t).mean()) for t in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95)}}


class HQSMemPipeline:
    """Per-sequence state machine; components are passed per call."""

    def __init__(self, config):
        self.config = config.validate()
        self.scheduler = FrameScheduler(
            dino_interval=config.dino.every_n_frames,
            long_term_interval=config.memory.long_term_interval,
            skipped_frame_policy=config.scheduler.skipped_frame_policy,
            iou_threshold=config.scheduler.iou_threshold,
            dino_trigger=config.scheduler.dino_trigger,
            confidence_threshold=config.scheduler.confidence_threshold,
        )
        self.memory = SmartMemory(
            capacity=config.memory.capacity,
            similarity_threshold=config.memory.similarity_threshold,
            freshness_weight=config.memory.freshness_weight,
        )
        self.reset()

    def reset(self):
        self.frame_index = -1
        self.dino_calls = 0
        self.memory_writes = 0
        self.refinement_acceptances = 0
        self.memory.reset()
        self.scheduler.reset()
        self.confidences = []
        self._prev_present = None
        self.counters = {
            "frames": 0,
            "refiner_calls": 0,
            "refiner_prompts": 0,
            "refinement": {},
            "memory_actions": {},
            "memory_skipped": {},
            "memory_write_frames": [],
            "teacher_forced_frames": 0,
            "gate": {},
        }
        self.best_similarities = []

    @staticmethod
    def _bump(counter, key, amount=1):
        counter[key] = counter.get(key, 0) + amount

    def initialize(self, labels, descriptors=None, reference_object_ids=None):
        """Frame 0: protect each object's reference descriptor.

        ``reference_object_ids`` (from the tracker) restricts protection to
        objects that actually received a reference K/V entry, keeping bank and
        K/V lengths equal.
        """
        self.reset()
        labels = np.asarray(labels)
        object_ids = sorted(int(i) for i in np.unique(labels))
        self.frame_index = 0
        if self.config.enable_dino and descriptors is not None:
            self.dino_calls += 1
        self.scheduler.schedule(0)
        if reference_object_ids is not None:
            object_ids = sorted(set(object_ids) | {int(i) for i in reference_object_ids})
        for object_id in object_ids:
            if reference_object_ids is not None and object_id not in reference_object_ids:
                continue
            descriptor = None if descriptors is None else descriptors.get(object_id)
            if descriptor is None:
                if reference_object_ids is None:
                    continue
                # The tracker holds a protected reference K/V entry for this
                # object, so the bank must hold the matching protected entry
                # to stay aligned. Protected entries are never removal
                # candidates, so their descriptor is never compared.
                descriptor = np.zeros(1, dtype=np.float32)
                self._bump(self.counters["memory_skipped"], "invalid_reference_descriptor")
            self.memory.bank(object_id).protect_initial(0, descriptor)

    def process_frame(self, tracker_prediction, segmenter=None, appearance_encoder=None,
                      image=None, memory_eligibility=None):
        """Process one frame.

        ``tracker_prediction``: dict with ``labels`` (H, W) and optionally
        ``probabilities`` ((C, H, W) array or zero-arg callable).
        ``memory_eligibility``: optional callable ``labels -> set(ids)`` giving
        the objects the tracker can store K/V features for (non-empty on its
        memory grid); SMem only updates banks of those objects.

        Returns ``(output_labels, commit_labels, FrameDiagnostics)``.
        """
        cfg = self.config
        self.frame_index += 1
        self.counters["frames"] += 1
        coarse_labels = np.asarray(tracker_prediction["labels"])
        coarse_probabilities = tracker_prediction.get("probabilities")
        present_now = frozenset(int(i) for i in np.unique(coarse_labels) if i != 0)
        confidence = tracker_prediction.get("confidence") or {}
        conf_values = [confidence[i] for i in present_now if confidence.get(i) is not None]
        min_confidence = min(conf_values) if conf_values else None
        if min_confidence is not None:
            self.confidences.append(float(min_confidence))
        ids_changed = self._prev_present is not None and present_now != self._prev_present
        self._prev_present = present_now
        schedule = self.scheduler.schedule(self.frame_index, min_confidence=min_confidence,
                                           ids_changed=ids_changed)

        encoder = appearance_encoder if cfg.enable_dino else None
        encoded = False
        if encoder is not None and schedule["dino_due"] and image is not None:
            encoder.encode(image)
            self.dino_calls += 1
            encoded = True

        refined_masks = {}
        reasons = {}
        best_similarities = {}
        present_ids = [int(i) for i in np.unique(coarse_labels) if i != 0]
        run_refinement = cfg.enable_dino and schedule["run_segmenter"]
        if run_refinement and segmenter is not None and image is not None and present_ids:
            coarse_masks = {i: coarse_labels == i for i in present_ids}
            boxes = {i: tight_bounding_box(coarse_masks[i]) for i in present_ids}
            segmenter.set_image(image)
            self.counters["refiner_calls"] += 1
            self.counters["refiner_prompts"] += len(present_ids)
            proposals = dict(zip(present_ids,
                                 _predict_batch(segmenter, [boxes[i] for i in present_ids])))

            use_dino_gate = schedule["dino_due"] and encoded
            if use_dino_gate:
                flat = []
                for i in present_ids:
                    flat.append(coarse_masks[i])
                    flat.extend(proposals[i])
                descriptors = _pool_many(encoder, flat)
            cursor = 0
            for i in present_ids:
                coarse_mask = coarse_masks[i]
                candidates = list(proposals[i] or [])
                if use_dino_gate:
                    coarse_descriptor = descriptors[cursor]
                    candidate_descriptors = descriptors[cursor + 1:cursor + 1 + len(candidates)]
                    cursor += 1 + len(candidates)
                if not candidates:
                    mask, score, reason = coarse_mask, 0.0, "no_candidates"
                elif use_dino_gate:
                    mask, score, reason = select_candidate(
                        coarse_mask,
                        candidates,
                        coarse_descriptor if coarse_descriptor is not None else np.zeros(1),
                        candidate_descriptors,
                        threshold=cfg.dino.mask_similarity_threshold,
                    )
                    if reason in ("accepted", "below_threshold"):
                        best_similarities[i] = score
                        self.best_similarities.append(score)
                        self._bump(self.counters["gate"],
                                   "accepted" if reason == "accepted" else "rejected")
                elif cfg.scheduler.skipped_frame_policy == "iou_sam":
                    mask, score, reason = select_iou_candidate(
                        coarse_mask, candidates, threshold=cfg.scheduler.iou_threshold)
                else:
                    mask, score, reason = coarse_mask, 0.0, "no_appearance_encoder"
                refined_masks[i] = mask
                reasons[i] = reason
                self._bump(self.counters["refinement"], reason)
                if reason == "accepted":
                    self.refinement_acceptances += 1

        if refined_masks:
            resolved_labels = resolve_overlaps(coarse_labels, refined_masks, coarse_probabilities)
        else:
            resolved_labels = coarse_labels

        commit_labels = resolved_labels if cfg.teacher_forcing else coarse_labels
        if refined_masks and cfg.teacher_forcing and not np.array_equal(resolved_labels, coarse_labels):
            self.counters["teacher_forced_frames"] += 1

        memory_decisions = {}
        if cfg.enable_smem and schedule["memory_allowed"] and encoder is not None and encoded:
            object_ids = [int(i) for i in np.unique(commit_labels)]
            if memory_eligibility is not None:
                eligible = memory_eligibility(commit_labels)
                skipped = [i for i in object_ids if i not in eligible]
                for _ in skipped:
                    self._bump(self.counters["memory_skipped"], "not_on_memory_grid")
                object_ids = [i for i in object_ids if i in eligible]
            descriptors = _pool_many(encoder, [commit_labels == i for i in object_ids])
            for object_id, descriptor in zip(object_ids, descriptors):
                if descriptor is None:
                    self._bump(self.counters["memory_skipped"], "invalid_descriptor")
                    continue
                decision = self.memory.bank(object_id).decide(self.frame_index, descriptor)
                self._bump(self.counters["memory_actions"], decision["action"])
                if decision["action"] in APPLIED_ACTIONS:
                    self.memory_writes += 1
                    memory_decisions[object_id] = decision
            if memory_decisions:
                self.counters["memory_write_frames"].append(self.frame_index)

        diagnostics = FrameDiagnostics(
            frame_index=self.frame_index,
            dino_calls=self.dino_calls,
            memory_writes=self.memory_writes,
            refinement_acceptances=self.refinement_acceptances,
            reasons=reasons,
            memory_decisions=memory_decisions,
            best_similarities=best_similarities,
        )
        return resolved_labels, commit_labels, diagnostics

    def summary(self):
        """JSON-serializable per-sequence counters."""
        values = np.asarray(self.best_similarities, dtype=np.float64)
        counts, _ = np.histogram(np.clip(values, -1.0, 1.0), bins=SIMILARITY_BIN_EDGES)
        threshold = self.config.dino.mask_similarity_threshold
        gate = self.counters["gate"]
        return {
            "frames": self.counters["frames"],
            "dino_calls": self.dino_calls,
            "refiner_calls": self.counters["refiner_calls"],
            "refiner_prompts": self.counters["refiner_prompts"],
            "refinement": dict(sorted(self.counters["refinement"].items())),
            "refinement_acceptances": self.refinement_acceptances,
            "teacher_forced_frames": self.counters["teacher_forced_frames"],
            "gate": {
                "threshold": threshold,
                # Gate decisions on frames where the DINO gate ran: the best
                # proposal was accepted (similarity > threshold) or rejected
                # (tracker mask kept).
                "accepted": int(gate.get("accepted", 0)),
                "rejected": int(gate.get("rejected", 0)),
                "histogram": {
                    "bin_edges": [float(v) for v in SIMILARITY_BIN_EDGES],
                    "counts": [int(c) for c in counts],
                },
            },
            "dino_trigger": {
                "mode": self.config.scheduler.dino_trigger,
                "reasons": dict(sorted(self.scheduler.trigger_counts.items())),
                "dino_frame_fraction": (self.dino_calls / max(1, self.counters["frames"] + 1)),
            },
            "tracker_confidence": _quantiles(self.confidences),
            "memory": {
                "writes": self.memory_writes,
                "actions": dict(sorted(self.counters["memory_actions"].items())),
                "skipped": dict(sorted(self.counters["memory_skipped"].items())),
                "write_frames": list(self.counters["memory_write_frames"]),
                "bank_sizes": {str(k): len(b.entries) for k, b in sorted(self.memory.banks.items())},
            },
        }
