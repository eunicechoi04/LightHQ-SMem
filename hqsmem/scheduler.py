"""Per-frame scheduling of DINO calls, refinement and long-term memory writes.

Online setting: decisions depend only on the frame index and on past state,
never on the sequence length or future frames. Long-term memory writes happen
every ``long_term_interval`` frames (fixed). The paper's offline
``ceil(L / 30)`` cadence for long videos (MuSMem Sec. 4.3.1) is intentionally
not supported because it needs the sequence length up front.
"""


class FrameScheduler:
    def __init__(self, dino_interval=1, long_term_interval=30,
                 skipped_frame_policy="tracker_only", iou_threshold=0.59):
        if dino_interval < 1:
            raise ValueError("dino_interval must be at least 1")
        if long_term_interval < 1:
            raise ValueError("long_term_interval must be at least 1")
        if skipped_frame_policy not in ("tracker_only", "iou_sam"):
            raise ValueError("unsupported skipped-frame policy")
        self.dino_interval = int(dino_interval)
        self.long_term_interval = int(long_term_interval)
        self.skipped_frame_policy = skipped_frame_policy
        self.iou_threshold = float(iou_threshold)
        self.reset()

    def reset(self):
        self.pending_memory_update = False
        self.last_dino_frame = None
        self.last_memory_frame = None

    def dino_due(self, frame_index):
        """DINO runs on frame 0 and then on frames 1, 1+n, 1+2n, ..."""
        if frame_index == 0:
            return True
        return frame_index >= 1 and (frame_index - 1) % self.dino_interval == 0

    def memory_due(self, frame_index):
        """Long-term memory write every ``long_term_interval`` frames."""
        if frame_index == 0:
            return True
        return frame_index % self.long_term_interval == 0

    def schedule(self, frame_index):
        """Return the plan for ``frame_index``.

        A memory write needs a DINO descriptor of the committed mask, so a due
        write is deferred to the next frame on which DINO runs.
        """
        dino_due = self.dino_due(frame_index)
        memory_due = self.memory_due(frame_index)
        if memory_due:
            self.pending_memory_update = True
        if dino_due:
            self.last_dino_frame = frame_index

        memory_allowed = dino_due and self.pending_memory_update
        if memory_allowed:
            self.pending_memory_update = False
            self.last_memory_frame = frame_index

        return {
            "dino_due": dino_due,
            "memory_due": memory_due,
            "memory_allowed": memory_allowed,
            "run_segmenter": dino_due or self.skipped_frame_policy == "iou_sam",
            "pending_memory_update": self.pending_memory_update,
        }
