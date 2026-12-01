#!/usr/bin/env python3
"""CPU smoke timing of the pipeline with a per-stage breakdown.

    python tools/benchmark_cpu.py --config configs/deaott__light_hq_sam.json \
        [--frames 20] [--width 640] [--threads 4] [--memory-growth]

Per-stage times are measured by wrapping component methods from the outside
(the pipeline itself contains no timing code):

  tracker  DeAOTTracker.predict + commit + memory_grid_object_ids
           (preprocess, encoder, LSTT, decoder, logit upsampling, memory write)
  dino     DinoV2AppearanceEncoder.encode + pool_many
  refiner  refiner.set_image + predict_candidates_batch (incl. mask upsampling)
  glue     the rest of Pipeline.step (boxes, gate, overlap resolution, SMem)

``--memory-growth`` times TrackerStepNet (= the engine's per-frame tracker
compute) with k = 1, 2, 5, 10 long-term memory frames filled synthetically,
at the clip resolution and at 1280x720.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)


def instrument(pipeline, timers):
    def wrap(obj, name, stage):
        fn = getattr(obj, name)

        def wrapped(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                timers[stage] += time.perf_counter() - t0

        setattr(obj, name, wrapped)

    for name in ("predict", "commit", "memory_grid_object_ids"):
        wrap(pipeline.tracker, name, "tracker")
    if pipeline.appearance is not None:
        for name in ("encode", "pool_many"):
            wrap(pipeline.appearance, name, "dino")
    if pipeline.refiner is not None:
        for name in ("set_image", "predict_candidates_batch"):
            wrap(pipeline.refiner, name, "refiner")


def time_sequence(pipeline, frames, labels, warmup):
    import torch

    timers = defaultdict(float)
    instrument(pipeline, timers)
    pipeline.start(frames[0], labels)
    for frame in frames[1:1 + warmup]:
        pipeline.step(frame)
    torch.manual_seed(0)
    pipeline.start(frames[0], labels)
    per_frame, stages = [], defaultdict(list)
    for frame in frames[1:]:
        timers.clear()
        t0 = time.perf_counter()
        pipeline.step(frame)
        total = time.perf_counter() - t0
        per_frame.append(1000 * total)
        for stage in ("tracker", "dino", "refiner"):
            stages[stage].append(1000 * timers[stage])
        stages["glue"].append(1000 * (total - sum(timers.values())))
    return {
        "frames_timed": len(per_frame),
        "mean_ms": statistics.mean(per_frame),
        "median_ms": statistics.median(per_frame),
        "per_frame_ms": [round(v, 1) for v in per_frame],
        "stages_mean_ms": {k: round(statistics.mean(v), 1) for k, v in stages.items()},
        "diagnostics_memory": pipeline.diagnostics()["memory"],
    }


def memory_growth(pipeline, frame_sizes, ks=(1, 2, 5, 10), repeats=3):
    import torch

    from hqsmem.export_probe import _demo_frame, _tracker_examples

    step = pipeline.tracker.networks()["step"]
    results = []
    for frame_size in frame_sizes:
        image, labels = _demo_frame(frame_size, 3)
        for k in ks:
            example, _ = _tracker_examples(pipeline.tracker, image, labels, k)
            example = tuple(t.to(pipeline.device) for t in example)
            with torch.inference_mode():
                step(*example)
                times = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    step(*example)
                    times.append(1000 * (time.perf_counter() - t0))
            results.append({"frame": f"{frame_size[1]}x{frame_size[0]}", "memory_frames": k,
                            "long_term_tokens": int(example[1].shape[0]),
                            "tracker_step_ms": round(statistics.median(times), 1)})
            print(json.dumps(results[-1]), file=sys.stderr, flush=True)
            del example
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", default=os.environ.get("HQSMEM_WEIGHTS_DIR",
                                                        "/workspace/staging/weights"))
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--memory-growth", action="store_true")
    ap.add_argument("--no-sequence", action="store_true")
    args = ap.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from hqsmem.api import build_pipeline
    from tests.clip import load_clip

    t0 = time.time()
    pipeline = build_pipeline(args.config, args.weights, "cpu")
    out = {"config": os.path.basename(args.config), "threads": args.threads,
           "build_s": round(time.time() - t0, 1), "torch": torch.__version__}
    frames, labels = load_clip(num_frames=args.frames, width=args.width)
    out["clip"] = {"frames": len(frames), "size": list(frames[0].shape[:2]),
                   "objects": int(labels.max())}
    if not args.no_sequence:
        out.update(time_sequence(pipeline, frames, labels, args.warmup))
        print(f"[bench] {out['config']}: mean {out['mean_ms']:.0f} ms/frame, stages "
              f"{out['stages_mean_ms']}", file=sys.stderr, flush=True)
    if args.memory_growth:
        out["memory_growth"] = memory_growth(pipeline, [frames[0].shape[:2], (720, 1280)])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
