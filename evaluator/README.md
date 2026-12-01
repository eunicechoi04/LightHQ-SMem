# LightHQ-SMem evaluator

Read-only harness. It imports the pipeline from `../LightHQ-SMem` through `hqsmem.api.build_pipeline`
and measures it; nothing the artifact reports about its own speed or size is trusted.

## Score (minimize)

**Mean single-stream CPU latency per frame, in milliseconds**, of the whole pipeline
(tracker + DINOv2 gate + refiner + memory update + glue), as a stand-in for on-device iPhone cost.

- Measured in a separate process with the GPU hidden, `torch.set_num_threads(4)`, pinned to 4 fixed
  cores, PyTorch eager on CPU, fp32.
- One `Pipeline.step(frame)` call = one frame = one timed sample. Frames are decoded into memory
  before timing (camera frames arrive decoded). `start()` (first frame) is timed separately and not
  scored. A 10-frame warm-up on the first clip is discarded.
- Clips are long (330 frames) so the long-term memory bank fills: memory size and update cadence
  show up in the score.
- Full mode times held-out LVOS clips; quick mode times one public LVOS clip.

## Gates (full / quick mode: any failure -> evaluation fails, summary on stderr)

1. **Weight budget**: all weights reachable from the pipeline object, counted at fp16, must be
   <= 200 MB (200 x 10^6 bytes). Computed by walking the object graph after `build_pipeline()`.
2. **Core ML export**: every network returned by `hqsmem.export_probe.export_networks(pipeline)` must
   `torch.jit.trace` and convert with `coremltools.convert(convert_to="mlprogram",
   compute_precision=FLOAT16, minimum_deployment_target=iOS17)`, and those networks must hold
   >= 99% of the pipeline's weight bytes.
3. **Quality floors** (once enabled): per dataset and per split (public, held-out), the primary metric
   must stay >= reference - tolerance. Primary metrics: J&F (DAVIS 2017 val, LVOS v2 val),
   VOTS quality Q (VOTSt val). Reference = full SMem (SwinB-DeAOT-L + HQ-SAM ViT-H).
4. **CPU/GPU consistency**: on each timing clip, J&F of the timed CPU run must be within 3.0 points
   of the GPU quality run on the same frames (the timed path must do the same work).

## Quality measurement

GPU, fp32 (TF32 disabled), frame by frame, objects given in frame 0. J and F follow
davis2017-evaluation (F tolerance 0.008 x diagonal). VOTS-style Q/Acc/Rob/NRE/DRE/ADQ are computed
locally per target (see `vos_metrics.py`). Scored on annotated frames after frame 0; VOTSt ignore
regions are excluded. Dataset value = mean over all objects. LVOS sequences are capped at 600 frames.

## Modes

```
./evaluate.sh                 # full: public + held-out quality, held-out timing, all gates
./evaluate.sh --quick         # public only (LVOS 300 frames), one public timing clip
./evaluate.sh --smoke         # 1 sequence per dataset x 30 frames + 40-frame timing: plumbing check
./evaluate.sh --probe public/davis/<seq>    # one sequence, per-frame J/F to stderr
```

Output: one JSON object on stdout, `{"score", "evaluation_details", "validation_details"}`, with a
per-sequence `records` array (per-object J, F, J&F, Q and VOTS sub-measures, pipeline diagnostics).
