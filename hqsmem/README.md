# hqsmem: HQ-SMem video object segmentation pipeline

This package is a DeAOT tracker (DMAOT engine) combined with a SAM-family box refiner, a DINOv2-S
proposal gate, SMem smart memory, and teacher-forced memory feedback. The evaluator
(`../evaluator/evaluate.py`) uses it only through `hqsmem.api` and `hqsmem.export_probe`.

```
hqsmem/
  api.py           build_pipeline / Pipeline: the evaluator contract
  pipeline.py      per-frame state machine (gate, overlap resolution, teacher forcing, SMem)
  memory.py        SMem banks (MuSMem update rule)
  kv.py            applies SMem decisions to the tracker's per-object K/V lists
  scheduler.py     DINO / refiner / memory-write schedule (online, fixed interval)
  selection.py     DINO gate, IoU gate, tight boxes, vectorised overlap resolution
  tracker.py       DeAOT wrapper (strict checkpoint load) + TrackerStepNet / TrackerMemoryWriteNet
  refiners.py      HQ-SAM / Light HQ-SAM / EfficientViT-SAM adapters (encoder_net, decoder_net)
  appearance.py    DINO encoder (DINOv2-S/14 or DINOv3 ViT-S/16; transformers AutoModel, local dir) + mask pooling
  interp.py        exact bicubic resize as constant-matrix matmuls (Core ML has no bicubic op)
  export_probe.py  export_networks(pipeline) for the Core ML gate
  config.py        strict config schema
configs/           JSON presets (submission.json is scored by the evaluator)
tools/             benchmark_cpu.py (per-stage CPU timing), export_coreml.py (evaluator Core ML recipe)
tests/             unittest/pytest, CPU, small inputs
```

## Per-frame data flow (`Pipeline.step`)

1. **Tracker** (`DeAOTTracker.predict`). The frame is resized with cv2 bicubic so its long edge
   is at most `model.tracker_longest_edge` (1040), with sides snapped to the stride-16 grid
   (`k*16+1` for the MobileNet DeAOTs), then normalised. It goes through the encoder, then LSTT
   (global attention over the long-term memory plus local 15x15 attention over the short-term
   frame from `short_term_gap` = 2 frames back), then the FPN decoder. The logits are upsampled
   bilinearly to the frame and the argmax gives the coarse label map. The softmax is computed
   lazily, only if overlap resolution needs it.
2. **DINOv2-S** (`appearance.encode`, every frame). The frame is resized with antialiased bicubic
   so its long edge is 518 and both sides are multiples of 14 (21x37 patches for 16:9). The
   result is the patch-token map.
3. **Refiner** (`set_image` + one batched `predict_candidates_batch`). Each tracked object's
   tight box gives `refiner.num_proposals` boolean masks at frame resolution.
4. **Gate** (HQ-SMem Eqs. 8-9). Each mask's descriptor is the mask-weighted mean of the DINO
   patch tokens (the mask is area-downsampled to the patch grid), L2-normalised. Per object, the
   gate picks the proposal whose descriptor has the highest cosine similarity to the
   tracker-mask descriptor, and accepts it only if that similarity is **> 0.80**. Otherwise the
   tracker mask is kept.
5. **Overlap resolution** (vectorised). A pixel claimed by one object goes to that object. A
   contested pixel goes to the tracker's owner if the owner is a claimant, otherwise to the
   claimant with the highest tracker probability (ties go to the lowest id). Unclaimed pixels are
   background. The result is the step output.
6. **Teacher forcing** (`tracker.commit`). The refined, overlap-resolved map is committed to the
   tracker every frame: the short-term memory (ID embedding of the committed mask fused into the
   frame's K/V) and, on SMem write frames, the long-term memory.
7. **SMem** (MuSMem Eqs. 12-14, no information-gain term). On frames with `t % 30 == 0` (fixed
   interval, online), each object present on the tracker's memory grid, background included,
   gets a descriptor of its committed mask. With `Rel = cos` and `Fr = 1/age`, the removal score
   is `S = Rel * (1 - 0.2 * Fr)`. The candidate is the argmax of S over non-protected entries.
   If `Rel(candidate, new) >= 0.5` the candidate is replaced (same entry id). Otherwise the new
   frame is appended, after evicting the candidate if the bank is full. Capacity is 10 per
   object, counting the protected first-frame entry. Each decision
   `{"action", "entry_id", "evicted_entry_id"}` is applied verbatim to the DMAOT engine's
   per-object K/V lists (`kv.apply_memory_decision`), which keep a parallel list of entry ids.
   A decision that cannot be matched raises an error. The engine never runs DMAOT's
   `drop_memories` on this path, because it always receives a decision dict, possibly empty.

## API (`hqsmem/api.py`)

```python
build_pipeline(config: dict | str | os.PathLike, weights_dir: str, device: str) -> Pipeline
Pipeline.start(frame, labels)  # RGB uint8 HxWx3, labels uint8 HxW (0 = bg, 1..N); resets ALL state
Pipeline.step(frame) -> np.ndarray      # uint8 HxW, values 0..N, input resolution
Pipeline.diagnostics() -> dict          # JSON: gate accept/reject + best similarities (list and
                                        # 0.01-bin histogram), refiner calls, SMem actions,
                                        # write frames, bank sizes == K/V entry counts
Pipeline.model_inventory() -> list[dict]  # {"name", "params", "fp16_bytes", "module"} x 3
```

- `step` processes exactly one frame using only past state. There is no timing code, file I/O or
  network access in `start` or `step`, and nothing is written to stdout. Runs are deterministic
  (no randomness at inference). CPU and CUDA run the same code path.
- `start` restarts the DMAOT engine (all sub-engines and memories are dropped) and resets the SMem
  banks, scheduler, counters, refiner features and DINO features.
- `N = labels.max()`. Gaps in `1..N` are allowed: an id that is absent from frame 0 simply has no
  memory.
- `weights_dir` layout: `trackers/DeAOT{T,S,L}_PRE_YTB_DAV.pth`,
  `trackers/SwinB_DeAOTL_PRE_YTB_DAV_VIP_MOSE_OVIS_LASOT_GOT.pth`,
  `refiners/{sam_hq_vit_tiny.pth, sam_hq_vit_h.pth, efficientvit_sam_l0.pt}`, `dino/dinov2-small/`.
  Every checkpoint is loaded with `map_location="cpu"` and an exact key-set check. DMAOT
  training checkpoints contribute only their `state_dict`.

## Configs (`configs/*.json`, strict schema: unknown keys are rejected)

`reference.json` (swinb_deaotl + hq_sam_vit_h), `{deaotl,deaots,deaott}__{hq_sam_vit_h,
light_hq_sam,efficientvit_sam_l0}.json`, and `submission.json`, which is a byte copy of
`deaotl__light_hq_sam.json`. All presets share these settings:

| key | value | meaning |
|---|---|---|
| `memory.capacity` | 10 | K/V frames per object, protected first frame included |
| `memory.similarity_threshold` | 0.5 | rho: replace if Rel >= rho |
| `memory.freshness_weight` | 0.2 | gamma |
| `memory.long_term_interval` | 30 | SMem write every 30 frames (fixed) |
| `memory.short_term_gap` | 2 | DeAOT short-term memory skip |
| `dino.every_n_frames` / `longest_edge` | 1 / 518 | |
| `dino.mask_similarity_threshold` | 0.80 | gate (strict >) |
| `refiner.num_proposals` | 3 | 1 or 3 |
| `teacher_forcing` | true | commit the refined map |
| `model.tracker_longest_edge` | 1040 | |

`enable_smem=false` is an ablation that falls back to DMAOT's own fixed-gap memory with
`drop_memories`. `enable_dino=false` gives the bare tracker, and the refiner and DINO are not
built at all.

### Refiner proposals

- **HQ-SAM / Light HQ-SAM** (`segment_anything_hq` 0.3). `SamPredictor.predict(box,
  multimask_output=True)` returns one mask: the multimask SAM logit with the highest predicted IoU
  plus the HQ-token logit. `num_proposals=1` reproduces this exactly (tested against the
  predictor). `num_proposals=3` applies the same merge to each of the three multimask logits:
  `proposal_i = sam_logit_i + hq_logit > 0`.
- **EfficientViT-SAM-L0**: the three multimask outputs, or the top-1 by predicted IoU.
  The model is vendored in `third_party/efficientvit_sam`: an inference-only subset of
  mit-han-lab/efficientvit@de7d773 (Apache-2.0, with LICENSE and NOTICE). Its prompt encoder and
  mask decoder are taken from `segment_anything_hq`, which is identical to Meta's code (verified
  by diff).

## Networks run per frame (`export_probe.export_networks`)

| name | inputs at 1280x720 | notes |
|---|---|---|
| `tracker_step` | image (1,3,577,1041) + per layer long K/V/IDV (24420,1,C), short K/V/IDV (1,C,37,66) | encoder + LSTT + decoder; full 10-frame memory |
| `tracker_memory_write` | one-hot (1,11,577,1041) (+ ID input per layer >= 1) | ID bank + `fuse_key_value_id` |
| `refiner_image_encoder` | (1,3,1024,1024), or (1,3,512,512) for EfficientViT | HQ-SAM: includes the image-only HQ-feature branch |
| `refiner_prompt_decoder` | image features + 3 boxes | box prompt + mask decoder, batched |
| `dino` | (1,3,294,518) | patch tokens |

All five networks convert with the evaluator's recipe (trace, then coremltools mlprogram, FP16,
iOS17) for deaott/deaotl + light_hq_sam and deaott + efficientvit_sam_l0
(`tools/export_coreml.py`). The exported modules are the same modules the live pipeline runs.
`tests/test_export.py` checks that `TrackerStepNet` and `TrackerMemoryWriteNet` reproduce the
live engine.

## Deviations from the paper and the prototype

- **SMem**: this is the simplified MuSMem rule without the information-gain term, as in the
  prototype.
  - Capacity counts the protected reference entry.
  - The background has its own bank, because DMAOT stores background K/V per frame like any
    object.
  - Objects that are absent from the committed mask, or have no cell on the 1/16 memory grid,
    are skipped. Their K/V memory is unchanged.
  - Writes happen at a fixed 30-frame interval. MuSMem's offline `ceil(L/30)` cadence needs the
    sequence length and is not supported.
  - Replacements keep the entry id, so the K/V slot is overwritten in place.
- **Gate** is strict `>` (the prototype accepted `>=`). Ties go to the lowest proposal index.
- **Local (short-term) attention**: without the CUDA spatial-correlation extension, the prototype
  unfolded V 225x and contracted it with an einsum. That took about 11 s per frame at 640 px on
  CPU and would need a transient of about 2.2 GB per layer at 720p. It is replaced by an exact
  dense form: window logits are gathered from Q.K^T over the zero-padded key grid, and the window
  weights are scattered into an (hw, hw) matrix for one GEMM with V. This is the same math as
  upstream DMAOT's `local2global`. It is tested against the unfold reference.
- **Export-motivated rewrites**: each is exact up to float rounding and is applied to the live
  modules.
  - DINOv2's position-embedding bicubic resize, and EfficientViT-SAM's bicubic neck upsampling,
    are written as constant-matrix matmuls (`interp.py`), because `upsample_bicubic2d` has no
    Core ML conversion.
  - SAM box-prompt embedding is computed without in-place slice updates or empty tensors.
  - Top-1 proposal selection uses `gather`.
  - HQ-SAM's image-only HQ features are computed once per frame instead of once per prompt batch.
- **No cached tensors on modules**. `LocalGatedPropagation` no longer caches `qk_mask`: a plain
  tensor attribute would count as uncovered weight in the evaluator's export-coverage gate.
- **DMAOT AOT blocks** default to `enable_corr=False`. Building any DeAOT model used to print a
  failed CUDA-extension import to stdout, which would corrupt the evaluator's stdout JSON.
- **Tracker preprocessing** normalises in float32. Upstream used float64 and then cast.
- **Removed prototype leftovers** (`run.py`, `vot_tracker.py`, `adapters.py`, `local.json/yaml`,
  the unused `seed` key). They referenced the old schema and old paths.

## Tests and tools

```
ulimit -v 6000000; OMP_NUM_THREADS=4 python -m pytest -q tests     # CPU, ~10 min
python tools/benchmark_cpu.py --config configs/deaott__light_hq_sam.json --memory-growth
python tools/export_coreml.py --config configs/submission.json --network tracker_step
python tools/export_coreml.py --config configs/submission.json --coverage
```

Test coverage:
- `test_api.py`: contract, determinism, `start()` reset (A, B, A), no stdout, K/V alignment
  through the API.
- `test_smem_kv.py`: a 240-frame run on the real engine. After every frame it checks that bank
  ids equal K/V ids, that each slot holds the right frame's features, capacity, the protected
  entry, the assembled memory size, and that `drop_memories` is never called.
- `test_refiners.py`: 3 vs 1 proposals, and equivalence to `SamPredictor` and to the vendored
  EfficientViT predictor.
- `test_export.py`: exported networks equal the live engine, share live parameters, trace, and
  pass the coverage gate.
- `test_local_attention.py` and `test_appearance.py`: exactness of the rewrites.
- `test_hqsmem.py`: the prototype unit tests.

## DINO encoder choice

`dino.model` names a sub-directory of `<weights_dir>/dino/` holding a Hugging Face export.
Supported model types: `dinov2` (default `dinov2-small`, ViT-S/14, input long edge 518) and
`dinov3_vit` (`dinov3-vits16` = facebook/dinov3-vits16-pretrain-lvd1689m, ViT-S/16 with 4 register
tokens and RoPE, input long edge 512, so about 25% fewer patch tokens per frame). `dino.patch_size`
and `dino.dimensions` must match the checkpoint. DINOv3 weights are gated on Hugging Face (Meta's
DINOv3 License) and are not in the weights source until downloaded. Presets:
`deaott__{light_hq_sam,efficientvit_sam_l0}__dinov3.json`. The gate threshold is encoder-specific
(similarity distributions differ), so it is swept per encoder. `tests/test_dinov3.py` checks
token slicing, grid, pooling and tracing on a tiny random DINOv3; its Core ML conversion was
verified with the evaluator recipe.
