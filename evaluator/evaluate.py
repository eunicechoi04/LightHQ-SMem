#!/usr/bin/env python3
"""LightHQ-SMem evaluator.

Score: mean single-stream CPU latency per frame (ms) of the full pipeline, measured by this
evaluator on fixed, pinned CPU cores with the GPU hidden, over long held-out clips (memory full).
Lower is better.

Gates (any failure -> non-zero exit, summary on stderr):
  * fp16 weight budget (<= 200 MB, computed here by walking the pipeline object graph)
  * Core ML export of every per-frame network (traced + converted here with coremltools)
  * per-dataset, per-split quality floors relative to the full-SMem reference (once set)
  * CPU/GPU consistency: the CPU (timed) path must reach the same quality as the GPU path

Modes:
  (default)        full: public + held-out quality on GPU, held-out timing clips on CPU
  --quick          public split only (LVOS capped at 300 frames), one public timing clip
  --smoke          1 sequence/dataset x 30 frames, 40-frame timing clip; checks plumbing
  --probe KEY      one sequence (split/dataset/seq), per-frame records to stderr
  --report-only    never fail on gates (used by the variant sweep)
Everything except the final JSON goes to stderr.
"""

import argparse
import copy
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.normpath(os.path.join(HERE, "..", "LightHQ-SMem"))
WEIGHTS = os.path.normpath(os.path.join(HERE, "..", "weights"))
SETTINGS = json.load(open(os.path.join(HERE, "settings.json")))
sys.path.insert(0, HERE)

import datasets as D  # noqa: E402
import vos_metrics as M  # noqa: E402


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fail(msg, summary=None):
    log("EVALUATION FAILED: " + msg)
    if summary is not None:
        log(json.dumps(summary, indent=1, default=str)[:200000])
    sys.exit(2)


# ----------------------------------------------------------------------------- helpers

def import_api():
    sys.path.insert(0, ARTIFACT)
    from hqsmem.api import build_pipeline  # noqa: WPS433
    return build_pipeline


def resolve_config(path):
    path = path or SETTINGS["submission_config"]
    if not os.path.isabs(path):
        cand = os.path.join(ARTIFACT, path)
        path = cand if os.path.exists(cand) else os.path.abspath(path)
    cfg = json.load(open(path))
    return path, cfg


REF_WEIGHTS = os.path.expanduser("~/lighthq-ref-weights")  # filled by init/fetch_reference_weights.sh


def resolve_weights(extra):
    """Weights dir = ../weights, optionally overlaid with an extra dir (reference-only models)."""
    if not extra:
        return WEIGHTS
    if extra == "ref":
        extra = REF_WEIGHTS
    merged = tempfile.mkdtemp(prefix="weights-merged-")
    for base in (WEIGHTS, extra):
        for dirpath, _, files in os.walk(base):
            rel = os.path.relpath(dirpath, base)
            if rel.startswith(".git"):
                continue
            os.makedirs(os.path.join(merged, rel), exist_ok=True)
            for f in files:
                dst = os.path.join(merged, rel, f)
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(os.path.join(dirpath, f), dst)
    return merged


def object_lut(objects):
    """Map dataset object ids -> contiguous 1..N for the pipeline, and back."""
    fwd = np.zeros(256, dtype=np.uint8)
    inv = np.zeros(256, dtype=np.uint8)
    for i, oid in enumerate(sorted(objects), start=1):
        fwd[oid] = i
        inv[i] = oid
    return fwd, inv


def first_frame_labels(seq):
    lab = seq.load_labels(seq.frames[0])
    keep = np.isin(lab, seq.objects)
    return np.where(keep, lab, 0).astype(np.uint8)


def check_output(pred, seq, n_obj):
    if not isinstance(pred, np.ndarray) or pred.dtype != np.uint8 or pred.shape != (seq.height, seq.width):
        shape = getattr(pred, "shape", None)
        dtype = getattr(pred, "dtype", None)
        raise RuntimeError(f"step() must return uint8 HxW = {(seq.height, seq.width)}, got {type(pred)} {shape} {dtype}")
    if pred.max(initial=0) > n_obj:
        raise RuntimeError(f"step() returned label {int(pred.max())} > number of objects {n_obj}")


def _score_frame(ann_path, ignore_path, objects, pred):
    from PIL import Image
    gt = np.array(Image.open(ann_path), dtype=np.uint8)
    ign = None
    if ignore_path and os.path.exists(ignore_path):
        a = np.array(Image.open(ignore_path))
        ign = (a > 127) if a.any() else None
    return M.frame_scores(pred, gt, objects, ign)


# ----------------------------------------------------------------------------- quality (GPU)

def run_quality(build_pipeline, cfg, weights, seqs, device, workers, per_frame_keys=(), probe=False):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe = build_pipeline(copy.deepcopy(cfg), weights, device)
    records = []
    pool = ProcessPoolExecutor(max_workers=workers)
    t_all = time.time()
    try:
        for si, seq in enumerate(seqs):
            torch.manual_seed(0)
            np.random.seed(0)
            fwd, inv = object_lut(seq.objects)
            n_obj = len(seq.objects)
            futures = []
            step_s = []
            t_seq = time.time()
            for i, fname, img in D.FrameReader(seq):
                if i == 0:
                    pipe.start(img, fwd[first_frame_labels(seq)])
                    continue
                t0 = time.perf_counter()
                pred = pipe.step(img)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                step_s.append(time.perf_counter() - t0)
                check_output(pred, seq, n_obj)
                if fname in seq.annotated:
                    futures.append((i, fname, pool.submit(
                        _score_frame, seq.ann_path(fname), seq.ignore_path(fname),
                        seq.objects, inv[pred])))
            per_obj = {o: [] for o in seq.objects}
            frame_rows = []
            for i, fname, fut in futures:
                fs = fut.result()
                for o, v in fs.items():
                    per_obj[o].append(v)
                frame_rows.append((i, fname, fs))
                if probe:
                    log(json.dumps({"frame": fname, "scores": {str(o): [round(v[0], 4), round(v[1], 4)] for o, v in fs.items()}}))
            objs = {str(o): M.summarize_object(v) for o, v in per_obj.items() if v}
            rec = {
                "id": seq.key,
                "split": seq.split,
                "dataset": seq.dataset,
                "sequence": seq.name,
                "frames": len(seq.frames),
                "scored_frames": len(futures),
                "objects": objs,
                "gpu_ms_per_frame": 1000 * statistics.mean(step_s) if step_s else None,
                "diagnostics": _safe_json(pipe.diagnostics()),
            }
            if seq.key in per_frame_keys or probe:
                rec["per_frame"] = [
                    {"index": i, "frame": f, "JF": {str(o): (v[0] + v[1]) / 2 for o, v in fs.items()}}
                    for i, f, fs in frame_rows
                ]
            records.append(rec)
            jf = [v["JF"] for v in objs.values() if v]
            log(f"[quality] {si + 1}/{len(seqs)} {seq.key}: {len(seq.frames)} frames in "
                f"{time.time() - t_seq:.0f}s, J&F {100 * np.mean(jf) if jf else float('nan'):.1f}")
    finally:
        pool.shutdown(wait=True)
    log(f"[quality] done in {time.time() - t_all:.0f}s")
    del pipe
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return records


def _safe_json(obj):
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        return json.loads(json.dumps(obj, default=str))


def aggregate(records):
    """Dataset-level measures = mean over all objects of the per-object measures."""
    out = {}
    for rec in records:
        key = (rec["split"], rec["dataset"])
        out.setdefault(key, []).extend(v for v in rec["objects"].values() if v)
    agg = {}
    for (split, ds), objs in sorted(out.items()):
        m = {"objects": len(objs)}
        for k in ("J", "F", "JF", "Q", "Acc", "Rob", "NRE", "DRE", "ADQ"):
            vals = [o[k] for o in objs if k in o]
            if vals:
                m[k] = 100 * float(np.mean(vals)) if k in ("J", "F", "JF") else float(np.mean(vals))
        agg.setdefault(split, {})[ds] = m
    return agg


# ----------------------------------------------------------------------------- timing (CPU subprocess)

def pick_cores(n):
    """One logical CPU per physical core (no SMT siblings), lowest-numbered first."""
    allowed = sorted(os.sched_getaffinity(0))
    by_core = {}
    for c in allowed:
        try:
            base = f"/sys/devices/system/cpu/cpu{c}/topology/"
            key = (open(base + "physical_package_id").read().strip(), open(base + "core_id").read().strip())
        except OSError:
            key = ("?", str(c))
        by_core.setdefault(key, []).append(c)
    firsts = sorted(v[0] for v in by_core.values())
    if len(firsts) >= n:
        return firsts[:n]
    return allowed[:n]


def timing_child(args):
    """Runs inside a subprocess with CUDA hidden, pinned to fixed cores."""
    threads = SETTINGS["timing"]["threads"]
    use = pick_cores(threads)
    os.sched_setaffinity(0, use)
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    build_pipeline = import_api()
    _, cfg = resolve_config(args.config)
    weights = args.weights
    clips = json.loads(args.clips)
    t_build = time.time()
    pipe = build_pipeline(copy.deepcopy(cfg), weights, "cpu")
    build_s = time.time() - t_build
    results = []
    warm = SETTINGS["timing"]["warmup_steps"]
    for ci, clip in enumerate(clips):
        seq = _find_seq(clip["split"], clip["dataset"], clip["seq"]).truncated(clip["frames"])
        fwd, inv = object_lut(seq.objects)
        frames = [img for _, _, img in D.FrameReader(seq)]  # preload; decode is not timed
        lab0 = fwd[first_frame_labels(seq)]
        if ci == 0 and warm:
            pipe.start(frames[0], lab0)
            for k in range(1, min(warm + 1, len(frames))):
                pipe.step(frames[k])
        torch.manual_seed(0)
        np.random.seed(0)
        t0 = time.perf_counter()
        pipe.start(frames[0], lab0)
        start_ms = 1000 * (time.perf_counter() - t0)
        ms = []
        preds = {}
        for i in range(1, len(frames)):
            t0 = time.perf_counter_ns()
            pred = pipe.step(frames[i])
            ms.append((time.perf_counter_ns() - t0) / 1e6)
            if seq.frames[i] in seq.annotated:
                preds[i] = inv[pred]
        jf = {}
        for i, p in preds.items():
            fs = _score_frame(seq.ann_path(seq.frames[i]), seq.ignore_path(seq.frames[i]), seq.objects, p)
            jf[i] = {str(o): (v[0] + v[1]) / 2 for o, v in fs.items()}
        results.append({
            "clip": seq.key, "frames": len(frames), "start_ms": start_ms,
            "mean_ms": statistics.mean(ms), "median_ms": statistics.median(ms),
            "p90_ms": float(np.percentile(ms, 90)), "max_ms": max(ms), "per_frame_ms": ms,
            "cpu_jf_per_frame": jf, "diagnostics": _safe_json(pipe.diagnostics()),
        })
        log(f"[timing] {seq.key}: mean {results[-1]['mean_ms']:.1f} ms/frame over {len(ms)} frames")
    out = {"threads": threads, "cores": use, "build_s": build_s, "clips": results,
           "cpu_model": _cpu_model(), "torch": torch.__version__}
    json.dump(out, open(args.out, "w"))


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _find_seq(split, dataset, name):
    for s in D.load_split(split, [dataset]):
        if s.name == name:
            return s
    raise KeyError(f"{split}/{dataset}/{name}")


def run_child(phase, args, extra, timeout):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    threads = str(SETTINGS["timing"]["threads"])
    env.update({"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads})
    out = tempfile.mktemp(suffix=f"-{phase}.json")
    cmd = [sys.executable, os.path.abspath(__file__), "--phase", phase, "--out", out,
           "--weights", args.weights_resolved] + (["--config", args.config] if args.config else []) + extra
    log(f"[{phase}] starting subprocess")
    proc = subprocess.run(cmd, env=env, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{phase} subprocess exited with {proc.returncode}")
    return json.load(open(out))


# ----------------------------------------------------------------------------- Core ML export (CPU subprocess)

def export_child(args):
    import torch
    import coremltools as ct

    torch.set_num_threads(SETTINGS["timing"]["threads"])
    build_pipeline = import_api()
    from hqsmem.export_probe import export_networks  # artifact-provided list of networks
    _, cfg = resolve_config(args.config)
    pipe = build_pipeline(copy.deepcopy(cfg), args.weights, "cpu")
    nets = export_networks(pipe)
    results = []
    covered = set()
    for name, module, example in nets:
        r = {"name": name}
        t0 = time.time()
        try:
            module = module.eval()
            for p in list(module.parameters()) + list(module.buffers()):
                covered.add(p.untyped_storage().data_ptr())
            with torch.no_grad():
                traced = torch.jit.trace(module, tuple(example), check_trace=False)
                ml = ct.convert(traced, inputs=[ct.TensorType(shape=tuple(x.shape)) for x in example],
                                convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                                minimum_deployment_target=ct.target.iOS17)
            d = tempfile.mkdtemp()
            ml.save(os.path.join(d, name + ".mlpackage"))
            r["ok"] = True
            r["mlpackage_bytes"] = _dir_bytes(os.path.join(d, name + ".mlpackage"))
            ops = {}
            try:
                prog = ml._mil_program
                for fn in prog.functions.values():
                    for op in fn.operations:
                        ops[op.op_type] = ops.get(op.op_type, 0) + 1
            except Exception:
                pass
            r["op_counts"] = ops
        except Exception as e:  # noqa: BLE001
            r["ok"] = False
            r["error"] = (type(e).__name__ + ": " + str(e))[:2000]
        r["seconds"] = time.time() - t0
        results.append(r)
        log(f"[export] {name}: {'ok' if r['ok'] else 'FAILED'} ({r['seconds']:.0f}s)")
    # coverage: weights held by the pipeline but not inside any exported network
    import gates
    total = 0
    uncovered = 0
    seen = set()
    for obj in gates._iter_objects(pipe):
        if isinstance(obj, torch.Tensor):
            key = obj.untyped_storage().data_ptr()
            if key in seen:
                continue
            seen.add(key)
            b = gates._tensor_fp16_bytes(obj)
            total += b
            if key not in covered:
                uncovered += b
    out = {"networks": results, "weight_bytes_total": total, "weight_bytes_uncovered": uncovered}
    json.dump(out, open(args.out, "w"))


def _dir_bytes(path):
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs)


# ----------------------------------------------------------------------------- main

def select_subset(name):
    sub = SETTINGS["subsets"][name]
    seqs = []
    for split in sub["splits"]:
        for ds, spec in sub["datasets"].items():
            for s in D.load_split(split, [ds]):
                if spec.get("seqs") and s.name not in spec["seqs"]:
                    continue
                seqs.append(s.truncated(spec.get("max_frames") or 0))
    return seqs


def select_sequences(mode, probe_key):
    seqs = []
    if probe_key:
        split, ds, name = probe_key.split("/", 2)
        return [_find_seq(split, ds, name)]
    splits = ["public"] if mode in ("quick", "smoke") else ["public", "heldout"]
    for split in splits:
        by_ds = {}
        for s in D.load_split(split, SETTINGS["datasets"]):
            by_ds.setdefault(s.dataset, []).append(s)
        for ds, lst in by_ds.items():
            cap = SETTINGS["max_frames"].get(ds) or 0
            if mode == "quick" and ds == "lvos":
                cap = 300
            if mode == "smoke":
                lst, cap = lst[:1], 30
            seqs.extend(s.truncated(cap) for s in lst)
    return seqs


def timing_clips(mode):
    t = SETTINGS["timing"]
    if mode == "smoke":
        s = [x for x in D.load_split("public", ["lvos"])][:1]
        return [{"split": "public", "dataset": "lvos", "seq": s[0].name, "frames": 40}] if s else []
    clips = t["quick_clips"] if mode == "quick" else t["full_clips"]
    return [dict(c, frames=c.get("frames", t["clip_frames"])) for c in clips]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main", choices=["main", "timing", "export"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--probe", default=None)
    ap.add_argument("--config", default=None, help="pipeline config (default: artifact configs/submission.json)")
    ap.add_argument("--extra-weights", default=None, help="extra weights dir overlaid on ../weights")
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--splits", default=None, help="comma list to restrict splits (sweep)")
    ap.add_argument("--subset", default=None, help="named sequence subset from settings.json (sweep)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--clips", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.phase == "timing":
        return timing_child(args)
    if args.phase == "export":
        return export_child(args)

    mode = "smoke" if args.smoke else "quick" if args.quick else "probe" if args.probe else "full"
    t_start = time.time()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_path, cfg = resolve_config(args.config)
    args.weights_resolved = resolve_weights(args.extra_weights)
    log(f"[eval] mode={mode} config={cfg_path} device={device}")
    build_pipeline = import_api()

    # --- size gate (before any frame is processed)
    import gates
    pipe0 = build_pipeline(copy.deepcopy(cfg), args.weights_resolved, "cpu")
    size = gates.weight_accounting(pipe0)
    try:
        inventory = [{k: v for k, v in e.items() if k != "module"} for e in pipe0.model_inventory()]
    except Exception as e:  # noqa: BLE001
        inventory = [{"error": str(e)}]
    del pipe0
    log(f"[size] fp16 weights {size['fp16_weight_bytes'] / 1e6:.1f} MB (budget {size['budget_bytes'] / 1e6:.0f} MB)")
    strict = not args.report_only and mode in ("full", "quick")
    if strict and not size["ok"]:
        fail("fp16 weight budget exceeded", {"size": size, "model_inventory": inventory})

    # --- export gate (CPU subprocess, before timing)
    export = None
    if not args.no_export and mode != "probe":
        try:
            export = run_child("export", args, [], SETTINGS["export"]["timeout_s"])
        except Exception as e:  # noqa: BLE001
            export = {"error": str(e), "networks": []}
        bad = [n for n in export.get("networks", []) if not n["ok"]]
        if strict and (export.get("error") or bad or not export.get("networks")):
            fail("Core ML export failed", export)

    # --- quality (GPU)
    seqs = select_subset(args.subset) if args.subset else select_sequences(mode, args.probe)
    if args.splits:
        keep = set(args.splits.split(","))
        seqs = [s for s in seqs if s.split in keep]
    clips = [] if (args.no_timing or mode == "probe") else timing_clips(mode)
    if args.subset and not args.no_timing and SETTINGS["subsets"][args.subset].get("timing_clips"):
        t = SETTINGS["timing"]
        clips = [dict(c, frames=c.get("frames", t["clip_frames"])) for c in SETTINGS["subsets"][args.subset]["timing_clips"]]
    clip_keys = {f"{c['split']}/{c['dataset']}/{c['seq']}" for c in clips}
    records = run_quality(build_pipeline, cfg, args.weights_resolved, seqs, device, args.workers,
                          per_frame_keys=clip_keys, probe=(mode == "probe"))
    quality = aggregate(records)

    # --- timing (CPU subprocess, GPU hidden)
    timing = None
    if clips:
        timing = run_child("timing", args, ["--clips", json.dumps(clips)], 6 * 3600)

    # --- gates
    gates_out = {"size": size}
    if export is not None:
        nets = export.get("networks", [])
        unc = export.get("weight_bytes_uncovered", 0) / max(1, export.get("weight_bytes_total", 1))
        gates_out["coreml_export"] = {
            "ok": bool(nets) and all(n["ok"] for n in nets) and unc <= SETTINGS["export"]["max_uncovered_fraction"],
            "networks": [{k: v for k, v in n.items() if k != "op_counts"} for n in nets],
            "uncovered_weight_fraction": unc,
            "error": export.get("error"),
        }
    floor = SETTINGS["quality_floor"]
    if floor.get("enabled"):
        viol = []
        for split, dsm in floor["reference"].items():
            for ds, ref in dsm.items():
                metric = SETTINGS["primary_metric"][ds]
                got = quality.get(split, {}).get(ds, {}).get(metric)
                need = ref - floor["tolerance"][ds]
                if got is None or got < need:
                    viol.append({"split": split, "dataset": ds, "metric": metric, "value": got, "floor": need})
        gates_out["quality_floor"] = {"ok": not viol, "violations": viol}
    if timing:
        diffs = []
        rec_by_key = {r["id"]: r for r in records}
        for c in timing["clips"]:
            r = rec_by_key.get(c["clip"])
            if not r or "per_frame" not in r:
                continue
            gpu = [np.mean(list(row["JF"].values())) for row in r["per_frame"] if row["index"] < c["frames"]]
            cpu = [np.mean(list(v.values())) for v in c["cpu_jf_per_frame"].values()]
            if gpu and cpu:
                diffs.append({"clip": c["clip"], "gpu_jf": 100 * np.mean(gpu), "cpu_jf": 100 * np.mean(cpu),
                              "abs_diff": abs(100 * np.mean(gpu) - 100 * np.mean(cpu))})
        lim = SETTINGS["cpu_gpu_consistency"]["max_abs_jf_diff"]
        gates_out["cpu_gpu_consistency"] = {"ok": all(d["abs_diff"] <= lim for d in diffs), "clips": diffs,
                                            "max_abs_jf_diff": lim}

    if timing:
        all_ms = [m for c in timing["clips"] for m in c["per_frame_ms"]]
        score = float(np.mean(all_ms))
        score_kind = "cpu_ms_per_frame"
    else:
        gms = [r["gpu_ms_per_frame"] for r in records if r["gpu_ms_per_frame"]]
        score = float(np.mean(gms)) if gms else 0.0
        score_kind = "gpu_ms_per_frame (timing skipped; informational only)"

    timing_summary = None
    if timing:
        timing_summary = {k: v for k, v in timing.items() if k != "clips"}
        timing_summary["clips"] = [{k: v for k, v in c.items() if k not in ("per_frame_ms", "cpu_jf_per_frame")}
                                   for c in timing["clips"]]
        for c, full in zip(timing_summary["clips"], timing["clips"]):
            c["per_frame_ms_rounded"] = [round(x, 2) for x in full["per_frame_ms"]]

    result = {
        "score": score,
        "evaluation_details": {
            "score_kind": score_kind,
            "mode": mode,
            "subset": args.subset,
            "config": cfg,
            "quality": quality,
            "timing": timing_summary,
            "model_inventory": inventory,
            "records": records,
            "wall_seconds": time.time() - t_start,
        },
        "validation_details": gates_out,
    }
    ok = all(g.get("ok", True) for g in gates_out.values())
    if not ok and not args.report_only and mode in ("full", "quick"):
        summary = {"score": score, "quality": quality, "validation_details": gates_out}
        fail("one or more gates failed: " + ", ".join(k for k, g in gates_out.items() if not g.get("ok", True)),
             summary)
    print(json.dumps(result, default=float))


if __name__ == "__main__":
    main()
