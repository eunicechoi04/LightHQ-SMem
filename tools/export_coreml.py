#!/usr/bin/env python3
"""Run the evaluator's Core ML export recipe on the pipeline's networks.

    python tools/export_coreml.py --config configs/deaott__light_hq_sam.json --list
    python tools/export_coreml.py --config ... --network tracker_step
    python tools/export_coreml.py --config ... --coverage

For each network from ``hqsmem.export_probe.export_networks`` (1280x720
shapes): ``torch.jit.trace(module, example, check_trace=False)`` then
``coremltools.convert(traced, inputs=[TensorType(shape=x.shape)...],
convert_to="mlprogram", compute_precision=FLOAT16,
minimum_deployment_target=iOS17)``, as in ../evaluator/evaluate.py. Run one
network per process to bound memory. ``--coverage`` traces every network
and reports the evaluator's weight-coverage and fp16 budget figures.
Prints one JSON object.
"""

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
GATES = os.path.join(os.path.dirname(REPO), "evaluator", "gates.py")


def convert(name, module, example):
    import coremltools as ct
    import torch

    result = {"name": name, "input_shapes": [list(x.shape) for x in example]}
    t0 = time.time()
    try:
        module = module.eval()
        with torch.no_grad():
            traced = torch.jit.trace(module, tuple(example), check_trace=False)
            result["trace_s"] = round(time.time() - t0, 1)
            ml = ct.convert(traced, inputs=[ct.TensorType(shape=tuple(x.shape)) for x in example],
                            convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                            minimum_deployment_target=ct.target.iOS17)
        out_dir = tempfile.mkdtemp(prefix="hqsmem-coreml-")
        try:
            path = os.path.join(out_dir, name + ".mlpackage")
            ml.save(path)
            result["mlpackage_bytes"] = sum(os.path.getsize(os.path.join(d, f))
                                            for d, _, fs in os.walk(path) for f in fs)
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
        ops = {}
        for fn in ml._mil_program.functions.values():
            for op in fn.operations:
                ops[op.op_type] = ops.get(op.op_type, 0) + 1
        result.update(ok=True, op_counts=ops)
    except Exception as exc:  # noqa: BLE001
        result.update(ok=False, error=(type(exc).__name__ + ": " + str(exc))[:4000],
                      traceback=traceback.format_exc()[-4000:])
    result["seconds"] = round(time.time() - t0, 1)
    return result


def coverage(pipeline, networks):
    import torch

    spec = importlib.util.spec_from_file_location("evaluator_gates", GATES)
    gates = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gates)
    budget = gates.weight_accounting(pipeline)
    covered = set()
    for _, module, example in networks:
        module = module.eval()
        for p in list(module.parameters()) + list(module.buffers()):
            covered.add(p.untyped_storage().data_ptr())
        with torch.no_grad():
            torch.jit.trace(module, tuple(example), check_trace=False)
    total = uncovered = 0
    seen = set()
    for obj in gates._iter_objects(pipeline):
        if isinstance(obj, torch.Tensor):
            key = obj.untyped_storage().data_ptr()
            if key in seen:
                continue
            seen.add(key)
            size = gates._tensor_fp16_bytes(obj)
            total += size
            uncovered += 0 if key in covered else size
    from tests.test_export import reachable_tensors

    full_total = full_uncovered = 0
    seen = set()
    for tensor in reachable_tensors(pipeline):
        key = tensor.untyped_storage().data_ptr()
        if key in seen:
            continue
        seen.add(key)
        size = gates._tensor_fp16_bytes(tensor)
        full_total += size
        full_uncovered += 0 if key in covered else size
    return {"weight_accounting": budget, "weight_bytes_total": total,
            "weight_bytes_uncovered": uncovered, "uncovered_fraction": uncovered / max(1, total),
            "full_walk": {"fp16_bytes_total": full_total, "fp16_bytes_uncovered": full_uncovered,
                          "uncovered_fraction": full_uncovered / max(1, full_total)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", default=os.environ.get("HQSMEM_WEIGHTS_DIR",
                                                        "/workspace/staging/weights"))
    ap.add_argument("--network", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    from hqsmem.api import build_pipeline
    from hqsmem.export_probe import export_networks

    pipeline = build_pipeline(args.config, args.weights, "cpu")
    networks = export_networks(pipeline)
    out = {"config": os.path.basename(args.config),
           "networks": [{"name": n, "params": sum(p.numel() for p in m.parameters()),
                         "input_shapes": [list(x.shape) for x in ex]} for n, m, ex in networks]}
    if args.coverage:
        out["coverage"] = coverage(pipeline, networks)
    if args.network:
        selected = [n for n in networks if n[0] == args.network]
        if not selected:
            raise SystemExit(f"unknown network {args.network}")
        out["result"] = convert(*selected[0])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
