#!/usr/bin/env python3
"""Quality-only parameter grid (used for the 1-vs-3 proposal x DINO-threshold study).

Runs the pipeline on GPU over the chosen split/datasets for every combination of dotted-key
overrides applied to a base config, and prints one JSON object with per-combination quality.
Quality only: no timing, no export. Intended for the public split (tuning never touches held-out).

  python grid.py --base configs/deaott__light_hq_sam.json \
      --grid refiner.num_proposals=1,3 --grid dino.mask_similarity_threshold=0.6,0.7,0.8,0.9 \
      --datasets davis,votst --split public
"""

import argparse
import copy
import itertools
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import evaluate as E  # noqa: E402
import datasets as D  # noqa: E402


def set_dotted(cfg, key, value):
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def parse_value(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="append", required=True)
    ap.add_argument("--grid", action="append", default=[])
    ap.add_argument("--datasets", default="davis,votst")
    ap.add_argument("--split", default="public")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--extra-weights", default=None)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.split != "public":
        sys.exit("grid.py tunes on the public split only")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = E.resolve_weights(args.extra_weights)
    build_pipeline = E.import_api()
    axes = []
    for g in args.grid:
        k, vs = g.split("=", 1)
        axes.append([(k, parse_value(v)) for v in vs.split(",")])
    seqs = [s.truncated(args.max_frames or E.SETTINGS["max_frames"].get(s.dataset) or 0)
            for s in D.load_split(args.split, args.datasets.split(","))]
    results = []
    t0 = time.time()
    for base in args.base:
        base_path, base_cfg = E.resolve_config(base)
        for combo in itertools.product(*axes) if axes else [()]:
            cfg = copy.deepcopy(base_cfg)
            for k, v in combo:
                set_dotted(cfg, k, v)
            label = os.path.basename(base_path) + " " + " ".join(f"{k}={v}" for k, v in combo)
            E.log(f"[grid] {label}")
            recs = E.run_quality(build_pipeline, cfg, weights, seqs, device, args.workers)
            q = E.aggregate(recs)
            diag = [r["diagnostics"] for r in recs]
            results.append({"base": base, "overrides": dict(combo), "quality": q,
                            "gpu_ms_per_frame": sum(r["gpu_ms_per_frame"] or 0 for r in recs) / max(1, len(recs)),
                            "diagnostics": diag, "records": recs})
    summary = [{"base": r["base"], "overrides": r["overrides"],
                **{f"{ds}_{k}": v.get(k) for ds, v in r["quality"].get(args.split, {}).items()
                   for k in ("JF", "Q")}} for r in results]
    print(json.dumps({"score": float(len(results)), "evaluation_details": {
        "summary": summary, "results": results, "wall_seconds": time.time() - t0}}, default=float))


if __name__ == "__main__":
    main()
