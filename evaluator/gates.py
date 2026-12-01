"""Deployability gates computed by the evaluator itself (not self-reported by the artifact)."""

import numpy as np
import torch
import torch.nn as nn

WEIGHT_BUDGET_BYTES = 200 * 10**6  # 200 MB of fp16 weights, all networks combined


def _iter_objects(root, max_depth=100000):
    """Yield every object reachable from `root` through attributes, containers and modules."""
    seen = set()
    stack = [(root, 0)]
    while stack:
        obj, depth = stack.pop()
        if id(obj) in seen or depth > max_depth:
            continue
        seen.add(id(obj))
        yield obj
        if isinstance(obj, (torch.Tensor, np.ndarray, str, bytes, int, float, bool, type(None))):
            continue
        if isinstance(obj, nn.Module):
            for m in obj.children():
                stack.append((m, depth + 1))
            for t in list(obj.parameters(recurse=False)) + list(obj.buffers(recurse=False)):
                stack.append((t, depth + 1))
        if isinstance(obj, dict):
            children = list(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            children = list(obj)
        else:
            d = getattr(obj, "__dict__", None)
            children = list(d.values()) if isinstance(d, dict) else []
            slots = getattr(type(obj), "__slots__", ())
            for s in slots if isinstance(slots, (list, tuple)) else ():
                if hasattr(obj, s):
                    children.append(getattr(obj, s))
        for c in children:
            if callable(c) and not isinstance(c, nn.Module) and not hasattr(c, "__dict__"):
                continue
            stack.append((c, depth + 1))


def _tensor_fp16_bytes(t):
    if t.is_floating_point():
        return t.numel() * 2
    return t.numel() * t.element_size()


def weight_accounting(pipeline, min_array_bytes=1 << 20):
    """Sum unique tensor storages reachable from the pipeline, counted at fp16 for floats.

    Call this right after build_pipeline() and before start(), so the tracker's memory bank
    (activations) is empty. Counts nn.Module parameters/buffers and any other tensor or
    numpy array >= 1 MiB (weights kept outside modules still count).
    """
    seen_storage = set()
    total = 0
    module_bytes = 0
    loose_bytes = 0
    n_tensors = 0
    for obj in _iter_objects(pipeline):
        if isinstance(obj, torch.Tensor):
            try:
                key = (obj.device.type, obj.untyped_storage().data_ptr())
            except Exception:
                key = ("id", id(obj))
            if key in seen_storage:
                continue
            seen_storage.add(key)
            b = _tensor_fp16_bytes(obj)
            total += b
            n_tensors += 1
            if isinstance(obj, nn.Parameter):
                module_bytes += b
            else:
                loose_bytes += b
        elif isinstance(obj, np.ndarray) and obj.nbytes >= min_array_bytes:
            key = ("np", obj.__array_interface__["data"][0])
            if key in seen_storage:
                continue
            seen_storage.add(key)
            b = obj.size * 2 if np.issubdtype(obj.dtype, np.floating) else obj.nbytes
            total += b
            loose_bytes += b
    return {
        "fp16_weight_bytes": int(total),
        "parameter_fp16_bytes": int(module_bytes),
        "other_tensor_bytes": int(loose_bytes),
        "tensors": n_tensors,
        "budget_bytes": WEIGHT_BUDGET_BYTES,
        "ok": total <= WEIGHT_BUDGET_BYTES,
    }
