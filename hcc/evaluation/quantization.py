"""Measure candidate grids on pre-codec nested chunks supplied as a .npy file.

Run ``python -m hcc.evaluation.quantization --help``. Measurements do not
establish a scientific error budget or imply lossless float32 compression.
"""

import argparse
import hashlib
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from hcc.compression import uint16_jxl as single
from hcc.compression import uint16_jxl_pyramid as pyramid


def errors(original, restored):
    """Score only finite inputs and require exact missing-data preservation."""
    valid = np.isfinite(original)
    if original.shape != restored.shape or not np.array_equal(valid, np.isfinite(restored)):
        raise ValueError("Reconstruction shape or finite mask differs")
    difference = restored[valid].astype(np.float64) - original[valid].astype(np.float64)
    return {
        "finite_count": int(valid.sum()),
        "max_error": float(np.abs(difference).max()) if difference.size else None,
        "rms_error": float(np.sqrt(np.mean(difference**2))) if difference.size else None,
        "bias": float(difference.mean()) if difference.size else None,
    }


def measure(cells, *, q, offset, step, codec, effort=7, repeats=3):
    """Measure one candidate, rejecting overflow instead of hiding clipping.

    ``step`` is in source DN. Single-layer grids coarsen Q and O together;
    pyramid detail steps retain the original parent grid. Errors, rather
    than equal nominal step settings, determine whether a comparison is fair.
    """
    cells = np.asarray(cells)
    single.check_rows_shape(cells.shape)
    if not np.issubdtype(cells.dtype, np.floating):
        raise TypeError("Expected floating input in physical units")
    if (
        not np.isfinite([q, offset, step]).all()
        or q <= 0
        or step <= 0
        or not isinstance(repeats, int)
        or repeats < 1
    ):
        raise ValueError("Need finite positive Q/step, finite offset and positive repeats")
    if codec == "hcc-uint16-jxl":
        params = dict(quantification_value=q / step, add_offset=offset / step)
        encode = lambda row: single.encode(row, **params, out_of_range="raise", effort=effort)
        decode = lambda data: single.decode(data, **params, dtype="float64")
    elif codec == "hcc-uint16-jxl-pyramid":
        params = dict(quantification_value=q, add_offset=offset)
        encode = lambda row: pyramid.encode(
            row, **params, relative_step=0, min_step=step, out_of_range="raise", effort=effort
        )
        decode = lambda data: pyramid.decode(data, **params, dtype="float64")
    else:
        raise ValueError(f"Unknown codec: {codec}")
    timings = []
    # Run outside tracemalloc so instrumentation does not distort timings.
    for _ in range(repeats):
        start = time.perf_counter()
        stream = single.encode_rows(cells, encode)
        encoded = time.perf_counter()
        restored = single.decode_rows(stream, cells.shape, decode)
        timings.append((encoded - start, time.perf_counter() - encoded))
    tracemalloc.start()
    try:
        memory_stream = single.encode_rows(cells, encode)
        single.decode_rows(memory_stream, cells.shape, decode)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "codec": codec,
        "step_dn": step,
        "bytes": len(stream),
        "bytes_per_cell": len(stream) / cells.size,
        "encode_seconds_median": float(np.median(timings, axis=0)[0]),
        "decode_seconds_median": float(np.median(timings, axis=0)[1]),
        "python_traced_peak_bytes": peak,
        **errors(cells, restored),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Pre-codec physical values, (*rows, 4**depth)")
    parser.add_argument("--quantification-value", type=float, required=True)
    parser.add_argument("--add-offset", type=float, required=True)
    parser.add_argument("--steps", type=float, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument(
        "--max-error", type=float, help="Optional externally chosen physical-unit budget"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_error is not None and (not np.isfinite(args.max_error) or args.max_error < 0):
        parser.error("max-error must be finite and nonnegative")
    cells = np.load(args.input, allow_pickle=False)
    results = []
    for codec in ("hcc-uint16-jxl", "hcc-uint16-jxl-pyramid"):
        for step in args.steps:
            result = measure(
                cells,
                q=args.quantification_value,
                offset=args.add_offset,
                step=step,
                codec=codec,
                repeats=args.repeats,
            )
            result["within_max_error_budget"] = (
                None
                if args.max_error is None or result["max_error"] is None
                else result["max_error"] <= args.max_error
            )
            results.append(result)
    import importlib.metadata

    from hcc.compression import _native

    report = {
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "shape": list(cells.shape),
        "dtype": str(cells.dtype),
        "quantification_value": args.quantification_value,
        "add_offset": args.add_offset,
        "max_error_budget": args.max_error,
        "repeats": args.repeats,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "imagecodecs", "healpix-compress")
        },
        "native_enabled": _native.module is not None,
        "memory_note": "Python-traced allocations only; excludes native codec workspace and process RSS",
        "comparison_note": "Compare measured errors at the same approved budget; equal DN steps do not imply equal errors",
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
