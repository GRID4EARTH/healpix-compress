"""Compare complete multilevel storage on supplied pre-codec nested chunks."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from hcc.evaluation import recursive
from hcc.evaluation.quantization import errors, measure


def evaluate(cells, *, coarse_depth, q, offset, relative_step=0.57, min_step=1.0, effort=7):
    """One experimental stream versus two complete production alternatives.

    Reports actual per-level errors. A size win alone is not an adoption rule:
    comparison at an externally approved per-level error remains mandatory.
    """
    references = recursive.levels(cells, coarse_depth)
    finest = max(references)
    start = time.perf_counter()
    stream = recursive.encode(
        cells,
        coarse_depth=coarse_depth,
        q=q,
        offset=offset,
        relative_step=relative_step,
        min_step=min_step,
        effort=effort,
    )
    encode_seconds = time.perf_counter() - start
    scores, singles, pyramid_finest = [], [], None
    for depth in sorted(references):
        start = time.perf_counter()
        restored, read = recursive.decode(stream, target_depth=depth)
        elapsed = time.perf_counter() - start
        scores.append(
            {
                "depth": depth,
                "bytes_read": read,
                "decode_seconds": elapsed,
                **errors(references[depth], restored),
            }
        )
        singles.append(
            {
                "depth": depth,
                **measure(
                    references[depth],
                    q=q,
                    offset=offset,
                    step=1,
                    codec="hcc-uint16-jxl",
                    effort=effort,
                    repeats=1,
                ),
            }
        )
        if depth == finest and finest >= 1:
            # The existing two-layer default at the finest level, combined
            # with separately stored coarse levels. Actual errors are reported.
            from hcc.compression import uint16_jxl_pyramid as production

            start = time.perf_counter()
            baseline = production.encode(
                references[depth],
                quantification_value=q,
                add_offset=offset,
                relative_step=relative_step,
                min_step=min_step,
                out_of_range="raise",
                effort=effort,
            )
            encoded = time.perf_counter()
            decoded = production.decode(
                baseline, quantification_value=q, add_offset=offset, dtype="float64"
            )
            pyramid_finest = {
                "bytes": len(baseline),
                "encode_seconds": encoded - start,
                "decode_seconds": time.perf_counter() - encoded,
                **errors(references[depth], decoded),
            }
    return {
        "experimental_bytes_all_levels": len(stream),
        "experimental_encode_seconds": encode_seconds,
        "experimental_levels": scores,
        "independent_single_layers": singles,
        "independent_single_bytes_all_levels": sum(row["bytes"] for row in singles),
        "production_finest_pyramid": pyramid_finest,
        "production_pyramid_plus_coarse_single_bytes": (
            None
            if pyramid_finest is None
            else pyramid_finest["bytes"]
            + sum(row["bytes"] for row in singles if row["depth"] < finest)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Physical values: (*rows, 4**depth)")
    parser.add_argument("--coarse-depth", type=int, required=True)
    parser.add_argument("--quantification-value", type=float, required=True)
    parser.add_argument("--add-offset", type=float, required=True)
    parser.add_argument("--relative-step", type=float, default=0.57)
    parser.add_argument("--min-step", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from hcc.compression import _native
    from hcc.compression.uint16_jxl import check_rows_shape

    data = np.load(args.input, allow_pickle=False)
    check_rows_shape(data.shape)
    if not np.issubdtype(data.dtype, np.floating):
        parser.error("Input must contain physical floating values")
    results = [
        evaluate(
            row,
            coarse_depth=args.coarse_depth,
            q=args.quantification_value,
            offset=args.add_offset,
            relative_step=args.relative_step,
            min_step=args.min_step,
        )
        for row in data.reshape(-1, data.shape[-1])
    ]
    import importlib.metadata

    report = {
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "configuration": {
            "coarse_depth": args.coarse_depth,
            "q": args.quantification_value,
            "offset": args.add_offset,
            "relative_step": args.relative_step,
            "min_step": args.min_step,
            "effort": 7,
            "predictor_size": 5,
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "imagecodecs", "healpix-compress")
        },
        "production_native_enabled": _native.module is not None,
        "prototype_native_enabled": False,
        "limitations": [
            "Experimental Python format; not a production codec or downstream reader implementation",
            "No externally approved error budgets are inferred; compare measured per-level errors before adoption",
            "bytes_read counts stream-prefix reads; decode_seconds is an in-memory measurement, not remote I/O latency",
            "Baseline sizes count codec streams; external Zarr metadata/object-store overhead is excluded for every candidate",
            "Single-layer memory measurements cover Python-traced allocations only; no process RSS claim",
        ],
        "chunks": results,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
