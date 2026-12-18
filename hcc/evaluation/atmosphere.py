"""Evaluate hcc-float-jxl against lossless compression on atmospheric fields.

Run ``python -m hcc.evaluation.atmosphere --help``. The input is a Zarr group
of float arrays laid out as ``(time, cells)`` or ``(time, level, cells)``,
nested HEALPix cells on the last axis. For each variable the error bound comes
from a JSON table (``--bounds``) or from the packing of the source GRIB
messages (``--grib``, needs ``eccodes``). Each candidate codec writes the
variable to an in-memory Zarr array; the report gives the errors against the
input, the size, the speeds, the share of rows stored exactly and, when
``healpy`` is installed, the angular power spectrum of the error.

The measurements do not choose a scientific error budget: they report what a
given bound costs and keeps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import zarr

from hcc.compression import float_jxl, uint16_jxl

#: Variables whose packing step changes by more than this factor across levels
#: get the ``profile`` kind (a 16-bit lattice over each row's span).
PROFILE_STEP_RATIO = 100.0


# --- bounds from the source packing -------------------------------------------------


def packing_step(binary_scale_factor: int, decimal_scale_factor: int) -> float:
    """The step of a GRIB simple packing, :math:`2^E \\cdot 10^{-D}`.

    Examples
    --------
    >>> packing_step(-10, 0)
    0.0009765625
    """
    return math.ldexp(1.0, int(binary_scale_factor)) * 10.0 ** (
        -int(decimal_scale_factor)
    )


def round_down_125(value: float) -> float:
    """The largest number of the form 1, 2 or 5 times a power of ten not above *value*.

    Examples
    --------
    >>> round_down_125(0.0037)
    0.002
    >>> round_down_125(7.0)
    5.0
    """
    if not (value > 0 and math.isfinite(value)):
        raise ValueError(f"expected a positive finite value, got {value!r}")
    exponent = math.floor(math.log10(value))
    for mantissa in (5.0, 2.0, 1.0):
        candidate = mantissa * 10.0**exponent
        if candidate <= value * (1 + 1e-12):
            return float(f"{candidate:.12g}")
    return float(f"{10.0 ** (exponent - 1) * 5:.12g}")  # pragma: no cover


def bound_table(steps: dict[str, dict[float | None, list[float]]]) -> dict[str, dict]:
    """Propose a bound for each variable from the packing steps of its messages.

    Parameters
    ----------
    steps : dict
        ``{variable: {level: [packing steps]}}``; ``level`` is ``None`` for a
        2-D variable.

    Returns
    -------
    dict
        ``{variable: entry}``, ``entry`` holding ``kind``, the preset
        arguments (``abs_error`` and, for ``profile``, ``range_error``) and
        ``packing_step_min`` and ``packing_step_max``. ``abs_error`` is half
        the smallest step, rounded down to 1, 2 or 5 times a power of ten;
        a variable whose step changes by more than :data:`PROFILE_STEP_RATIO`
        across levels gets the ``profile`` kind, with that ``abs_error`` as
        its floor.
    """
    table = {}
    for variable, by_level in steps.items():
        all_steps = [s for level_steps in by_level.values() for s in level_steps]
        smallest, largest = min(all_steps), max(all_steps)
        per_level_min = [min(v) for v in by_level.values()]
        profile = len(by_level) > 1 and max(per_level_min) > PROFILE_STEP_RATIO * min(
            per_level_min
        )
        entry = {
            "kind": "profile" if profile else "scalar",
            "abs_error": round_down_125(smallest / 2),
            "packing_step_min": smallest,
            "packing_step_max": largest,
        }
        if profile:
            entry["range_error"] = float_jxl.RANGE_ERROR_16BIT
        table[variable] = entry
    return table


def read_grib_steps(
    paths,
) -> dict[str, dict[float | None, list[float]]]:  # pragma: no cover
    """Read the packing step of every message of GRIB files (needs ``eccodes``).

    Returns ``{shortName: {level or None: [steps]}}``; messages that are not
    simple-packed are skipped.
    """
    import eccodes

    steps: dict[str, dict[float | None, list[float]]] = {}
    for path in paths:
        with open(path, "rb") as f:
            while (message := eccodes.codes_grib_new_from_file(f)) is not None:
                try:
                    if eccodes.codes_get(message, "packingType") != "grid_simple":
                        continue
                    name = eccodes.codes_get(message, "shortName")
                    level_type = eccodes.codes_get(message, "typeOfLevel")
                    level = (
                        float(eccodes.codes_get(message, "level"))
                        if level_type == "isobaricInhPa"
                        else None
                    )
                    step = packing_step(
                        eccodes.codes_get(message, "binaryScaleFactor"),
                        eccodes.codes_get(message, "decimalScaleFactor"),
                    )
                    steps.setdefault(name, {}).setdefault(level, []).append(step)
                finally:
                    eccodes.codes_release(message)
    return steps


# --- measuring a candidate ------------------------------------------------------------


def candidates(entry: dict) -> list[tuple[str, dict]]:
    """The codec candidates for a variable whose bound entry is *entry*.

    Returns ``(label, settings)`` pairs; ``settings`` are passed to
    :func:`zarr.create_array` (``serializer``, ``compressors``). The 16-bit
    packing baseline (``hcc-uint16-jxl`` over the variable's range) is added
    by :func:`evaluate_variable`, which knows that range.
    """
    from zarr.codecs import BloscCodec

    from hcc.codecs.float_jxl import lookup_preset

    bound = {
        k: entry[k] for k in ("abs_error", "rel_error", "range_error") if k in entry
    }
    [fine] = lookup_preset(entry["kind"], **bound)
    coarse = coarser(fine)
    return [
        ("zarr default (zstd)", {}),
        (
            "blosc zstd-5 shuffle",
            {"compressors": [BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")]},
        ),
        (
            "blosc zstd-5 bitshuffle",
            {"compressors": [BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle")]},
        ),
        (
            "hcc-float-jxl",
            {
                "serializer": fine,
                "compressors": None,
            },
        ),
        (
            "hcc-float-jxl, bound x4",
            {
                "serializer": coarse,
                "compressors": None,
            },
        ),
    ]


def coarser(codec, factor: float = 4.0):
    """*codec* with every non-zero component of its bound times *factor*.

    The components are kept within the limits the codec accepts.
    """
    from hcc.codecs.float_jxl import HccFloatJxlCodec

    return HccFloatJxlCodec(
        abs_error=factor * codec.abs_error,
        rel_error=min(factor * codec.rel_error, 1.0),
        range_error=min(factor * codec.range_error, 0.5),
        effort=codec.effort,
    )


def allowed_error(
    values: np.ndarray, codec, row_cells: int | None = None
) -> np.ndarray | None:
    """The bound of ``hcc-float-jxl`` for every value; ``None`` otherwise.

    The codec codes each chunk's last axis as one row, so the range-based part
    of the bound is computed over the same rows: *row_cells* is the chunk size
    along the last axis (the whole axis by default). A partial last chunk is
    padded with NaN, which the bound ignores.
    """
    if getattr(codec, "name", None) != "hcc-float-jxl":
        return None
    n = values.shape[-1]
    row_cells = row_cells or n
    rows = values.reshape(-1, n)
    out = np.empty(rows.shape, dtype=np.float64)
    for i, row in enumerate(rows):
        for start in range(0, n, row_cells):
            part = row[start : start + row_cells]
            out[i, start : start + row_cells] = float_jxl.error_bound(
                np.where(np.isfinite(part), part, np.nan),
                abs_error=codec.abs_error,
                rel_error=codec.rel_error,
                range_error=codec.range_error,
                dtype=values.dtype,
            )
    return out.reshape(values.shape)


def _exact_rows(store: dict, shape: tuple[int, ...]) -> tuple[int, int]:
    """Rows stored exactly and rows in all, from the chunk objects of an hcc-float-jxl array."""
    exact = total = 0
    n_rows = math.prod(shape[:-1])
    for key, buffer in store.items():
        if key.endswith("zarr.json"):
            continue
        data = buffer.to_bytes()
        if n_rows == 1 and data[:4] == b"HFJX":
            streams = [data]
        else:
            lengths = np.frombuffer(data[: 8 * n_rows], dtype="<u8").astype(np.int64)
            ends = 8 * n_rows + np.cumsum(lengths)
            streams = [data[end - size : end] for end, size in zip(ends, lengths)]
        for stream in streams:
            total += 1
            exact += float_jxl.stream_info(stream)["mode"] == float_jxl.MODE_EXACT
    return exact, total


def measure(values: np.ndarray, label: str, settings: dict, *, chunks) -> dict:
    """Write *values* with one candidate, read them back and score the result."""
    store = zarr.storage.MemoryStore()
    array = zarr.create_array(
        store,
        shape=values.shape,
        chunks=chunks,
        dtype=values.dtype,
        fill_value=float("nan"),
        config={"write_empty_chunks": True},
        **settings,
    )
    start = time.perf_counter()
    array[...] = values
    written = time.perf_counter()
    restored = array[...]
    read = time.perf_counter()

    stored = sum(
        len(buffer.to_bytes())
        for key, buffer in store._store_dict.items()
        if not key.endswith("zarr.json")
    )
    mib = values.nbytes / 2**20
    result = {
        "candidate": label,
        "codecs": [c.to_dict() for c in array.metadata.codecs],
        "stored_bytes": stored,
        "ratio": values.nbytes / stored,
        "bits_per_value": 8 * stored / values.size,
        "encode_mib_per_s": mib / (written - start),
        "decode_mib_per_s": mib / (read - written),
    }

    nan_in = np.isnan(values)
    result["nan_mask_identical"] = bool(np.array_equal(nan_in, np.isnan(restored)))
    finite = np.isfinite(values) & np.isfinite(restored)
    diff = restored[finite].astype(np.float64) - values[finite].astype(np.float64)
    result["max_error"] = float(np.abs(diff).max()) if diff.size else 0.0
    result["rms_error"] = float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0
    result["bias"] = float(diff.mean()) if diff.size else 0.0
    zeros = values == 0
    result["zeros_kept"] = bool(np.all(restored[zeros] == 0))

    serializer = settings.get("serializer")
    bound = allowed_error(values, serializer, row_cells=chunks[-1])
    if bound is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.abs(restored.astype(np.float64) - values) / bound
        # None (JSON null) when no value is finite, like the other metrics
        result["max_error_over_bound"] = (
            float(np.max(ratio[finite])) if finite.any() else None
        )
        exact, total = _exact_rows(store._store_dict, chunks)
        result["rows_stored_exactly"] = exact
        result["rows"] = total
    result["_restored"] = restored
    return result


# --- spectrum -------------------------------------------------------------------------


def spectrum_summary(
    original: np.ndarray, restored: np.ndarray, threshold: float = 0.01
):
    """Compare the angular power spectra of a nested full-sky field and its decoding.

    Needs ``healpy``; returns ``None`` without it, or when the field holds NaN.
    Returns the largest deviation of the decoded spectrum from the original
    (relative), and the smallest multipole where the error spectrum exceeds
    *threshold* times the original (``None`` if nowhere).
    """
    try:
        import healpy
    except ImportError:
        return None
    original = np.asarray(original, dtype=np.float64)
    restored = np.asarray(restored, dtype=np.float64)
    if not (np.isfinite(original).all() and np.isfinite(restored).all()):
        return None
    to_ring = lambda m: healpy.reorder(m, n2r=True)  # noqa: E731
    c_original = healpy.anafast(to_ring(original))
    c_restored = healpy.anafast(to_ring(restored))
    c_error = healpy.anafast(to_ring(restored - original))
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = np.abs(c_restored / c_original - 1)[1:]
        error_share = (c_error / c_original)[1:]
    above = np.nonzero(error_share > threshold)[0]
    return {
        "lmax": int(c_original.size - 1),
        "max_relative_spectrum_change": float(np.nanmax(relative)),
        "first_ell_error_above_threshold": int(above[0] + 1) if above.size else None,
        "threshold": threshold,
    }


# --- one variable ---------------------------------------------------------------------


def evaluate_variable(values: np.ndarray, entry: dict, *, row_cells: int) -> list[dict]:
    """Every candidate on one variable, with *row_cells* cells per row."""
    values = np.asarray(values)
    uint16_jxl.check_chunk_shape((row_cells,))
    chunks = (*values.shape[:-1], row_cells)
    settings = candidates(entry)

    finite = values[np.isfinite(values)]
    if finite.size:
        lo, hi = float(finite.min()), float(finite.max())
        q = 65533.0 / (hi - lo) if hi > lo else 1.0
        from hcc.codecs.uint16_jxl import HccUint16JxlCodec

        settings.append(
            (
                "16-bit packing over the variable's range (hcc-uint16-jxl)",
                {
                    "serializer": HccUint16JxlCodec(
                        quantification_value=q,
                        add_offset=lo * q - 1,
                        effort=3,
                        out_of_range="clip",
                    ),
                    "compressors": None,
                },
            )
        )

    results = []
    for label, setting in settings:
        result = measure(values, label, setting, chunks=chunks)
        restored = result.pop("_restored")
        # spectrum of the first time (and level): one global field
        first = (0,) * (values.ndim - 1)
        result["spectrum"] = spectrum_summary(values[first], restored[first])
        results.append(result)
    return results


# --- command line ---------------------------------------------------------------------


def _hash_group(group) -> str:
    digest = hashlib.sha256()
    for name in sorted(group.array_keys()):
        digest.update(name.encode())
        digest.update(
            json.dumps(
                group[name].metadata.to_dict(), sort_keys=True, default=str
            ).encode()
        )
    return digest.hexdigest()


def run(
    store, bounds: dict, *, variables=None, time_slice=slice(None), row_cells=4**6
) -> dict:
    """Evaluate the variables of a Zarr group; returns the report."""
    import importlib.metadata

    group = zarr.open_group(store, mode="r")
    names = variables or sorted(n for n in group.array_keys() if n in bounds)
    report = {
        "input": str(store),
        "input_metadata_sha256": _hash_group(group),
        "row_cells": row_cells,
        "time_slice": [time_slice.start, time_slice.stop],
        "bounds": {n: bounds[n] for n in names},
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "zarr", "imagecodecs", "healpix-compress")
        },
        "variables": {},
    }
    totals: dict[str, list[int]] = {}
    for name in names:
        values = np.asarray(group[name][time_slice])
        if not np.issubdtype(values.dtype, np.floating):
            continue
        results = evaluate_variable(values, bounds[name], row_cells=row_cells)
        report["variables"][name] = results
        for r in results:
            raw, stored = totals.setdefault(r["candidate"], [0, 0])
            totals[r["candidate"]] = [raw + values.nbytes, stored + r["stored_bytes"]]
    report["totals"] = {
        label: {
            "raw_bytes": raw,
            "stored_bytes": stored,
            "ratio": raw / stored,
            "reaches_2": raw / stored >= 2,
        }
        for label, (raw, stored) in totals.items()
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "store", help="Zarr group with (time, [level,] cells) float arrays"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--bounds", type=Path, help="JSON {variable: {kind, abs_error, ...}}"
    )
    source.add_argument(
        "--grib", type=Path, nargs="+", help="source GRIB files (needs eccodes)"
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        help="variables to evaluate (default: all with a bound)",
    )
    parser.add_argument(
        "--times", default=":", help="time slice, e.g. 0:24 (default: all)"
    )
    parser.add_argument(
        "--row-cells", type=int, default=4**6, help="cells per row (power of four)"
    )
    parser.add_argument(
        "--bounds-output", type=Path, help="write the proposed bound table here"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.bounds is not None:
        bounds = json.loads(args.bounds.read_text(encoding="utf-8"))
    else:  # pragma: no cover - needs eccodes and GRIB files
        bounds = bound_table(read_grib_steps(args.grib))
    if args.bounds_output is not None:
        args.bounds_output.write_text(
            json.dumps(bounds, indent=2) + "\n", encoding="utf-8"
        )
    start, _, stop = args.times.partition(":")
    time_slice = slice(int(start) if start else None, int(stop) if stop else None)
    report = run(
        args.store,
        bounds,
        variables=args.variables,
        time_slice=time_slice,
        row_cells=args.row_cells,
    )
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
