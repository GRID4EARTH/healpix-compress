"""Error-bounded coding of floating-point HEALPix chunks with lossless JPEG XL.

Each row of a chunk (the :math:`4^\\delta` cells of one nested parent cell) is
rounded to an integer lattice whose step follows a guaranteed error bound,

.. math::

    |x' - x| \\le a + r\\,|x| + f\\,S,

with :math:`a` the ``abs_error``, :math:`r` the ``rel_error``, :math:`f` the
``range_error`` and :math:`S` the span (largest minus smallest finite value)
of the row, then
de-interleaved from Morton order into a square raster
(:func:`hcc.compression.zorder.expand_tile`) and stored as 16-bit integers with
lossless JPEG XL. Unlike :mod:`hcc.compression.uint16_jxl`, there is no scale
or offset to choose: the offset is set per row from the row's own values, so
one bound serves fields whose mean changes from row to row (geopotential across
pressure levels, temperature across the globe).

Two lattices:

* ``rel_error = 0``: the values themselves, with a step just under
  :math:`2(a + fS)`. Zero is on the lattice. With ``range_error = 0`` the step
  is the same in every row; with ``range_error > 0`` it follows each row's own
  span, the way 16-bit packing (GRIB simple packing, CF ``scale_factor``) sets
  a step per field from its range: :data:`RANGE_ERROR_16BIT` puts every row on
  a 16-bit lattice over its span, so a row never gets a coarser step than a
  16-bit packing of a field that contains it. This serves fields whose range
  changes by orders of magnitude from row to row (specific humidity or cloud
  water across pressure levels) with one configuration per array. Such a
  step can come close to the spacing of float32 values when a row's span is
  small next to its values, so with ``range_error > 0`` the guarantee also
  allows the rounding to the array dtype: the error is at most
  :math:`a + fS + \\epsilon M`, :math:`\\epsilon` being the machine epsilon of
  the dtype and :math:`M` the row's largest magnitude (at least one spacing
  there, and finite up to the dtype maximum), as for 16-bit packed values
  decoded to float32.
* ``rel_error > 0``: :math:`y = \\operatorname{sign}(x)\\log(1 + |x| / c)` with
  :math:`c = a / r`, with a step just under :math:`2\\log(1 + r)`. The error is
  then at most :math:`a + r|x|`: about :math:`a` near zero and about
  :math:`r|x|` far from it, which suits non-negative intermittent fields
  (precipitation, cloud water) and fields spanning several decades (specific
  humidity across pressure levels). Zero stays exactly zero and signs are kept.

The bound is a guarantee, not a target: the encoder reconstructs each row the
way the decoder will, in the output dtype, and checks every cell. A row that
does not fit, because its lattice span exceeds the 65 535 numbers of the
16-bit raster, because it holds infinities, or because a cell would exceed the
bound, is stored exactly instead (its bytes, shuffled and compressed with
zlib). Nothing is clipped. ``NaN`` cells round-trip as ``NaN`` (the
number ``0``); a row without any finite value is stored as its header alone.

Row stream (little-endian)::

    header  "HFJX", version, mode, transform, dtype code,
            abs_error (f8), rel_error (f8), step (f8), base (i8)   40 bytes
    payload mode 0: none (every cell NaN)
            mode 1: lossless JPEG XL codestream of the uint16 raster
            mode 2: zlib of the byte-shuffled values (exact)

A cell of number :math:`n > 0` is :math:`t = (n + \\mathrm{base})\\,\\mathrm{step}`
on the lattice, and :math:`x = t` (``transform 0``) or
:math:`x = \\operatorname{sign}(t)\\,c\\,(e^{|t|} - 1)` (``transform 1``).
Every number needed to decode is in the header, so decoding does not depend on
the codec configuration.
"""

from __future__ import annotations

import math
import struct
import zlib

import numpy as np
import numpy.typing as npt

from hcc.compression.uint16_jxl import MAX_DN, NODATA_DN, _jpegxl, check_chunk_shape
from hcc.compression.zorder import expand_tile, flatten_tile

_MAGIC = b"HFJX"
_VERSION = 1
_HEADER = struct.Struct("<4sBBBBdddq")

#: Row stored as its header alone: every cell is NaN.
MODE_EMPTY = 0
#: Row stored on the error-bounded lattice with lossless JPEG XL.
MODE_JXL = 1
#: Row stored exactly: byte-shuffled values compressed with zlib.
MODE_EXACT = 2

#: The values themselves are rounded to the lattice.
TRANSFORM_LINEAR = 0
#: :math:`\\operatorname{sign}(x)\\log(1 + |x| / c)` is rounded to the lattice.
TRANSFORM_LOG = 1

_DTYPES = {1: np.dtype("<f4"), 2: np.dtype("<f8")}
_DTYPE_CODES = {dtype: code for code, dtype in _DTYPES.items()}

#: Smallest relative bound: below it, the rounding of the decoded values to
#: float32 would take most of the budget.
MIN_REL_ERROR = 1e-6

#: Smallest range bound: a row then spans at most 65 520 steps, inside the
#: 65 535 numbers of the 16-bit raster.
MIN_RANGE_ERROR = 1.0 / (2 * 65520)

#: The range bound of a 16-bit lattice over each row's span: an error of at
#: most half of :math:`S / 65520`, within 0.03 % of half the step of a 16-bit
#: packing of the same values.
RANGE_ERROR_16BIT = MIN_RANGE_ERROR

#: Default JPEG XL effort: on 1024-cell rows of smooth fields, effort 3 is
#: within about 1 % of effort 7 in size and encodes about five times faster.
DEFAULT_EFFORT = 3

# lattice indices are computed in float64: keep them well inside its integers
_MAX_INDEX = 2.0**52


def check_error_bound(
    abs_error: float, rel_error: float, range_error: float = 0.0
) -> None:
    """Reject an error bound the codec cannot guarantee.

    Parameters
    ----------
    abs_error : float
        The absolute bound :math:`a`, positive and finite.
    rel_error : float
        The relative bound :math:`r`: ``0``, or in
        :math:`[10^{-6}, 1]`.
    range_error : float, default 0.0
        The bound :math:`f` as a fraction of the row's span: ``0``, or in
        :math:`[1 / 131040, 0.5]`; only with ``rel_error = 0``.
    """
    if not (math.isfinite(abs_error) and abs_error > 0):
        raise ValueError(f"abs_error must be positive and finite, got {abs_error!r}")
    if not (rel_error == 0 or MIN_REL_ERROR <= rel_error <= 1):
        raise ValueError(
            f"rel_error must be 0 or in [{MIN_REL_ERROR:g}, 1], got {rel_error!r}"
        )
    if not (range_error == 0 or MIN_RANGE_ERROR <= range_error <= 0.5):
        raise ValueError(
            f"range_error must be 0 or in [{MIN_RANGE_ERROR:g}, 0.5], got {range_error!r}"
        )
    if range_error > 0 and rel_error > 0:
        raise ValueError("range_error and rel_error cannot both be set")


def error_bound(
    values: npt.NDArray[np.floating],
    *,
    abs_error: float,
    rel_error: float = 0.0,
    range_error: float = 0.0,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.float64]:
    """The largest error allowed on each value of one row, :math:`a + r|x| + fS`.

    With ``range_error > 0``, the machine epsilon of *dtype* times the row's
    largest magnitude (at least one spacing there) is allowed on top, for the
    rounding to the array dtype.

    Parameters
    ----------
    values : numpy.ndarray
        The original values of one row.
    abs_error, rel_error, range_error : float
        The bound.
    dtype : dtype-like, optional
        The array dtype; the dtype of *values* by default.

    Returns
    -------
    numpy.ndarray of float64
        Same shape as *values*.
    """
    values = np.asarray(values)
    dtype = np.dtype(dtype) if dtype is not None else values.dtype
    values = values.astype(np.float64)
    bound = abs_error + rel_error * np.abs(values)
    if range_error:
        finite = values[np.isfinite(values)]
        if finite.size:
            span = float(finite.max() - finite.min())
            largest = float(np.max(np.abs(finite)))
            # eps |x| is at least one spacing at |x| and, unlike np.spacing,
            # stays finite at the largest value of the dtype
            rounding = (
                max(
                    float(np.finfo(dtype).eps) * largest,
                    float(np.finfo(dtype).smallest_subnormal),
                )
                if np.issubdtype(dtype, np.floating)
                else 0.0
            )
            bound = bound + range_error * span + rounding
    return bound


def _forward(x: np.ndarray, transform: int, c: float) -> np.ndarray:
    if transform == TRANSFORM_LINEAR:
        return x
    return np.sign(x) * np.log1p(np.abs(x) / c)


def _inverse(t: np.ndarray, transform: int, c: float) -> np.ndarray:
    if transform == TRANSFORM_LINEAR:
        return t
    return np.sign(t) * (c * np.expm1(np.abs(t)))


def _step(
    finite: np.ndarray,
    dtype: np.dtype,
    abs_error: float,
    rel_error: float,
    range_error: float = 0.0,
) -> float:
    """The lattice step, kept under the bound by the rounding of the output dtype."""
    if rel_error == 0:
        # half a step of quantisation plus the rounding to dtype, at most
        # half a spacing at the largest magnitude
        if range_error:
            # the rounding to dtype is allowed on top of the bound: the step
            # keeps a row within 1 / (2 range_error) steps
            span = float(finite.max() - finite.min())
            return 2.0 * (abs_error + range_error * span)
        largest = float(np.max(np.abs(finite))) if finite.size else 0.0
        half_spacing = float(np.spacing(dtype.type(largest))) / 2 if largest else 0.0
        return 2.0 * (abs_error - 2.0 * half_spacing)
    # the rounding to dtype is relative: at most eps/2 |x|, budgeted twice
    eps = float(np.finfo(dtype).eps)
    return 2.0 * math.log1p(rel_error - 2.0 * eps)


def _header(
    mode: int, transform: int, dtype: np.dtype, abs_error, rel_error, step=0.0, base=0
) -> bytes:
    return _HEADER.pack(
        _MAGIC,
        _VERSION,
        mode,
        transform,
        _DTYPE_CODES[dtype],
        float(abs_error),
        float(rel_error),
        float(step),
        int(base),
    )


def _encode_exact(cells: np.ndarray, header: bytes) -> bytes:
    cells = np.ascontiguousarray(cells)
    shuffled = cells.view(np.uint8).reshape(-1, cells.dtype.itemsize).T
    return header + zlib.compress(np.ascontiguousarray(shuffled).tobytes(), 6)


def encode(
    cells: npt.NDArray[np.floating],
    *,
    abs_error: float,
    rel_error: float = 0.0,
    range_error: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> bytes:
    """Compress one nested chunk with a guaranteed error bound.

    Parameters
    ----------
    cells : numpy.ndarray of dtype float32 or float64
        A 1-D nested chunk of :math:`4^\\delta` cells.
    abs_error : float
        The absolute bound :math:`a`, in the units of the values.
    rel_error : float, default 0.0
        The relative bound :math:`r`; ``0`` for an absolute bound only.
    range_error : float, default 0.0
        The bound :math:`f` as a fraction of the row's span :math:`S`; ``0``,
        or at least :data:`MIN_RANGE_ERROR` (:data:`RANGE_ERROR_16BIT` for a
        16-bit lattice over the span). Only with ``rel_error = 0``.
    effort : int, default 3
        JPEG XL encoder effort in :math:`[1, 9]`.

    Returns
    -------
    bytes
        The row stream; decoding it gives values within
        :math:`a + r|x| + fS` of the finite cells (plus the dtype epsilon
        times the row's largest magnitude when ``range_error > 0``), exactly the infinities and
        ``NaN`` where the cells are ``NaN``.

    See Also
    --------
    decode : The inverse operation.
    stream_info : The mode, lattice and bound a stream was written with.

    Examples
    --------
    >>> import numpy as np
    >>> cells = np.linspace(200, 300, 4**4, dtype="float32")
    >>> restored = decode(encode(cells, abs_error=0.01))
    >>> bool(np.all(np.abs(restored.astype("float64") - cells) <= 0.01))
    True
    """
    cells = np.asarray(cells)
    check_chunk_shape(cells.shape)
    dtype = cells.dtype.newbyteorder("<")
    if dtype not in _DTYPE_CODES:
        raise TypeError(f"expected float32 or float64 cells, got {cells.dtype}")
    check_error_bound(abs_error, rel_error, range_error)
    if not 1 <= effort <= 9:
        raise ValueError(f"effort must be in [1, 9], got {effort!r}")
    cells = cells.astype(dtype, copy=False)
    transform = TRANSFORM_LOG if rel_error > 0 else TRANSFORM_LINEAR
    c = abs_error / rel_error if rel_error > 0 else 1.0

    x = cells.astype(np.float64)
    nan = np.isnan(x)
    valid = ~nan
    if not valid.any():
        return _header(MODE_EMPTY, transform, dtype, abs_error, rel_error)

    exact = _header(MODE_EXACT, transform, dtype, abs_error, rel_error)
    finite = x[valid]
    if not np.isfinite(finite).all():
        return _encode_exact(cells, exact)

    with np.errstate(over="ignore", invalid="ignore"):
        step = _step(finite, dtype, abs_error, rel_error, range_error)
    if not (math.isfinite(step) and step > 0 and math.isfinite(c)):
        return _encode_exact(cells, exact)
    t = _forward(finite, transform, c) / step
    if not np.isfinite(t).all() or np.max(np.abs(t)) >= _MAX_INDEX:
        return _encode_exact(cells, exact)
    k = np.rint(t)
    k_min = float(k.min())
    if float(k.max()) - k_min + 1 > MAX_DN:
        return _encode_exact(cells, exact)

    # reconstruct as the decoder will, in the output dtype, and check every cell
    # with huge bounds the arithmetic can overflow: a non-finite value never passes
    with np.errstate(over="ignore", invalid="ignore"):
        restored = _inverse(k * step, transform, c).astype(dtype).astype(np.float64)
        err = np.abs(restored - finite)
    if not np.isfinite(err).all() or np.any(
        err
        > error_bound(
            finite,
            abs_error=abs_error,
            rel_error=rel_error,
            range_error=range_error,
            dtype=dtype,
        )
    ):
        return _encode_exact(cells, exact)

    base = int(k_min) - 1
    dn = np.full(cells.shape, NODATA_DN, dtype=np.uint16)
    dn[valid] = (k - base).astype(np.uint16)
    raster = np.ascontiguousarray(expand_tile(dn))
    header = _header(MODE_JXL, transform, dtype, abs_error, rel_error, step, base)
    return header + bytes(_jpegxl().jpegxl_encode(raster, lossless=True, effort=effort))


def _parse_header(stream: bytes) -> dict:
    if len(stream) < _HEADER.size:
        raise ValueError(f"truncated hcc-float-jxl row: {len(stream)} bytes")
    magic, version, mode, transform, code, abs_error, rel_error, step, base = (
        _HEADER.unpack_from(stream)
    )
    if magic != _MAGIC:
        raise ValueError(f"not an hcc-float-jxl row: magic {magic!r}")
    if version != _VERSION:
        raise ValueError(f"unsupported hcc-float-jxl row version {version}")
    if mode not in (MODE_EMPTY, MODE_JXL, MODE_EXACT):
        raise ValueError(f"unknown hcc-float-jxl row mode {mode}")
    if transform not in (TRANSFORM_LINEAR, TRANSFORM_LOG):
        raise ValueError(f"unknown hcc-float-jxl transform {transform}")
    if code not in _DTYPES:
        raise ValueError(f"unknown hcc-float-jxl dtype code {code}")
    return {
        "mode": mode,
        "transform": transform,
        "dtype": _DTYPES[code],
        "abs_error": abs_error,
        "rel_error": rel_error,
        "step": step,
        "base": base,
    }


def stream_info(stream: bytes) -> dict:
    """The header of a row stream.

    Parameters
    ----------
    stream : bytes
        A row stream written by :func:`encode`.

    Returns
    -------
    dict
        ``mode`` (:data:`MODE_EMPTY`, :data:`MODE_JXL` or :data:`MODE_EXACT`),
        ``transform``, ``dtype`` (of the encoded cells), ``abs_error``,
        ``rel_error``, ``step`` and ``base``.
    """
    return _parse_header(stream)


def decode(
    stream: bytes, *, size: int | None = None, dtype: npt.DTypeLike | None = None
) -> npt.NDArray[np.floating]:
    """Decompress a row stream written by :func:`encode`.

    Parameters
    ----------
    stream : bytes
        The row stream.
    size : int, optional
        The number of cells; needed only for a row of ``NaN`` alone, whose
        stream holds no raster.
    dtype : dtype-like, optional
        Dtype of the result; the dtype of the encoded cells by default.

    Returns
    -------
    numpy.ndarray
        The 1-D nested chunk.

    See Also
    --------
    encode : The forward operation.
    """
    info = _parse_header(stream)
    out_dtype = np.dtype(dtype) if dtype is not None else info["dtype"]
    payload = stream[_HEADER.size :]
    mode = info["mode"]

    if mode == MODE_EMPTY:
        if size is None:
            raise ValueError("decoding a row of NaN alone needs its size")
        check_chunk_shape((size,))
        return np.full(size, np.nan, dtype=out_dtype)

    if mode == MODE_EXACT:
        stored = info["dtype"]
        raw = np.frombuffer(zlib.decompress(payload), dtype=np.uint8)
        if raw.size % stored.itemsize:
            raise ValueError("corrupt hcc-float-jxl exact row")
        cells = (
            np.ascontiguousarray(raw.reshape(stored.itemsize, -1).T)
            .view(stored)
            .reshape(-1)
        )
    else:
        raster = np.asarray(_jpegxl().jpegxl_decode(payload))
        if (
            raster.ndim != 2
            or raster.shape[0] != raster.shape[1]
            or raster.dtype != np.uint16
        ):
            raise ValueError(
                f"expected a square uint16 raster, got shape {raster.shape} and dtype {raster.dtype}"
            )
        dn = np.asarray(flatten_tile(raster)).reshape(-1)
        c = (
            info["abs_error"] / info["rel_error"]
            if info["transform"] == TRANSFORM_LOG
            else 1.0
        )
        t = (dn.astype(np.float64) + info["base"]) * info["step"]
        # through the dtype of the encoded cells, as the encoder checked them
        cells = _inverse(t, info["transform"], c).astype(info["dtype"])
        cells[dn == NODATA_DN] = np.nan

    if size is not None and cells.size != size:
        raise ValueError(f"expected {size} cells, the row holds {cells.size}")
    return cells.astype(out_dtype, copy=False)
