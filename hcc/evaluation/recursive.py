"""Experimental recursive stream for offline evaluation only (not a Zarr codec).

Parents are finite-child means of the original level immediately below.
Prediction uses reconstructed parents, so quantization error does not silently
accumulate across levels. The coarse base is lossless on the selected DN grid.
Each subsequent level carries fitted filters, quantized detail and a full mask.
The framing is private and deliberately distinct from production streams.
"""

import io
import struct
import zlib

import numpy as np

from hcc.compression import uint16_jxl as single
from hcc.compression import uint16_jxl_pyramid as pyramid
from hcc.compression.zorder import expand_tile, flatten_tile

_HEADER = struct.Struct("<4sBddBB")
_FRAME = struct.Struct("<QI")
_DETAIL = struct.Struct("<BdqIII")
_MAGIC = b"HCRX"
_VERSION = 1


def levels(cells, coarse_depth):
    """Independent original (pre-compression) levels in nested order."""
    cells = np.asarray(cells, dtype=np.float64)
    depth = single.check_chunk_shape(cells.shape)
    if not 0 <= coarse_depth <= depth <= 12:
        raise ValueError("Need 0 <= coarse_depth <= finest_depth <= 12")
    result = {depth: cells}
    while depth > coarse_depth:
        rows = cells.reshape(-1, 4)
        valid = np.isfinite(rows)
        count = valid.sum(axis=1)
        cells = np.divide(
            np.where(valid, rows, 0).sum(axis=1),
            count,
            out=np.full(count.shape, np.nan),
            where=count > 0,
        )
        depth -= 1
        result[depth] = cells
    return result


def _fill(raster):
    valid = np.isfinite(raster)
    return np.where(valid, raster, raster[valid].mean() if valid.any() else 0.0)


def _pack_frame(body):
    return _FRAME.pack(len(body), zlib.crc32(body)) + body


def _read_exact(source, size):
    data = source.read(size)
    if len(data) != size:
        raise ValueError("Truncated experimental stream")
    return data


def _read_frame(source):
    size, checksum = _FRAME.unpack(_read_exact(source, _FRAME.size))
    if size > 2**31:
        raise ValueError("Experimental frame exceeds size limit")
    body = _read_exact(source, size)
    if zlib.crc32(body) != checksum:
        raise ValueError("Corrupt experimental frame checksum")
    return body


def encode(
    cells,
    *,
    coarse_depth,
    q=10000.0,
    offset=-1000.0,
    relative_step=0.57,
    min_step=1.0,
    predictor_size=5,
    effort=7,
):
    """Encode one chunk, with no production registration or implicit clipping."""
    originals = levels(cells, coarse_depth)
    finest = max(originals)
    k = predictor_size
    if (
        not np.isfinite([q, offset, relative_step, min_step]).all()
        or q <= 0
        or relative_step < 0
        or min_step <= 0
    ):
        raise ValueError("Invalid mapping or detail step")
    if not isinstance(k, int) or not 1 <= k <= 15 or k % 2 == 0:
        raise ValueError("predictor_size must be an odd integer from 1 to 15")
    base = single.encode(
        originals[coarse_depth],
        quantification_value=q,
        add_offset=offset,
        out_of_range="raise",
        effort=effort,
    )
    reconstructed = single.decode(base, quantification_value=q, add_offset=offset, dtype="float64")
    frames = [_pack_frame(base)]
    jxl = single._jpegxl()
    for depth in range(coarse_depth + 1, finest + 1):
        target = expand_tile(originals[depth])
        parent = _fill(expand_tile(reconstructed))
        h = parent.shape[0]
        valid = np.isfinite(target)
        full = valid.reshape(h, 2, h, 2).all(axis=(1, 3))
        design = pyramid._design(parent, k)
        coef = pyramid._fit(parent, target, full, k, design)
        prediction = pyramid._predict(parent, coef, k, design)
        residual = (target - prediction) * q
        sigma = residual[valid].std() if valid.any() else 0.0
        step = max(min_step, relative_step * float(sigma))
        rounded = np.where(valid, np.rint(residual / step), 0)
        low, high = float(rounded.min()), float(rounded.max())
        if not np.isfinite([low, high]).all() or abs(low) > 2**52 or high - low > 65535:
            raise ValueError(
                "Detail cannot fit uint16 without clipping; choose another explicit step"
            )
        low = int(low)
        detail = (rounded - low).astype(np.uint16)
        coefficients = coef.astype("<f4").tobytes()
        payload = bytes(
            jxl.jpegxl_encode(np.ascontiguousarray(detail), lossless=True, effort=effort)
        )
        mask = zlib.compress(np.packbits(valid.ravel()).tobytes())
        body = (
            _DETAIL.pack(k, step, low, len(coefficients), len(payload), len(mask))
            + coefficients
            + payload
            + mask
        )
        frames.append(_pack_frame(body))
        decoded = prediction + (detail.astype(np.float64) + low) * step / q
        decoded[~valid] = np.nan
        reconstructed = flatten_tile(decoded)
    return _HEADER.pack(_MAGIC, _VERSION, q, offset, coarse_depth, finest) + b"".join(frames)


def decode(source, *, target_depth=None):
    """Read only the prefix needed for a level; return cells and actual bytes read.

    ``source`` may be bytes or a binary file positioned at the stream start.
    Coarse reads validate only their prefix. A finest-level read also rejects
    trailing data. Existing two-layer streams use their existing reader.
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    start = source.tell()
    magic, version, q, offset, coarse, finest = _HEADER.unpack(_read_exact(source, _HEADER.size))
    if magic != _MAGIC or version != _VERSION:
        raise ValueError("Unsupported experimental stream version")
    if not np.isfinite([q, offset]).all() or q <= 0 or not 0 <= coarse <= finest <= 12:
        raise ValueError("Invalid experimental stream header")
    target = finest if target_depth is None else target_depth
    if not coarse <= target <= finest:
        raise ValueError("Requested depth outside experimental stream")
    current = single.decode(
        _read_frame(source), quantification_value=q, add_offset=offset, dtype="float64"
    )
    if current.size != 4**coarse:
        raise ValueError("Experimental base shape mismatch")
    for depth in range(coarse + 1, target + 1):
        body = _read_frame(source)
        if len(body) < _DETAIL.size:
            raise ValueError("Truncated experimental detail header")
        k, step, low, nc, nd, nm = _DETAIL.unpack(body[: _DETAIL.size])
        if not 1 <= k <= 15 or k % 2 == 0 or not np.isfinite(step) or step <= 0:
            raise ValueError("Invalid experimental predictor or step")
        if nc != 4 * (k * k + 1) * 4 or len(body) != _DETAIL.size + nc + nd + nm:
            raise ValueError("Invalid experimental component lengths")
        pos = _DETAIL.size
        coef = np.frombuffer(body[pos : pos + nc], dtype="<f4").reshape(4, k * k + 1)
        if not np.isfinite(coef).all():
            raise ValueError("Nonfinite experimental predictor")
        pos += nc
        detail = np.asarray(single._jpegxl().jpegxl_decode(body[pos : pos + nd]))
        side = 2**depth
        if detail.shape != (side, side) or detail.dtype != np.uint16:
            raise ValueError("Experimental detail shape/dtype mismatch")
        # Bound mask decompression to its expected size, including malformed data.
        packed_size = (4**depth + 7) // 8
        inflater = zlib.decompressobj()
        packed = inflater.decompress(body[pos + nd :], packed_size + 1)
        if len(packed) != packed_size or not inflater.eof or inflater.unused_data:
            raise ValueError("Invalid experimental mask")
        mask = (
            np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=4**depth)
            .reshape(side, side)
            .astype(bool)
        )
        prediction = pyramid._predict(_fill(expand_tile(current)), coef, k)
        restored = prediction + (detail.astype(np.float64) + low) * step / q
        restored[~mask] = np.nan
        current = flatten_tile(restored)
    if target == finest and source.read(1):
        raise ValueError("Trailing bytes after experimental stream")
    return current, source.tell() - start
