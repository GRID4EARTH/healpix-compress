from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from zarr.abc.codec import Codec

if TYPE_CHECKING:
    from zarr.core.common import JSON


def _codec_as_json(codec: Codec | dict[str, JSON]) -> dict[str, JSON]:
    if isinstance(codec, Codec):
        return codec.to_dict()

    return codec


def _codec_pipeline_as_json(
    codecs: list[Codec | dict[str, JSON]] | None,
) -> list[dict[str, JSON]] | None:
    if codecs is None:
        return codecs

    return [_codec_as_json(codec) for codec in codecs]


def _alternatives() -> str:
    """The row codecs to suggest instead, among those this install registers."""
    from zarr.registry import get_codec_class

    names = []
    for name in ("hcc-float-jxl", "hcc-uint16-jxl"):
        try:
            get_codec_class(name)
        except Exception:  # unknown codec (UnknownCodecError or KeyError)
            continue
        names.append(name)
    return (
        f"use {' or '.join(names) or 'hcc-uint16-jxl'}, which code each row of a "
        "chunk with leading axes and keep NaN"
    )


def check_nested_1d_chunks(name: str, chunk_grid) -> None:
    """Refuse chunks other than one nested parent cell of 4**delta cells.

    Called from the ``validate`` of the codecs that code 1-D chunks only, so
    that the array is refused when it is created, with a clear message.
    """
    chunk_shape = getattr(chunk_grid, "chunk_shape", None)
    if chunk_shape is None:
        return
    chunk_shape = tuple(chunk_shape)
    size = chunk_shape[-1] if chunk_shape else 0
    delta = round(math.log(size, 4)) if size > 0 else -1
    if len(chunk_shape) != 1 or size <= 0 or 4**delta != size:
        raise ValueError(
            f"{name} codes 1-D chunks of 4**delta cells (one nested parent cell) only; "
            f"got chunks of shape {chunk_shape}: {_alternatives()}"
        )


def reject_nan(name: str, values) -> None:
    """Refuse to write NaN with a codec that cannot restore it."""
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.floating):
        n_nan = int(np.count_nonzero(np.isnan(values)))
        if n_nan:
            raise ValueError(
                f"{name} cannot store NaN: the chunk holds {n_nan} NaN cells, which would "
                f"not read back as NaN; {_alternatives()}"
            )
