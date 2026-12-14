"""Zarr serializer storing floating-point HEALPix chunks within a guaranteed error bound.

See :mod:`hcc.compression.float_jxl` for the coding of a row: an integer
lattice set by the bound, an offset per row, lossless JPEG XL, and an exact
fallback for the rows that do not fit.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from zarr.abc.codec import ArrayBytesCodec
from zarr.core.common import parse_named_configuration

from hcc.compression import float_jxl, uint16_jxl

if TYPE_CHECKING:
    from typing import Self

    from zarr.abc.buffer import Buffer, NDBuffer
    from zarr.core.array_spec import ArraySpec
    from zarr.core.common import JSON


@dataclass(frozen=True)
class HccFloatJxlCodec(ArrayBytesCodec):
    """Zarr ArrayBytesCodec: error-bounded lattice per row plus lossless JPEG XL.

    For float32 or float64 arrays. Every finite value is restored within
    :math:`a + r|x| + fS` of the original, with :math:`a` the ``abs_error``,
    :math:`r` the ``rel_error``, :math:`f` the ``range_error`` and :math:`S`
    the span of the value's row; ``NaN`` and infinities are restored exactly.
    Each chunk must hold nested chunks of :math:`4^\\delta` cells along its last
    axis; leading axes (time, pressure level, ...) are free and each row is
    coded on its own, with its own offset, so one bound serves rows of very
    different means. A row that cannot be stored within the bound on the
    16-bit raster is stored exactly; nothing is clipped.

    Parameters
    ----------
    abs_error : float
        The absolute bound :math:`a`, in the units of the values; positive.
    rel_error : float, default 0.0
        The relative bound :math:`r`; ``0``, or in :math:`[10^{-6}, 1]` to
        round the logarithm of the values instead (fields that are mostly
        small with a long tail, or span several decades).
    range_error : float, default 0.0
        The bound as a fraction of each row's span; ``0``, or at least
        :data:`hcc.compression.float_jxl.MIN_RANGE_ERROR`. The step then
        follows each row's range, like a 16-bit packing per field
        (:data:`hcc.compression.float_jxl.RANGE_ERROR_16BIT`), so one
        configuration serves rows whose range changes by orders of magnitude
        (humidity across pressure levels). The rounding to the array dtype,
        the dtype epsilon times the row's largest magnitude, is then allowed
        on top of the bound. Only with ``rel_error = 0``; written
        to ``zarr.json`` only when it is not ``0``.
    effort : int, default 3
        JPEG XL encoder effort in :math:`[1, 9]`; the decoded values do not
        depend on it.

    See Also
    --------
    hcc.compression.float_jxl.encode : The encoding of a row.
    hcc.codecs.uint16_jxl.HccUint16JxlCodec : A fixed scale and offset instead
        of a bound.

    Examples
    --------
    >>> HccFloatJxlCodec(abs_error=0.01).to_dict()
    {'name': 'hcc-float-jxl', 'configuration': {'abs_error': 0.01, 'rel_error': 0.0, 'effort': 3}}
    """

    name: ClassVar[str] = "hcc-float-jxl"

    abs_error: float
    rel_error: float = 0.0
    effort: int = float_jxl.DEFAULT_EFFORT
    range_error: float = 0.0

    def __post_init__(self) -> None:
        float_jxl.check_error_bound(
            float(self.abs_error), float(self.rel_error), float(self.range_error)
        )
        if not 1 <= int(self.effort) <= 9:
            raise ValueError(f"effort must be in [1, 9], got {self.effort!r}")

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        """Deserialise from a Zarr codec JSON object.

        Parameters
        ----------
        data : dict
            Codec JSON as stored in ``zarr.json``.

        Returns
        -------
        HccFloatJxlCodec
        """
        _, configuration_parsed = parse_named_configuration(
            data, cls.name, require_configuration=True
        )
        return cls(**(configuration_parsed or {}))

    def to_dict(self) -> dict[str, JSON]:
        """Serialise to a Zarr codec JSON object.

        Returns
        -------
        dict
            JSON-serialisable representation for storage in ``zarr.json``.
        """
        configuration = {
            "abs_error": float(self.abs_error),
            "rel_error": float(self.rel_error),
            "effort": int(self.effort),
        }
        if self.range_error:
            configuration["range_error"] = float(self.range_error)
        return {"name": self.name, "configuration": configuration}

    def validate(self, *, shape, dtype, chunk_grid) -> None:
        """Reject arrays this codec cannot store.

        Parameters
        ----------
        shape : tuple of int
            Array shape.
        dtype : ZDType
            Array dtype; must be float32 or float64.
        chunk_grid : ChunkGrid
            Chunk grid; the last axis of the chunks must have a power-of-four
            size.
        """
        native = dtype.to_native_dtype()
        if native.newbyteorder("<") not in (np.dtype("<f4"), np.dtype("<f8")):
            raise ValueError(
                f"{self.name} stores float32 or float64 values, got {native}"
            )
        chunk_shape = getattr(chunk_grid, "chunk_shape", None)
        if chunk_shape is not None:
            uint16_jxl.check_rows_shape(tuple(chunk_shape))

    def compute_encoded_size(
        self, input_byte_length: int, chunk_spec: ArraySpec
    ) -> int:
        raise NotImplementedError(
            "the size of a JPEG XL codestream depends on the content"
        )

    async def _decode_single(
        self, chunk_data: Buffer, chunk_spec: ArraySpec
    ) -> NDBuffer:
        # in a worker thread, like zarr's own compressors
        cells = await asyncio.to_thread(
            uint16_jxl.decode_rows,
            chunk_data.to_bytes(),
            tuple(chunk_spec.shape),
            partial(
                float_jxl.decode,
                size=chunk_spec.shape[-1],
                dtype=chunk_spec.dtype.to_native_dtype(),
            ),
        )
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(cells)

    async def _encode_single(
        self, chunk_array: NDBuffer, chunk_spec: ArraySpec
    ) -> Buffer | None:
        stream = await asyncio.to_thread(
            uint16_jxl.encode_rows,
            chunk_array.as_numpy_array(),
            partial(
                float_jxl.encode,
                abs_error=float(self.abs_error),
                rel_error=float(self.rel_error),
                range_error=float(self.range_error),
                effort=int(self.effort),
            ),
        )
        return chunk_spec.prototype.buffer.from_bytes(stream)


#: The kinds of field :func:`lookup_preset` knows, and the bound parameters
#: each one takes: required, optional.
PRESET_KINDS = {
    "scalar": (("abs_error",), ()),
    "wind": (("abs_error",), ()),
    "fraction": (("abs_error",), ()),
    "masked": (("abs_error",), ()),
    "positive": (("abs_error", "rel_error"), ()),
    "profile": (("abs_error",), ("range_error",)),
}


def lookup_preset(
    kind: str,
    *,
    abs_error: float | None = None,
    rel_error: float | None = None,
    range_error: float | None = None,
    effort: int = float_jxl.DEFAULT_EFFORT,
) -> list[HccFloatJxlCodec]:
    """Build the serializer for a kind of field, with the bound given.

    The bound is always given by the caller: its value belongs to the
    variable, not to this package.

    Parameters
    ----------
    kind : {'scalar', 'wind', 'fraction', 'masked', 'positive', 'profile'}
        * ``'scalar'``, ``'wind'``, ``'fraction'``, ``'masked'``: an absolute
          bound, ``abs_error``. They differ only by name (temperature or
          pressure, signed wind components, fractions in [0, 1], fields with
          NaN); NaN is exact in every kind. Decoded fractions may leave
          [0, 1] by up to ``abs_error``.
        * ``'positive'``: ``abs_error + rel_error |x|``, for non-negative
          intermittent fields (precipitation, cloud water): zero stays zero
          and no negative value appears.
        * ``'profile'``: ``abs_error + range_error S`` with ``S`` the span of
          each row, for fields whose range changes by orders of magnitude
          between levels (specific humidity); ``range_error`` defaults to
          :data:`hcc.compression.float_jxl.RANGE_ERROR_16BIT` and
          ``abs_error`` is a floor.
    abs_error, rel_error, range_error : float, optional
        The bound, as :class:`HccFloatJxlCodec` takes it; which ones a kind
        needs is listed above.
    effort : int, default 3
        JPEG XL encoder effort.

    Returns
    -------
    list of HccFloatJxlCodec
        The serializer, to pass as ``serializer=`` with ``compressors=None``.

    Examples
    --------
    >>> lookup_preset("scalar", abs_error=0.01)
    [HccFloatJxlCodec(abs_error=0.01, rel_error=0.0, effort=3, range_error=0.0)]
    >>> lookup_preset("positive", abs_error=1e-7, rel_error=0.01)[0].rel_error
    0.01
    """
    if kind not in PRESET_KINDS:
        raise ValueError(
            f"unknown preset for {HccFloatJxlCodec.name}: {kind!r}; "
            f"expected one of {sorted(PRESET_KINDS)}"
        )
    required, optional = PRESET_KINDS[kind]
    given = {
        name: value
        for name, value in (
            ("abs_error", abs_error),
            ("rel_error", rel_error),
            ("range_error", range_error),
        )
        if value is not None
    }
    missing = [name for name in required if name not in given]
    if missing:
        raise TypeError(
            f"the {kind!r} preset needs {', '.join(missing)}: "
            "the bound of each variable is chosen by the caller"
        )
    extra = sorted(set(given) - set(required) - set(optional))
    if extra:
        raise TypeError(f"the {kind!r} preset does not take {', '.join(extra)}")
    if kind == "profile":
        given.setdefault("range_error", float_jxl.RANGE_ERROR_16BIT)
    return [HccFloatJxlCodec(effort=effort, **given)]
