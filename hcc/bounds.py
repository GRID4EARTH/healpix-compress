"""The error bound of a codec pipeline, to record with the data.

A Zarr codec cannot write attributes, so the bound is described here and the
writer (healpix-convert, healpix-pipeline) stores it as a variable attribute,
:data:`ERROR_BOUND_ATTRIBUTE`, next to the codec configuration that
``zarr.json`` already holds.
"""

from __future__ import annotations

from typing import Any

#: The variable attribute proposed for the description returned by
#: :func:`error_bound`.
ERROR_BOUND_ATTRIBUTE = "hcc_error_bound"

# codecs that restore the values bit for bit
_LOSSLESS = {
    "bytes",
    "zstd",
    "gzip",
    "blosc",
    "crc32c",
    "transpose",
    "vlen-utf8",
    "vlen-bytes",
    "numcodecs.zstd",
    "numcodecs.zlib",
    "numcodecs.gzip",
    "numcodecs.blosc",
    "numcodecs.lz4",
    "numcodecs.lzma",
    "numcodecs.bz2",
    "numcodecs.shuffle",
    "numcodecs.crc32",
    "numcodecs.adler32",
    "numcodecs.fletcher32",
}

_FLOAT_JXL_DEFINITION = (
    "|x' - x| <= abs_error + rel_error*|x| + range_error*S for every finite value x, "
    "S being the span of the finite values of its row (the 4**delta cells of one "
    "parent cell at one index of the leading axes); with range_error > 0, the "
    "machine epsilon of the array dtype times the row's largest magnitude is "
    "allowed on top. "
    "NaN and infinities are exact."
)


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("healpix-compress")
    except PackageNotFoundError:  # pragma: no cover - source tree without metadata
        return "unknown"


def _as_dicts(codecs) -> list[dict[str, Any]]:
    """The codecs of an array, a list of codecs or their JSON, as JSON."""
    metadata = getattr(codecs, "metadata", None)
    if metadata is not None and hasattr(metadata, "codecs"):
        codecs = metadata.codecs
    out = []
    for codec in codecs:
        if hasattr(codec, "to_dict"):
            codec = codec.to_dict()
        out.append(codec)
    return out


def _flatten(codecs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The codecs, with those inside a sharding codec in their place."""
    out = []
    for codec in codecs:
        if codec.get("name") == "sharding_indexed":
            inner = (codec.get("configuration") or {}).get("codecs") or []
            out.extend(_flatten(list(inner)))
        else:
            out.append(codec)
    return out


def _describe(codec: dict[str, Any]) -> dict[str, Any]:
    name = codec["name"]
    configuration = codec.get("configuration") or {}
    if name == "hcc-float-jxl":
        range_error = float(configuration.get("range_error", 0.0))
        return {
            "codec": name,
            "bounded": True,
            "abs_error": float(configuration["abs_error"]),
            "rel_error": float(configuration.get("rel_error", 0.0)),
            "range_error": range_error,
            "dtype_rounding_allowed": range_error > 0,
            "clipping_possible": False,
            "definition": _FLOAT_JXL_DEFINITION,
        }
    # the pyramid codecs are not listed: their residuals are clipped to 16 bits,
    # which can exceed any step even for inputs inside the representable range
    if name in ("hcc-uint16-jxl", "hcc-sentinel2"):
        q = float(configuration.get("quantification_value", 10000.0))
        return {
            "codec": name,
            "bounded": True,
            "abs_error": 0.5 / q,
            "rel_error": 0.0,
            "range_error": 0.0,
            "dtype_rounding_allowed": True,
            "clipping_possible": True,
            "definition": (
                "|x' - x| <= 1 / (2 quantification_value) for finite values inside "
                "the range the scale and offset can hold; values outside it are clipped"
            ),
        }
    return {
        "codec": name,
        "bounded": False,
        "definition": "lossy: the error is not bounded per value",
    }


def _lossless(codec: dict[str, Any]) -> bool:
    name = codec.get("name")
    if name == "numcodecs.delta":
        # differences then a cumulative sum restore integers exactly (modulo
        # wrap-around) but not floats; a narrower astype loses values too
        import numpy as np

        configuration = codec.get("configuration") or {}
        try:
            dtype = np.dtype(configuration.get("dtype"))
            astype = np.dtype(configuration.get("astype") or dtype)
        except TypeError:
            return False
        return np.issubdtype(dtype, np.integer) and astype == dtype
    return name in _LOSSLESS


def error_bound(codecs) -> dict[str, Any] | None:
    """Describe the error bound of an array's codecs.

    Parameters
    ----------
    codecs : zarr.Array, list of zarr codecs, or list of codec JSON
        The codec pipeline, as an array holds it, as Python codecs or as the
        ``codecs`` list of ``zarr.json``. Codecs inside a sharding codec are
        looked at.

    Returns
    -------
    dict or None
        ``None`` when every codec is lossless. Otherwise a JSON-serialisable
        description, to store as the :data:`ERROR_BOUND_ATTRIBUTE` attribute:
        ``codec``, ``bounded`` and ``definition``, and for bounded codecs
        ``abs_error``, ``rel_error``, ``range_error``,
        ``dtype_rounding_allowed`` and ``clipping_possible``; plus
        ``healpix_compress_version``. A pipeline with more than one lossy
        codec is described as not bounded.

    Examples
    --------
    >>> from hcc.codecs.float_jxl import HccFloatJxlCodec
    >>> bound = error_bound([HccFloatJxlCodec(abs_error=0.01)])
    >>> bound["abs_error"], bound["bounded"]
    (0.01, True)
    >>> error_bound([{"name": "bytes"}, {"name": "zstd", "configuration": {"level": 0}}]) is None
    True
    """
    lossy = [c for c in _flatten(_as_dicts(codecs)) if not _lossless(c)]
    if not lossy:
        return None
    if len(lossy) == 1:
        description = _describe(lossy[0])
    else:
        description = {
            "codec": "+".join(c["name"] for c in lossy),
            "bounded": False,
            "definition": "more than one lossy codec: the bound is not described",
        }
    description["healpix_compress_version"] = _version()
    return description
