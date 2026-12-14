from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zarr.abc.codec import Codec


def preset(codec: str, name: str, **parameters) -> list[Codec]:
    """lookup codec presets and generate a codec pipeline

    See :doc:`/codecs` for the codecs and their presets.

    Parameters
    ----------
    codec : str
        The name of the codec as declared by its `name` class attribute.
    name : str
        The name of the preset.
    **parameters
        Parameters of the preset; only ``hcc-float-jxl`` takes any (its error
        bound, see :func:`hcc.codecs.float_jxl.lookup_preset`).

    Returns
    -------
    codecs : list of codec
        The codec pipeline as a list of codecs.
    """

    if codec == "hcc-float-jxl":
        from hcc.codecs.float_jxl import lookup_preset

        return lookup_preset(name, **parameters)
    if parameters:
        raise TypeError(
            f"presets of {codec} take no parameters, got {sorted(parameters)}"
        )

    match codec:
        case "hcc-grad-dct":
            from hcc.codecs.grad_dct import lookup_preset

            return lookup_preset(name)
        case "hcc-grad-dwt":
            from hcc.codecs.grad_dwt import lookup_preset

            return lookup_preset(name)
        case "hcc-uint16-jxl":
            from hcc.codecs.uint16_jxl import lookup_preset

            return lookup_preset(name)
        case "hcc-uint16-jxl-pyramid":
            from hcc.codecs.uint16_jxl_pyramid import lookup_preset

            return lookup_preset(name)
        case "hcc-sentinel2":
            # the id before 0.5.0
            from hcc.codecs._aliases import lookup_preset

            return lookup_preset(name)
        case "hcc-sentinel2-pyramid":
            # the id before 0.5.0
            from hcc.codecs._aliases import lookup_pyramid_preset

            return lookup_pyramid_preset(name)
        case _:
            raise ValueError(f"unknown codec: {codec}")
