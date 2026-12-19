import numpy as np
import pytest
import zarr

import hcc
from hcc.codecs.dct import HccDctCodec
from hcc.codecs.grad_dct import HccGradDctCodec
from hcc.codecs.grad_dwt import HccGradDwtCodec


def serializers():
    return {
        "hcc-decompose/grad-dct": hcc.preset("hcc-grad-dct", "low")[0],
        "hcc-decompose/grad-dwt": hcc.preset("hcc-grad-dwt", "low")[0],
        "hcc-dct": HccDctCodec(delta=2, top_k=16),
    }


def create(serializer, shape, chunks):
    return zarr.create_array(
        zarr.storage.MemoryStore(),
        shape=shape,
        chunks=chunks,
        dtype="float32",
        serializer=serializer,
        compressors=None,
    )


@pytest.mark.parametrize("label", sorted(serializers()))
@pytest.mark.parametrize(
    ("shape", "chunks"),
    [((2, 4**4), (1, 4**4)), ((4, 2, 4**4), (4, 2, 4**4)), ((96,), (48,))],
)
def test_refuses_chunks_other_than_one_parent_cell(label, shape, chunks):
    with pytest.raises(ValueError, match="1-D chunks of 4\\*\\*delta cells"):
        create(serializers()[label], shape, chunks)


@pytest.mark.parametrize("label", sorted(serializers()))
def test_refuses_nan(label):
    z = create(serializers()[label], (4**4,), (4**4,))
    data = np.linspace(0, 1, 4**4, dtype="float32")
    data[::7] = np.nan

    with pytest.raises(
        ValueError, match="cannot store NaN: the chunk holds 37 NaN cells"
    ):
        z[:] = data


@pytest.mark.parametrize("label", sorted(serializers()))
def test_one_parent_cell_without_nan_still_works(label):
    z = create(serializers()[label], (2 * 4**4,), (4**4,))
    data = np.sin(np.linspace(0, 6, 2 * 4**4)).astype("float32")

    z[:] = data

    assert np.isfinite(z[:]).all()


@pytest.mark.parametrize(
    "codec", [HccGradDctCodec(), HccGradDwtCodec()], ids=["grad-dct", "grad-dwt"]
)
def test_residual_codecs_refused_on_their_own(codec):
    with pytest.raises(ValueError, match="residual of hcc-decompose"):
        zarr.create_array(
            zarr.storage.MemoryStore(),
            shape=(4**4,),
            chunks=(4**4,),
            dtype="float32",
            filters=[codec],
        )


def test_suggests_only_registered_codecs():
    from zarr.registry import get_codec_class

    from hcc.codecs.utils import _alternatives

    message = _alternatives()
    for name in ("hcc-float-jxl", "hcc-uint16-jxl"):
        if name in message:
            get_codec_class(name)
