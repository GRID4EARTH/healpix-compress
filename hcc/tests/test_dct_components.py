"""Opt-in component storage must preserve DCT reconstruction and legacy reads."""

import base64

import numpy as np
import pytest
import zarr
from zarr.codecs import BytesCodec, GzipCodec, ZstdCodec
from zarr.core.array_spec import ArrayConfig, ArraySpec

from hcc.codecs.dct import HccDctCodec
from hcc.codecs.packing import unpack_buffers


@pytest.mark.parametrize("dtype", ["<f4", "<f8", ">f4", ">f8"])
@pytest.mark.parametrize(
    "pipelines",
    [{}, {"quantization": [BytesCodec(), ZstdCodec()], "positions": [BytesCodec(), GzipCodec()]}],
)
def test_real_zarr_reopen_and_reference(dtype, pipelines):
    data = np.linspace(-1, 2, 64).astype(dtype)
    codec = HccDctCodec(delta=1, top_k=12, component_codecs=pipelines)
    config = codec.to_dict()
    assert HccDctCodec.from_dict(config).to_dict() == config
    store = zarr.storage.MemoryStore()
    array = zarr.create_array(
        store=store, shape=data.shape, dtype=dtype, chunks=(64,), serializer=codec, compressors=None
    )
    array[:] = data
    actual = zarr.open_array(store=store)[:]
    # Component transport is lossless: compare with the direct DCT algorithm,
    # keeping its intentional quantization error separate from storage error.
    expected = codec.decompress(codec.compress(data))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.asyncio
async def test_pinned_pre_component_stream():
    # Original pack_array stream with fixed mean, scale, quantization and
    # positions, pinned independently of the current encoder.
    stream = base64.b64decode(
        "mpmZmZmZuT+amZmZmZnJPzMzMzMzM9M/mpmZmZmZ2T8AAAAAAADQP2QAOP8sAXD+AAAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAAgAAAAAAAAAAgAAAAAAAAACAAAAAAAAAAgAAAAAAAAAA=="
    )
    prototype = zarr.core.buffer.numpy_buffer_prototype()
    spec = ArraySpec(
        shape=(16,),
        dtype=zarr.dtype.Float64(endianness="little"),
        fill_value=0,
        config=ArrayConfig.from_dict({}),
        prototype=prototype,
    )
    codec = HccDctCodec(delta=1, top_k=4).evolve_from_array_spec(spec)
    assert "component_codecs" not in codec.to_dict()["configuration"]
    result = await codec._decode_single(prototype.buffer.from_bytes(stream), spec)
    np.testing.assert_allclose(
        result.as_numpy_array(),
        [
            0.09985162085132573,
            0.09985162085132573,
            0.10040892125828066,
            0.10040892125828066,
            0.19985162085132574,
            0.19985162085132574,
            0.20040892125828066,
            0.20040892125828066,
            0.2988281160048194,
            0.2988281160048194,
            0.30167430462247413,
            0.30167430462247413,
            0.39882811600481943,
            0.39882811600481943,
            0.40167430462247417,
            0.40167430462247417,
        ],
        rtol=0,
        atol=1e-15,
    )


def test_invalid_component_name_and_pipeline():
    with pytest.raises(ValueError, match="Unknown DCT"):
        HccDctCodec(delta=1, top_k=4, component_codecs={"typo": [BytesCodec()]})
    with pytest.raises(ValueError):
        HccDctCodec(delta=1, top_k=4, component_codecs={"mean": [GzipCodec()]})


@pytest.mark.parametrize("stream", [b"", b"\x04", b"garbage\x01", b"\x01" + b"\0" * 7 + b"\x01"])
def test_reject_corrupt_component_framing(stream):
    prototype = zarr.core.buffer.numpy_buffer_prototype()
    with pytest.raises(ValueError, match="framing"):
        unpack_buffers(prototype, prototype.buffer.from_bytes(stream))
