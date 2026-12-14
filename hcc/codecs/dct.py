from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import ClassVar, Self

import numpy as np
from zarr.abc.codec import ArrayBytesCodec, Codec
from zarr.buffer.cpu import numpy_buffer_prototype
from zarr.codecs import BytesCodec
from zarr.core.array_spec import ArraySpec
from zarr.core.buffer import Buffer, NDBuffer
from zarr.core.common import JSON, parse_named_configuration
from zarr.dtype import Int16, UInt64, ZDType, parse_dtype
from zarr.registry import get_pipeline_class

from hcc.codecs.decompose import parse_codec
from hcc.codecs.packing import pack_array, pack_buffers, unpack_array, unpack_buffers
from hcc.codecs.utils import _codec_pipeline_as_json, check_nested_1d_chunks, reject_nan
from hcc.compression import dct


@dataclass(frozen=True)
class HccDctCodec(ArrayBytesCodec):
    delta: int
    top_k: int

    quantization_dtype: ZDType = Int16(endianness="little")
    dtypes: list[ZDType] = field(default_factory=list)

    # None retains the original metadata and byte format. Opt-in pipelines use
    # the existing length-framed buffer format, with fixed component shapes.
    component_codecs: dict[str, list[Codec]] | None = None
    components: ClassVar[tuple[str, ...]] = ("mean", "scale", "quantization", "positions")
    name: ClassVar[str] = "hcc-dct"

    def __post_init__(self):
        if self.component_codecs is not None:
            unknown = set(self.component_codecs) - set(self.components)
            if unknown:
                raise ValueError(f"Unknown DCT components: {sorted(unknown)}")
            parsed = {
                name: [parse_codec(deepcopy(codec)) for codec in pipeline]
                for name, pipeline in self.component_codecs.items()
            }
            for pipeline in parsed.values():
                get_pipeline_class().from_codecs(pipeline)
            object.__setattr__(self, "component_codecs", parsed)

    def _component_specs(self, spec):
        if len(spec.shape) != 1 or spec.shape[0] % (4**self.delta):
            raise ValueError("DCT component pipelines require a 1-D chunk divisible by 4**delta")
        count = min(self.top_k, spec.shape[0])
        sizes = (spec.shape[0] // (4**self.delta), 1, count, count)
        dtypes = (spec.dtype, spec.dtype, self.quantization_dtype, UInt64(endianness="little"))
        return [
            replace(spec, shape=(size,), dtype=dtype, fill_value=0)
            for size, dtype in zip(sizes, dtypes)
        ]

    def _component_pipeline(self, name, spec):
        codecs = self.component_codecs.get(name, [BytesCodec(endian="little")])
        # Materialize the evolved sequence: Zarr 3.1 consumes generators twice
        # during pipeline validation, unlike later releases.
        evolved = []
        for codec in codecs:
            codec = codec.evolve_from_array_spec(array_spec=spec)
            evolved.append(codec)
            spec = codec.resolve_metadata(spec)
        return get_pipeline_class().from_codecs(evolved)

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        _, configuration_parsed = parse_named_configuration(
            data, cls.name, require_configuration=True
        )
        configuration_parsed = deepcopy(configuration_parsed or {})
        quantization_dtype = configuration_parsed.get("quantization_dtype")
        if quantization_dtype is not None:
            configuration_parsed["quantization_dtype"] = parse_dtype(
                quantization_dtype, zarr_format=3
            )

        return cls(**configuration_parsed)

    def validate(self, *, shape, dtype, chunk_grid) -> None:
        """Refuse chunks other than one nested parent cell (1-D, 4**delta cells)."""
        check_nested_1d_chunks(self.name, chunk_grid)

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> Self:
        value_dtype = array_spec.dtype
        dtypes = [
            value_dtype,
            value_dtype,
            parse_dtype(self.quantization_dtype, zarr_format=3),
            UInt64(endianness="little"),
        ]

        return replace(self, dtypes=dtypes)

    def to_dict(self) -> dict[str, JSON]:
        result = {
            "name": self.name,
            "configuration": {
                "delta": self.delta,
                "top_k": self.top_k,
                "quantization_dtype": self.quantization_dtype.to_json(zarr_format=3),
            },
        }
        if self.component_codecs is not None:
            result["configuration"]["component_codecs"] = {
                name: _codec_pipeline_as_json(pipeline)
                for name, pipeline in self.component_codecs.items()
            }
        return result

    def compress(self, data: np.ndarray) -> list[np.ndarray]:
        compressed = dct.compress(
            data,
            delta=self.delta,
            top_k=self.top_k,
            quantization_dtype=self.quantization_dtype.to_native_dtype(),
            scale_dtype=data.dtype,
        )

        return compressed.extract_arrays()

    def decompress(self, components: list[np.ndarray]) -> np.ndarray:
        compressed = dct.CompressedChunk.from_arrays(self.delta, components)
        return dct.decompress(compressed, delta=self.delta, top_k=self.top_k)

    async def _decode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer | None:
        prototype = numpy_buffer_prototype()

        # To decode, we need: dtypes, endianness, and shape (but all arrays are 1D, so shape is not needed)
        if self.component_codecs is None:
            compressed = unpack_array(prototype, chunk_data, self.dtypes)
        else:
            buffers = unpack_buffers(prototype, chunk_data)
            if len(buffers) != len(self.components):
                raise ValueError("Expected four DCT component buffers")
            compressed = []
            for name, buffer, spec in zip(
                self.components, buffers, self._component_specs(chunk_spec)
            ):
                decoded = await self._component_pipeline(name, spec).decode([(buffer, spec)])
                if decoded[0] is None:
                    raise ValueError(f"Missing DCT component: {name}")
                compressed.append(decoded[0].as_numpy_array())

        chunk_array = self.decompress(compressed)

        return prototype.nd_buffer.from_ndarray_like(chunk_array)

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        # encoding scheme:
        # 1. extract arrays
        # 2. convert arrays to bytes (TODO: use codec pipeline)
        # 3. compute byte lengths
        # 4. convert byte length array to bytes
        # 5. concatenate

        values = chunk_array.as_numpy_array()
        reject_nan(self.name, values)
        compressed = self.compress(values)

        prototype = numpy_buffer_prototype()

        if self.component_codecs is None:
            return pack_array(prototype, compressed)
        buffers = []
        for name, array, spec in zip(
            self.components, compressed, self._component_specs(chunk_spec)
        ):
            # Scalar scales have a stable one-element wire shape.
            array = np.asarray(array, dtype=spec.dtype.to_native_dtype()).reshape(spec.shape)
            buffer = prototype.nd_buffer.from_numpy_array(array)
            encoded = await self._component_pipeline(name, spec).encode([(buffer, spec)])
            if encoded[0] is None:
                raise ValueError(f"Missing encoded DCT component: {name}")
            buffers.append(encoded[0])
        return pack_buffers(prototype, buffers)
