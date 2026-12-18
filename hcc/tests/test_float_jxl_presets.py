import json

import numpy as np
import pytest
import zarr

import hcc
from hcc.codecs.float_jxl import PRESET_KINDS, HccFloatJxlCodec
from hcc.compression import float_jxl

pytest.importorskip("imagecodecs")


class TestPresets:
    @pytest.mark.parametrize("kind", ["scalar", "wind", "fraction", "masked"])
    def test_absolute_kinds(self, kind):
        [codec] = hcc.preset("hcc-float-jxl", kind, abs_error=0.01)

        assert codec == HccFloatJxlCodec(abs_error=0.01)

    def test_positive(self):
        [codec] = hcc.preset(
            "hcc-float-jxl", "positive", abs_error=1e-7, rel_error=0.01
        )

        assert codec == HccFloatJxlCodec(abs_error=1e-7, rel_error=0.01)

    def test_profile_defaults_to_16_bit_lattice(self):
        [codec] = hcc.preset("hcc-float-jxl", "profile", abs_error=1e-12)

        assert codec.range_error == float_jxl.RANGE_ERROR_16BIT
        [coarser] = hcc.preset(
            "hcc-float-jxl", "profile", abs_error=1e-12, range_error=1e-4
        )
        assert coarser.range_error == 1e-4

    def test_effort(self):
        [codec] = hcc.preset("hcc-float-jxl", "scalar", abs_error=1.0, effort=7)

        assert codec.effort == 7

    @pytest.mark.parametrize("kind", sorted(PRESET_KINDS))
    def test_bound_is_required(self, kind):
        with pytest.raises(TypeError, match="needs"):
            hcc.preset("hcc-float-jxl", kind)

    def test_positive_needs_relative_bound(self):
        with pytest.raises(TypeError, match="rel_error"):
            hcc.preset("hcc-float-jxl", "positive", abs_error=1e-7)

    @pytest.mark.parametrize(
        ("kind", "bound"),
        [
            ("scalar", {"abs_error": 0.01, "rel_error": 0.1}),
            ("wind", {"abs_error": 0.01, "range_error": 1e-4}),
            ("positive", {"abs_error": 1e-7, "rel_error": 0.01, "range_error": 1e-4}),
        ],
    )
    def test_refuses_parameters_of_other_kinds(self, kind, bound):
        with pytest.raises(TypeError, match="does not take"):
            hcc.preset("hcc-float-jxl", kind, **bound)

    def test_unknown_kind(self):
        with pytest.raises(ValueError, match="unknown preset"):
            hcc.preset("hcc-float-jxl", "temperature", abs_error=0.01)

    def test_other_codecs_take_no_parameters(self):
        with pytest.raises(TypeError, match="no parameters"):
            hcc.preset("hcc-grad-dct", "low", abs_error=0.01)

    def test_metadata_holds_the_configuration_not_the_preset(self):
        [codec] = hcc.preset("hcc-float-jxl", "profile", abs_error=1e-12)
        store = zarr.storage.MemoryStore()
        z = zarr.create_array(
            store,
            shape=(2, 4**4),
            chunks=(2, 4**4),
            dtype="float32",
            serializer=codec,
            compressors=None,
        )
        z[:] = np.linspace(1e-6, 1e-2, 2 * 4**4, dtype="float32").reshape(2, -1)

        metadata = json.loads(store._store_dict["zarr.json"].to_bytes())
        assert metadata["codecs"] == [codec.to_dict()]
        assert "profile" not in json.dumps(metadata)


class TestErrorBound:
    def test_float_jxl(self):
        bound = hcc.error_bound([HccFloatJxlCodec(abs_error=0.01)])

        assert bound["codec"] == "hcc-float-jxl"
        assert bound["bounded"] is True
        assert (bound["abs_error"], bound["rel_error"], bound["range_error"]) == (
            0.01,
            0.0,
            0.0,
        )
        assert bound["dtype_rounding_allowed"] is False
        assert bound["clipping_possible"] is False
        assert "healpix_compress_version" in bound
        json.dumps(bound)

    def test_float_jxl_range_allows_dtype_rounding(self):
        [codec] = hcc.preset("hcc-float-jxl", "profile", abs_error=1e-12)

        bound = hcc.error_bound([codec])

        assert bound["range_error"] == float_jxl.RANGE_ERROR_16BIT
        assert bound["dtype_rounding_allowed"] is True

    def test_from_array_and_from_json(self):
        codec = HccFloatJxlCodec(abs_error=0.5, rel_error=1e-3)
        z = zarr.create_array(
            zarr.storage.MemoryStore(),
            shape=(4**3,),
            chunks=(4**3,),
            dtype="float32",
            serializer=codec,
            compressors=None,
        )

        from_array = hcc.error_bound(z)
        from_json = hcc.error_bound([codec.to_dict()])

        assert from_array == from_json
        assert from_array["rel_error"] == 1e-3

    def test_inside_sharding(self):
        z = zarr.create_array(
            zarr.storage.MemoryStore(),
            shape=(4, 4**4),
            chunks=(2, 4**3),
            shards=(4, 4**4),
            dtype="float32",
            serializer=HccFloatJxlCodec(abs_error=0.1),
            compressors=None,
        )

        assert hcc.error_bound(z)["abs_error"] == 0.1

    def test_lossless(self):
        z = zarr.create_array(zarr.storage.MemoryStore(), shape=(8,), dtype="float32")

        assert hcc.error_bound(z) is None
        assert (
            hcc.error_bound([{"name": "bytes"}, {"name": "blosc", "configuration": {}}])
            is None
        )

    def test_uint16_jxl(self):
        bound = hcc.error_bound(
            [
                {
                    "name": "hcc-uint16-jxl",
                    "configuration": {"quantification_value": 100.0},
                }
            ]
        )

        assert bound["abs_error"] == 0.005
        assert bound["clipping_possible"] is True

    def test_not_bounded(self):
        [serializer] = hcc.preset("hcc-grad-dct", "low")

        bound = hcc.error_bound([serializer])

        assert bound["bounded"] is False
        assert bound["codec"] == "hcc-decompose"

    def test_attribute_name(self):
        assert hcc.ERROR_BOUND_ATTRIBUTE == "hcc_error_bound"


def test_pyramid_is_not_bounded_even_with_unit_steps():
    # residuals are clipped to 16 bits: an in-range input can still lose 32767
    from hcc.compression import uint16_jxl_pyramid

    groups = [[1, 65535, 65535, 65535], [65535, 1, 1, 1], [1, 1, 1, 1], [65535] * 4]
    cells = np.array(sum(groups, []), dtype="float32")
    config = {"quantification_value": 1.0, "add_offset": 0.0}
    restored = uint16_jxl_pyramid.decode(
        uint16_jxl_pyramid.encode(cells, relative_step=0, min_step=1, **config),
        **config,
    )
    assert np.abs(restored - cells).max() > 0.5
    bound = hcc.error_bound(
        [
            {
                "name": "hcc-uint16-jxl-pyramid",
                "configuration": {"relative_step": 0, "min_step": 1, **config},
            }
        ]
    )
    assert bound["bounded"] is False


@pytest.mark.parametrize(
    ("configuration", "lossless"),
    [
        ({"dtype": "<i4"}, True),
        ({"dtype": "<i4", "astype": "<i4"}, True),
        ({"dtype": "<i4", "astype": "<i2"}, False),
        ({"dtype": "<f8"}, False),
    ],
)
def test_delta_is_lossless_only_for_integers(configuration, lossless):
    bound = hcc.error_bound(
        [{"name": "numcodecs.delta", "configuration": configuration}]
    )
    assert (bound is None) is lossless
