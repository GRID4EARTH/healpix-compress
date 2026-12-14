import json

import numpy as np
import pytest
import zarr
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from hcc.codecs.float_jxl import HccFloatJxlCodec
from hcc.compression import float_jxl

pytest.importorskip("imagecodecs")


def smooth_row(rng, delta, *, mean=0.0, amplitude=1.0, dtype="float32"):
    n = 2**delta
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    raster = np.sin(xx / 5.0 + rng.uniform(0, 6)) * np.cos(
        yy / 7.0
    ) + 0.05 * rng.standard_normal((n, n))
    from hcc.compression.zorder import flatten_tile

    return (mean + amplitude * flatten_tile(raster)).astype(dtype)


def assert_within_bound(restored, original, abs_error, rel_error):
    original = np.asarray(original)
    restored = np.asarray(restored)
    np.testing.assert_array_equal(np.isnan(restored), np.isnan(original))
    finite = np.isfinite(original)
    np.testing.assert_array_equal(
        restored[~finite & ~np.isnan(original)], original[~finite & ~np.isnan(original)]
    )
    error = np.abs(
        restored[finite].astype(np.float64) - original[finite].astype(np.float64)
    )
    bound = float_jxl.error_bound(
        original[finite], abs_error=abs_error, rel_error=rel_error
    )
    assert np.all(error <= bound), float(np.max(error - bound))


class TestEncodeDecode:
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize(
        ("mean", "amplitude", "abs_error"),
        [
            pytest.param(250.0, 30.0, 0.01, id="temperature"),
            pytest.param(0.0, 20.0, 0.01, id="wind-signed"),
            pytest.param(5.0e5, 2.0e3, 1.0, id="geopotential-large-offset"),
            pytest.param(1.0e5, 1.0e3, 0.5, id="pressure"),
        ],
    )
    def test_absolute_bound(self, dtype, mean, amplitude, abs_error):
        rng = np.random.default_rng(0)
        cells = smooth_row(rng, 5, mean=mean, amplitude=amplitude, dtype=dtype)

        stream = float_jxl.encode(cells, abs_error=abs_error)
        restored = float_jxl.decode(stream)

        assert float_jxl.stream_info(stream)["mode"] == float_jxl.MODE_JXL
        assert restored.dtype == cells.dtype
        assert_within_bound(restored, cells, abs_error, 0.0)

    def test_relative_bound_over_decades(self):
        rng = np.random.default_rng(1)
        # specific-humidity-like: 1e-7 to 2e-2, with exact zeros
        cells = np.exp(-9 + 2.5 * smooth_row(rng, 6, dtype="float64")).astype("float32")
        cells[::17] = 0.0

        stream = float_jxl.encode(cells, abs_error=1e-9, rel_error=1e-3)
        restored = float_jxl.decode(stream)

        info = float_jxl.stream_info(stream)
        assert info["mode"] == float_jxl.MODE_JXL
        assert info["transform"] == float_jxl.TRANSFORM_LOG
        assert_within_bound(restored, cells, 1e-9, 1e-3)
        np.testing.assert_array_equal(restored[::17], 0.0)

    def test_relative_bound_keeps_signs(self):
        rng = np.random.default_rng(2)
        cells = (1e-3 * smooth_row(rng, 4, dtype="float64") ** 3).astype("float32")

        restored = float_jxl.decode(
            float_jxl.encode(cells, abs_error=1e-8, rel_error=1e-2)
        )

        assert_within_bound(restored, cells, 1e-8, 1e-2)
        assert np.all(np.sign(restored) * np.sign(cells) >= 0)

    def test_nan_mask(self):
        rng = np.random.default_rng(3)
        cells = smooth_row(rng, 5, mean=290.0, amplitude=5.0)
        cells[rng.random(cells.size) < 0.4] = np.nan

        restored = float_jxl.decode(float_jxl.encode(cells, abs_error=0.005))

        assert_within_bound(restored, cells, 0.005, 0.0)

    def test_all_nan(self):
        cells = np.full(4**3, np.nan, dtype="float32")

        stream = float_jxl.encode(cells, abs_error=0.1)

        assert float_jxl.stream_info(stream)["mode"] == float_jxl.MODE_EMPTY
        assert len(stream) == 40
        restored = float_jxl.decode(stream, size=4**3)
        assert restored.shape == (4**3,) and np.isnan(restored).all()
        with pytest.raises(ValueError, match="size"):
            float_jxl.decode(stream)

    def test_infinities_are_stored_exactly(self):
        rng = np.random.default_rng(4)
        cells = smooth_row(rng, 3)
        cells[[1, 5]] = [np.inf, -np.inf]
        cells[7] = np.nan

        stream = float_jxl.encode(cells, abs_error=0.1)

        assert float_jxl.stream_info(stream)["mode"] == float_jxl.MODE_EXACT
        np.testing.assert_array_equal(float_jxl.decode(stream), cells)

    def test_span_too_wide_is_stored_exactly(self):
        # 1e6 steps of 2e-3 do not fit in 16 bits: no clipping, exact bytes
        cells = np.linspace(0.0, 2000.0, 4**4).astype("float32")

        stream = float_jxl.encode(cells, abs_error=1e-3)

        assert float_jxl.stream_info(stream)["mode"] == float_jxl.MODE_EXACT
        np.testing.assert_array_equal(float_jxl.decode(stream), cells)

    def test_bound_below_float32_spacing_is_stored_exactly(self):
        # float32 spacing at 1e5 is about 0.008: a 1e-3 bound cannot hold
        cells = np.full(4**2, 1.0e5, dtype="float32") + np.arange(16, dtype="float32")

        stream = float_jxl.encode(cells, abs_error=1e-3)

        assert float_jxl.stream_info(stream)["mode"] == float_jxl.MODE_EXACT
        np.testing.assert_array_equal(float_jxl.decode(stream), cells)

    def test_offset_follows_the_row(self):
        rng = np.random.default_rng(5)
        low = smooth_row(rng, 4, mean=1.0e3, amplitude=10.0)
        high = smooth_row(rng, 4, mean=4.0e5, amplitude=10.0)

        s_low = float_jxl.encode(low, abs_error=0.5)
        s_high = float_jxl.encode(high, abs_error=0.5)

        assert float_jxl.stream_info(s_low)["mode"] == float_jxl.MODE_JXL
        assert float_jxl.stream_info(s_high)["mode"] == float_jxl.MODE_JXL
        assert (
            float_jxl.stream_info(s_high)["base"] > float_jxl.stream_info(s_low)["base"]
        )

    def test_single_cell(self):
        cells = np.array([273.15], dtype="float32")

        restored = float_jxl.decode(float_jxl.encode(cells, abs_error=0.01))

        assert_within_bound(restored, cells, 0.01, 0.0)

    def test_deterministic(self):
        rng = np.random.default_rng(6)
        cells = smooth_row(rng, 4, mean=10.0)

        assert float_jxl.encode(cells, abs_error=0.01) == float_jxl.encode(
            cells, abs_error=0.01
        )

    def test_effort_does_not_change_values(self):
        rng = np.random.default_rng(7)
        cells = smooth_row(rng, 5, mean=250.0, amplitude=20.0)

        a = float_jxl.decode(float_jxl.encode(cells, abs_error=0.01, effort=1))
        b = float_jxl.decode(float_jxl.encode(cells, abs_error=0.01, effort=7))

        np.testing.assert_array_equal(a, b)

    def test_compresses_a_smooth_field(self):
        rng = np.random.default_rng(8)
        cells = smooth_row(rng, 6, mean=250.0, amplitude=20.0)

        stream = float_jxl.encode(cells, abs_error=0.01)

        assert len(stream) < cells.nbytes / 2

    @pytest.mark.parametrize(
        ("abs_error", "rel_error"),
        [
            (0.0, 0.0),
            (-1.0, 0.0),
            (np.inf, 0.0),
            (np.nan, 0.0),
            (1.0, -0.1),
            (1.0, 1e-9),
            (1.0, 2.0),
        ],
    )
    def test_invalid_bound(self, abs_error, rel_error):
        with pytest.raises(ValueError):
            float_jxl.encode(
                np.zeros(4, "float32"), abs_error=abs_error, rel_error=rel_error
            )

    def test_invalid_input(self):
        with pytest.raises(TypeError):
            float_jxl.encode(np.zeros(4, "int16"), abs_error=1.0)
        with pytest.raises(ValueError, match="power of four"):
            float_jxl.encode(np.zeros(5, "float32"), abs_error=1.0)
        with pytest.raises(ValueError, match="effort"):
            float_jxl.encode(np.zeros(4, "float32"), abs_error=1.0, effort=0)

    def test_corrupt_stream(self):
        stream = float_jxl.encode(np.zeros(4, "float32"), abs_error=1.0)
        with pytest.raises(ValueError, match="magic"):
            float_jxl.decode(b"XXXX" + stream[4:])
        with pytest.raises(ValueError, match="truncated"):
            float_jxl.decode(stream[:10])
        with pytest.raises(ValueError, match="version"):
            float_jxl.decode(stream[:4] + bytes([9]) + stream[5:])

    @settings(max_examples=60, deadline=None)
    @given(
        data=hnp.arrays(
            np.float32,
            st.sampled_from([1, 4, 16, 64]),
            # mostly moderate values, with NaN, infinities and extremes mixed in
            elements=st.one_of(
                st.floats(-1e6, 1e6, width=32),
                st.floats(-1e6, 1e6, width=32),
                st.floats(width=32),
            ),
        ),
        abs_error=st.sampled_from([1e-4, 1e-2, 0.5, 10.0]),
        rel_error=st.sampled_from([0.0, 1e-5, 1e-3, 0.1]),
    )
    def test_bound_property(self, data, abs_error, rel_error):
        restored = float_jxl.decode(
            float_jxl.encode(data, abs_error=abs_error, rel_error=rel_error),
            size=data.size,
        )

        assert_within_bound(restored, data, abs_error, rel_error)


class TestHccFloatJxlCodec:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"abs_error": 0.01},
            {"abs_error": 1e-9, "rel_error": 1e-3},
            {"abs_error": 1.0, "effort": 7},
        ],
    )
    def test_serialization_roundtrip(self, kwargs):
        codec = HccFloatJxlCodec(**kwargs)

        assert HccFloatJxlCodec.from_dict(codec.to_dict()) == codec

    def test_needs_a_bound(self):
        with pytest.raises(TypeError):
            HccFloatJxlCodec()
        with pytest.raises(ValueError):
            HccFloatJxlCodec(abs_error=0.0)
        with pytest.raises(ValueError, match="effort"):
            HccFloatJxlCodec(abs_error=1.0, effort=10)

    @pytest.mark.parametrize("chunks", [(2, 3, 4**4), (1, 1, 4**4), (4, 3, 4**3)])
    def test_zarr_roundtrip_time_level_cells(self, chunks):
        rng = np.random.default_rng(10)
        n_time, n_level = 4, 3
        # geopotential-like: the mean changes by 1e5 between levels
        data = np.stack(
            [
                np.stack(
                    [
                        smooth_row(rng, 5, mean=1.0e5 * (level + 1), amplitude=500.0)
                        for level in range(n_level)
                    ]
                )
                for _ in range(n_time)
            ]
        )
        data[0, 1, ::7] = np.nan
        codec = HccFloatJxlCodec(abs_error=1.0)

        store = zarr.storage.MemoryStore()
        z = zarr.create_array(
            store,
            shape=data.shape,
            chunks=chunks,
            dtype="float32",
            fill_value=float("nan"),
            serializer=codec,
            compressors=None,
            dimension_names=["time", "pressure", "cells"],
        )
        z[:] = data

        reopened = zarr.open_array(store, mode="r")
        assert_within_bound(reopened[:], data, 1.0, 0.0)
        metadata = json.loads(store._store_dict["zarr.json"].to_bytes())
        assert metadata["codecs"] == [codec.to_dict()]

    def test_zarr_roundtrip_float64_relative(self):
        rng = np.random.default_rng(11)
        data = np.clip(smooth_row(rng, 4, dtype="float64"), 0, None) ** 2 * 1e-3
        codec = HccFloatJxlCodec(abs_error=1e-7, rel_error=1e-2)

        store = zarr.storage.MemoryStore()
        z = zarr.create_array(
            store,
            shape=data.shape,
            chunks=(4**3,),
            dtype="float64",
            serializer=codec,
            compressors=None,
        )
        z[:] = data

        restored = z[:]
        assert restored.dtype == np.float64
        assert_within_bound(restored, data, 1e-7, 1e-2)
        np.testing.assert_array_equal(restored[data == 0], 0.0)

    def test_zarr_all_nan_chunk(self):
        store = zarr.storage.MemoryStore()
        z = zarr.create_array(
            store,
            shape=(2, 4**3),
            chunks=(2, 4**3),
            dtype="float32",
            fill_value=0.0,
            serializer=HccFloatJxlCodec(abs_error=0.1),
            compressors=None,
            config={"write_empty_chunks": True},
        )
        z[:] = np.nan

        assert np.isnan(z[:]).all()

    def test_rejects_integer_dtype(self):
        with pytest.raises(ValueError, match="float32 or float64"):
            zarr.create_array(
                zarr.storage.MemoryStore(),
                shape=(16,),
                chunks=(16,),
                dtype="int16",
                serializer=HccFloatJxlCodec(abs_error=1.0),
                compressors=None,
            )

    def test_rejects_chunk_not_a_power_of_four(self):
        with pytest.raises(ValueError, match="power of four"):
            zarr.create_array(
                zarr.storage.MemoryStore(),
                shape=(2, 24),
                chunks=(1, 24),
                dtype="float32",
                serializer=HccFloatJxlCodec(abs_error=1.0),
                compressors=None,
            )

    def test_registered_by_name(self):
        from zarr.registry import get_codec_class

        import hcc  # noqa: F401

        assert get_codec_class("hcc-float-jxl") is HccFloatJxlCodec


def test_exact_fallback_accepts_strided_cells():
    cells = np.arange(8, dtype="float32")[::2]
    restored = float_jxl.decode(float_jxl.encode(cells, abs_error=1e-20))
    np.testing.assert_array_equal(restored, cells)


@pytest.mark.parametrize(
    ("abs_error", "rel_error"), [(1e308, 0.0), (1e308, 1e-6)]
)
def test_overflowing_bound_never_writes_nan(abs_error, rel_error):
    cells = np.linspace(-1.0, 1.0, 16, dtype="float64")
    restored = float_jxl.decode(
        float_jxl.encode(cells, abs_error=abs_error, rel_error=rel_error)
    )
    assert np.isfinite(restored).all()
    assert np.all(np.abs(restored - cells) <= abs_error + rel_error * np.abs(cells))


def assert_rows_within_range_bound(restored, original, abs_error, range_error):
    """Check the range-mode bound row by row (the span is the row's own)."""
    rows_restored = np.asarray(restored).reshape(-1, np.shape(original)[-1])
    rows_original = np.asarray(original).reshape(-1, np.shape(original)[-1])
    for got, row in zip(rows_restored, rows_original):
        np.testing.assert_array_equal(np.isnan(got), np.isnan(row))
        finite = np.isfinite(row)
        if not finite.any():
            continue
        error = np.abs(got[finite].astype(np.float64) - row[finite].astype(np.float64))
        bound = float_jxl.error_bound(
            row[finite], abs_error=abs_error, range_error=range_error, dtype=row.dtype
        )
        assert np.all(error <= bound), float(np.max(error - bound))


def humidity_levels(rng, n_levels=25, delta=5):
    """Rows whose range goes from about 1e-6 (upper levels) to 2e-2 (lower)."""
    scales = np.logspace(-6, np.log10(2e-2), n_levels)
    return np.stack(
        [
            (scale * (1.2 + smooth_row(rng, delta, dtype="float64"))).astype("float32")
            for scale in scales
        ]
    )


class TestRowRange:
    ABS = 1e-12
    RANGE = float_jxl.RANGE_ERROR_16BIT

    def test_one_configuration_for_all_levels(self):
        rng = np.random.default_rng(20)
        levels = humidity_levels(rng)

        streams = [
            float_jxl.encode(row, abs_error=self.ABS, range_error=self.RANGE)
            for row in levels
        ]
        restored = np.stack([float_jxl.decode(s) for s in streams])

        assert all(
            float_jxl.stream_info(s)["mode"] == float_jxl.MODE_JXL for s in streams
        )
        assert_rows_within_range_bound(restored, levels, self.ABS, self.RANGE)

    def test_step_follows_the_row_span(self):
        rng = np.random.default_rng(21)
        levels = humidity_levels(rng, n_levels=3)

        steps = [
            float_jxl.stream_info(
                float_jxl.encode(row, abs_error=self.ABS, range_error=self.RANGE)
            )["step"]
            for row in levels
        ]
        spans = np.ptp(levels.astype("float64"), axis=1)

        np.testing.assert_allclose(
            steps, 2 * (self.ABS + self.RANGE * spans), rtol=1e-12
        )

    def test_no_coarser_than_16_bit_packing(self):
        # the error stays within half the step of a 16-bit packing of each row
        rng = np.random.default_rng(22)
        levels = humidity_levels(rng, n_levels=5).astype("float64")

        for row in levels:
            restored = float_jxl.decode(
                float_jxl.encode(row, abs_error=self.ABS, range_error=self.RANGE)
            )
            packing_half_step = np.ptp(row) / 65535 / 2
            assert (
                np.max(np.abs(restored - row)) <= packing_half_step * 1.0003 + self.ABS
            )

    def test_absolute_bound_alone_falls_back_on_the_lower_levels(self):
        # why the mode exists: a bound fine enough for the upper levels does
        # not fit the lower ones in 16 bits
        rng = np.random.default_rng(23)
        levels = humidity_levels(rng)
        abs_error = np.ptp(levels[0].astype("float64")) / 60000 / 2

        modes = [
            float_jxl.stream_info(float_jxl.encode(row, abs_error=abs_error))["mode"]
            for row in levels
        ]

        assert modes[0] == float_jxl.MODE_JXL
        assert modes[-1] == float_jxl.MODE_EXACT

    def test_constant_row(self):
        cells = np.full(4**3, 0.0123, dtype="float32")

        restored = float_jxl.decode(
            float_jxl.encode(cells, abs_error=self.ABS, range_error=self.RANGE)
        )

        assert_rows_within_range_bound(restored, cells, self.ABS, self.RANGE)

    def test_nan_and_infinities(self):
        rng = np.random.default_rng(24)
        cells = humidity_levels(rng, n_levels=1)[0]
        cells[::5] = np.nan
        restored = float_jxl.decode(
            float_jxl.encode(cells, abs_error=self.ABS, range_error=self.RANGE)
        )
        assert_rows_within_range_bound(restored, cells, self.ABS, self.RANGE)

        cells[3] = np.inf
        stream = float_jxl.encode(cells, abs_error=self.ABS, range_error=self.RANGE)
        assert float_jxl.stream_info(stream)["mode"] == float_jxl.MODE_EXACT
        np.testing.assert_array_equal(float_jxl.decode(stream), cells)

    @pytest.mark.parametrize(
        ("rel_error", "range_error"),
        [(0.0, 1e-7), (0.0, 0.6), (0.0, -1e-3), (1e-3, 1e-3)],
    )
    def test_invalid_range_bound(self, rel_error, range_error):
        with pytest.raises(ValueError):
            float_jxl.encode(
                np.zeros(4, "float32"),
                abs_error=1.0,
                rel_error=rel_error,
                range_error=range_error,
            )

    @settings(max_examples=60, deadline=None)
    @given(
        data=hnp.arrays(
            st.sampled_from([np.float32, np.float64]),
            st.sampled_from([1, 4, 16, 64]),
            elements=st.one_of(
                st.floats(-1e6, 1e6, width=32),
                st.floats(-0.0009765625, 0.0009765625, width=32),
                st.floats(width=32),
            ),
        ),
        abs_error=st.sampled_from([1e-12, 1e-6, 1e-2]),
        range_error=st.sampled_from([float_jxl.RANGE_ERROR_16BIT, 1e-4, 0.01, 0.5]),
    )
    def test_bound_property(self, data, abs_error, range_error):
        restored = float_jxl.decode(
            float_jxl.encode(data, abs_error=abs_error, range_error=range_error),
            size=data.size,
        )

        if np.isinf(data).any():
            np.testing.assert_array_equal(restored, data)
        else:
            assert_rows_within_range_bound(restored, data, abs_error, range_error)


class TestHccFloatJxlCodecRowRange:
    def test_serialization(self):
        codec = HccFloatJxlCodec(abs_error=1e-12, range_error=1e-4)

        assert codec.to_dict()["configuration"]["range_error"] == 1e-4
        assert HccFloatJxlCodec.from_dict(codec.to_dict()) == codec

    def test_zero_range_error_is_not_written(self):
        # the metadata of the other modes stays as before
        configuration = HccFloatJxlCodec(abs_error=0.01).to_dict()["configuration"]

        assert "range_error" not in configuration

    def test_rejects_range_with_relative(self):
        with pytest.raises(ValueError, match="both"):
            HccFloatJxlCodec(abs_error=1e-9, rel_error=1e-3, range_error=1e-4)

    def test_zarr_roundtrip_time_level_cells(self):
        rng = np.random.default_rng(30)
        data = np.stack([humidity_levels(rng, n_levels=25, delta=4) for _ in range(3)])
        data[1, 20, ::9] = np.nan
        codec = HccFloatJxlCodec(
            abs_error=1e-12, range_error=float_jxl.RANGE_ERROR_16BIT
        )

        store = zarr.storage.MemoryStore()
        z = zarr.create_array(
            store,
            shape=data.shape,
            chunks=(3, 5, 4**4),
            dtype="float32",
            fill_value=float("nan"),
            serializer=codec,
            compressors=None,
            dimension_names=["time", "pressure", "cells"],
        )
        z[:] = data

        reopened = zarr.open_array(store, mode="r")
        assert_rows_within_range_bound(
            reopened[:], data, 1e-12, float_jxl.RANGE_ERROR_16BIT
        )
        metadata = json.loads(store._store_dict["zarr.json"].to_bytes())
        assert metadata["codecs"] == [codec.to_dict()]


def test_range_step_overflow_falls_back_to_exact():
    cells = np.array([-1e308, 0.0, 1e308, 0.0])
    restored = float_jxl.decode(
        float_jxl.encode(
            cells, abs_error=1e-12, range_error=float_jxl.RANGE_ERROR_16BIT
        )
    )
    np.testing.assert_array_equal(restored, cells)


def test_range_rounding_at_dtype_maximum_stays_finite():
    top = np.finfo("float32").max
    cells = np.array([0.0, top, top, 0.0], dtype="float32")
    restored = float_jxl.decode(
        float_jxl.encode(cells, abs_error=1e-12, range_error=0.3)
    )
    assert np.isfinite(restored).all()
    assert np.isfinite(
        float_jxl.error_bound(cells, abs_error=1e-12, range_error=0.3)
    ).all()
    assert_rows_within_range_bound(restored, cells, 1e-12, 0.3)
