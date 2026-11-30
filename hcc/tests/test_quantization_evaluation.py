import numpy as np
import pytest

from hcc.compression import uint16_jxl as single
from hcc.evaluation.quantization import errors, measure

pytest.importorskip("imagecodecs")


@pytest.mark.parametrize("size", [16, 256, 4096])
@pytest.mark.parametrize("step", [1, 4, 16])
def test_signed_fixed_step_bound_with_distinct_row_masks(size, step):
    rng = np.random.default_rng(50)
    cells = rng.uniform(-10, 10, (3, size)).astype("float32")
    cells[0, ::3] = np.nan
    cells[1, :] = np.nan
    cells[2, -1] = np.nan
    report = measure(
        cells, q=100, offset=-32768, step=step, codec="hcc-uint16-jxl", effort=1, repeats=1
    )
    # Independent nearest-grid bound, including a rounding allowance.
    assert report["max_error"] <= step / 200 + 2e-6
    assert report["rms_error"] <= report["max_error"]
    assert abs(report["bias"]) <= report["max_error"]
    assert report["finite_count"] == np.isfinite(cells).sum()
    assert report["bytes"] > 0


@pytest.mark.parametrize("policy", ["warn", "raise", "clip"])
def test_range_endpoints_and_negative_mapping(policy):
    q, offset = 100, -32768
    low, high = single.value_range(quantification_value=q, add_offset=offset)
    values = np.array([low - 0.02, low, -1, 0, high, high + 0.02, np.nan])
    kwargs = dict(quantification_value=q, add_offset=offset, out_of_range=policy)
    if policy == "raise":
        with pytest.raises(ValueError, match="outside"):
            single.quantize(values, **kwargs)
        return
    if policy == "warn":
        with pytest.warns(single.OutOfRangeWarning, match="2 of 6"):
            actual = single.quantize(values, **kwargs)
    else:
        actual = single.quantize(values, **kwargs)
    np.testing.assert_array_equal(actual, [1, 1, 32668, 32768, 65535, 65535, 0])


@pytest.mark.parametrize("codec", ["hcc-uint16-jxl", "hcc-uint16-jxl-pyramid"])
def test_measure_all_missing_and_sparse(codec):
    cells = np.full((2, 64), np.nan)
    report = measure(cells, q=10000, offset=-1000, step=1, codec=codec, effort=1, repeats=1)
    assert report["max_error"] is None
    cells[1, 1] = 0.1234
    report = measure(cells, q=10000, offset=-1000, step=1, codec=codec, effort=1, repeats=1)
    assert report["finite_count"] == 1


def test_score_independent_numbers_and_mask_rejection():
    report = errors(np.array([1, 2, np.nan]), np.array([2, 0, np.nan]))
    assert report["max_error"] == 2
    assert report["rms_error"] == np.sqrt(2.5)
    assert report["bias"] == -0.5
    with pytest.raises(ValueError, match="mask"):
        errors(np.array([np.nan]), np.array([0.0]))


def test_measure_rejects_overflow_instead_of_reporting_clipped_accuracy():
    with pytest.raises(ValueError, match="outside"):
        measure(
            np.full(64, -5.0),
            q=10000,
            offset=-1000,
            step=1,
            codec="hcc-uint16-jxl",
            effort=1,
            repeats=1,
        )


def test_float32_offset_arithmetic_does_not_cross_nearest_grid_boundary():
    # Large offsets exposed premature float32 intermediate rounding.
    # Compute the intended nearest integer from the exact input values.
    cells = np.random.default_rng(50).uniform(-10, 10, (3, 256)).astype("float32")
    expected = np.rint(cells.astype("float64") * 100 + 32768).astype("uint16")
    actual = single.quantize(
        cells, quantification_value=100, add_offset=-32768, out_of_range="raise"
    )
    np.testing.assert_array_equal(actual, expected)
