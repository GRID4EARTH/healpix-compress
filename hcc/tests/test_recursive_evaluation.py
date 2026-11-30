import io

import numpy as np
import pytest

from hcc.compression import uint16_jxl_pyramid as production
from hcc.evaluation import recursive

pytest.importorskip("imagecodecs")


@pytest.mark.parametrize("kind", ["constant", "smooth", "noise", "edge", "holes", "one", "missing"])
def test_levels_masks_and_independent_error_bounds(kind):
    cells = np.linspace(0.1, 0.4, 256)
    if kind == "constant":
        cells[:] = 0.2
    elif kind == "noise":
        cells = np.random.default_rng(36).uniform(0, 0.5, 256)
    elif kind == "edge":
        cells[128:] = 0.8
    elif kind == "holes":
        cells[::5] = np.nan
    elif kind == "one":
        cells[:] = np.nan
        cells[13] = 0.3
    elif kind == "missing":
        cells[:] = np.nan
    stream = recursive.encode(cells, coarse_depth=1, relative_step=0, min_step=4, effort=1)
    reference = {4: cells}
    # Separate, direct Python aggregation reference, deliberately independent
    # from the vectorized prototype implementation.
    for level in (3, 2, 1):
        parents = []
        for children in reference[level + 1].reshape(-1, 4):
            finite = [float(x) for x in children if np.isfinite(x)]
            parents.append(sum(finite) / len(finite) if finite else np.nan)
        reference[level] = np.array(parents)
    previous_read = 0
    for level in (1, 2, 3, 4):
        source = io.BytesIO(stream)
        restored, read = recursive.decode(source, target_depth=level)
        assert read == source.tell()
        assert read > previous_read
        previous_read = read
        expected = reference[level]
        assert restored.shape == expected.shape
        np.testing.assert_array_equal(np.isfinite(restored), np.isfinite(expected))
        valid = np.isfinite(expected)
        bound = 0.5 / 10000 if level == 1 else 4 / 20000
        assert np.all(np.abs(restored[valid] - expected[valid]) <= bound + 1e-12)
    assert previous_read == len(stream)


def test_prefix_read_does_not_require_finer_frames():
    stream = recursive.encode(np.linspace(0.1, 0.3, 256), coarse_depth=1, effort=1)
    expected, length = recursive.decode(stream, target_depth=1)
    actual, read = recursive.decode(stream[:length], target_depth=1)
    np.testing.assert_array_equal(actual, expected)
    assert read == length
    with pytest.raises(ValueError, match="Truncated"):
        recursive.decode(stream[:length])


@pytest.mark.parametrize("damage", ["version", "truncate", "checksum", "trailing"])
def test_reject_corrupted_stream(damage):
    stream = recursive.encode(np.linspace(0.1, 0.3, 64), coarse_depth=1, effort=1)
    if damage == "version":
        stream = stream[:4] + b"\xff" + stream[5:]
    elif damage == "truncate":
        stream = stream[:-1]
    elif damage == "checksum":
        stream = stream[:-1] + bytes([stream[-1] ^ 1])
    else:
        stream += b"extra"
    with pytest.raises(ValueError):
        recursive.decode(stream)


def test_does_not_change_or_accept_production_stream():
    cells = np.linspace(0.1, 0.3, 64)
    stream = production.encode(cells, relative_step=0, effort=1)
    before = production.decode(stream)
    recursive.encode(cells, coarse_depth=1, effort=1)
    np.testing.assert_array_equal(production.decode(stream), before)
    with pytest.raises(ValueError, match="Unsupported"):
        recursive.decode(stream)


def test_reject_unrepresentable_detail_instead_of_clipping():
    cells = np.array([1e8, -1e8, 1e8, -1e8] * 16)
    with pytest.raises(ValueError, match="without clipping"):
        recursive.encode(cells, coarse_depth=1, relative_step=0, min_step=1, effort=1)


@pytest.mark.parametrize("value", [0.2, np.nan])
def test_one_cell_base_and_existing_single_layer_decode(value):
    from hcc.compression import uint16_jxl as single

    cells = np.array([value])
    actual = single.decode(single.encode(cells, effort=1), dtype="float64")
    assert actual.shape == (1,)
    np.testing.assert_allclose(actual, cells, atol=1e-15, equal_nan=True)
    stream = recursive.encode(np.full(16, value), coarse_depth=0, effort=1)
    base, _ = recursive.decode(stream, target_depth=0)
    assert base.shape == (1,)
    np.testing.assert_allclose(base, cells, atol=1e-15, equal_nan=True)


def test_report_counts_complete_product_and_each_level():
    from hcc.evaluation.recursive_report import evaluate

    report = evaluate(
        np.linspace(0.1, 0.3, 64), coarse_depth=0, q=10000, offset=-1000, relative_step=0, effort=1
    )
    assert [row["depth"] for row in report["experimental_levels"]] == [0, 1, 2, 3]
    assert (
        report["experimental_levels"][-1]["bytes_read"] == report["experimental_bytes_all_levels"]
    )
    independent = report["independent_single_layers"]
    assert report["independent_single_bytes_all_levels"] == sum(row["bytes"] for row in independent)
    assert report["production_pyramid_plus_coarse_single_bytes"] == (
        report["production_finest_pyramid"]["bytes"] + sum(row["bytes"] for row in independent[:-1])
    )
