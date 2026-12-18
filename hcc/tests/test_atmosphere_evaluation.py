import json

import numpy as np
import pytest
import zarr

from hcc.compression import float_jxl
from hcc.compression.zorder import flatten_tile
from hcc.evaluation import atmosphere

pytest.importorskip("imagecodecs")

LEVEL = 4  # 12 * 4**4 cells, small enough for a test
ROW = 4**3


def synthetic(rng, shape_lead, *, mean, amplitude, positive=False):
    """Smooth nested fields of 12 faces, shape (*shape_lead, 12 * 4**LEVEL)."""
    n = 2**LEVEL
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    out = np.empty((*shape_lead, 12 * n * n), dtype="float32")
    for index in np.ndindex(*shape_lead):
        faces = [
            flatten_tile(
                np.sin(xx / 3.0 + rng.uniform(0, 6)) * np.cos(yy / 4.0)
                + 0.1 * rng.standard_normal((n, n))
            )
            for _ in range(12)
        ]
        field = np.concatenate(faces)
        out[index] = mean + amplitude * (
            np.clip(field, 0, None) ** 2 if positive else field
        )
    return out


def test_packing_step_and_rounding():
    assert atmosphere.packing_step(-10, 0) == 2.0**-10
    assert atmosphere.packing_step(3, 2) == pytest.approx(0.08)
    assert atmosphere.round_down_125(0.0037) == 0.002
    assert atmosphere.round_down_125(0.005) == 0.005
    assert atmosphere.round_down_125(7.0) == 5.0
    assert atmosphere.round_down_125(1.0) == 1.0
    with pytest.raises(ValueError):
        atmosphere.round_down_125(0.0)


def test_bound_table():
    steps = {
        "t": {500.0: [2.0**-6, 2.0**-7], 850.0: [2.0**-6]},
        "q": {50.0: [2.0**-40], 1000.0: [2.0**-22]},
        "2t": {None: [2.0**-5]},
    }

    table = atmosphere.bound_table(steps)

    assert table["t"] == {
        "kind": "scalar",
        "abs_error": atmosphere.round_down_125(2.0**-8),
        "packing_step_min": 2.0**-7,
        "packing_step_max": 2.0**-6,
    }
    assert table["q"]["kind"] == "profile"
    assert table["q"]["range_error"] == float_jxl.RANGE_ERROR_16BIT
    assert table["2t"]["kind"] == "scalar"


@pytest.mark.parametrize(
    ("entry", "mean", "amplitude", "positive"),
    [
        ({"kind": "scalar", "abs_error": 0.01}, 250.0, 20.0, False),
        ({"kind": "positive", "abs_error": 1e-7, "rel_error": 0.01}, 0.0, 1e-3, True),
        (
            {
                "kind": "profile",
                "abs_error": 1e-12,
                "range_error": float_jxl.RANGE_ERROR_16BIT,
            },
            0.01,
            0.005,
            False,
        ),
    ],
)
def test_evaluate_variable(entry, mean, amplitude, positive):
    rng = np.random.default_rng(0)
    values = synthetic(rng, (2, 2), mean=mean, amplitude=amplitude, positive=positive)
    values[0, 1, ::11] = np.nan

    results = atmosphere.evaluate_variable(values, entry, row_cells=ROW)

    by_label = {r["candidate"]: r for r in results}
    assert set(by_label) >= {
        "zarr default (zstd)",
        "blosc zstd-5 shuffle",
        "hcc-float-jxl",
        "hcc-float-jxl, bound x4",
    }
    for r in results:
        assert r["nan_mask_identical"]
        assert r["stored_bytes"] > 0 and r["ratio"] > 0
    for label in (
        "zarr default (zstd)",
        "blosc zstd-5 shuffle",
        "blosc zstd-5 bitshuffle",
    ):
        assert by_label[label]["max_error"] == 0
    lossy = by_label["hcc-float-jxl"]
    assert lossy["max_error_over_bound"] <= 1.0
    assert lossy["rows"] == 2 * 2 * 12 * 4**LEVEL // ROW
    assert by_label["hcc-float-jxl, bound x4"]["max_error_over_bound"] <= 4.0
    if positive:
        assert lossy["zeros_kept"]


def test_command_line(tmp_path):
    rng = np.random.default_rng(1)
    group = zarr.open_group(tmp_path / "day.zarr", mode="w")
    group.create_array(
        "t", data=synthetic(rng, (2, 2), mean=250.0, amplitude=20.0), chunks=(2, 2, ROW)
    )
    group.create_array(
        "tp",
        data=synthetic(rng, (2,), mean=0.0, amplitude=1e-3, positive=True),
        chunks=(2, ROW),
    )
    bounds = {
        "t": {"kind": "scalar", "abs_error": 0.01},
        "tp": {"kind": "positive", "abs_error": 1e-7, "rel_error": 0.01},
    }
    (tmp_path / "bounds.json").write_text(json.dumps(bounds))

    atmosphere.main(
        [
            str(tmp_path / "day.zarr"),
            "--bounds",
            str(tmp_path / "bounds.json"),
            "--row-cells",
            str(ROW),
            "--times",
            "0:2",
            "--output",
            str(tmp_path / "report.json"),
        ]
    )

    report = json.loads((tmp_path / "report.json").read_text())
    assert set(report["variables"]) == {"t", "tp"}
    assert set(report["totals"]["hcc-float-jxl"]) == {
        "raw_bytes",
        "stored_bytes",
        "ratio",
        "reaches_2",
    }
    assert "healpix-compress" in report["versions"]
    assert len(report["input_metadata_sha256"]) == 64


def test_spectrum_summary():
    pytest.importorskip("healpy")
    rng = np.random.default_rng(2)
    original = synthetic(rng, (), mean=250.0, amplitude=20.0).astype("float64")
    restored = original + 1e-4 * rng.standard_normal(original.shape)

    summary = atmosphere.spectrum_summary(original, restored)

    assert summary["lmax"] == 3 * 2**LEVEL - 1
    assert summary["max_relative_spectrum_change"] < 0.1


def test_spectrum_summary_without_healpy_or_with_nan():
    values = np.zeros(12 * 4**LEVEL)
    values[0] = np.nan

    assert atmosphere.spectrum_summary(values, values) is None


def test_allowed_error_follows_the_codec_rows():
    from hcc.codecs.float_jxl import HccFloatJxlCodec

    codec = HccFloatJxlCodec(abs_error=1e-12, range_error=0.25)
    values = np.concatenate([np.linspace(0, 1, 16), np.linspace(0, 100, 16)])
    bound = atmosphere.allowed_error(values, codec, row_cells=16)
    assert bound[:16].max() < 1.0 < bound[16:].min()


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (
            {"kind": "positive", "abs_error": 1e-7, "rel_error": 0.01},
            (4e-7, 0.04, 0.0),
        ),
        ({"kind": "profile", "abs_error": 1e-12}, None),
    ],
)
def test_coarse_candidate_scales_every_component(entry, expected):
    from hcc.codecs.float_jxl import lookup_preset

    labels = dict(atmosphere.candidates(entry))
    fine = lookup_preset(entry["kind"], **{k: v for k, v in entry.items() if k != "kind"})[0]
    coarse = labels["hcc-float-jxl, bound x4"]["serializer"]
    if expected is None:
        expected = (4 * fine.abs_error, 0.0, min(4 * fine.range_error, 0.5))
    assert (coarse.abs_error, coarse.rel_error, coarse.range_error) == pytest.approx(
        expected
    )


def test_all_nan_values_give_a_json_ratio():
    values = np.full((2, 16), np.nan, dtype="float32")
    [codec] = atmosphere.candidates({"kind": "scalar", "abs_error": 0.1})[3:4]
    result = atmosphere.measure(values, "hcc", codec[1], chunks=(1, 16))
    result.pop("_restored")
    assert result["max_error_over_bound"] is None
    json.dumps(result, allow_nan=False)
