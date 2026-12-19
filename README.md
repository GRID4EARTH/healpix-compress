# healpix-based chunk compression

This module contains compression algorithms and codecs to compress / uncompress chunks that are aligned with healpix cells.

The idea is that we can downscale the input chunk by a given amount of refinement levels using a simple aggregation (mean), then compute the residuals between input data and aggregation result, and apply a lossy compression algorithm to the residuals.

The result is multiple arrays (one array for the result of the aggregation, and at least one array of potentially different shape for the residuals), which for the zarr codec are converted to bytes and packed into a single binary blob.

## Parameters

The codec has two parameters:

- `delta`: how many refinement levels to average over. The averages will then have a refinement level of `original_level - delta`.
- `top_k`: how many parameters to keep. This is equivalent to a low-pass filter. The details depend on the actual compression algorithm.

## 16-bit integer data: `hcc-uint16-jxl`

Many products store a variable as unsigned or signed 16-bit integers with a scale and an offset. The `hcc-uint16-jxl` serializer stores a chunk the same way: the cells are rounded to 16-bit digital numbers, `DN = round(Q * x - O)` with `DN = 0` for no-data, de-interleaved into a square raster and compressed with lossless JPEG XL. Decoding restores the quantised values exactly, `x = (DN + O) / Q`; the rounding to the DN lattice is the only error, so data that were already stored as 16-bit integers with that scale and offset round-trip unchanged. The last axis of a chunk must have a power-of-four size (one nested parent cell); leading axes (time, band, ...) are allowed, each row being coded on its own.

`Q` is the number of steps per unit and `O` shifts the values into `[1, 65535]`: the codec holds values from `(1 + O) / Q` to `(65535 + O) / Q`. Finite values outside that range are clipped, with an `OutOfRangeWarning` by default (`out_of_range="raise"` raises instead, `out_of_range="clip"` stays silent). Data stored as floats, or packed with a scale that changes per field or per time step, would be rounded by this codec.

It needs the optional dependency `imagecodecs` (`pip install healpix-compress[jpegxl]`).

```python
import zarr
import hcc

z = root.create_array(
    "reflectance",
    data=data,
    fill_value=float("nan"),
    chunks=(4**10,),
    # steps of 1e-4 from -0.0999 to 6.4535: the codec's defaults, the "reflectance" preset
    serializer=hcc.codecs.uint16_jxl.HccUint16JxlCodec(
        quantification_value=10000.0, add_offset=-1000.0
    ),
    filters=None,
    compressors=None,
    dimension_names=["cells"],
)
```

A signed variable stored as `int16` with a scale of `0.01`, so from `-327.67` to `327.67`, takes `Q = 100` and `O = -32768`:

```python
serializer = hcc.codecs.uint16_jxl.HccUint16JxlCodec(
    quantification_value=100.0, add_offset=-32768.0
)
```

For packed integers `p` with a CF `scale_factor`, `add_offset` and `_FillValue`, `hcc.compression.uint16_jxl.from_cf` gives the `Q` and `O` that keep every valid `p` exactly (`DN = p + s`) and put the fill value on no-data: `Q = 1 / scale_factor` and `O = add_offset / scale_factor - s`, with `s = 0` for `uint16` with a fill value of `0`, `s = 1` for `uint16` with `65535`, `s = 32768` for `int16` with `-32768` and `s = 32769` for `int16` with `32767`. The codec holds 65535 values besides no-data, so the fill value must be one end of the type's range.

```python
from hcc.compression.uint16_jxl import from_cf

params = from_cf(0.0001, -0.1, dtype="uint16", fill_value=65535)
# {'quantification_value': 10000.0, 'add_offset': -1001.0}
serializer = hcc.codecs.uint16_jxl.HccUint16JxlCodec(**params)
```

### Two-layer variant: lossless parents, quantised children

`hcc-uint16-jxl-pyramid` keeps the parent level (the mean of each group of four children) lossless on the DN lattice, predicts the children from it with a least-squares filter over the 5 x 5 parent neighbourhood, and quantises the difference with a step proportional to that difference's standard deviation in the chunk (`relative_step`). Rough chunks get a coarse step and smooth chunks a fine one. For a 10 m reflectance band resampled with a point-spread-function kernel, `relative_step=0.36` (the `transfer-floor` preset) puts the error it adds on the native pixels at the error the transfer itself leaves there; `relative_step=0` keeps the children on the DN lattice. The same scale, offset and `out_of_range` apply to the parent means.

```python
serializer = hcc.codecs.uint16_jxl_pyramid.HccUint16JxlPyramidCodec(relative_step=0.36)
```

The JPEG XL layers are lossless, so `effort` and `decoding_speed` change the size and the speed of the chunks, not the decoded cells. On 10 m reflectance chunks at effort 7, the default `decoding_speed=2` makes the chunks about 3 % larger than `decoding_speed=0` (the only setting of earlier versions) for half the JPEG XL encoding and decoding times; `decoding_speed=1` keeps the size of `0` and saves about a third.

#### Size on a Sentinel-2 L2A band

Band B02 (490 nm, 10 m) of one whole Sentinel-2 L2A tile around Paris, France, at HEALPix level 20: 334.8 million cells of about 6.2 m. The cells lie in the level-7 cells 11175, 11181, 11184 to 11190, 11192 and 11193 (nested indexing, WGS84 ellipsoid). The array holds float64 bottom-of-atmosphere reflectances (digital numbers x 0.0001 - 0.1), in chunks of 262 144 cells (one level-11 cell each).

| Storage | Size (MB) |
|---|---|
| float64 under `bytes` + `zstd` (level 0) | 1276 |
| digital numbers (uint16) under `bytes` + `zstd` (level 0) | 428 |
| `hcc-uint16-jxl-pyramid` with `relative_step=0.57` | 157 |

#### Native kernels

The optional package in [`rust/`](rust/) (`healpix-compress-native`, module `hcc_native`, Rust and pyo3) runs everything but the JPEG XL and zlib streams and the least-squares fit natively, without holding the GIL. On Linux x86_64 with NumPy's OpenBLAS it gives the same codestreams and decoded cells as the Python reference, bit for bit (other BLAS implementations may differ by a few ULPs; see [caveats](docs/caveats.rst)); the codec uses it when it is installed, unless `HCC_NATIVE=0`. It is built with a Rust toolchain and maturin:

```bash
pip install ./rust
```

### Compatibility

Deprecated codec ids remain registered so that existing stores stay readable.
New examples and stores use `hcc-uint16-jxl` and `hcc-uint16-jxl-pyramid`.

## Floating-point data within an error bound: `hcc-float-jxl`

`hcc-float-jxl` stores float32 or float64 chunks so that every finite value comes back within a guaranteed bound, `|x' - x| <= abs_error + rel_error * |x|`; `NaN` and infinities come back exactly. There is no scale or offset to choose: each row (the cells of one nested parent cell, for each index of the leading axes such as time and pressure level) is rounded to a lattice set by the bound, with its own offset, de-interleaved into a square raster and stored as 16-bit integers with lossless JPEG XL.

- `rel_error=0` rounds the values themselves, with a step just under `2 * abs_error` (smooth scalars, wind components, fractions, masked fields).
- `rel_error>0` rounds `sign(x) * log(1 + |x| * rel_error / abs_error)`, so the error is about `abs_error` near zero and about `rel_error * |x|` far from it (precipitation, cloud water, fields that span several decades). Zero stays exactly zero.
- `range_error>0` adds `range_error * S` to the bound, `S` being the span (largest minus smallest finite value) of the row, so the step follows each row's range the way a 16-bit packing (GRIB simple packing, CF `scale_factor`) follows each field's. `hcc.compression.float_jxl.RANGE_ERROR_16BIT` puts every row on a 16-bit lattice over its span: one configuration then serves a variable whose range changes by orders of magnitude between pressure levels (specific humidity, cloud water), and no row gets a coarser step than a 16-bit packing of a field that contains it. In this mode the rounding to the array dtype (the dtype epsilon times the row's largest magnitude, at least one spacing there) is allowed on top of the bound, as for packed values decoded to float32; `abs_error` is a floor, e.g. `1e-12`. It cannot be combined with `rel_error`.

The encoder checks every cell against the bound in the array dtype. A row that does not fit (a span of more than 65 535 steps, infinities, or a bound finer than the float32 spacing) is stored exactly instead, its bytes shuffled and compressed with zlib; nothing is clipped. Each row stream carries the numbers needed to decode it. It needs `imagecodecs` (`pip install healpix-compress[jpegxl]`).

```python
from hcc.codecs.float_jxl import HccFloatJxlCodec

z = root.create_array(
    "t",
    shape=(24, 25, 12 * 4**8),        # (time, pressure, cells) at level 8
    chunks=(24, 1, 4**6),             # one level-2 parent cell per chunk row
    dtype="float32",
    fill_value=float("nan"),
    serializer=HccFloatJxlCodec(abs_error=0.01),
    compressors=None,
    dimension_names=["time", "pressure", "cells"],
)
```

## Wavelet residuals: `hcc-grad-dwt`

`hcc-grad-dwt` codes the residual of `hcc-decompose` with a multi-level 2-D wavelet transform: the approximation subband is kept lossless (float32), each detail subband is quantised to int8 or int16 with its own scale. It needs the optional dependency PyWavelets (`pip install healpix-compress[wavelets]`).

```python
from hcc.codecs.presets import preset

[serializer] = preset("hcc-grad-dwt", "medium")
```

## Usage of the zarr codec

### Direct use with `zarr-python`

To write the data:

```python
import zarr
import hcc

data = ...
chunks = ...

store = ...
root = zarr.api.synchronous.create_group(store, zarr_format=3)

z = root.create_array(
    "array1",
    data=data,
    fill_value=float("nan"),
    chunks=chunks,
    serializer=hcc.codecs.dct.HccDctCodec(delta=delta, top_k=top_k),
    filters=None,
    compressors=None,
    dimension_names=["cells"],
)

print(z[:])
```

To read the data back into memory, all we have to do is import the package:

```python
import zarr
import hcc

store = ...
root = zarr.open_group(store, mode="r")
z = root["z"]
print(z[:])
```

### Through `xarray`

Writing:

```python
import xarray as xr
import hcc

ds = ...
store = ...
chunks = ...

ds.to_zarr(
    store,
    encoding={
        "array1": {
            "serializer": {
                "name": "hcc-dct",
                "configuration": {"delta": delta, "top_k": top_k},
            },
            "chunks": chunks,
        }
    },
)
```

Reading:

```python
import xarray as xr
import hcc

ds = xr.open_dataset(store, engine="zarr", chunks={})
ds
```

## Evaluating float32 physical values

The 16-bit codecs quantize physical values; they do not store arbitrary
float32 values losslessly. For an unclipped single-layer mapping the nearest-grid
error is at most `1/(2*Q)` plus floating-point rounding. Scaling is performed in
float64, including for float32 inputs: this corrects offset-induced rounding
across half-DN boundaries (some boundary samples may now encode one DN differently).
The stored format and readers are unchanged. RMS `step/sqrt(12)` is a model for
uniformly distributed rounding errors, not a guaranteed dataset error.

Choose a scientific budget per variable before selecting a step. Reflectance
presets do not establish a radiance or temperature budget. Use `value_range`
and `out_of_range="raise"` to expose values that do not fit; an appropriate offset
can represent negatives, but any clipping needs explicit scientific justification.
Resampling error and subsequent compression error must be measured separately.

Evaluate real pre-codec nested chunks exported as a NumPy file:

```bash
python -m hcc.evaluation.quantization chunks.npy --quantification-value 10000 --add-offset -1000 --steps 1 4 16 32 --output evaluation.json
```

Optionally pass an externally approved `--max-error` in physical units. The
report includes masks, measured maximum/RMS error and bias, sizes, timings,
input hash and versions. Memory is Python-traced allocations only, excluding
native codec workspace and process RSS. Compare candidates at the same measured
error budget; equal nominal DN steps do not imply equal error for the two codecs.
No production defaults are selected by this offline evaluation tool.

## Experimental recursive evaluation

The offline `hcc.evaluation.recursive` prototype evaluates recursion for #36.
It is not registered as a production codec and does not replace existing
`hcc-uint16-jxl-pyramid` streams. Its private `HCRX` version 1 framing includes
mapping parameters, per-level frame lengths and checksums. Coarse requests read
only their required prefix; full reads reject truncation and trailing bytes.

Parents are finite-child means computed from original data, level by level.
The coarse base is lossless on the DN grid. Each finer level fits the existing
least-squares predictor to reconstructed parents, quantizes the detail, and
stores the mask explicitly. A detail range that does not fit is rejected rather
than clipped. With `relative_step=0`, the per-level detail error is at most half
`min_step/Q`, plus floating-point rounding. Coarse base error is at most half a
DN. Parent means are not defined as means of reconstructed children.

For Sentinel-2 10 m products, export real PSF output in nested order before
applying a serializer, with one chunk per row in a NumPy file. Use the product's
actual Q/O. Depth is relative to the chunk parent (for a level-11 parent,
level 14 is depth 3 and level 20 is depth 9). Run:

```bash
python -m hcc.evaluation.recursive_report chunks.npy --coarse-depth 3 --quantification-value 10000 --add-offset -1000 --output recursive-evaluation.json
```

The report compares the complete experimental stream with independent
single-layer streams at every level, and with the production finest-level
pyramid plus separately stored coarse single layers. It includes measured
errors and masks per level, total stream bytes, prefix bytes read and in-memory
encode/decode times. Container metadata and object-store overhead are excluded
for every candidate; remote I/O latency is not measured. Compare measured errors
against approved per-level budgets before drawing size conclusions. Adaptive
steps do not guarantee those budgets. The prototype currently uses Python
kernels, so performance is not a native-kernel comparison.

Real pre-codec Sentinel-2 chunks and approved budgets are still required for an
adoption decision. No default, production format, downstream reader, existing
store or publishing configuration is changed by this experiment. A one-cell
single-layer decode regression discovered while exercising the coarse base is
also fixed, preserving its documented one-dimensional output shape.
