What's new
==========

0.6.0 (2026-12-21)
------------------

New features
~~~~~~~~~~~~

- ``hcc-float-jxl``: a serializer for float32 and float64 fields configured
  by the error a user accepts. Every finite value comes back within
  ``abs_error + rel_error * |x|``; NaN and infinities come back exactly; a
  row that cannot meet the bound is stored losslessly, never clipped. Rows
  (one parent cell at one time and level) are stored as 16-bit integers with
  lossless JPEG XL, each with its own offset (:issue:`56`).
- ``range_error``: a bound that follows each row's range, the way 16-bit
  packing follows each field's; one setting then serves fields such as
  specific humidity on every pressure level (:issue:`58`).
- Presets by kind of field, ``hcc.preset("hcc-float-jxl", kind, **bound)``,
  and ``hcc.error_bound`` to record an array's bound as the variable
  attribute ``hcc_error_bound`` (:issue:`60`).
- ``python -m hcc.evaluation.atmosphere``: errors, size, speed and spectrum
  of ``hcc-float-jxl`` against lossless codecs on a Zarr group (:issue:`61`).
- ``HccDctCodec(component_codecs=...)``: optional codec pipelines for the
  ``mean``, ``scale``, ``quantization`` and ``positions`` components. The
  default (``None``) writes the same metadata and bytes as before
  (:issue:`15`).
- ``hcc.evaluation.quantization`` and ``hcc.evaluation.recursive``: measure
  the quantization error of ``hcc-uint16-jxl`` and the cost of a recursive
  pyramid layout; the production format does not change (:issue:`50`,
  :issue:`36`).
- CI builds and tests a Linux x86_64 abi3 wheel of the native extension
  (manylinux2014, Python 3.11 or later). It is a workflow artifact, not
  published on PyPI (:issue:`44`).

Changes
~~~~~~~

- ``hcc-uint16-jxl``: float32 input is promoted to float64 before scaling,
  so every value goes to its nearest integer step; float32 arithmetic could
  pick the neighbouring step at a half-step boundary (:issue:`50`).
- ``hcc-uint16-jxl``: decoding a single-cell tile no longer fails
  (:issue:`36`).
- ``hcc-decompose`` and ``hcc-dct`` refuse chunks other than one nested
  parent cell, and NaN, with a clear error; ``hcc-grad-dct`` and
  ``hcc-grad-dwt`` are refused on their own. Writes that produced wrong data
  now fail (:issue:`62`).

Compatibility
~~~~~~~~~~~~~

- Stores written with 0.5.0 or earlier read unchanged.
- An ``hcc-dct`` array written with ``component_codecs`` set needs 0.6.0 or
  later; without it, the bytes are those of 0.5.0.
- Stores written with ``hcc-float-jxl`` need healpix-compress 0.6.0 or later
  with the ``jpegxl`` extra; earlier versions refuse to open them (unknown
  codec) rather than return wrong values.
