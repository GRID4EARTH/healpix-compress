What's new
==========

0.6.0 (unreleased)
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

Changes
~~~~~~~

- ``hcc-decompose`` and ``hcc-dct`` refuse chunks other than one nested
  parent cell, and NaN, with a clear error; ``hcc-grad-dct`` and
  ``hcc-grad-dwt`` are refused on their own. Writes that produced wrong data
  now fail (:issue:`62`).

Compatibility
~~~~~~~~~~~~~

- Stores written with 0.5.0 or earlier read unchanged.
- Stores written with ``hcc-float-jxl`` need healpix-compress 0.6.0 or later
  with the ``jpegxl`` extra; earlier versions refuse to open them (unknown
  codec) rather than return wrong values.
