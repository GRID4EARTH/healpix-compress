API Reference — hcc
===================

.. currentmodule:: hcc

.. autosummary::
   :toctree: generated/

   preset
   error_bound

API Reference — grad_dct
========================

.. currentmodule:: hcc.compression.grad_dct

.. automodule:: hcc.compression.grad_dct
   :no-members:
   :no-undoc-members:

Public interface
----------------

Main entry points for compressing and decompressing HEALPix chunks.

.. autosummary::
   :toctree: generated/
   :nosignatures:
   :template: function.rst

   compress
   decompress
   compression_info

Low-level codec
---------------

Operate directly on 2-D ``float32`` tiles (no Z-order conversion).

.. autosummary::
   :toctree: generated/
   :nosignatures:
   :template: function.rst

   encode
   decode

Signal processing primitives
-----------------------------

Used internally by the encoder/decoder; exposed for testing and experimentation.

.. autosummary::
   :toctree: generated/
   :nosignatures:
   :template: function.rst

   block_mean_2x2
   downsample
   upsample
   local_std

API Reference — grad_dwt
========================

.. currentmodule:: hcc.compression.grad_dwt

.. automodule:: hcc.compression.grad_dwt
   :no-members:
   :no-undoc-members:

Needs PyWavelets (``healpix-compress[wavelets]``).

.. autosummary::
   :toctree: generated/
   :nosignatures:
   :template: function.rst

   compress
   decompress
   compression_info
   lookup_preset
   compress_residuals
   decompress_residuals
   dwt_forward
   dwt_inverse

Zarr codec
----------

.. currentmodule:: hcc.codecs.grad_dwt

.. autosummary::
   :toctree: generated/

   HccGradDwtCodec
   lookup_preset

API Reference — float_jxl
=========================

.. currentmodule:: hcc.compression.float_jxl

.. automodule:: hcc.compression.float_jxl
   :no-members:
   :no-undoc-members:

.. autosummary::
   :toctree: generated/
   :template: function.rst

   encode
   decode
   stream_info
   error_bound
   check_error_bound

Zarr serializer
---------------

.. currentmodule:: hcc.codecs.float_jxl

The codec id is ``hcc-float-jxl``.

.. autosummary::
   :toctree: generated/

   HccFloatJxlCodec
   lookup_preset

API Reference — uint16_jxl
==========================

.. currentmodule:: hcc.compression.uint16_jxl

.. automodule:: hcc.compression.uint16_jxl
   :no-members:
   :no-undoc-members:

A nested chunk rounded to 16-bit integers with a scale and an offset,
de-interleaved from Morton order and stored with lossless JPEG XL. Up to
0.4.x this module was ``hcc.compression.sentinel2`` (still importable,
deprecated).

.. autosummary::
   :toctree: generated/
   :template: function.rst

   quantize
   dequantize
   value_range
   from_cf
   encode
   decode
   check_chunk_shape
   check_rows_shape
   encode_rows
   decode_rows

Zarr serializer
---------------

.. currentmodule:: hcc.codecs.uint16_jxl

The codec id is ``hcc-uint16-jxl``; ``hcc-sentinel2``, its id up to 0.4.x,
stays registered so that existing stores open.

.. autosummary::
   :toctree: generated/

   HccUint16JxlCodec
   lookup_preset

API Reference — uint16_jxl_pyramid
==================================

.. currentmodule:: hcc.compression.uint16_jxl_pyramid

.. automodule:: hcc.compression.uint16_jxl_pyramid
   :no-members:
   :no-undoc-members:

Up to 0.4.x this module was ``hcc.compression.sentinel2_pyramid`` (still
importable, deprecated). A lossless parent level on the digital-number lattice and the children
predicted from it, with a quantised detail whose step follows the chunk.

.. autosummary::
   :toctree: generated/
   :template: function.rst

   encode
   decode
   stream_info

Zarr serializer
---------------

.. currentmodule:: hcc.codecs.uint16_jxl_pyramid

The codec id is ``hcc-uint16-jxl-pyramid``; ``hcc-sentinel2-pyramid``, its id
up to 0.4.x, stays registered so that existing stores open.

.. autosummary::
   :toctree: generated/

   HccUint16JxlPyramidCodec
   lookup_preset
