Things to know
==============

Native kernels: where they match the Python implementation
-----------------------------------------------------------

The pyramid serializer can run on the optional native kernels
(``healpix-compress-native``, built from ``rust/``). The decoder computes the
same prediction as the encoder, so both must sum in the same order. The
native kernels follow the summation order of numpy with OpenBLAS:

- on Linux x86_64 with numpy's OpenBLAS, the native kernels and the Python
  implementation give the same codestreams and the same decoded cells, bit
  for bit (checked on CI, with and without the native package);
- with another BLAS (Apple Accelerate, MKL, ...) numpy can sum in another
  order, so a chunk encoded on one platform and decoded on another may not
  give the same cells bit for bit.

Encode and decode with the same implementation on the same platform when
that matters. ``HCC_NATIVE=0`` turns the native kernels off.

Which versions read ``decoding_speed``
--------------------------------------

The default ``decoding_speed=2`` is not written to the array metadata, so
healpix-compress 0.3.x reads those stores. A store written with
``decoding_speed=0`` or ``1`` needs healpix-compress 0.4.0 or later: 0.3.x
raises a ``TypeError`` on the unknown key.

What each codec accepts
-----------------------

.. list-table::
   :header-rows: 1

   * - Codec
     - Chunks
     - NaN
   * - ``hcc-float-jxl``, ``hcc-uint16-jxl``, ``hcc-uint16-jxl-pyramid``
     - leading axes allowed; last axis of :math:`4^\delta` cells
     - kept
   * - ``hcc-decompose`` (with ``hcc-grad-dct`` or ``hcc-grad-dwt``), ``hcc-dct``
     - 1-D only, :math:`4^\delta` cells
     - refused when writing

The 1-D codecs refuse other chunks when the array is created, and refuse
NaN when a chunk is written: NaN did not read back as NaN. Reading stores
written before is unchanged. ``hcc-grad-dct`` and ``hcc-grad-dwt`` code the
residual of ``hcc-decompose`` and are refused on their own; use
:func:`hcc.preset`, which wraps them.
