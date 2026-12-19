Choosing an error bound
=======================

``hcc-float-jxl`` is configured by the error a user accepts. Every finite
value comes back within

.. math::

   |x' - x| \le a + r\,|x| + f\,S

with :math:`a` the ``abs_error``, :math:`r` the ``rel_error``, :math:`f` the
``range_error`` and :math:`S` the span of the value's row: the
:math:`4^\delta` cells of one parent cell at one time and level. NaN and
infinities come back exactly. A row that cannot meet the bound is stored
losslessly; nothing is clipped.

Presets by kind of field
------------------------

:func:`hcc.preset` builds the serializer for a kind of field. The bound value
is always given by the caller: it belongs to the variable, not to this
package.

.. list-table::
   :header-rows: 1

   * - Kind
     - For
     - Bound
     - Arguments
   * - ``scalar``
     - temperature, pressure, geopotential
     - :math:`a`
     - ``abs_error``
   * - ``wind``
     - wind components
     - :math:`a`
     - ``abs_error``
   * - ``fraction``
     - cloud cover, sea-ice fraction
     - :math:`a`
     - ``abs_error``
   * - ``masked``
     - SST, soil, sea ice (with NaN)
     - :math:`a`
     - ``abs_error``
   * - ``positive``
     - precipitation, cloud water
     - :math:`a + r|x|`
     - ``abs_error``, ``rel_error``
   * - ``profile``
     - specific humidity across levels
     - :math:`a + fS`
     - ``abs_error`` (a floor), ``range_error`` (16-bit lattice by default)

.. code-block:: python

   import hcc

   [serializer] = hcc.preset("hcc-float-jxl", "scalar", abs_error=0.01)
   [humidity] = hcc.preset("hcc-float-jxl", "profile", abs_error=1e-12)

Decoded fractions may leave [0, 1] by up to ``abs_error``. In the ``profile``
kind, the rounding to float32 (float32 epsilon times the row's largest
magnitude)
is allowed on top of the bound, as for 16-bit packed values decoded to
float32.

A rule for reanalysis data
--------------------------

For data that come from 16-bit packed GRIB messages, ``abs_error`` at most
half the smallest packing step :math:`2^E \cdot 10^{-D}` of the variable adds
no more error than the packing of the source. For variables whose range
changes by orders of magnitude between levels, the ``profile`` kind gives
every row a 16-bit lattice over its own span.

Chunks
------

* At level 8, one parent cell of :math:`4^6 = 4096` cells per chunk on the
  cell axis.
* The time and level chunk lengths do not change the size: rows are coded on
  their own.
* Coarser levels of a hierarchy: aggregate the original values, not decoded
  ones, and encode each level with its own bound. Levels 4 and coarser are
  small enough to store losslessly.

Recording the bound
-------------------

A codec cannot write attributes. :func:`hcc.error_bound` describes the bound
of an array's codecs, for the writer to store as the variable attribute
:data:`hcc.ERROR_BOUND_ATTRIBUTE` (``hcc_error_bound``):

.. code-block:: python

   array.attrs[hcc.ERROR_BOUND_ATTRIBUTE] = hcc.error_bound(array)

It returns ``None`` for lossless codecs.

Evaluating a bound
------------------

``python -m hcc.evaluation.atmosphere`` writes each variable of a Zarr group
with lossless codecs, with ``hcc-float-jxl`` at its bound and at four times
it, and with a 16-bit packing of the variable's range, and reports the
errors, the size, the speeds, the share of rows stored exactly and, with
``healpy`` installed, the change of the angular power spectrum. The bounds
come from a JSON table (``--bounds``) or from the packing of the source GRIB
messages (``--grib``, needs ``eccodes``; ``--bounds-output`` writes the
proposed table).
