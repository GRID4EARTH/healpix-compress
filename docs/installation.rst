Installation
============

healpix-compress needs Python 3.11 or later and zarr 3. Install it from PyPI:

.. code-block:: bash

   pip install healpix-compress

Optional dependencies
---------------------

Some codecs need an extra package:

``jpegxl``
    `imagecodecs <https://github.com/cgohlke/imagecodecs>`_, for the lossless
    JPEG XL serializers (``hcc-uint16-jxl`` and ``hcc-uint16-jxl-pyramid``).

``wavelets``
    `PyWavelets <https://pywavelets.readthedocs.io>`_, for ``hcc-grad-dwt``.

.. code-block:: bash

   pip install "healpix-compress[jpegxl,wavelets]"

Native kernels
--------------

The pyramid serializer can run on optional native kernels, the
``healpix-compress-native`` package in ``rust/``. Building it needs a Rust
toolchain; from a clone of the repository:

.. code-block:: bash

   pip install ./rust

The codec uses the native kernels when they are installed, unless the
environment variable ``HCC_NATIVE`` is ``0``. See :doc:`caveats` for when the
native kernels and the Python implementation give the same cells.

From source
-----------

.. code-block:: bash

   git clone https://github.com/GRID4EARTH/healpix-compress
   cd healpix-compress
   pip install -e ".[jpegxl,wavelets]"

CI wheel artifacts
------------------

The Native wheels workflow builds a manylinux2014 x86_64 wheel using the
CPython 3.11 stable ABI (Python >= 3.11). Each build installs the wheel in a
fresh environment, verifies native dispatch and ``HCC_NATIVE=0``, and runs
the codec tests without Rust on PATH. Download the wheel artifact from a
successful workflow run and install the wheel with pip. Windows, macOS and
other architectures still require a source build and are not wheel targets.

The native distribution keeps its independent version in ``rust/Cargo.toml``
(currently 0.1.0). These artifacts are not published to PyPI. Synchronizing
versions, registering a publisher and publishing releases remain separate
release-policy decisions. Numerical guarantees are described in :doc:`caveats`.
