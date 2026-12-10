Real-to-complex Fourier transforms
==================================

SHIFT provides real FFTs that retain only the independent half-spectrum of a
real field. The last axis has length ``N // 2 + 1`` in Fourier space; other
axes retain their full lengths. This reduces Fourier storage and MPI payloads
without first constructing a full complex spectrum.

Serial transforms and angular modes
-----------------------------------

Use ``rfft1D``/``irfft1D``, ``rfft2D``/``irfft2D`` or
``rfft3D``/``irfft3D``. For example::

    import numpy as np
    from shift import cart

    ngrid = [32, 24, 17]
    boxsize = [100.0, 80.0, 60.0]
    field = np.random.default_rng(42).normal(size=ngrid).astype(np.float32)
    modes = cart.rfft3D(field, boxsize)
    kx, ky, kz = cart.kgrid3D_rfft(boxsize, ngrid, dtype=np.float32)
    reconstructed = cart.irfft3D(modes, boxsize, ngrid)
    # modes and each k grid have shape (32, 24, 9).

Inverse transforms require the original real-space ``ngrid``. A half-spectrum
length alone cannot distinguish an odd real-space length from an even one.
A scalar ``ngrid`` denotes a square/cube, while a sequence describes each axis.
For serial forward transforms the input shape supplies the grid dimensions.
``rfft1D`` and ``irfft1D`` also accept ``axis`` for batched transforms;
``ngrid`` in the inverse is the original length of that axis.

``boxsize`` is a scalar physical side length, or one length per axis for 2D/3D.
For a rectangular grid with scalar ``boxsize``, each axis has the same physical
extent and its own spacing ``dx_i = boxsize / N_i``. The forward normalisation
is ``prod(dx_i) / (2*pi)**(ndim/2)``, and the inverse undoes it. Float32 inputs
produce complex64 spectra and float32 reconstructions; float64 inputs produce
complex128 and float64 respectively. Complex forward inputs are rejected.
Inputs and previously returned arrays are preserved.

For rectangular grids, compare amplitudes against SciPy with the scaling above
or the existing distributed full FFT. Some existing serial full-FFT wrappers
have legacy spacing inconsistencies for rectangular shapes; the new real FFTs
use each axis's original length consistently.

``kgrid1D_rfft``, ``kgrid2D_rfft`` and ``kgrid3D_rfft`` accept the original
real-space grid size. Like the existing ``kgrid`` helpers, they return angular
wavenumbers (multiples of ``2*pi / boxsize``), with optional floating ``dtype``.
The final axis contains non-negative frequencies. For even lengths its Nyquist
mode is positive, while full axes follow signed FFT ordering, including a
negative Nyquist mode. For odd lengths there is no Nyquist endpoint.

MPI transforms and modes
------------------------

MPI real FFTs use the same input x slabs as the full complex FFT routines::

    from shift import cart, mpiutils

    mpi = mpiutils.MPI()
    # field_local has this rank's real-space x slab, e.g. (nx_local, Ny, Nz).
    modes_local = cart.mpi_rfft3D(field_local, boxsize, ngrid, mpi)
    kx, ky, kz = cart.mpi_kgrid3D_rfft(boxsize, ngrid, mpi, dtype=np.float32)
    field_back = cart.mpi_irfft3D(modes_local, boxsize, ngrid, mpi)

Every transform uses one redistribution. The last-axis real FFT happens before
the forward redistribution, so only half-spectrum data is packed and exchanged.
The inverse reverses those operations, expanding to real data after the backward
redistribution. The persistent send workspace, its memory controls and output
ownership rules remain as described in :doc:`mpi_workspaces`.

For original global dimensions ``[Nx, Ny]`` or ``[Nx, Ny, Nz]``:

* ``mpi_rfft2D`` maps ``(nx_local, Ny)`` to ``(Nx, ny_half_local)``. Ranks split
  ``Ny // 2 + 1`` in Fourier space, rather than ``Ny``.
* ``mpi_rfft3D`` maps ``(nx_local, Ny, Nz)`` to
  ``(Nx, ny_local, Nz // 2 + 1)``. Ranks split the full ``Ny`` axis.
* ``mpi_irfft2D`` and ``mpi_irfft3D`` return the original real-space x slabs.

``mpi_kgrid2D_rfft`` and ``mpi_kgrid3D_rfft`` return local mode grids matching
those exact output layouts. They allocate only local grids, using global 1D
axes. ``mpi_kgrid1D_rfft`` returns a rank's slice of the non-negative 1D modes,
useful as the y-mode vector of a 2D half-spectrum. There is no distributed
1D transform, as with the existing MPI FFT API.

Equal reduced slabs use ``Alltoall``; unequal reduced slabs use ``Alltoallv``.
Even if the real grid divides evenly over ranks, its half-spectrum may require
unequal slabs. Empty slabs are supported, but more ranks than available slabs
will not provide useful scaling. Single-rank calls allocate no send workspace.

For a 1536 cubed float32 field the Fourier shape is ``(1536, 1536, 769)``.
A complex64 send workspace for that shape uses approximately 14.5 GB globally
with equal slabs, roughly half the full-complex workspace. Retention is based
on byte capacity: an MPI instance that previously transformed a full spectrum
keeps that larger capacity. Call ``mpi.release_send_workspace()`` before
measuring real FFT memory requirements separately.

Half-spectrum operations
------------------------

Fourier-space edits must preserve the Hermitian symmetry needed for a real
inverse, including the boundary planes. Use the matching real-FFT mode grids
rather than full ``kgrid`` arrays. The zero and even-length Nyquist modes have
special symmetry constraints; for example, odd derivatives conventionally
zero the differentiated axis's Nyquist plane.

When computing full-spectrum sums or power from a half-spectrum, interior
last-axis frequencies count twice. The zero plane and the even-length Nyquist
plane count once. Existing power-spectrum, convolution and multiplication
helpers continue to use their existing full FFT paths; these new APIs do not
change those helpers.
