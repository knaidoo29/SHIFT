# Changelog

This changelog documents changes from version **1.3.0** onwards. Changes in
earlier versions are not included and will not be backfilled.

Record future changes under **Unreleased**, then move them into a versioned
section when publishing a release.

## Unreleased

## 1.3.0

### Added

- Persistent MPI communication send buffers for distributed 2D/3D FFT, DST,
  DCT and real FFT transforms. Each MPI instance retains one capacity-based
  workspace shared across shapes, dtypes and transform directions, preserving
  the send address across requests that fit its capacity. This avoids repeated
  send-buffer allocations during compatible transforms.
- Buffer-cache configuration through `MPI(cache_send_buffers=...,
  max_send_buffer_bytes=...)` and
  `mpi.configure_send_workspace(cache=..., max_bytes=...)`. Caching is enabled
  by default without a byte limit; requests above a configured per-rank limit
  use temporary send memory.
- Explicit buffer release through `mpi.release_send_workspace()`, retained-memory
  reporting through `mpi.send_workspace_nbytes`, and scoped buffer borrowing
  through `mpi.send_workspace(shape, dtype)`.
- Workspace guards that reject overlapping or nested borrowing and prevent
  release or configuration while a buffer is in use.
- Serial real-to-complex FFTs and inverse transforms in 1D, 2D and 3D, plus
  distributed equivalents in 2D and 3D. Inverse transforms require the original
  real-space grid dimensions to support odd and even lengths.
- Matching `kgrid*_rfft` and `mpi_kgrid*_rfft` angular Fourier-mode grids for
  half-spectrum layouts, with configurable floating precision.
- A standalone MPI benchmark comparing cached and uncached FFT, real FFT, DST
  and DCT execution, including first-call and steady-state timings, communication
  time, redistribution overhead and retained workspace memory.
- Documentation and regression tests for real-FFT layouts, normalisation,
  Nyquist conventions, workspace ownership and memory management. CI checks
  docstring parameter consistency and enforces 100% statement and branch
  coverage within the existing configured library scope.

### Changed

- Equal and unequal 2D/3D slab redistributions pack directly into reusable send
  memory using the existing `Alltoall` and `Alltoallv` paths. Receive arrays
  remain independently allocated to preserve previously returned fields.
- Single-rank redistribution returns an independent copy without allocating a
  communication workspace. Transform inputs remain unchanged.
- Equal-slab backward redistribution copies input data into the stable send
  workspace. This adds a local packing copy whose performance trade-off should
  be measured for the target workload.
- Distributed real FFTs shorten the final axis before redistribution, reducing
  Fourier storage and communication payloads to the half-spectrum size.
