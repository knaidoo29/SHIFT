# Changelog

This changelog documents changes from version **1.3.0** onwards. Changes in
earlier versions are not included and will not be backfilled.

Record future changes under **Unreleased**, then move them into a versioned
section when publishing a release.

## Unreleased

## 1.3.0

### Added

- Serial real-to-complex FFTs and inverse transforms in 1D, 2D and 3D, plus
  distributed equivalents in 2D and 3D. Inverse transforms require the original
  real-space grid dimensions to support odd and even lengths.
- Matching `kgrid*_rfft` and `mpi_kgrid*_rfft` angular Fourier-mode grids for
  half-spectrum layouts, with configurable floating precision.
- One reusable, capacity-based MPI send workspace per MPI instance, shared
  across transform families, shapes and dtypes. Users can release the workspace,
  disable retention or set a per-rank retained-memory limit.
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
- Equal-slab backward redistribution copies input data into the stable send
  workspace. This adds a local packing copy whose performance trade-off should
  be measured for the target workload.
- Distributed real FFTs shorten the final axis before redistribution, reducing
  Fourier storage and communication payloads to the half-spectrum size.
