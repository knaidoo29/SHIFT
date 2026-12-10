"""Run on all ranks together: MPI RFFTs and their matching mode grids."""

import numpy as np
import pytest
import scipy.fft as scfft

from shift import cart, mpiutils


def _shape(size, ndim, mode):
    if mode == 'scalar':
        return (4 * size,) * ndim
    if mode == 'empty':
        return (1, 1) + ((3,) if ndim == 3 else ())
    if mode.startswith('equal'):
        if ndim == 2:
            return (4 * size, 6 * size - (1 if mode == 'equal_odd' else 2))
        return (4 * size, 3 * size, 7 if mode == 'equal_odd' else 8)
    return (4 * size + 1, 6 * size if ndim == 2 else 3 * size + 1) + ((9,) if ndim == 3 else ())


@pytest.mark.parametrize('ndim', [2, 3])
@pytest.mark.parametrize('mode', ['equal_even', 'equal_odd', 'unequal', 'scalar', 'empty'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cache', [True, False])
def test_mpi_real_fft_and_modes(ndim, mode, dtype, cache):
    mpi = mpiutils.MPI(cache_send_buffers=cache)
    forward = getattr(cart, f'mpi_rfft{ndim}D')
    inverse = getattr(cart, f'mpi_irfft{ndim}D')
    kgrid = getattr(cart, f'mpi_kgrid{ndim}D_rfft')
    shape = _shape(mpi.size, ndim, mode)
    boxes = [3.0] * ndim if mode == 'scalar' else [2.0 + i for i in range(ndim)]
    boxsize = boxes[0] if mode == 'scalar' else boxes
    ngrid = shape[0] if mode == 'scalar' else shape
    half_shape = (*shape[:-1], shape[-1] // 2 + 1)
    x1, x2 = mpi.split(shape[0])
    y1, y2 = mpi.split(half_shape[1])
    local_y = (slice(None), slice(y1[mpi.rank], y2[mpi.rank]))
    tolerance = 5e-6 if dtype == np.float32 else 1e-11
    checks = []
    saved = []
    for seed in (4, 5):
        global_data = np.random.default_rng(seed).normal(size=shape).astype(dtype)
        original = global_data[x1[mpi.rank]:x2[mpi.rank]]
        # Exercise noncontiguous real inputs without changing their dimensions.
        storage = np.empty((*original.shape[:-1], original.shape[-1] * 2), dtype=dtype)
        local = storage[..., ::2]
        local[...] = original
        local.flags.writeable = False
        got = forward(local, boxsize, ngrid, mpi)
        scale = np.prod(np.asarray(boxes) / shape) / (2 * np.pi) ** (ndim / 2)
        reference = scfft.fftn(global_data)[..., :half_shape[-1]] * scale
        snapshot = got.copy()
        # Ensure inverse also works with a strided, read-only half-spectrum.
        spec_storage = np.empty((*got.shape[:-1], got.shape[-1] * 2), dtype=got.dtype)
        spec = spec_storage[..., ::2]
        spec[...] = got
        spec.flags.writeable = False
        recovered = inverse(spec, boxsize, ngrid, mpi)
        checks.extend([
            got.dtype == (np.complex64 if dtype == np.float32 else np.complex128),
            recovered.dtype == dtype,
            np.allclose(got, reference[local_y], rtol=tolerance, atol=tolerance),
            np.allclose(recovered, original, rtol=tolerance, atol=tolerance),
            np.array_equal(local, original), np.array_equal(spec, snapshot),
        ])
        saved.extend([(got, snapshot), (recovered, recovered.copy())])
        # An independent inverse of serial reference modes also checks that the
        # distributed inverse does not rely on its own forward's layout errors.
        ref_inverse = inverse(reference[local_y].copy(), boxsize, ngrid, mpi)
        checks.append(np.allclose(ref_inverse, original, rtol=tolerance, atol=tolerance))

    modes = kgrid(boxsize, ngrid, mpi, dtype=dtype)
    axes = [2 * np.pi * (np.fft.rfftfreq(n, d=length/n) if i == ndim-1
                         else np.fft.fftfreq(n, d=length/n))
            for i, (n, length) in enumerate(zip(shape, boxes))]
    axes[1] = axes[1][y1[mpi.rank]:y2[mpi.rank]]
    expected_modes = np.meshgrid(*axes, indexing='ij')
    checks.extend(mode.dtype == dtype and mode.shape == got.shape
                  and np.allclose(mode, expected, rtol=2e-7, atol=2e-7)
                  for mode, expected in zip(modes, expected_modes))
    if ndim == 2:
        ky = cart.mpi_kgrid1D_rfft(boxes[1], shape[1], mpi, dtype=dtype)
        checks.append(np.allclose(ky, axes[1], rtol=2e-7, atol=2e-7))
    mpi.release_send_workspace()
    checks.extend(np.array_equal(a, b) for a, b in saved)
    failures = mpi.comm.allgather(not all(checks))
    assert not any(failures), f'RFFT mismatch on ranks {failures}'


@pytest.mark.parametrize('ndim', [2, 3])
def test_mpi_real_fft_alternating_full_and_half_spectra(ndim):
    mpi = mpiutils.MPI()
    checks = []
    saved = []
    for kind, mode, dtype in [('rfft', 'equal_even', np.float32),
                              ('fft', 'unequal', np.float64),
                              ('rfft', 'equal_odd', np.float64),
                              ('rfft', 'unequal', np.float32)]:
        shape = _shape(mpi.size, ndim, mode)
        data = np.random.default_rng(12).normal(size=shape).astype(dtype)
        x1, x2 = mpi.split(shape[0])
        local = data[x1[mpi.rank]:x2[mpi.rank]].copy()
        got = getattr(cart, f'mpi_{kind}{ndim}D')(local, 3.0, shape, mpi)
        recovered = getattr(cart, f'mpi_i{kind}{ndim}D')(got, 3.0, shape, mpi)
        tolerance = 5e-6 if dtype == np.float32 else 1e-11
        checks.append(np.allclose(recovered, local, rtol=tolerance, atol=tolerance))
        saved.extend([(got, got.copy()), (recovered, recovered.copy())])
    checks.extend(np.array_equal(a, b) for a, b in saved)
    failures = mpi.comm.allgather(not all(checks))
    assert not any(failures), f'Alternating FFT/RFFT mismatch: {failures}'


@pytest.mark.parametrize('ndim', [2, 3])
def test_mpi_real_fft_invalid_inputs(ndim):
    mpi = mpiutils.MPI()
    for prefix in ('mpi_rfft', 'mpi_irfft'):
        function = getattr(cart, f'{prefix}{ndim}D')
        with pytest.raises(ValueError, match='Expected local shape'):
            function(np.ones((1,) * ndim), 2.0, 4 * mpi.size, mpi)
        with pytest.raises(ValueError, match='dimensions must have length'):
            function(np.ones((1,) * ndim), [2.0] * (ndim + 1), 4, mpi)
