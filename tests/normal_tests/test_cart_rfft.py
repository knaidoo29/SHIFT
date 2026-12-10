"""Real FFT normalisation, Hermitian layout, modes and ownership."""

import numpy as np
import pytest
import scipy.fft as scfft

from shift import cart


@pytest.mark.parametrize('shape', [(7,), (8,), (1,), (5, 7), (6, 8), (3, 4, 5), (4, 5, 6)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar_box', [False, True])
def test_real_fft_reference_roundtrip(shape, dtype, scalar_box):
    ndim = len(shape)
    forward = getattr(cart, f'rfft{ndim}D')
    inverse = getattr(cart, f'irfft{ndim}D')
    boxes = [3.0] * ndim if scalar_box else [2.0 + i for i in range(ndim)]
    boxsize = boxes[0] if ndim == 1 or scalar_box else boxes
    data = np.random.default_rng(7).normal(size=shape).astype(dtype)
    original = data.copy()
    data.flags.writeable = False
    got = forward(data, boxsize)
    scale = np.prod(np.asarray(boxes) / shape) / (2 * np.pi) ** (ndim / 2)
    expected = scfft.fftn(data)[..., :shape[-1] // 2 + 1] * scale
    tolerance = 3e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(got, expected, rtol=tolerance, atol=tolerance)
    assert got.dtype == (np.complex64 if dtype == np.float32 else np.complex128)
    saved = got.copy()
    got.flags.writeable = False
    ngrid = shape[0] if ndim == 1 else shape
    recovered = inverse(got, boxsize, ngrid)
    assert recovered.dtype == dtype
    np.testing.assert_allclose(recovered, original, rtol=tolerance, atol=tolerance)
    np.testing.assert_array_equal(data, original)
    np.testing.assert_array_equal(got, saved)
    assert not np.shares_memory(recovered, got)


@pytest.mark.parametrize('axis', [-1, 0, 1, 2])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_real_fft_axis_and_strides(axis, dtype):
    data = np.random.default_rng(3).normal(size=(8, 10, 14)).astype(dtype)[::2, ::2, ::2]
    got = cart.rfft1D(data, 2.5, axis=axis)
    expected = scfft.fft(data, axis=axis)
    index = [slice(None)] * 3
    n = data.shape[axis]
    index[axis] = slice(0, n // 2 + 1)
    expected = expected[tuple(index)] * (2.5 / n / np.sqrt(2 * np.pi))
    tolerance = 2e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(got, expected, rtol=tolerance, atol=tolerance)
    recovered = cart.irfft1D(got, 2.5, n, axis=axis)
    np.testing.assert_allclose(recovered, data, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize('shape', [(7,), (8,), (5, 7), (6, 8), (3, 4, 5), (4, 5, 6)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_real_fft_modes(shape, dtype):
    ndim = len(shape)
    boxes = [3.0 + i for i in range(ndim)]
    modes = getattr(cart, f'kgrid{ndim}D_rfft')(
        boxes[0] if ndim == 1 else boxes, shape[0] if ndim == 1 else shape, dtype=dtype)
    modes = (modes,) if ndim == 1 else modes
    axes = [2 * np.pi * (np.fft.rfftfreq(n, d=length/n) if i == ndim-1
                         else np.fft.fftfreq(n, d=length/n))
            for i, (n, length) in enumerate(zip(shape, boxes))]
    expected = np.meshgrid(*axes, indexing='ij')
    for got, reference in zip(modes, expected):
        assert got.dtype == dtype
        assert got.shape == (*shape[:-1], shape[-1] // 2 + 1)
        np.testing.assert_allclose(got, reference, rtol=2e-7, atol=2e-7)
    assert modes[-1].reshape(-1)[-1] > 0


@pytest.mark.parametrize('ndim', [1, 2, 3])
def test_real_fft_constant_normalisation_and_scalar_modes(ndim):
    n = 8
    boxes = 4.0
    spectrum = getattr(cart, f'rfft{ndim}D')(np.ones((n,) * ndim), boxes)
    expected = np.zeros(spectrum.shape, dtype=complex)
    expected[(0,) * ndim] = boxes ** ndim / (2 * np.pi) ** (ndim / 2)
    np.testing.assert_allclose(spectrum, expected, atol=1e-12)
    modes = getattr(cart, f'kgrid{ndim}D_rfft')(boxes, n)
    modes = (modes,) if ndim == 1 else modes
    assert all(mode.shape == spectrum.shape for mode in modes)


@pytest.mark.parametrize('ndim', [1, 2, 3])
def test_real_fft_invalid_inputs(ndim):
    forward = getattr(cart, f'rfft{ndim}D')
    inverse = getattr(cart, f'irfft{ndim}D')
    modes = getattr(cart, f'kgrid{ndim}D_rfft')
    with pytest.raises(TypeError):
        forward(np.ones((4,) * ndim, dtype=complex), 1.0)
    with pytest.raises(ValueError):
        inverse(np.ones((4,) * ndim, dtype=complex), 1.0, 4)
    for box, n in [(0, 4), (np.nan, 4), (1, 0), (1, -2), ([1, 2, 3, 4], 4)]:
        with pytest.raises(ValueError):
            modes(box, n)
    with pytest.raises(TypeError):
        modes(1, 4, dtype=int)
    if ndim > 1:
        with pytest.raises(ValueError):
            forward(np.ones(8), 1.0)


@pytest.mark.parametrize('ndim', [2, 3])
def test_real_fft_plane_wave_modes_and_amplitude(ndim):
    shape = (7, 8, 9)[:ndim]
    boxes = (3.0, 4.0, 5.0)[:ndim]
    wave = (1, 2, 1)[:ndim]
    coordinates = np.meshgrid(*(np.arange(n) / n for n in shape), indexing='ij')
    phase = sum(2 * np.pi * m * x for m, x in zip(wave, coordinates))
    spectrum = getattr(cart, f'rfft{ndim}D')(np.cos(phase), boxes)
    modes = getattr(cart, f'kgrid{ndim}D_rfft')(boxes, shape)
    peak = np.unravel_index(np.argmax(np.abs(spectrum)), spectrum.shape)
    assert peak == wave
    expected_amplitude = np.prod(boxes) / (2 * (2 * np.pi) ** (ndim / 2))
    np.testing.assert_allclose(spectrum[peak], expected_amplitude, rtol=1e-12, atol=1e-12)
    for mode, m, length in zip(modes, wave, boxes):
        np.testing.assert_allclose(mode[peak], 2 * np.pi * m / length, rtol=1e-12)


def test_slab_real_fft_rejects_incorrect_axis_length():
    from shift.cart.mpi_fft import slab_rfft1D

    data = np.ones((3, 8), dtype=np.float32)
    with pytest.raises(ValueError, match='Local axis length'):
        slab_rfft1D(data, 2.0, 7, axis=1)
    np.testing.assert_array_equal(data, np.ones((3, 8)))


def _rfft_docstring_functions():
    import importlib
    from tests.check_rfft_coverage import rfft_functions

    return [getattr(importlib.import_module(filename[:-3].replace('/', '.')), node.name)
            for filename, node in rfft_functions()]


@pytest.mark.parametrize('function', _rfft_docstring_functions(), ids=lambda f: f.__name__)
def test_real_fft_docstring_parameters_and_returns(function):
    """Keep public and shared real FFT documentation consistent with the API."""
    import inspect
    import re

    doc = inspect.getdoc(function)
    assert doc is not None
    assert '\nParameters\n----------\n' in doc
    assert '\nReturns\n-------\n' in doc
    parameters = doc.split('\nParameters\n----------\n', 1)[1].split('\nReturns\n', 1)[0]
    documented = re.findall(r'^(\w+) : .+$', parameters, flags=re.MULTILINE)
    assert documented == list(inspect.signature(function).parameters)
    returns = doc.split('\nReturns\n-------\n', 1)[1].split('\nNotes\n', 1)[0]
    assert re.search(r'^\w+ : .+\n    \S', returns, flags=re.MULTILINE)
