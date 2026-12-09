import numpy as np
import pytest

import shift


def test_mpi_fft2D_roundtrip():
    
    mpi = shift.mpiutils.MPI()

    boxsize = 100
    ngrid = 16

    x3D, y3D = shift.cart.mpi_grid2D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_fft2D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_ifft2D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)

    boxsize = [100, 50]
    ngrid = [16, 8]

    x3D, y3D = shift.cart.mpi_grid2D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_fft2D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_ifft2D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)



def test_mpi_dct2D_roundtrip():
    
    mpi = shift.mpiutils.MPI()

    boxsize = 100
    ngrid = 16

    x3D, y3D = shift.cart.mpi_grid2D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_dct2D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_idct2D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)

    boxsize = [100, 50]
    ngrid = [16, 8]

    x3D, y3D = shift.cart.mpi_grid2D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_dct2D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_idct2D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)



def test_mpi_dst2D_roundtrip():
    
    mpi = shift.mpiutils.MPI()

    boxsize = 100
    ngrid = 16

    x3D, y3D = shift.cart.mpi_grid2D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_dst2D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_idst2D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)

    boxsize = [100, 50]
    ngrid = [16, 8]

    x3D, y3D = shift.cart.mpi_grid2D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_dst2D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_idst2D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)


def test_mpi_fft3D_roundtrip():
    
    mpi = shift.mpiutils.MPI()

    boxsize = 100
    ngrid = 16

    x3D, y3D, z3D = shift.cart.mpi_grid3D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_fft3D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_ifft3D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)

    boxsize = [100, 50, 25]
    ngrid = [16, 8, 4]
    
    x3D, y3D, z3D = shift.cart.mpi_grid3D(boxsize, ngrid, mpi)

    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_fft3D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_ifft3D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)


def test_mpi_dct3D_roundtrip():
    
    mpi = shift.mpiutils.MPI()

    boxsize = 100
    ngrid = 16

    x3D, y3D, z3D = shift.cart.mpi_grid3D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_dct3D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_idct3D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)

    boxsize = [100, 50, 25]
    ngrid = [16, 8, 4]
    
    x3D, y3D, z3D = shift.cart.mpi_grid3D(boxsize, ngrid, mpi)

    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_dct3D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_idct3D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)



def test_mpi_dst3D_roundtrip():
    
    mpi = shift.mpiutils.MPI()

    boxsize = 100
    ngrid = 16

    x3D, y3D, z3D = shift.cart.mpi_grid3D(boxsize, ngrid, mpi)
    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_dst3D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_idst3D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)

    boxsize = [100, 50, 25]
    ngrid = [16, 8, 4]

    x3D, y3D, z3D = shift.cart.mpi_grid3D(boxsize, ngrid, mpi)

    f = np.random.normal(size=np.shape(x3D))

    fk = shift.cart.mpi_dst3D(f, boxsize, ngrid, mpi)
    f2 = shift.cart.mpi_idst3D(fk, boxsize, ngrid, mpi)

    np.testing.assert_allclose(f, f2, rtol=1e-12, atol=1e-12)

import scipy.fft as scfft
from shift.cart.mpi_fft import (
    redistribute_forward_2D,
    redistribute_forward_3D,
    redistribute_backward_2D,
    redistribute_backward_3D,
)


def _redistribution_grid(size, ndim, grid_mode):
    """Choose grids exercising both equal and unequal MPI slab widths."""
    if grid_mode == "equal_scalar":
        ngrid = 4 * size
        shape = (ngrid,) * ndim
    elif grid_mode == "equal_rectangular":
        shape = tuple(k * size for k in (4, 3, 2)[:ndim])
        ngrid = list(shape)
    elif grid_mode == "unequal_rectangular":
        shape = tuple(k * size + 1 for k in (4, 3, 2)[:ndim])
        ngrid = list(shape)
    else:
        raise ValueError(grid_mode)
    return ngrid, shape


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("grid_mode", ["equal_scalar", "equal_rectangular", "unequal_rectangular"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
def test_redistribute_matches_global_array(ndim, grid_mode, dtype):
    """Check x-to-y and y-to-x redistributions against known global slices."""
    mpi = shift.mpiutils.MPI()
    ngrid, shape = _redistribution_grid(mpi.size, ndim, grid_mode)

    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    if np.issubdtype(np.dtype(dtype), np.complexfloating):
        global_data = (values + 1j * (values + 7)).astype(dtype)
    else:
        global_data = values.astype(dtype)

    xstart, xstop = mpi.split(shape[0])
    ystart, ystop = mpi.split(shape[1])

    local_x = np.ascontiguousarray(global_data[xstart[mpi.rank]:xstop[mpi.rank]])
    expected_y = np.ascontiguousarray(global_data[:, ystart[mpi.rank]:ystop[mpi.rank]])

    if ndim == 2:
        got_y = redistribute_forward_2D(local_x, ngrid, mpi)
        got_x = redistribute_backward_2D(got_y, ngrid, mpi)
    else:
        got_y = redistribute_forward_3D(local_x, ngrid, mpi)
        got_x = redistribute_backward_3D(got_y, ngrid, mpi)

    # Evaluate *after* all MPI calls, then share results with all ranks. This
    # prevents rank-dependent assertion failures from desynchronising pytest.
    local_ok = (
        got_y.dtype == global_data.dtype
        and got_x.dtype == global_data.dtype
        and np.array_equal(got_y, expected_y)
        and np.array_equal(got_x, local_x)
    )
    failures = mpi.comm.allgather(None if local_ok else mpi.rank)
    assert all(rank is None for rank in failures), (
        f"Redistribution mismatch on ranks {[rank for rank in failures if rank is not None]} "
        f"(ndim={ndim}, mode={grid_mode}, dtype={np.dtype(dtype)})"
    )


@pytest.mark.parametrize(
    "function,ndim",
    [
        (redistribute_forward_2D, 2),
        (redistribute_backward_2D, 2),
        (redistribute_forward_3D, 3),
        (redistribute_backward_3D, 3),
    ],
)
@pytest.mark.parametrize("failure", ["wrong_grid_length", "wrong_local_shape"])
def test_redistribute_rejects_invalid_inputs(function, ndim, failure):
    """Exercise dimensionality and local-shape validation on every rank."""
    mpi = shift.mpiutils.MPI()
    _, shape = _redistribution_grid(mpi.size, ndim, "equal_rectangular")
    local = np.zeros((1,) * ndim, dtype=np.float64)

    if failure == "wrong_grid_length":
        bad_grid = list(shape[:-1])
        with pytest.raises(ValueError, match="Length of grid dimensions"):
            function(local, bad_grid, mpi)
    else:
        with pytest.raises(ValueError, match="Expected local shape"):
            function(local, list(shape), mpi)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("kind", ["fft", "dct", "dst"])
@pytest.mark.parametrize("grid_mode", ["equal_rectangular", "unequal_rectangular"])
def test_forward_transform_matches_serial_scipy(ndim, kind, grid_mode):
    """Check distributed transforms against an independent full-grid transform."""
    mpi = shift.mpiutils.MPI()
    ngrid, shape = _redistribution_grid(mpi.size, ndim, grid_mode)
    boxsize = [120.0, 90.0, 60.0][:ndim]

    global_data = np.random.default_rng(1234).normal(size=shape)
    xstart, xstop = mpi.split(shape[0])
    ystart, ystop = mpi.split(shape[1])
    local_x = np.ascontiguousarray(global_data[xstart[mpi.rank]:xstop[mpi.rank]])

    funcs = {
        (2, "fft"): shift.cart.mpi_fft2D,
        (2, "dct"): shift.cart.mpi_dct2D,
        (2, "dst"): shift.cart.mpi_dst2D,
        (3, "fft"): shift.cart.mpi_fft3D,
        (3, "dct"): shift.cart.mpi_dct3D,
        (3, "dst"): shift.cart.mpi_dst3D,
    }
    got = funcs[(ndim, kind)](local_x, boxsize, ngrid, mpi)

    if kind == "fft":
        expected_global = scfft.fftn(global_data)
    elif kind == "dct":
        expected_global = scfft.dctn(global_data, type=2)
    else:
        expected_global = scfft.dstn(global_data, type=2)

    # The SHIFT transforms multiply each axis by dx / sqrt(2*pi).
    spacing = np.asarray(boxsize) / np.asarray(shape)
    expected_global *= float(np.prod(spacing) / (2.0 * np.pi) ** (ndim / 2))
    expected_y = expected_global[:, ystart[mpi.rank]:ystop[mpi.rank]]

    local_ok = np.allclose(got, expected_y, rtol=1e-11, atol=1e-10)
    failures = mpi.comm.allgather(None if local_ok else mpi.rank)
    assert all(rank is None for rank in failures), (
        f"Forward {kind} mismatch on ranks {[rank for rank in failures if rank is not None]} "
        f"(ndim={ndim}, mode={grid_mode})"
    )


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("kind", ["fft", "dct", "dst"])
@pytest.mark.parametrize("cache", [True, False])
def test_repeated_transforms_workspace_ownership(ndim, kind, cache):
    """Alternate resolutions and precisions on a long-lived MPI instance."""
    mpi = shift.mpiutils.MPI(cache_send_buffers=cache)
    forward = getattr(shift.cart, f"mpi_{kind}{ndim}D")
    backward = getattr(shift.cart, f"mpi_i{kind}{ndim}D")
    retained_outputs = []
    checks = []
    for mode, dtype, seed in [
        ("equal_rectangular", np.float32, 1),
        ("equal_rectangular", np.float32, 2),
        ("unequal_rectangular", np.float64, 3),
        ("equal_scalar", np.float64, 4),
        ("equal_rectangular", np.float32, 5),
    ]:
        ngrid, shape = _redistribution_grid(mpi.size, ndim, mode)
        global_data = np.random.default_rng(seed).normal(size=shape).astype(dtype)
        x1, x2 = mpi.split(shape[0])
        y1, y2 = mpi.split(shape[1])
        # Strided input, with exactly the expected local shape.
        original = global_data[x1[mpi.rank]:x2[mpi.rank]]
        storage = np.empty((*original.shape[:-1], 2 * original.shape[-1]), dtype=dtype)
        local = storage[..., ::2]
        local[...] = original
        spectrum = forward(local, list(shape), ngrid, mpi)
        recovered = backward(spectrum, list(shape), ngrid, mpi)
        reference = {"fft": scfft.fftn, "dct": scfft.dctn, "dst": scfft.dstn}[kind](global_data)
        reference *= (2.0 * np.pi) ** (-ndim / 2)
        tolerance = 5e-6 if dtype == np.float32 else 1e-11
        checks.extend([
            np.allclose(spectrum, reference[:, y1[mpi.rank]:y2[mpi.rank]],
                        rtol=tolerance, atol=tolerance),
            np.allclose(recovered, original, rtol=tolerance, atol=tolerance),
            np.array_equal(local, original),
            spectrum.dtype == (np.dtype(dtype) if kind != "fft" else
                               np.dtype(np.complex64 if dtype == np.float32 else np.complex128)),
        ])
        retained_outputs.extend([(spectrum, spectrum.copy()), (recovered, recovered.copy())])
    checks.extend(np.array_equal(output, snapshot) for output, snapshot in retained_outputs)
    checks.append((mpi.send_workspace_nbytes > 0) == (cache and mpi.size > 1))
    mpi.release_send_workspace()
    checks.append(mpi.send_workspace_nbytes == 0)
    failures = mpi.comm.allgather(not all(checks))
    assert not any(failures), f"Repeated {kind} failed on ranks {failures}"


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("mode", ["equal_rectangular", "unequal_rectangular", "empty_slabs"])
def test_redistribution_workspace_reuse_and_ownership(ndim, dtype, mode):
    mpi = shift.mpiutils.MPI()
    if mode == "empty_slabs":
        shape = (max(1, mpi.size - 1), max(1, mpi.size - 2)) + ((3,) if ndim == 3 else ())
        ngrid = list(shape)
    else:
        ngrid, shape = _redistribution_grid(mpi.size, ndim, mode)
    forward = getattr(shift.cart, f"redistribute_forward_{ndim}D")
    backward = getattr(shift.cart, f"redistribute_backward_{ndim}D")
    x1, x2 = mpi.split(shape[0])
    y1, y2 = mpi.split(shape[1])
    saved = []
    addresses = []
    original_alltoall, original_alltoallv = mpi.Alltoall, mpi.Alltoallv

    def record_alltoall(send, recv):
        addresses.append(send.ctypes.data)
        return original_alltoall(send, recv)

    def record_alltoallv(send, *args):
        addresses.append(send.ctypes.data)
        return original_alltoallv(send, *args)

    mpi.Alltoall, mpi.Alltoallv = record_alltoall, record_alltoallv
    checks = []
    for seed in range(3):
        values = np.arange(np.prod(shape)).reshape(shape) + seed * 100
        if np.issubdtype(dtype, np.complexfloating):
            values = values + 1j * (values + 3)
        values = values.astype(dtype)
        local = values[x1[mpi.rank]:x2[mpi.rank]].copy()
        y = forward(local, ngrid, mpi)
        x = backward(y, ngrid, mpi)
        checks.extend([np.array_equal(y, values[:, y1[mpi.rank]:y2[mpi.rank]]),
                       np.array_equal(x, local),
                       np.array_equal(local, values[x1[mpi.rank]:x2[mpi.rank]])])
        saved.extend([(y, y.copy()), (x, x.copy())])
    # Unequal x/y slabs can need different capacities in the two directions;
    # after the first pair the shared allocation must be large enough for both.
    if mpi.size > 1 and mode != "empty_slabs":
        checks.append(len(set(addresses[2:])) == 1)
    if mpi.size == 1:
        checks.append(mpi.send_workspace_nbytes == 0)
    mpi.release_send_workspace()
    checks.extend(np.array_equal(a, b) for a, b in saved)
    failures = mpi.comm.allgather(not all(checks))
    assert not any(failures), f"Redistribution ownership/reuse failed: {failures}"
