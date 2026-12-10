"""Workspace lifecycle tests without requiring an MPI installation."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from shift.mpiutils import MPI


@pytest.fixture
def mpi(monkeypatch):
    comm = SimpleNamespace(Get_rank=lambda: 0, Get_size=lambda: 3)
    monkeypatch.setitem(sys.modules, 'mpi4py', SimpleNamespace(
        MPI=SimpleNamespace(COMM_WORLD=comm)))
    return MPI()


def test_workspace_capacity_and_dtype_reuse(mpi):
    with mpi.send_workspace((4, 8), np.complex128) as buf:
        address = buf.ctypes.data
        buf.fill(17)
        assert buf.flags.c_contiguous
        assert buf.flags.aligned
    assert mpi.send_workspace_nbytes == 512
    for shape, dtype in [((8, 8), np.float64), ((2, 4), np.complex64),
                         ((3, 5), np.float32), ((4, 8), np.complex128)]:
        with mpi.send_workspace(shape, dtype) as buf:
            assert buf.shape == shape
            assert buf.dtype == dtype
            assert buf.ctypes.data == address
            assert buf.flags.aligned
    with mpi.send_workspace(100, np.complex128) as buf:
        assert buf.nbytes == 1600
    assert mpi.send_workspace_nbytes == 1600
    mpi.release_send_workspace()
    assert mpi.send_workspace_nbytes == 0
    with mpi.send_workspace(8, np.float32):
        pass
    assert mpi.send_workspace_nbytes == 32


def test_workspace_limits_and_disable(mpi):
    mpi.configure_send_workspace(max_bytes=64)
    with mpi.send_workspace(8, np.float64) as buf:
        address = buf.ctypes.data
    with mpi.send_workspace(9, np.float64) as buf:
        assert buf.ctypes.data != address
    assert mpi.send_workspace_nbytes == 64
    with mpi.send_workspace(4, np.complex64) as buf:
        assert buf.ctypes.data == address
    mpi.configure_send_workspace(max_bytes=16)
    assert mpi.send_workspace_nbytes == 0
    for options in [dict(cache=False), dict(max_bytes=0)]:
        mpi.configure_send_workspace(**options)
        with mpi.send_workspace(8, np.float64):
            pass
        assert mpi.send_workspace_nbytes == 0
    mpi.configure_send_workspace()
    with mpi.send_workspace(8, np.float64):
        pass
    mpi.configure_send_workspace(cache=False)
    assert mpi.send_workspace_nbytes == 0


def test_workspace_exclusive_and_exception_safe(mpi):
    def borrow():
        with mpi.send_workspace(4, np.float64):
            pass

    with mpi.send_workspace(4, np.float64):
        for action in (borrow, mpi.release_send_workspace, mpi.configure_send_workspace):
            with pytest.raises(RuntimeError, match='already in use'):
                action()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(RuntimeError, match='already in use'):
                pool.submit(borrow).result()
    with pytest.raises(ValueError, match='packing failed'):
        with mpi.send_workspace(4, np.float64):
            raise ValueError('packing failed')
    borrow()
    mpi.release_send_workspace()


def test_workspace_serial_empty_and_validation(mpi):
    mpi.size = 1
    with mpi.send_workspace(8, np.float64):
        pass
    assert mpi.send_workspace_nbytes == 0
    mpi.size = 3
    with mpi.send_workspace((0, 3), np.complex64) as buf:
        assert buf.shape == (0, 3)
    assert mpi.send_workspace_nbytes == 0
    with pytest.raises(ValueError):
        mpi.configure_send_workspace(max_bytes=-1)
    with pytest.raises(TypeError):
        mpi.configure_send_workspace(max_bytes=1.5)
    with pytest.raises(ValueError):
        with mpi.send_workspace((-1, 2), np.float64):
            pass
    with pytest.raises(TypeError):
        with mpi.send_workspace(4, object):
            pass
