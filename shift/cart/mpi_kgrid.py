import numpy as np

from typing import Tuple, Union

from . import kgrid


def mpi_kgrid1D(boxsize: float, ngrid: int, MPI: type, dtype: np.dtype = np.float64) -> np.ndarray:
    """
    Returns the Fourier modes for the Fast Fourier Transform on a 1D
    cartesian grid.

    Parameters
    ----------
    boxsize : float
        Box size.
    ngrid : int
        Grid division along one axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    k : array
        Fourier modes.
    """
    k = kgrid.kgrid1D(boxsize, ngrid, dtype=dtype)
    split1, split2 = MPI.split(len(k))
    k = k[split1[MPI.rank] : split2[MPI.rank]]
    return k


def mpi_kgrid2D(
    boxsize: Union[float, list], ngrid: Union[int, list], MPI: type, dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for the Fast Fourier Transform on a 2D
    cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list for each axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    kx2D : array
        Fourier x-mode.
    ky2D : array
        Fourier y-mode.
    """
    if np.isscalar(boxsize):
        xboxsize = boxsize
        yboxsize = boxsize
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        xboxsize = boxsize[0]
        yboxsize = boxsize[1]
    if np.isscalar(ngrid):
        xngrid = ngrid
        yngrid = ngrid
    else:
        assert (
            len(ngrid) == 2
        ), "Length of list of grid dimensions must be equal to the dimenions 2."
        xngrid = ngrid[0]
        yngrid = ngrid[1]
    ky = mpi_kgrid1D(yboxsize, yngrid, MPI, dtype=dtype)
    kx = kgrid.kgrid1D(xboxsize, xngrid, dtype=dtype)
    # Create Fourier grid
    kx2D, ky2D = np.meshgrid(kx, ky, indexing="ij")
    return kx2D, ky2D


def mpi_kgrid3D(
    boxsize: Union[float, list], ngrid: Union[int, list], MPI: type, dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for the Fast Fourier Transform on a 3D
    cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list for each axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    kx3D : array
        Fourier x-mode.
    ky3D : array
        Fourier y-mode.
    kz3D : array
        Fourier z-mode.
    """
    if np.isscalar(boxsize):
        xboxsize = boxsize
        yboxsize = boxsize
        zboxsize = boxsize
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        xboxsize = boxsize[0]
        yboxsize = boxsize[1]
        zboxsize = boxsize[2]
    if np.isscalar(ngrid):
        xngrid = ngrid
        yngrid = ngrid
        zngrid = ngrid
    else:
        assert (
            len(ngrid) == 3
        ), "Length of list of grid dimensions must be equal to the dimenions 3."
        xngrid = ngrid[0]
        yngrid = ngrid[1]
        zngrid = ngrid[2]
    ky = mpi_kgrid1D(yboxsize, yngrid, MPI, dtype=dtype)
    kx = kgrid.kgrid1D(xboxsize, xngrid, dtype=dtype)
    kz = kgrid.kgrid1D(zboxsize, zngrid, dtype=dtype)
    # Create Fourier grid
    kx3D, ky3D, kz3D = np.meshgrid(kx, ky, kz, indexing="ij")
    return kx3D, ky3D, kz3D


def mpi_kgrid1D_dct(boxsize: float, ngrid: int, MPI: type, dtype: np.dtype = np.float64) -> np.ndarray:
    """
    Returns the Fourier modes for the Discrete Cosine Transform on a 1D
    cartesian grid.

    Parameters
    ----------
    boxsize : float
        Box size.
    ngrid : int
        Grid division along one axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    k : array
        Fourier modes.
    """
    k = kgrid.kgrid1D_dct(boxsize, ngrid, dtype=dtype)
    split1, split2 = MPI.split(len(k))
    k = k[split1[MPI.rank] : split2[MPI.rank]]
    return k


def mpi_kgrid2D_dct(
    boxsize: Union[float, list], ngrid: Union[int, list], MPI: type, dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for the Discrete Cosine Transform on a 2D
    cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list for each axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    kx2D : array
        Fourier x-mode.
    ky2D : array
        Fourier y-mode.
    """
    if np.isscalar(boxsize):
        xboxsize = boxsize
        yboxsize = boxsize
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        xboxsize = boxsize[0]
        yboxsize = boxsize[1]
    if np.isscalar(ngrid):
        xngrid = ngrid
        yngrid = ngrid
    else:
        assert (
            len(ngrid) == 2
        ), "Length of list of grid dimensions must be equal to the dimenions 2."
        xngrid = ngrid[0]
        yngrid = ngrid[1]
    kx = kgrid.kgrid1D_dct(xboxsize, xngrid, dtype=dtype)
    ky = mpi_kgrid1D_dct(yboxsize, yngrid, MPI, dtype=dtype)
    # Create Fourier grid
    kx2D, ky2D = np.meshgrid(kx, ky, indexing="ij")
    return kx2D, ky2D


def mpi_kgrid3D_dct(
    boxsize: Union[float, list], ngrid: Union[int, list], MPI: type, dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for the Discrete Cosine Transform on a 3D
    cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list for each axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    kx3D : array
        Fourier x-mode.
    ky3D : array
        Fourier y-mode.
    kz3D : array
        Fourier z-mode.
    """
    if np.isscalar(boxsize):
        xboxsize = boxsize
        yboxsize = boxsize
        zboxsize = boxsize
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        xboxsize = boxsize[0]
        yboxsize = boxsize[1]
        zboxsize = boxsize[2]
    if np.isscalar(ngrid):
        xngrid = ngrid
        yngrid = ngrid
        zngrid = ngrid
    else:
        assert (
            len(ngrid) == 3
        ), "Length of list of grid dimensions must be equal to the dimenions 3."
        xngrid = ngrid[0]
        yngrid = ngrid[1]
        zngrid = ngrid[2]
    kx = kgrid.kgrid1D_dct(xboxsize, xngrid, dtype=dtype)
    ky = mpi_kgrid1D_dct(yboxsize, yngrid, MPI, dtype=dtype)
    kz = kgrid.kgrid1D_dct(zboxsize, zngrid, dtype=dtype)
    # Create Fourier grid
    kx3D, ky3D, kz3D = np.meshgrid(kx, ky, kz, indexing="ij")
    return kx3D, ky3D, kz3D


def mpi_kgrid1D_dst(boxsize: float, ngrid: int, MPI: type, dtype: np.dtype = np.float64):
    """
    Returns the Fourier modes for the Discrete Sine Transform on a 1D
    cartesian grid.

    Parameters
    ----------
    boxsize : float
        Box size.
    ngrid : int
        Grid division along one axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    k : array
        Fourier modes.
    """
    k = kgrid.kgrid1D_dst(boxsize, ngrid, dtype=dtype)
    split1, split2 = MPI.split(len(k))
    k = k[split1[MPI.rank] : split2[MPI.rank]]
    return k


def mpi_kgrid2D_dst(
    boxsize: Union[float, list], ngrid: Union[int, list], MPI: type, dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for the Discrete Sine Transform on a 2D
    cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list for each axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    kx2D : array
        Fourier x-mode.
    ky2D : array
        Fourier y-mode.
    """
    if np.isscalar(boxsize):
        xboxsize = boxsize
        yboxsize = boxsize
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        xboxsize = boxsize[0]
        yboxsize = boxsize[1]
    if np.isscalar(ngrid):
        xngrid = ngrid
        yngrid = ngrid
    else:
        assert (
            len(ngrid) == 2
        ), "Length of list of grid dimensions must be equal to the dimenions 2."
        xngrid = ngrid[0]
        yngrid = ngrid[1]
    ky = mpi_kgrid1D_dst(yboxsize, yngrid, MPI, dtype=dtype)
    kx = kgrid.kgrid1D_dst(xboxsize, xngrid, dtype=dtype)
    # Create Fourier grid
    kx2D, ky2D = np.meshgrid(kx, ky, indexing="ij")
    return kx2D, ky2D


def mpi_kgrid3D_dst(
    boxsize: Union[float, list], ngrid: Union[int, list], MPI: type, dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for the Discrete Sine Transform on a 3D
    cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list for each axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    kx3D : array
        Fourier x-mode.
    ky3D : array
        Fourier y-mode.
    kz3D : array
        Fourier z-mode.
    """
    if np.isscalar(boxsize):
        xboxsize = boxsize
        yboxsize = boxsize
        zboxsize = boxsize
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        xboxsize = boxsize[0]
        yboxsize = boxsize[1]
        zboxsize = boxsize[2]
    if np.isscalar(ngrid):
        xngrid = ngrid
        yngrid = ngrid
        zngrid = ngrid
    else:
        assert (
            len(ngrid) == 3
        ), "Length of list of grid dimensions must be equal to the dimenions 3."
        xngrid = ngrid[0]
        yngrid = ngrid[1]
        zngrid = ngrid[2]
    ky = mpi_kgrid1D_dst(yboxsize, yngrid, MPI, dtype=dtype)
    kx = kgrid.kgrid1D_dst(xboxsize, xngrid, dtype=dtype)
    kz = kgrid.kgrid1D_dst(zboxsize, zngrid, dtype=dtype)
    # Create Fourier grid
    kx3D, ky3D, kz3D = np.meshgrid(kx, ky, kz, indexing="ij")
    return kx3D, ky3D, kz3D



def mpi_kgrid1D_rfft(
    boxsize: float, ngrid: int, MPI: type, dtype: np.dtype = np.float64
) -> np.ndarray:
    """
    Returns the Fourier modes for a real FFT on a 1D cartesian grid.

    Parameters
    ----------
    boxsize : float
        Box size.
    ngrid : int
        Original real space grid division along one axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Floating data type of the output arrays. Default is np.float64.

    Returns
    -------
    k : array
        Non-negative angular Fourier modes assigned to this rank.

    Notes
    -----
    Mode spacing is ``2*pi / boxsize`` along each axis. The final axis
    contains non-negative frequencies, including a positive Nyquist mode
    for even grids. Other axes retain signed FFT ordering.
    Ranks split the reduced length ``ngrid // 2 + 1``. This vector matches
    the y modes of ``mpi_rfft2D``; there is no distributed 1D transform.
    """
    k = kgrid.kgrid1D_rfft(boxsize, ngrid, dtype=dtype)
    start, stop = MPI.split(len(k))
    return k[start[MPI.rank]:stop[MPI.rank]]


def _mpi_rfft_modes(boxsize, ngrid, MPI, ndim, dtype):
    # Construct only 1D global axes before slicing y; never build global grids.
    """
    Constructs local angular mode grids for distributed real FFTs.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Original real space grid dimensions.
    MPI : object
        MPIutils MPI object.
    ndim : int
        Number of grid dimensions.
    dtype : np.dtype
        Floating data type of the output grids.

    Returns
    -------
    modes : tuple of ndarray
        Local Fourier mode grids in axis order.
    """
    axes = kgrid._rfft_axes(boxsize, ngrid, ndim, dtype)
    start, stop = MPI.split(len(axes[1]))
    axes[1] = axes[1][start[MPI.rank]:stop[MPI.rank]]
    return tuple(np.meshgrid(*axes, indexing="ij"))


def mpi_kgrid2D_rfft(
    boxsize: Union[float, list], ngrid: Union[int, list], MPI: type, dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for a real FFT on a 2D cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Original real space grid division along one axis or a list for each axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Floating data type of the output arrays. Default is np.float64.

    Returns
    -------
    kx2D : array
        Fourier x-mode on the local y slab.
    ky2D : array
        Fourier y-mode on the local y slab.

    Notes
    -----
    Mode spacing is ``2*pi / boxsize`` along each axis. The final axis
    contains non-negative frequencies, including a positive Nyquist mode
    for even grids. Other axes retain signed FFT ordering.
    Ranks split ``Ny // 2 + 1`` along y. The returned grids match
    ``mpi_rfft2D`` and are allocated only for the local slab.
    """
    return _mpi_rfft_modes(boxsize, ngrid, MPI, 2, dtype)


def mpi_kgrid3D_rfft(
    boxsize: Union[float, list], ngrid: Union[int, list], MPI: type, dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for a real FFT on a 3D cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Original real space grid division along one axis or a list for each axis.
    MPI : object
        MPIutils MPI object.
    dtype : np.dtype, optional
        Floating data type of the output arrays. Default is np.float64.

    Returns
    -------
    kx3D : array
        Fourier x-mode on the local y slab.
    ky3D : array
        Fourier y-mode on the local y slab.
    kz3D : array
        Fourier z-mode on the local y slab.

    Notes
    -----
    Mode spacing is ``2*pi / boxsize`` along each axis. The final axis
    contains non-negative frequencies, including a positive Nyquist mode
    for even grids. Other axes retain signed FFT ordering.
    Ranks split the full ``Ny`` axis along y. The returned grids match
    ``mpi_rfft3D`` and are allocated only for the local slab.
    """
    return _mpi_rfft_modes(boxsize, ngrid, MPI, 3, dtype)
