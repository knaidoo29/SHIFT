import numpy as np

from typing import Tuple, Union

from . import utils
from .utils import _rfft_geometry


def kgrid1D(boxsize: float, ngrid: int, dtype: np.dtype = np.float64) -> np.ndarray:
    """
    Returns the fourier modes for the Fourier transform of a cartesian grid.

    Parameters
    ----------
    boxsize : float
        Box size.
    ngrid : int
        Grid division along one axis.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    k : array
        Fourier modes.
    """
    # fundamental frequency
    kf = utils.get_kf(boxsize)
    # Fourier modes along one axis
    k = np.arange(0.0, ngrid, 1.0, dtype=dtype)
    condition = np.where(k >= ngrid / 2.0)[0]
    k[condition] -= ngrid
    k *= kf
    return k


def kgrid2D(
    boxsize: Union[float, list], ngrid: Union[int, list], dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the fourier modes for the Fourier transform of a cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list for each axis.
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
    kx = kgrid1D(xboxsize, xngrid, dtype=dtype)
    ky = kgrid1D(yboxsize, yngrid, dtype=dtype)
    # Create Fourier grid
    kx2D, ky2D = np.meshgrid(kx, ky, indexing="ij")
    return kx2D, ky2D


def kgrid3D(
    boxsize: Union[float, list], ngrid: Union[int, list], dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the fourier modes for the Fourier transform of a cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list of divisions across each axes.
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
    kx = kgrid1D(xboxsize, xngrid, dtype=dtype)
    ky = kgrid1D(yboxsize, yngrid, dtype=dtype)
    kz = kgrid1D(zboxsize, zngrid, dtype=dtype)
    # Create Fourier grid
    kx3D, ky3D, kz3D = np.meshgrid(kx, ky, kz, indexing="ij")
    return kx3D, ky3D, kz3D


def kgrid1D_dct(boxsize: float, ngrid: int, dtype: np.dtype = np.float64) -> np.ndarray:
    """
    Returns the fourier modes for the Discrete Cosine transform on a cartesian grid.

    Parameters
    ----------
    boxsize : float
        Box size.
    ngrid : int
        Grid division along one axis.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    k : array
        Fourier modes.
    """
    # fundamental frequency
    kf = utils.get_kf(boxsize)
    # Fourier modes along one axis
    k = np.arange(0.0, ngrid, 1.0, dtype=dtype)
    k *= kf / 2.0
    return k


def kgrid2D_dct(
    boxsize: Union[float, list], ngrid: Union[int, list], dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the fourier modes for the Discrete Cosine transform on a 2D cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list of divisions across each axes.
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
    kx = kgrid1D_dct(xboxsize, xngrid, dtype=dtype)
    ky = kgrid1D_dct(yboxsize, yngrid, dtype=dtype)
    # Create Fourier grid
    kx2D, ky2D = np.meshgrid(kx, ky, indexing="ij")
    return kx2D, ky2D


def kgrid3D_dct(
    boxsize: Union[float, list], ngrid: Union[int, list], dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the fourier modes for the Discrete Cosine transform on a 3D cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list of divisions across each axes.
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
    kx = kgrid1D_dct(xboxsize, xngrid, dtype=dtype)
    ky = kgrid1D_dct(yboxsize, yngrid, dtype=dtype)
    kz = kgrid1D_dct(zboxsize, zngrid, dtype=dtype)
    # Create Fourier grid
    kx3D, ky3D, kz3D = np.meshgrid(kx, ky, kz, indexing="ij")
    return kx3D, ky3D, kz3D


def kgrid1D_dst(boxsize: float, ngrid: int, dtype: np.dtype = np.float64) -> np.ndarray:
    """
    Returns the fourier modes for the Discrete Sine Transform of a cartesian grid.

    Parameters
    ----------
    boxsize : float
        Box size.
    ngrid : int
        Grid division along one axis.
    dtype : np.dtype, optional
        Data type of the output array.

    Returns
    -------
    k : array
        Fourier modes.
    """
    # fundamental frequency
    kf = utils.get_kf(boxsize)
    # Fourier modes along one axis
    k = np.arange(0.0, ngrid, 1.0, dtype=dtype) + 1
    k *= kf / 2.0
    return k


def kgrid2D_dst(
    boxsize: Union[float, list], ngrid: Union[int, list], dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the fourier modes for the Discrete Sine transform on a 2D cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list of divisions across each axes.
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
    kx = kgrid1D_dst(xboxsize, xngrid, dtype=dtype)
    ky = kgrid1D_dst(yboxsize, yngrid, dtype=dtype)
    # Create Fourier grid
    kx2D, ky2D = np.meshgrid(kx, ky, indexing="ij")
    return kx2D, ky2D


def kgrid3D_dst(
    boxsize: Union[float, list], ngrid: Union[int, list], dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the fourier modes for the Discrete Sine transform on a 3D cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Grid division along one axis or a list of divisions across each axes.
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
    kx = kgrid1D_dst(xboxsize, xngrid, dtype=dtype)
    ky = kgrid1D_dst(yboxsize, yngrid, dtype=dtype)
    kz = kgrid1D_dst(zboxsize, zngrid, dtype=dtype)
    # Create Fourier grid
    kx3D, ky3D, kz3D = np.meshgrid(kx, ky, kz, indexing="ij")
    return kx3D, ky3D, kz3D



def kgrid1D_rfft(boxsize: float, ngrid: int, dtype: np.dtype = np.float64) -> np.ndarray:
    """
    Returns the Fourier modes for a real FFT on a 1D cartesian grid.

    Parameters
    ----------
    boxsize : float
        Box size.
    ngrid : int
        Original real space grid division along one axis.
    dtype : np.dtype, optional
        Floating data type of the output arrays. Default is np.float64.

    Returns
    -------
    k : array
        Non-negative angular Fourier modes.

    Notes
    -----
    Mode spacing is ``2*pi / boxsize`` along each axis. The final axis
    contains non-negative frequencies, including a positive Nyquist mode
    for even grids. Other axes retain signed FFT ordering.
    """
    boxes, shape = _rfft_geometry(boxsize, ngrid, 1)
    if not np.issubdtype(np.dtype(dtype), np.floating):
        raise TypeError("Fourier modes require a floating dtype.")
    k = np.arange(shape[0] // 2 + 1, dtype=dtype)
    k *= utils.get_kf(boxes[0])
    return k


def _rfft_axes(boxsize, ngrid, ndim, dtype):
    """
    Constructs one-dimensional angular mode vectors for a real FFT.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Original real space grid dimensions.
    ndim : int
        Number of grid dimensions.
    dtype : np.dtype
        Floating data type of the output vectors.

    Returns
    -------
    axes : list of ndarray
        Signed full-axis vectors followed by a non-negative final-axis vector.
    """
    boxes, shape = _rfft_geometry(boxsize, ngrid, ndim)
    if not np.issubdtype(np.dtype(dtype), np.floating):
        raise TypeError("Fourier modes require a floating dtype.")
    axes = [kgrid1D(boxes[i], shape[i], dtype=dtype) for i in range(ndim - 1)]
    axes.append(kgrid1D_rfft(boxes[-1], shape[-1], dtype=dtype))
    return axes


def kgrid2D_rfft(
    boxsize: Union[float, list], ngrid: Union[int, list], dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for a real FFT on a 2D cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Original real space grid division along one axis or a list for each axis.
    dtype : np.dtype, optional
        Floating data type of the output arrays. Default is np.float64.

    Returns
    -------
    kx2D : array
        Fourier x-mode.
    ky2D : array
        Fourier y-mode.

    Notes
    -----
    Mode spacing is ``2*pi / boxsize`` along each axis. The final axis
    contains non-negative frequencies, including a positive Nyquist mode
    for even grids. Other axes retain signed FFT ordering.
    """
    return tuple(np.meshgrid(*_rfft_axes(boxsize, ngrid, 2, dtype), indexing="ij"))


def kgrid3D_rfft(
    boxsize: Union[float, list], ngrid: Union[int, list], dtype: np.dtype = np.float64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the Fourier modes for a real FFT on a 3D cartesian grid.

    Parameters
    ----------
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Original real space grid division along one axis or a list for each axis.
    dtype : np.dtype, optional
        Floating data type of the output arrays. Default is np.float64.

    Returns
    -------
    kx3D : array
        Fourier x-mode.
    ky3D : array
        Fourier y-mode.
    kz3D : array
        Fourier z-mode.

    Notes
    -----
    Mode spacing is ``2*pi / boxsize`` along each axis. The final axis
    contains non-negative frequencies, including a positive Nyquist mode
    for even grids. Other axes retain signed FFT ordering.
    """
    return tuple(np.meshgrid(*_rfft_axes(boxsize, ngrid, 3, dtype), indexing="ij"))
