import numpy as np
import scipy.fft as scfft

from typing import Union

from .utils import _rfft_geometry


def fft1D(f_real: np.ndarray, boxsize: float, axis: int = -1) -> np.ndarray:
    """
    Performs Forward FFT on real space data.

    Parameters
    ----------
    f_real : ndarray
        Real space data.
    boxsize : float
        Box size.
    axis : int, optional
        Axis to perform FFT.

    Returns
    -------
    f_fourier : ndarray
        Fourier modes.
    """
    dx = boxsize / float(len(f_real))
    f_fourier = scfft.fft(f_real, axis=axis)
    f_fourier *= dx / np.sqrt(2.0 * np.pi)
    return f_fourier


def ifft1D(f_fourier: np.ndarray, boxsize: float, axis: int = -1) -> np.ndarray:
    """
    Performs backward fft of a Fourier grid.

    Parameters
    ----------
    f_fourier : ndarray
        Fourier modes.
    boxsize : float
        Box size.
    axis : int, optional
        Axis to perform FFT.

    Returns
    -------
    f_real : ndarray
        Real space data.
    """
    dx = boxsize / float(len(f_fourier))
    f_real = scfft.ifft(f_fourier, axis=axis)
    f_real *= np.sqrt(2.0 * np.pi) / dx
    return f_real.real


def fft2D(f_real: np.ndarray, boxsize: Union[float, list]) -> np.ndarray:
    """
    Performs Forward FFT on input grid data.

    Parameters
    ----------
    f_real : 2darray
        Real space data.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.

    Returns
    -------
    f_fourier : 2darray
        Fourier modes.
    """
    assert f_real.ndim == 2, "Data must be 2 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_real))
        dy = dx
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        dx = boxsize[0] / float(len(f_real))
        dy = boxsize[1] / float(len(f_real[0]))
    f_fourier = scfft.fftn(f_real)
    f_fourier *= dx * dy * (1 / np.sqrt(2.0 * np.pi)) ** 2.0
    return f_fourier


def ifft2D(f_fourier: np.ndarray, boxsize: Union[float, list]) -> np.ndarray:
    """
    Performs backward fft of a Fourier grid.

    Parameters
    ----------
    f_fourier : ndarray
        Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.

    Returns
    -------
    f_real : 2darray
        Real space data.
    """
    assert f_fourier.ndim == 2, "Data must be 2 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_fourier))
        dy = dx
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        dx = boxsize[0] / float(len(f_fourier))
        dy = boxsize[1] / float(len(f_fourier[0]))
    f_real = scfft.ifftn(f_fourier)
    f_real *= ((np.sqrt(2.0 * np.pi)) ** 2.0) / (dx * dy)
    return f_real.real


def fft3D(f_real: np.ndarray, boxsize: Union[float, list]) -> np.ndarray:
    """
    Performs Forward FFT on input grid data.

    Parameters
    ----------
    f_real : 3darray
        Real space data.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.

    Returns
    -------
    f_fourier : 3darray
        Fourier modes.
    """
    assert f_real.ndim == 3, "Data must be 3 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_real))
        dy = dx
        dz = dx
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        dx = boxsize[0] / float(len(f_real))
        dy = boxsize[1] / float(len(f_real[0]))
        dz = boxsize[2] / float(len(f_real[1]))
    f_fourier = scfft.fftn(f_real)
    f_fourier *= dx * dy * dz * (1 / np.sqrt(2.0 * np.pi)) ** 3.0
    return f_fourier


def ifft3D(f_fourier: np.ndarray, boxsize: Union[float, list]) -> np.ndarray:
    """
    Performs backward fft of a Fourier grid.

    Parameters
    ----------
    f_fourier : 3darray
        Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.

    Returns
    -------
    f_real : 3darray
        Real space data.
    """
    assert f_fourier.ndim == 3, "Data must be 3 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_fourier))
        dy = dx
        dz = dx
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        dx = boxsize[0] / float(len(f_fourier))
        dy = boxsize[1] / float(len(f_fourier[0]))
        dz = boxsize[2] / float(len(f_fourier[1]))
    f_real = scfft.ifftn(f_fourier)
    f_real *= ((np.sqrt(2.0 * np.pi)) ** 3.0) / (dx * dy * dz)
    return f_real.real


def dct1D(
    f_real: np.ndarray, boxsize: float, axis: int = -1, type: int = 2
) -> np.ndarray:
    """
    Performs forward DCT in 1D.

    Parameters
    ----------
    f_real : 1darray or ndarray
        Real space data.
    Boxsize
        Box size.
    axis : int, optional
        Axis to perform DCT.
    type : int, optional
        Type of DCT for scipy to perform.

    Returns
    -------
    f_fourier : ndarray
        Fourier modes.
    """
    dx = boxsize / float(len(f_real))
    f_fourier = scfft.dct(f_real, axis=axis, type=type)
    f_fourier *= dx / np.sqrt(2.0 * np.pi)
    return f_fourier


def idct1D(
    f_fourier: np.ndarray, boxsize: float, axis: int = -1, type: int = 2
) -> np.ndarray:
    """
    Performs backward DCT in 1D.

    Parameters
    ----------
    f_fourier : ndarray
        Fourier modes.
    boxsize : float
        Box size.
    axis : int, optional
        Axis to perform DCT.
    type : int, optional
        Type of iDCT for scipy to perform.

    Returns
    -------
    f_real : 1darray or ndarray
        Real space data.
    """
    dx = boxsize / float(len(f_fourier))
    f_real = scfft.idct(f_fourier, axis=axis, type=type)
    f_real *= np.sqrt(2.0 * np.pi) / dx
    return f_real


def dct2D(f_real: np.ndarray, boxsize: Union[float, list], type: int = 2) -> np.ndarray:
    """
    Performs forward DCT in 2D.

    Parameters
    ----------
    f_real : 2darray
        Real space data.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    type : int, optional
        Type of DCT for scipy to perform.

    Returns
    -------
    f_fourier : ndarray
        Fourier modes.
    """
    assert f_real.ndim == 2, "Data must be 2 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_real))
        dy = dx
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        dx = boxsize[0] / float(len(f_real))
        dy = boxsize[1] / float(len(f_real[0]))
    f_fourier = scfft.dctn(f_real, type=type)
    f_fourier *= dx * dy * (1 / np.sqrt(2.0 * np.pi)) ** 2.0
    return f_fourier


def idct2D(
    f_fourier: np.ndarray, boxsize: Union[float, list], type: int = 2
) -> np.ndarray:
    """
    Performs backward DCT in 2D.

    Parameters
    ----------
    f_fourier : 2darray
        Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    type : int, optional
        Type of iDCT for scipy to perform.

    Returns
    -------
    f_real : 2darray
        Real space data.
    """
    assert f_fourier.ndim == 2, "Data must be 2 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_fourier))
        dy = dx
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        dx = boxsize[0] / float(len(f_fourier))
        dy = boxsize[1] / float(len(f_fourier[0]))
    f_real = scfft.idctn(f_fourier, type=type)
    f_real *= ((np.sqrt(2.0 * np.pi)) ** 2.0) / (dx * dy)
    return f_real


def dct3D(f_real: np.ndarray, boxsize: Union[float, list], type: int = 2) -> np.ndarray:
    """
    Performs forward DCT in 3D.

    Parameters
    ----------
    f_real : 3darray
        Real space data.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    type : int, optional
        Type of DCT for scipy to perform.

    Returns
    -------
    f_fourier : ndarray
        Fourier modes.
    """
    assert f_real.ndim == 3, "Data must be 3 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_real))
        dy = dx
        dz = dx
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        dx = boxsize[0] / float(len(f_real))
        dy = boxsize[1] / float(len(f_real[0]))
        dz = boxsize[2] / float(len(f_real[1]))
    f_fourier = scfft.dctn(f_real, type=type)
    f_fourier *= dx * dy * dz * (1 / np.sqrt(2.0 * np.pi)) ** 3.0
    return f_fourier


def idct3D(
    f_fourier: np.ndarray, boxsize: Union[float, list], type: int = 2
) -> np.ndarray:
    """
    Performs backward DCT in 3D.

    Parameters
    ----------
    f_fourier : ndarray
        Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    type : int, optional
        Type of iDCT for scipy to perform.

    Returns
    -------
    f_real : 3darray
        Real space data.
    """
    assert f_fourier.ndim == 3, "Data must be 3 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_fourier))
        dy = dx
        dz = dx
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        dx = boxsize[0] / float(len(f_fourier))
        dy = boxsize[1] / float(len(f_fourier[0]))
        dz = boxsize[2] / float(len(f_fourier[1]))
    f_real = scfft.idctn(f_fourier, type=type)
    f_real *= ((np.sqrt(2.0 * np.pi)) ** 3.0) / (dx * dy * dz)
    return f_real


def dst1D(
    f_real: np.ndarray, boxsize: float, axis: int = -1, type: int = 2
) -> np.ndarray:
    """
    Performs forward DST in 1D.

    Parameters
    ----------
    f_real : 1darray or ndarray
        Real space data.
    Boxsize
        Box size.
    axis : int, optional
        Axis to perform DST.
    type : int, optional
        Type of DST for scipy to perform.

    Returns
    -------
    f_fourier : ndarray
        Fourier modes.
    """
    dx = boxsize / float(len(f_real))
    f_fourier = scfft.dst(f_real, axis=axis, type=type)
    f_fourier *= dx / np.sqrt(2.0 * np.pi)
    return f_fourier


def idst1D(
    f_fourier: np.ndarray, boxsize: float, axis: int = -1, type: int = 2
) -> np.ndarray:
    """
    Performs backward DST in 1D.

    Parameters
    ----------
    f_fourier : ndarray
        Fourier modes.
    boxsize : float
        Box size.
    axis : int, optional
        Axis to perform DST.
    type : int, optional
        Type of iDST for scipy to perform.

    Returns
    -------
    f_real : 1darray or ndarray
        Real space data.
    """
    dx = boxsize / float(len(f_fourier))
    f_real = scfft.idst(f_fourier, axis=axis, type=type)
    f_real *= np.sqrt(2.0 * np.pi) / dx
    return f_real


def dst2D(f_real: np.ndarray, boxsize: Union[float, list], type: int = 2) -> np.ndarray:
    """
    Performs forward DST in 2D.

    Parameters
    ----------
    f_real : 2darray
        Real space data.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    type : int, optional
        Type of DST for scipy to perform.

    Returns
    -------
    f_fourier : ndarray
        Fourier modes.
    """
    assert f_real.ndim == 2, "Data must be 2 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_real))
        dy = dx
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        dx = boxsize[0] / float(len(f_real))
        dy = boxsize[1] / float(len(f_real[0]))
    f_fourier = scfft.dstn(f_real, type=type)
    f_fourier *= dx * dy * (1 / np.sqrt(2.0 * np.pi)) ** 2.0
    return f_fourier


def idst2D(
    f_fourier: np.ndarray, boxsize: Union[float, list], type: int = 2
) -> np.ndarray:
    """
    Performs backward DST in 2D.

    Parameters
    ----------
    f_fourier : 2darray
        Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    type : int, optional
        Type of iDST for scipy to perform.

    Returns
    -------
    f_real : 2darray
        Real space data.
    """
    assert f_fourier.ndim == 2, "Data must be 2 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_fourier))
        dy = dx
    else:
        assert (
            len(boxsize) == 2
        ), "Length of list of box dimensions must be equal to the dimenions 2."
        dx = boxsize[0] / float(len(f_fourier))
        dy = boxsize[1] / float(len(f_fourier[0]))
    f_real = scfft.idstn(f_fourier, type=type)
    f_real *= ((np.sqrt(2.0 * np.pi)) ** 2.0) / (dx * dy)
    return f_real


def dst3D(f_real: np.ndarray, boxsize: Union[float, list], type: int = 2) -> np.ndarray:
    """
    Performs forward DST in 3D.

    Parameters
    ----------
    f_real : 3darray
        Real space data.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    type : int, optional
        Type of DST for scipy to perform.

    Returns
    -------
    f_fourier : ndarray
        Fourier modes.
    """
    assert f_real.ndim == 3, "Data must be 3 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_real))
        dy = dx
        dz = dx
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        dx = boxsize[0] / float(len(f_real))
        dy = boxsize[1] / float(len(f_real[0]))
        dz = boxsize[2] / float(len(f_real[1]))
    f_fourier = scfft.dstn(f_real, type=type)
    f_fourier *= dx * dy * dz * (1 / np.sqrt(2.0 * np.pi)) ** 3.0
    return f_fourier


def idst3D(
    f_fourier: np.ndarray, boxsize: Union[float, list], type: int = 2
) -> np.ndarray:
    """
    Performs backward DST in 3D.

    Parameters
    ----------
    f_fourier : ndarray
        Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    type : int, optional
        Type of iDST for scipy to perform.

    Returns
    -------
    f_real : 3darray
        Real space data.
    """
    assert f_fourier.ndim == 3, "Data must be 3 dimensional"
    if np.isscalar(boxsize):
        dx = boxsize / float(len(f_fourier))
        dy = dx
        dz = dx
    else:
        assert (
            len(boxsize) == 3
        ), "Length of list of box dimensions must be equal to the dimenions 3."
        dx = boxsize[0] / float(len(f_fourier))
        dy = boxsize[1] / float(len(f_fourier[0]))
        dz = boxsize[2] / float(len(f_fourier[1]))
    f_real = scfft.idstn(f_fourier, type=type)
    f_real *= ((np.sqrt(2.0 * np.pi)) ** 3.0) / (dx * dy * dz)
    return f_real



def rfft1D(f_real: np.ndarray, boxsize: float, axis: int = -1) -> np.ndarray:
    """
    Performs forward real-to-complex FFT along one axis.

    Parameters
    ----------
    f_real : ndarray
        Real space data.
    boxsize : float
        Box size along the transformed axis.
    axis : int, optional
        Axis to perform the transform. Default is -1.

    Returns
    -------
    f_fourier : ndarray
        Fourier modes with axis length ``N // 2 + 1``.

    Notes
    -----
    The transform is normalised by ``(boxsize / N) / sqrt(2*pi)``.
    Float32 and float64 inputs produce complex64 and complex128 modes,
    respectively. The input array is preserved.
    """
    f_real = np.asarray(f_real)
    boxes, shape = _rfft_geometry(boxsize, f_real.shape[axis], 1)
    result = scfft.rfft(f_real, axis=axis)
    result *= boxes[0] / shape[0] / np.sqrt(2.0 * np.pi)
    return result


def irfft1D(
    f_fourier: np.ndarray, boxsize: float, ngrid: int, axis: int = -1
) -> np.ndarray:
    """
    Performs backward complex-to-real FFT along one axis.

    Parameters
    ----------
    f_fourier : ndarray
        Half-spectrum Fourier modes.
    boxsize : float
        Box size along the transformed axis.
    ngrid : int
        Original real space grid length along the transformed axis.
    axis : int, optional
        Axis to perform the transform. Default is -1.

    Returns
    -------
    f_real : ndarray
        Real space data with axis length ``ngrid``.

    Notes
    -----
    The original grid length is required for odd and even grids. The input
    spectrum is preserved, and the forward SHIFT normalisation is undone.
    """
    f_fourier = np.asarray(f_fourier)
    boxes, shape = _rfft_geometry(boxsize, ngrid, 1)
    if f_fourier.shape[axis] != shape[0] // 2 + 1:
        raise ValueError("Spectrum length does not match the real-space grid.")
    result = scfft.irfft(f_fourier, n=shape[0], axis=axis)
    result *= np.sqrt(2.0 * np.pi) * shape[0] / boxes[0]
    return result


def _rfft_nd(f, boxsize, ndim, ngrid=None):
    """
    Computes a normalised multidimensional real FFT or its inverse.

    Parameters
    ----------
    f : ndarray
        Real space data or half-spectrum Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ndim : int
        Number of transformed dimensions.
    ngrid : int or list, optional
        Original grid dimensions for an inverse transform. If None, perform
        a forward transform using the input shape.

    Returns
    -------
    result : ndarray
        Normalised half-spectrum or reconstructed real space data.
    """
    f = np.asarray(f)
    if f.ndim != ndim:
        raise ValueError(f"Data must be {ndim} dimensional.")
    boxes, shape = _rfft_geometry(boxsize, f.shape if ngrid is None else ngrid, ndim)
    scale = float(np.prod(np.asarray(boxes) / shape) / (2.0 * np.pi) ** (ndim / 2))
    if ngrid is None:
        result = scfft.rfftn(f)
        result *= scale
    else:
        expected = (*shape[:-1], shape[-1] // 2 + 1)
        if f.shape != expected:
            raise ValueError(f"Expected spectrum shape {expected}, received {f.shape}.")
        result = scfft.irfftn(f, s=shape, overwrite_x=False)
        result /= scale
    return result


def rfft2D(f_real: np.ndarray, boxsize: Union[float, list]) -> np.ndarray:
    """
    Performs forward real-to-complex FFT in 2D.

    Parameters
    ----------
    f_real : 2darray
        Real space data.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.

    Returns
    -------
    f_fourier : 2darray
        Fourier modes. The final axis has length ``N // 2 + 1``.

    Notes
    -----
    The transform is normalised by ``dx*dy / (2*pi)``
    using the original spacing along each axis. Float32 and float64
    inputs produce complex64 and complex128 modes, respectively.
    The input is preserved. Use ``kgrid2D_rfft`` for matching modes.
    """
    return _rfft_nd(f_real, boxsize, 2)


def irfft2D(
    f_fourier: np.ndarray, boxsize: Union[float, list], ngrid: Union[int, list]
) -> np.ndarray:
    """
    Performs backward complex-to-real FFT in 2D.

    Parameters
    ----------
    f_fourier : ndarray
        Half-spectrum Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Original real space grid division along one axis or a list for each
        axis. A scalar denotes equal grid dimensions.

    Returns
    -------
    f_real : 2darray
        Real space data with the original grid dimensions.

    Notes
    -----
    The original grid dimensions are required for odd and even grids.
    The input spectrum is preserved, and forward SHIFT normalisation
    is undone.
    """
    return _rfft_nd(f_fourier, boxsize, 2, ngrid=ngrid)


def rfft3D(f_real: np.ndarray, boxsize: Union[float, list]) -> np.ndarray:
    """
    Performs forward real-to-complex FFT in 3D.

    Parameters
    ----------
    f_real : 3darray
        Real space data.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.

    Returns
    -------
    f_fourier : 3darray
        Fourier modes. The final axis has length ``N // 2 + 1``.

    Notes
    -----
    The transform is normalised by ``dx*dy*dz / (2*pi)**1.5``
    using the original spacing along each axis. Float32 and float64
    inputs produce complex64 and complex128 modes, respectively.
    The input is preserved. Use ``kgrid3D_rfft`` for matching modes.
    """
    return _rfft_nd(f_real, boxsize, 3)


def irfft3D(
    f_fourier: np.ndarray, boxsize: Union[float, list], ngrid: Union[int, list]
) -> np.ndarray:
    """
    Performs backward complex-to-real FFT in 3D.

    Parameters
    ----------
    f_fourier : ndarray
        Half-spectrum Fourier modes.
    boxsize : float or list
        Box size or a list of the dimensions of each axis.
    ngrid : int or list
        Original real space grid division along one axis or a list for each
        axis. A scalar denotes equal grid dimensions.

    Returns
    -------
    f_real : 3darray
        Real space data with the original grid dimensions.

    Notes
    -----
    The original grid dimensions are required for odd and even grids.
    The input spectrum is preserved, and forward SHIFT normalisation
    is undone.
    """
    return _rfft_nd(f_fourier, boxsize, 3, ngrid=ngrid)
