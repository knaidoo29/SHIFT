"""Measure actual SHIFT transforms; run as a module from the repository root.

Example: mpiexec -n 3 python -m benchmarks.mpi_transforms --grid 48 36 24
Set FFT/BLAS thread environment variables before launching Python.
"""

import argparse
from contextlib import contextmanager
import importlib
import json
from time import perf_counter

import numpy as np

from shift.mpiutils import MPI

transforms = importlib.import_module('shift.cart.mpi_fft')


class Timings:
    """Instrument transform boundaries without changing packing or collectives."""

    def __init__(self):
        self.local = 0.0
        self.redistribution = 0.0
        self.communication = 0.0

    def wrap(self, function, phase):
        def measured(*args, **kwargs):
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                setattr(self, phase, getattr(self, phase) + perf_counter() - start)
        return measured

    @contextmanager
    def instrument(self, mpi, ndim, kind):
        originals = {}
        names = [f'slab_{kind}1D', f'slab_i{kind}1D',
                 f'redistribute_forward_{ndim}D', f'redistribute_backward_{ndim}D']
        if kind == 'rfft':
            names.extend(['slab_fft1D', 'slab_ifft1D'])
        for name in names:
            originals[name] = getattr(transforms, name)
            phase = 'local' if name.startswith('slab_') else 'redistribution'
            setattr(transforms, name, self.wrap(originals[name], phase))
        alltoall, alltoallv = mpi.Alltoall, mpi.Alltoallv
        mpi.Alltoall = self.wrap(alltoall, 'communication')
        mpi.Alltoallv = self.wrap(alltoallv, 'communication')
        try:
            yield
        finally:
            for name, function in originals.items():
                setattr(transforms, name, function)
            mpi.Alltoall, mpi.Alltoallv = alltoall, alltoallv

    def measure(self, mpi, function, *args):
        self.local = self.redistribution = self.communication = 0.0
        mpi.Barrier()
        start = perf_counter()
        result = function(*args)
        total = perf_counter() - start
        # This residual includes allocation, packing, unpacking, splitting and
        # count/displacement bookkeeping. No extra barriers inside transforms.
        values = np.array([total, self.local,
                           max(0.0, self.redistribution - self.communication),
                           self.communication])
        maxima = np.empty_like(values)
        mpi.comm.Allreduce(values, maxima, op=mpi.mpi.MAX)
        return result, maxima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', nargs='+', type=int, default=[64, 64, 64])
    parser.add_argument('--dtype', choices=['float32', 'float64'], default='float32')
    parser.add_argument('--kind', choices=['fft', 'rfft', 'dct', 'dst'], default='fft')
    parser.add_argument('--cache', choices=['both', 'cached', 'uncached'], default='both')
    parser.add_argument('--max-bytes', type=int, default=None,
                        help='Maximum cached bytes per rank')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeat', type=int, default=5)
    args = parser.parse_args()
    if len(args.grid) not in (2, 3) or min(args.grid) <= 0:
        parser.error('--grid requires two or three positive dimensions')
    if args.repeat < 1 or args.warmup < 0:
        parser.error('--repeat must be positive and --warmup non-negative')
    if args.max_bytes is not None and args.max_bytes < 0:
        parser.error('--max-bytes must be non-negative')

    mpi = MPI()
    if min(args.grid[:2]) < mpi.size:
        parser.error('each distributed dimension must be at least the rank count')
    ndim = len(args.grid)
    x1, x2 = mpi.split(args.grid[0])
    local_shape = (int(x2[mpi.rank] - x1[mpi.rank]), *args.grid[1:])
    # Generate only local real data; never allocate a global reference mesh.
    data = np.random.default_rng(mpi.rank).standard_normal(
        local_shape, dtype=np.dtype(args.dtype))
    forward = getattr(transforms, f'mpi_{args.kind}{ndim}D')
    backward = getattr(transforms, f'mpi_i{args.kind}{ndim}D')
    timer = Timings()
    phases = ['total', 'local_transform', 'pack_unpack_alloc_metadata', 'communication']
    if mpi.rank == 0:
        print(json.dumps(dict(grid=args.grid, dtype=args.dtype, kind=args.kind,
                              ranks=mpi.size, numpy=np.__version__,
                              mpi_library=mpi.mpi.Get_library_version().strip(),
                              timing='seconds; maximum across ranks per phase per call')),
              flush=True)
    modes = [True, False] if args.cache == 'both' else [args.cache == 'cached']
    for cache in modes:
        mpi.release_send_workspace()
        mpi.configure_send_workspace(cache=cache, max_bytes=args.max_bytes)
        samples = {'forward': [], 'inverse': []}
        with timer.instrument(mpi, ndim, args.kind):
            for iteration in range(1 + args.warmup + args.repeat):
                spectrum, ftime = timer.measure(mpi, forward, data, args.grid, args.grid, mpi)
                recovered, itime = timer.measure(mpi, backward, spectrum, args.grid, args.grid, mpi)
                if iteration == 0:
                    first = {'forward': ftime, 'inverse': itime}
                elif iteration > args.warmup:
                    samples['forward'].append(ftime)
                    samples['inverse'].append(itime)
                # Drop outputs between calls so memory use matches an ordinary
                # forward/inverse loop. Returned arrays never own the workspace.
                if iteration == args.warmup + args.repeat:
                    error = float(np.max(np.abs(recovered - data)))
                del spectrum, recovered
        error = mpi.comm.allreduce(error, op=mpi.mpi.MAX)
        local_bytes = mpi.send_workspace_nbytes
        max_bytes = mpi.comm.allreduce(local_bytes, op=mpi.mpi.MAX)
        total_bytes = mpi.comm.allreduce(local_bytes, op=mpi.mpi.SUM)
        if mpi.rank == 0:
            for direction in ('forward', 'inverse'):
                measurements = np.asarray(samples[direction])
                print(json.dumps(dict(
                    cache=cache, direction=direction,
                    first=dict(zip(phases, first[direction].tolist())),
                    steady_mean=dict(zip(phases, measurements.mean(axis=0).tolist())),
                    steady_min=dict(zip(phases, measurements.min(axis=0).tolist())),
                    steady_max=dict(zip(phases, measurements.max(axis=0).tolist())),
                    retained_bytes_max_rank=max_bytes, retained_bytes_global=total_bytes,
                    reconstruction_max_abs=error,
                )), flush=True)
        mpi.release_send_workspace()


if __name__ == '__main__':
    main()
