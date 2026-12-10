import numpy as np

from contextlib import contextmanager
from operator import index
from threading import Lock
from typing import Any, Tuple, Optional, Union


def get_MPI_loop_size(loop_size: int, MPI_size: int) -> int:
    """
    Converts a loop size to the MPI loop size which distributes the loop across
    the cores.

    Parameters
    ----------
    loop_size : int
        Size of the loop.
    MPI_size : int
        Number of processors or MPI jobs.

    Returns
    -------
    MPI_loop_size : int
        Size of the MPI_loop.
    """
    MPI_loop_size = int(np.floor(loop_size / MPI_size))
    if MPI_loop_size * MPI_size < loop_size:
        MPI_loop_size += 1
    return MPI_loop_size


class MPI:


    def __init__(self, cache_send_buffers=True, max_send_buffer_bytes=None):
        """
        Initialises MPI with an optional persistent send workspace.

        Parameters
        ----------
        cache_send_buffers : bool, optional
            Retain one reusable send allocation. Default is True.
        max_send_buffer_bytes : int or None, optional
            Maximum retained workspace bytes per rank. None means no byte
            limit. See ``configure_send_workspace`` for memory semantics.
        """
        from mpi4py import MPI as mpi

        self.mpi = mpi
        self.comm = mpi.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        self.loop_size = None
        self.mpi_info = "Proc " + str(self.rank + 1) + " of " + str(self.size)
        self._send_workspace = None
        self._send_workspace_lock = Lock()
        self.configure_send_workspace(cache_send_buffers, max_send_buffer_bytes)


    @contextmanager
    def _send_workspace_guard(self):
        if not self._send_workspace_lock.acquire(blocking=False):
            raise RuntimeError("The MPI send workspace is already in use.")
        try:
            yield
        finally:
            self._send_workspace_lock.release()


    def configure_send_workspace(self, cache=True, max_bytes=None):
        """Configure send workspace retention on this rank.

        Parameters
        ----------
        cache : bool, optional
            Retain one reusable send allocation. Default is True.
        max_bytes : int or None, optional
            Maximum retained bytes per rank. None means no byte limit;
            requests above the limit use a temporary allocation. A value
            of zero disables retention. Changing configuration releases
            any retained allocation that exceeds the new limit.

        Notes
        -----
        This is a local operation; apply the desired configuration on every
        rank. Configuration and release are prohibited during workspace use.
        """
        if max_bytes is not None:
            max_bytes = index(max_bytes)
            if max_bytes < 0:
                raise ValueError("max_bytes must be non-negative.")
        with self._send_workspace_guard():
            self._cache_send_buffers = bool(cache)
            self._max_send_buffer_bytes = max_bytes
            if not cache or (
                max_bytes is not None and self.send_workspace_nbytes > max_bytes
            ):
                self._send_workspace = None


    @property
    def send_workspace_nbytes(self):
        """Number of bytes retained in this rank's send workspace."""
        return 0 if self._send_workspace is None else self._send_workspace.nbytes


    def release_send_workspace(self):
        """Drop the cached send allocation without changing cache settings.

        No workspace may be active. Memory registration and allocator caches
        are managed by MPI and NumPy, so process RSS need not fall immediately.
        """
        with self._send_workspace_guard():
            self._send_workspace = None


    @contextmanager
    def send_workspace(self, shape, dtype):
        """Borrow a contiguous send buffer until blocking communication ends.

        A single allocation is shared across shapes and non-object dtypes.
        Requests fitting its byte capacity reuse the same base address; larger
        requests replace it without geometric over-allocation. Oversized or
        disabled-cache requests are temporary and do not evict the cache.
        Single-rank requests are also temporary.

        The contents are uninitialised. Fill the buffer before sending it.
        Neither the buffer nor any view may escape this context as an output,
        and asynchronous communication must finish before leaving the context.
        Nested or concurrent use on the same MPI instance raises RuntimeError.
        This guard does not make other MPI operations thread-safe or ensure
        collective ordering across ranks.
        """
        dtype = np.dtype(dtype)
        if dtype.hasobject:
            raise TypeError("Object dtypes cannot be transferred as raw bytes.")
        shape = (index(shape),) if np.isscalar(shape) else tuple(map(index, shape))
        if any(length < 0 for length in shape):
            raise ValueError("Workspace dimensions must be non-negative.")
        # Python integer arithmetic avoids overflow for large grid sizes.
        nelements = 1
        for length in shape:
            nelements *= length
        nbytes = nelements * dtype.itemsize

        with self._send_workspace_guard():
            retain = (
                self.size > 1
                and self._cache_send_buffers
                and (self._max_send_buffer_bytes is None
                     or nbytes <= self._max_send_buffer_bytes)
                and nbytes > 0
            )
            if not retain:
                yield np.empty(shape, dtype=dtype)
            else:
                if self.send_workspace_nbytes < nbytes:
                    # Release the old allocation before allocating its replacement.
                    self._send_workspace = None
                    self._send_workspace = np.empty(nbytes, dtype=np.uint8)
                yield self._send_workspace[:nbytes].view(dtype).reshape(shape)


    def Barrier(self):
        """
        Tells all jobs to wait -- to ensure jobs are synchronised.
        """
        self.comm.Barrier()


    def set_loop(self, loop_size: int) -> int:
        """
        Sets the size of a distributed loop.

        Parameters
        ----------
        loop_size : int

        Yields
        ------
        Size of the MPI_loop.
        """
        self.loop_size = loop_size
        return get_MPI_loop_size(loop_size, self.size)
    

    def clean_loop(self):
        """
        Gets ride of loop_size definition.
        """
        self.loop_size = None


    def split(
        self,
        length: int,
        size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find the beginning and end indices for splitting an array across ranks.

        The array is divided as evenly as possible, with any remainder assigned
        to the lower-ranked partitions.

        Parameters
        ----------
        length : int
            Length of the array to split.
        size : int, optional
            Number of partitions. If not provided, ``self.size`` is used.

        Returns
        -------
        split1 : np.ndarray
            Starting index of each partition.
        split2 : np.ndarray
            Ending index of each partition.
        """
        if length < 0:
            raise ValueError("length must be non-negative.")

        nparts = self.size if size is None else size

        if nparts <= 0:
            raise ValueError("size must be greater than zero.")

        base, remainder = divmod(length, nparts)

        counts = np.full(nparts, base, dtype=int)
        counts[:remainder] += 1

        splits = np.empty(nparts + 1, dtype=int)
        splits[0] = 0
        splits[1:] = np.cumsum(counts)

        split1 = splits[:-1]
        split2 = splits[1:]

        return split1, split2

    
    def split_array(self, array: np.ndarray) -> np.ndarray:
        """
        Returns the values of the split array.

        Parameters
        ----------
        array : array_like
            Array to be split.

        Yields
        ------
        Split array.
        """
        split1, split2 = self.split(len(array))
        return array[split1[self.rank] : split2[self.rank]]


    def mpi_print(self, *value: Any) -> None:
        """
        Python print function using flush=True so print statements are outputed
        immediately in an MPI setting.
        """
        print(*value, flush=True)


    def mpi_print_zero(self, *value: Any) -> None:
        """
        Prints only at node rank = 0.
        """
        if self.rank == 0:
            self.mpi_print(*value)


    @staticmethod
    def _byte_view(data: np.ndarray) -> np.ndarray:
        """
        Return a one-dimensional byte view of a contiguous NumPy array.

        The view shares memory with the original array and does not
        perform any numerical conversion or data copying.
        """
        data = np.asarray(data)

        if data.dtype.hasobject:
            raise TypeError("Object dtypes cannot be transferred as raw bytes.")

        if not data.flags.c_contiguous:
            raise ValueError("MPI buffers must be C-contiguous.")

        return data.reshape(-1).view(np.uint8)
    

    def Bcast(self, data: np.ndarray, root: int = 0) -> None:
        """
        Broadcast a NumPy array from one MPI rank to all ranks.

        The array on the root rank is transferred to all other ranks, with
        received data written directly into their existing arrays.

        Supports numerical and structured dtypes. Array data is transferred
        as raw bytes to preserve the original dtype.

        Parameters
        ----------
        data : np.ndarray
            C-contiguous array containing the data to broadcast on the root
            rank, or the receive buffer on all other ranks. All ranks must
            provide arrays with the same dtype and total number of bytes.
        root : int, optional
            Rank containing the array to broadcast. Default is 0.

        Returns
        -------
        None
            The broadcast data is written directly into ``data`` on all
            non-root ranks. The root rank's array remains unchanged.

        Notes
        -----
        All ranks must call this function collectively with the same ``root``
        and compatible array buffers.

        The arrays may have different shapes, provided their total number
        of bytes is identical. Object dtypes are not supported.

        When the communicator contains only one rank, no communication or
        copying is performed.
        """
        if self.size == 1:
            return
        else:
            self.comm.Bcast([self._byte_view(data), self.mpi.BYTE], root=root)


    def bcast(self, data, root=0):
        """
        Broadcast a Python object from one MPI rank to all ranks.

        The object provided by the root rank is broadcast to every rank using
        the object-based MPI broadcast operation. Unlike ``Bcast``, this
        method supports arbitrary serializable Python objects rather than
        requiring a preallocated NumPy array.

        Parameters
        ----------
        data : Any
            Python object to broadcast on the root rank. On non-root ranks,
            this argument is ignored and may be None.
        root : int, optional
            Rank containing the object to broadcast. Default is 0.

        Returns
        -------
        dataout : Any
            Python object received from the root rank, returned on every
            MPI rank.

        Notes
        -----
        All ranks must call this function collectively with the same ``root``.

        This function uses the object-based ``mpi4py`` ``bcast`` collective
        and therefore uses Python serialization.

        When the communicator contains only one rank, the original object
        is returned directly without MPI communication or copying.
        """
        if self.size == 1:
            return data
        else:
            return self.comm.bcast(data, root=root)


    def Send_up(self, data: np.ndarray, tag: int = 10) -> np.ndarray:
        """
        Send an array to the next MPI rank and receive an array from the
        previous MPI rank.

        The rank ordering is periodic, such that the final rank sends to rank 0
        and rank 0 receives from the final rank.

        Parameters
        ----------
        data : np.ndarray
            Array to send to the next MPI rank.
        tag : int, optional
            MPI message tag used for the exchange. Default is 10.

        Returns
        -------
        dataout : np.ndarray
            Array received from the previous MPI rank.
        """
        if self.size == 1:
            return np.ascontiguousarray(data).copy()
        else:
            source = (self.rank - 1) % self.size
            dest = (self.rank + 1) % self.size

            datain = np.ascontiguousarray(data)
            dataout = np.empty_like(datain, dtype=data.dtype)

            self.comm.Sendrecv(
                sendbuf=[datain.view(np.uint8), self.mpi.BYTE],
                dest=dest,
                sendtag=tag,
                recvbuf=[dataout.view(np.uint8), self.mpi.BYTE],
                source=source,
                recvtag=tag,
            )

            return dataout  


    def Send_up_variable(
        self,
        data: np.ndarray,
        tag: int = 10,
    ) -> np.ndarray:
        """
        Send a variable-length array to the next MPI rank and receive a
        variable-length array from the previous MPI rank.

        The rank ordering is periodic, such that the final rank sends to rank 0
        and rank 0 receives from the final rank.

        The array may vary in length along its first axis. Any trailing
        dimensions and the dtype must be compatible between neighbouring ranks.

        Parameters
        ----------
        data : np.ndarray
            Array to send to the next MPI rank.
        tag : int, optional
            Base MPI message tag used for the exchange. The size exchange uses
            ``tag`` and the data exchange uses ``tag + 1``. Default is 10.

        Returns
        -------
        dataout : np.ndarray
            Array received from the previous MPI rank.
        """
        if self.size == 1:
            return np.ascontiguousarray(data).copy()
        else:
            source = (self.rank - 1) % self.size
            dest = (self.rank + 1) % self.size

            datain = np.ascontiguousarray(data)

            # Exchange the length of the first axis.
            sendcount = np.array([datain.shape[0]], dtype=np.int64)
            recvcount = np.empty(1, dtype=np.int64)

            self.comm.Sendrecv(
                sendbuf=sendcount,
                dest=dest,
                sendtag=tag,
                recvbuf=recvcount,
                source=source,
                recvtag=tag,
            )

            # Allocate the receive buffer with matching trailing dimensions.
            dataout = np.empty(
                (recvcount[0], *datain.shape[1:]),
                dtype=datain.dtype,
            )
            
            # Exchange the array data.
            self.comm.Sendrecv(
                sendbuf=[datain.view(np.uint8), self.mpi.BYTE],
                dest=dest,
                sendtag=tag + 1,
                recvbuf=[dataout.view(np.uint8), self.mpi.BYTE],
                source=source,
                recvtag=tag + 1,
            )

            return dataout


    def Send_down(
        self,
        data: np.ndarray,
        tag: int = 20,
    ) -> np.ndarray:
        """
        Send an array to the previous MPI rank and receive an array from the
        next MPI rank.

        The rank ordering is periodic, such that rank 0 sends to the final rank
        and the final rank receives from rank 0.

        Parameters
        ----------
        data : np.ndarray
            Array to send to the previous MPI rank.
        tag : int, optional
            MPI message tag used for the exchange. Default is 20.

        Returns
        -------
        dataout : np.ndarray
            Array received from the next MPI rank.
        """
        if self.size == 1:
            return np.ascontiguousarray(data).copy()
        else:
            dest = (self.rank - 1) % self.size
            source = (self.rank + 1) % self.size

            datain = np.ascontiguousarray(data)
            dataout = np.empty_like(datain, dtype=data.dtype)
            
            self.comm.Sendrecv(
                sendbuf=[datain.view(np.uint8), self.mpi.BYTE],
                dest=dest,
                sendtag=tag,
                recvbuf=[dataout.view(np.uint8), self.mpi.BYTE],
                source=source,
                recvtag=tag,
            )

            return dataout


    def Send_down_variable(
        self,
        data: np.ndarray,
        tag: int = 20,
    ) -> np.ndarray:
        """
        Send a variable-length array to the previous MPI rank and receive a
        variable-length array from the next MPI rank.

        The rank ordering is periodic, such that rank 0 sends to the final rank
        and the final rank receives from rank 0.

        The array is assumed to vary only along the first axis. Any trailing
        dimensions must be the same on all ranks.

        Parameters
        ----------
        data : np.ndarray
            Array to send to the previous MPI rank.
        tag : int, optional
            Base MPI message tag used for the exchange. The size exchange uses
            ``tag`` and the data exchange uses ``tag + 1``. Default is 20.

        Returns
        -------
        dataout : np.ndarray
            Array received from the next MPI rank.

        Notes
        -----
        This function first exchanges the length of the first axis, then
        allocates the required receive buffer, and finally exchanges the data.

        All ranks must call this function collectively with compatible trailing
        dimensions and dtype.
        """
        if self.size == 1:
            return np.ascontiguousarray(data).copy()
        else:
            dest = (self.rank - 1) % self.size
            source = (self.rank + 1) % self.size

            datain = np.ascontiguousarray(data)

            # Exchange the length of the first axis.
            sendcount = np.array([datain.shape[0]], dtype=np.int64)
            recvcount = np.empty(1, dtype=np.int64)

            self.comm.Sendrecv(
                sendbuf=sendcount,
                dest=dest,
                sendtag=tag,
                recvbuf=recvcount,
                source=source,
                recvtag=tag,
            )

            # Allocate the receive buffer with matching trailing dimensions.
            dataout = np.empty(
                (recvcount[0], *datain.shape[1:]),
                dtype=datain.dtype,
            )

            # Exchange the array data.
            self.comm.Sendrecv(
                sendbuf=[datain.view(np.uint8), self.mpi.BYTE],
                dest=dest,
                sendtag=tag + 1,
                recvbuf=[dataout.view(np.uint8), self.mpi.BYTE],
                source=source,
                recvtag=tag + 1,
            )

            return dataout


    def gather(self, data, root: int = 0):
        """
        Gather Python objects from all MPI ranks onto one rank.

        Unlike ``Gather``, this operation preserves each rank's contribution
        as a separate Python object rather than concatenating numerical arrays.

        Parameters
        ----------
        data : Any
            Python object contributed by the local MPI rank.
        root : int, optional
            Rank on which the gathered objects are returned. Default is 0.

        Returns
        -------
        dataout : list or None
            List containing one object from each MPI rank on the root rank.
            Returns None on all other ranks.

        Notes
        -----
        This function uses the object-based ``mpi4py`` ``gather`` collective
        and therefore uses Python serialization.
        """
        if self.size == 1:
            return [data]
        else:
            return self.comm.gather(data, root=root)

    
    def Gather(
        self,
        data: np.ndarray,
        root: int = 0,
    ) -> Optional[np.ndarray]:
        """
        Gather one-dimensional NumPy arrays onto a single MPI rank.

        Arrays contributed by each rank are concatenated in rank order,
        preserving the relative ordering of entries within each rank.
        Uses ``Gather`` when all ranks contribute equal-sized arrays and
        ``Gatherv`` otherwise.

        Supports numerical and structured dtypes. Array data is transferred
        as raw bytes to preserve the original dtype.

        Parameters
        ----------
        data : np.ndarray
            One-dimensional array containing the local contribution to the
            gathered output. All ranks must provide arrays with the same dtype,
            although their lengths may differ.
        root : int, optional
            Rank on which the gathered array is returned. Default is 0.

        Returns
        -------
        dataout : np.ndarray or None
            One-dimensional array containing the concatenated contributions
            from all ranks, returned on the root rank. The output preserves
            the input dtype and is C-contiguous. Returns None on all
            non-root ranks.

        Notes
        -----
        All ranks must call this function collectively with the same ``root``
        and compatible dtypes.

        Individual ranks may contribute empty arrays.

        When the communicator contains only one rank, a copy of the input
        array is returned without MPI communication.
        """
        data = np.ascontiguousarray(data)

        if data.ndim != 1:
            raise ValueError("Gather requires one-dimensional arrays.")

        if self.size == 1:
            return data.copy()
        else:

            # Determine the number of entries contributed by each rank.
            nlocal = np.array([data.size], dtype=np.int64)
            counts = np.empty(self.size, dtype=np.int64)

            self.comm.Allgather(nlocal, counts)

            # Allocate the receive array.
            if self.rank == root:
                dataout = np.empty(int(counts.sum()), dtype=data.dtype)
                recvbuf = self._byte_view(dataout)
            else:
                dataout = None
                recvbuf = None

            sendbuf = self._byte_view(data)

            if np.all(counts == counts[0]):

                self.comm.Gather(
                    [sendbuf, self.mpi.BYTE],
                    [recvbuf, self.mpi.BYTE] if self.rank == root else None,
                    root=root,
                )

            else:

                # Convert element counts and displacements to bytes.
                bytecounts = counts * data.dtype.itemsize

                bytedispls = np.zeros(self.size, dtype=np.int64)
                bytedispls[1:] = np.cumsum(bytecounts[:-1])

                self.comm.Gatherv(
                    [sendbuf, self.mpi.BYTE],
                    [
                        recvbuf,
                        bytecounts,
                        bytedispls,
                        self.mpi.BYTE,
                    ] if self.rank == root else None,
                    root=root,
                )

            return dataout


    def Scatter(
        self,
        data: Optional[np.ndarray],
        dtype: np.dtype,
        root: int = 0,
    ) -> np.ndarray:
        """
        Distribute a one-dimensional NumPy array across MPI ranks.

        The input array is divided as evenly as possible, with any remainder
        assigned to the lower-ranked partitions. Uses ``Scatter`` when all
        partitions have equal sizes and ``Scatterv`` otherwise.

        Supports numerical and structured dtypes. Array data is transferred
        as raw bytes to preserve the original dtype.

        Parameters
        ----------
        data : np.ndarray or None
            One-dimensional array to distribute. Must be provided on the root
            rank. On all other ranks, ``data`` may be None.
        dtype : np.dtype
            Expected dtype of the input array and the distributed output.
            Must be identical on all ranks.
        root : int, optional
            Rank containing the input array. Default is 0.

        Returns
        -------
        data_local : np.ndarray
            One-dimensional array containing the partition assigned to the
            local MPI rank. The output preserves the input dtype and is
            C-contiguous.

        Notes
        -----
        All ranks must call this function collectively with the same ``dtype``
        and ``root``.

        When the communicator contains only one rank, a copy of the input
        array is returned without MPI communication.
        """
        dtype = np.dtype(dtype)

        # Validate input on the root rank.
        if self.rank == root:

            if data is None:
                raise ValueError("data cannot be None on the root rank.")

            data = np.ascontiguousarray(data)

            if data.ndim != 1:
                raise ValueError("Scatter requires one-dimensional arrays.")

            if data.dtype != dtype:
                raise TypeError("Input dtype does not match requested dtype.")

        # Serial case.
        if self.size == 1:
            return data.copy()

        else:

            # Determine global array length.
            n = np.empty(1, dtype=np.int64)

            if self.rank == root:
                n[0] = data.size

            self.Bcast(n, root=root)

            split1, split2 = self.split(int(n[0]))
            counts = split2 - split1

            data_local = np.empty(
                int(counts[self.rank]),
                dtype=dtype,
            )

            sendbuf = self._byte_view(data) if self.rank == root else None
            recvbuf = self._byte_view(data_local)

            if np.all(counts == counts[0]):

                self.comm.Scatter(
                    [sendbuf, self.mpi.BYTE] if self.rank == root else None,
                    [recvbuf, self.mpi.BYTE],
                    root=root,
                )

            else:

                # Convert element counts and displacements to bytes.
                bytecounts = counts * dtype.itemsize
                bytedispls = split1 * dtype.itemsize

                self.comm.Scatterv(
                    [
                        sendbuf,
                        bytecounts,
                        bytedispls,
                        self.mpi.BYTE,
                    ] if self.rank == root else None,
                    [recvbuf, self.mpi.BYTE],
                    root=root,
                )

            return data_local


    def Alltoall(
        self,
        sendbuf: np.ndarray,
        recvbuf: np.ndarray,
    ) -> None:
        """
        Perform an equal-sized all-to-all exchange of NumPy arrays.

        Each rank divides its send buffer into equally sized segments, sending
        the segment at position ``i`` to rank ``i``. Received segments are
        stored in source-rank order in the receive buffer.

        Supports numerical and structured dtypes. Array data is transferred
        as raw bytes to preserve the original dtype.

        Parameters
        ----------
        sendbuf : np.ndarray
            C-contiguous array containing the data to send. The total number
            of bytes must be divisible by the number of MPI ranks.
        recvbuf : np.ndarray
            C-contiguous array into which received data is written. Must have
            the same dtype and total number of bytes as ``sendbuf``.

        Returns
        -------
        None
            The received data is written directly into ``recvbuf``.

        Notes
        -----
        All ranks must call this function collectively with compatible buffer
        sizes and dtypes. Each rank must send the same number of bytes to
        every destination rank.

        The buffers may have different shapes, provided their total number
        of bytes is identical. Object dtypes are not supported.

        When the communicator contains only one rank, the send buffer is
        copied directly into the receive buffer without MPI communication.
        """
        sendbuf = np.asarray(sendbuf)
        recvbuf = np.asarray(recvbuf)

        if sendbuf.dtype != recvbuf.dtype:
            raise TypeError("Send and receive dtypes must match.")

        sendbytes = self._byte_view(sendbuf)
        recvbytes = self._byte_view(recvbuf)

        if sendbytes.size != recvbytes.size:
            raise ValueError("Send and receive buffers must have equal sizes.")

        if sendbytes.size % self.size != 0:
            raise ValueError("Buffer size cannot be divided equally among ranks.")

        if self.size == 1:
            np.copyto(recvbytes, sendbytes)
            return
        else:
            self.comm.Alltoall(
                [sendbytes, self.mpi.BYTE],
                [recvbytes, self.mpi.BYTE],
            )


    def Alltoallv(
        self,
        sendbuf: np.ndarray,
        sendcounts: np.ndarray,
        senddispls: np.ndarray,
        recvbuf: np.ndarray,
        recvcounts: np.ndarray,
        recvdispls: np.ndarray,
    ) -> None:
        """
        Perform a variable-sized all-to-all exchange of NumPy arrays.

        Each rank sends a potentially different number of elements to every
        destination rank. Send counts and displacements specify the segments
        to transfer, while receive counts and displacements specify where
        incoming segments are stored in the receive buffer.

        Supports numerical and structured dtypes. Array data is transferred
        as raw bytes to preserve the original dtype. Counts and displacements
        are specified in array elements and converted internally to bytes.

        Parameters
        ----------
        sendbuf : np.ndarray
            C-contiguous array containing the data to send.
        sendcounts : np.ndarray
            One-dimensional integer array of length ``self.size`` specifying
            the number of elements sent to each destination rank.
        senddispls : np.ndarray
            One-dimensional integer array of length ``self.size`` specifying
            the starting offset of each outgoing segment in ``sendbuf``.
        recvbuf : np.ndarray
            C-contiguous array into which received data is written.
            Must have the same dtype as ``sendbuf``.
        recvcounts : np.ndarray
            One-dimensional integer array of length ``self.size`` specifying
            the number of elements received from each source rank.
        recvdispls : np.ndarray
            One-dimensional integer array of length ``self.size`` specifying
            the starting offset of each incoming segment in ``recvbuf``.

        Returns
        -------
        None
            The received data is written directly into ``recvbuf``.

        Notes
        -----
        All ranks must call this function collectively with compatible dtypes
        and matching communication counts. The number of elements sent from
        rank ``i`` to rank ``j`` must equal the number of elements rank ``j``
        expects to receive from rank ``i``.

        Counts and displacements must be non-negative and describe segments
        within their respective buffers. The send and receive buffers may
        have different sizes and shapes. Object dtypes are not supported.

        Unlike ``Alltoall``, the number of elements exchanged with each rank
        may differ, and the specified segments need not cover the entire
        buffers. Elements outside the receiving segments remain unchanged.

        When the communicator contains only one rank, the specified segment
        is copied directly from the send buffer to the receive buffer
        without MPI communication.
        """
        sendbuf = np.asarray(sendbuf)
        recvbuf = np.asarray(recvbuf)

        if sendbuf.dtype != recvbuf.dtype:
            raise TypeError("Send and receive dtypes must match.")

        itemsize = sendbuf.dtype.itemsize

        sendbytes = self._byte_view(sendbuf)
        recvbytes = self._byte_view(recvbuf)

        # Convert counts and displacements to bytes.
        sendcounts_bytes = np.asarray(sendcounts, dtype=np.int64) * itemsize
        recvcounts_bytes = np.asarray(recvcounts, dtype=np.int64) * itemsize

        senddispls_bytes = np.asarray(senddispls, dtype=np.int64) * itemsize
        recvdispls_bytes = np.asarray(recvdispls, dtype=np.int64) * itemsize

        if self.size == 1:
            sendcount = int(sendcounts_bytes[0])
            recvcount = int(recvcounts_bytes[0])

            senddispl = int(senddispls_bytes[0])
            recvdispl = int(recvdispls_bytes[0])

            if sendcount != recvcount:
                raise ValueError("Send and receive counts must match.")

            if (
                sendcount < 0
                or senddispl < 0
                or recvdispl < 0
                or senddispl + sendcount > sendbytes.size
                or recvdispl + recvcount > recvbytes.size
            ):
                raise ValueError("Invalid counts or displacements.")

            np.copyto(
                recvbytes[recvdispl:recvdispl + recvcount],
                sendbytes[senddispl:senddispl + sendcount],
            )

        else:

            self.comm.Alltoallv(
                [
                    sendbytes,
                    sendcounts_bytes,
                    senddispls_bytes,
                    self.mpi.BYTE,
                ],
                [
                    recvbytes,
                    recvcounts_bytes,
                    recvdispls_bytes,
                    self.mpi.BYTE,
                ],
            )


    def Alltoall_arrays(
        self,
        data: np.ndarray,
        ranks: np.ndarray,
    ) -> np.ndarray:
        """
        Redistribute entries of an array to specified MPI ranks.

        The first axis of ``data`` identifies independently distributed entries.
        Entries are grouped by destination rank and exchanged using
        ``Alltoallv``.

        Parameters
        ----------
        data : np.ndarray
            Array whose first axis identifies independently distributed entries.
            All ranks must use compatible trailing dimensions and dtype.
        ranks : np.ndarray
            Integer destination MPI rank for each entry along the first axis.

        Returns
        -------
        dataout : np.ndarray
            Entries assigned to the local MPI rank.

        Notes
        -----
        Entries sent from a given source rank preserve their relative ordering.
        Received entries are grouped in source-rank order.
        """
        data = np.asarray(data)
        ranks = np.asarray(ranks)

        if data.ndim == 0:
            raise ValueError("data must have at least one dimension.")

        if ranks.ndim != 1:
            raise ValueError("ranks must be a one-dimensional array.")

        if data.shape[0] != ranks.size:
            raise ValueError(
                "The number of destination ranks must match data.shape[0]."
            )

        if not np.issubdtype(ranks.dtype, np.integer):
            raise TypeError("ranks must contain integer MPI ranks.")

        if np.any((ranks < 0) | (ranks >= self.size)):
            raise ValueError("Destination MPI rank is out of range.")

        # Serial case: all entries belong to rank 0.
        if self.size == 1:
            return np.array(data, copy=True, order="C")
        else:
            # Group entries by destination while preserving relative ordering
            # within each destination.
            order = np.argsort(ranks, kind="stable")
            senddata = np.ascontiguousarray(data[order])

            # Number of rows being sent to each rank.
            sendcounts_rows = np.bincount(
                ranks,
                minlength=self.size,
            ).astype(np.int64)

            recvcounts_rows = np.empty_like(sendcounts_rows)

            self.Alltoall(
                sendcounts_rows,
                recvcounts_rows,
            )

            # Number of dtype elements in each row.
            row_size = int(np.prod(data.shape[1:], dtype=np.int64))

            sendcounts = sendcounts_rows * row_size
            recvcounts = recvcounts_rows * row_size

            senddispls = np.zeros(self.size, dtype=np.int64)
            recvdispls = np.zeros(self.size, dtype=np.int64)

            senddispls[1:] = np.cumsum(sendcounts[:-1])
            recvdispls[1:] = np.cumsum(recvcounts[:-1])

            # Allocate the receiving array.
            dataout = np.empty(
                (int(recvcounts_rows.sum()), *data.shape[1:]),
                dtype=data.dtype,
            )

            # Exchange the array entries.
            self.Alltoallv(
                senddata.reshape(-1),
                sendcounts,
                senddispls,
                dataout.reshape(-1),
                recvcounts,
                recvdispls,
            )

            return dataout
            

    def Sum(
        self,
        data: Union[np.ndarray, int, float],
        root: int = 0,
    ) -> Union[np.ndarray, int, float, None]:
        """
        Sum values across all MPI ranks onto a single rank.

        Parameters
        ----------
        data : np.ndarray, int or float
            Local value or array to include in the global sum.
        root : int, optional
            MPI rank on which the summed result is returned. Default is 0.

        Returns
        -------
        result : np.ndarray, int, float or None
            Sum of the input values across all MPI ranks on the root rank.
            Returns None on all other ranks.
        """
        if self.size == 1:
            data = np.asarray(data)

            if data.ndim == 0:
                return data.item()

            return data.copy()
        else:
            sendbuf = np.asarray(data)

            if self.rank == root:
                recvbuf = np.empty_like(sendbuf)
            else:
                recvbuf = None

            self.comm.Reduce(
                sendbuf,
                recvbuf,
                op=self.mpi.SUM,
                root=root,
            )

            if self.rank != root:
                return None

            if recvbuf.ndim == 0:
                return recvbuf.item()

            return recvbuf


    def Mean(self, data: np.ndarray):
        """
        Compute the mean of a distributed array across all MPI ranks.

        The calculation preserves the natural precision of the input array.
        Integer arrays are promoted to double precision, consistent with the
        usual behaviour of NumPy mean operations.

        Parameters
        ----------
        data : np.ndarray
            Local portion of the distributed array.

        Returns
        -------
        mean : scalar
            Global mean, returned on every MPI rank.
        """
        data = np.asarray(data)
        
        if np.issubdtype(data.dtype, np.integer):
            dtype = np.float64
        elif data.dtype == np.float16:
            dtype = np.float32
        else:
            dtype = data.dtype

        dtype = np.dtype(dtype)
        
        if self.size == 1:
            if data.size == 0:
                raise ValueError(
                    "Cannot compute the mean of an empty distributed array."
                )
            return np.mean(data, dtype=dtype)
        else:

            local_sum = np.array(
                [np.sum(data, dtype=dtype)],
                dtype=dtype,
            )
            global_sum = np.empty_like(local_sum)

            local_count = np.array(
                [data.size],
                dtype=np.int64,
            )
            global_count = np.empty_like(local_count)

            self.comm.Allreduce(
                local_sum,
                global_sum,
                op=self.mpi.SUM,
            )

            self.comm.Allreduce(
                local_count,
                global_count,
                op=self.mpi.SUM,
            )

            if global_count[0] == 0:
                raise ValueError(
                    "Cannot compute the mean of an empty distributed array."
                )

            return dtype.type(global_sum[0] / global_count[0])


    def Min(self, data: np.ndarray):
        """
        Find the global minimum across all MPI ranks.

        Empty local arrays are ignored when determining the global minimum.

        Parameters
        ----------
        data : np.ndarray
            Local portion of the distributed array.

        Returns
        -------
        minval : scalar
            Global minimum, returned on every MPI rank.
        """
        data = np.asarray(data)

        if data.dtype.kind not in "biuf":
            raise TypeError(f"Min does not support dtype {data.dtype}.")

        if self.size == 1:
            return np.min(data)
        else:
            if np.issubdtype(data.dtype, np.floating):
                local_min = np.inf if data.size == 0 else np.min(data)

            elif np.issubdtype(data.dtype, np.integer):
                local_min = (
                    np.iinfo(data.dtype).max
                    if data.size == 0
                    else np.min(data)
                )

            else:  # Only bool remains after dtype validation above.
                local_min = True if data.size == 0 else np.min(data)

            sendbuf = np.array([local_min], dtype=data.dtype)
            recvbuf = np.empty_like(sendbuf)

            self.comm.Allreduce(
                sendbuf,
                recvbuf,
                op = self.mpi.LAND if data.dtype == np.dtype(bool) else self.mpi.MIN
            )

            return recvbuf[0]


    def Max(self, data: np.ndarray):
        """
        Find the global maximum across all MPI ranks.

        Empty local arrays are ignored when determining the global maximum.

        Parameters
        ----------
        data : np.ndarray
            Local portion of the distributed array.

        Returns
        -------
        maxval : scalar
            Global maximum, returned on every MPI rank.
        """
        data = np.asarray(data)

        if data.dtype.kind not in "biuf":
            raise TypeError(f"Max does not support dtype {data.dtype}.")

        if self.size == 1:
            return np.max(data)
        else:
            data = np.asarray(data)

            if np.issubdtype(data.dtype, np.floating):
                local_max = -np.inf if data.size == 0 else np.max(data)

            elif np.issubdtype(data.dtype, np.integer):
                local_max = (
                    np.iinfo(data.dtype).min
                    if data.size == 0
                    else np.max(data)
                )

            else:  # Only bool remains after dtype validation above.
                local_max = False if data.size == 0 else np.max(data)

            sendbuf = np.array([local_max], dtype=data.dtype)
            recvbuf = np.empty_like(sendbuf)

            self.comm.Allreduce(
                sendbuf,
                recvbuf,
                op = self.mpi.LOR if data.dtype == np.dtype(bool) else self.mpi.MAX
            )

            return recvbuf[0]
    

    def end(self): # pragma: no cover
        """
        Ends MPI environment.
        """
        self.mpi.Finalize()
