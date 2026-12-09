Persistent MPI send workspaces
==============================

Distributed FFTs, DSTs and DCTs redistribute x slabs to y slabs and back.
Repeatedly allocating the packed send array can make communication expensive.
COSMA8 experiments with a 1536 cubed complex64 mesh and 256 ranks measured
approximately 2.44 seconds per forward exchange with fresh send allocations,
versus 0.38 seconds with reused send memory. Memory registration caching may
explain this difference, but the mechanism has not been established. These
measurements motivate this optimisation; improvements depend on the machine,
MPI implementation and workload.

Workspace lifetime and memory
-----------------------------

Each ``shift.mpiutils.MPI`` instance retains at most one send allocation. Reuse
that instance across transforms to benefit from the cache::

    mpi = shift.mpiutils.MPI()
    modes = shift.cart.mpi_fft3D(field, boxsize, ngrid, mpi)
    reconstructed = shift.cart.mpi_ifft3D(modes, boxsize, ngrid, mpi)
    print(mpi.send_workspace_nbytes)  # retained bytes on this rank
    mpi.release_send_workspace()

The allocation is shared across forward/inverse transforms, transform families,
shapes and dtypes. A request fitting the existing byte capacity uses the same
base address. A larger request replaces the allocation with exactly the required
capacity; there is no geometric growth or per-shape cache. Smaller subsequent
transforms retain the larger capacity until explicit release. Release drops
SHIFT's reference, but NumPy's allocator and MPI's registration caches control
when physical memory is returned to the operating system.

A complex64 1536 cubed mesh needs approximately 29 GB (27 GiB) of retained send
memory across all ranks with equal slabs. Unequal or rectangular decompositions
may require different local capacities in each direction; each rank retains the
largest request it has encountered. Reusing the same MPI instance avoids
retaining independent workspaces for every transform family or mesh resolution.
Separate instances have separate allocations.

To disable retention, or limit retained memory per rank::

    mpi = shift.mpiutils.MPI(cache_send_buffers=False)
    # Alternatively, set a 256 MiB per-rank limit at construction:
    mpi = shift.mpiutils.MPI(max_send_buffer_bytes=256 * 1024**2)

    # Configure an existing instance on every rank:
    mpi.configure_send_workspace(cache=False)
    mpi.configure_send_workspace(cache=True, max_bytes=256 * 1024**2)
    mpi.configure_send_workspace()  # enable caching without a byte limit

A zero limit disables retention. Requests exceeding the limit use temporary
send arrays and leave any smaller cached allocation intact. The limit controls
retained workspace bytes, not total process memory or transient allocations.
Disabling caching clears the allocation, as does lowering the limit below its
current capacity. Configuration and release are local operations and introduce
no collectives.

Packing and ownership
---------------------

All four 2D/3D redistribution functions use the workspace: equal slabs use
``Alltoall`` and unequal slabs use ``Alltoallv``. They copy input views directly
into the destination workspace, avoiding flattening copies of strided source
blocks. The collective wrappers retain their existing byte-transfer semantics.
Single-rank redistribution returns an independent copy without borrowing or
allocating a send workspace.

Receive arrays are freshly allocated for each operation. In particular,
equal-slab forward redistribution returns a view of its receive array. Reusing
that receive allocation would overwrite previously returned fields, so receive
arrays are never cached. Inputs are unchanged, and no returned transform or
redistribution output shares memory with the send workspace.

The equal-slab backward path previously often sent an input view directly.
Packing that input into stable memory adds a local copy. Benchmark forward and
inverse directions separately to assess whether communication savings offset
that cost. With caching disabled the new implementation still packs into a
fresh send allocation; this comparison isolates allocation reuse, rather than
reproducing the old backward path exactly. Retention also extends the lifetime
of send memory between calls and can increase peak memory use during local
transforms or other simulation work.

Concurrency
-----------

The workspace is borrowed through ``mpi.send_workspace(shape, dtype)`` and held
until blocking communication and reconstruction complete. It must not be used
as an independently owned output. Any asynchronous MPI request using it must
finish before the borrow ends. Overlapping or nested workspace borrowing,
release or configuration on the same MPI instance raises ``RuntimeError``;
the guard is released even when packing or communication raises an exception.

This guard does not make distributed transforms thread-safe: MPI thread support
and collective ordering remain the caller's responsibility. Serialise transforms
on a communicator. A local rejection is not a collective error protocol and can
leave other ranks waiting if the caller violates this requirement. Separate MPI
instances alone do not provide separate communicators.

Performance benchmark
---------------------

From the repository root, using an environment with SHIFT and mpi4py available::

    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    mpiexec -n 3 python -m benchmarks.mpi_transforms --grid 48 36 24

For the COSMA8 investigation, allocate the appropriate nodes and launch one rank
per physical core using the site's launcher. Run the following payload at
128 ranks on one node, 128 and 256 ranks on two nodes, and 512 ranks on four
nodes::

    python -m benchmarks.mpi_transforms --grid 1536 1536 1536 \
        --dtype float32 --kind fft --cache both --warmup 2 --repeat 10

The default ``--cache both`` measures caching enabled and then disabled, releasing
the workspace between modes. Use ``--cache cached`` and ``--cache uncached`` in
separate jobs (and reverse their order across trials) to check allocation,
registration and system-state effects. Use ``--dtype float64``, ``--kind dct`` or
``--kind dst`` for other transforms. Two grid dimensions select a 2D transform;
rectangular grids and dimensions not divisible by the rank count exercise the
other packing paths. ``--max-bytes`` sets the per-rank retention limit.

Output is JSON Lines. Each direction reports the first forward/inverse pair
and steady-state mean/minimum/maximum after warmup. The first inverse may reuse
memory populated by the first forward operation. Timings include:

* Complete transform wall time.
* Local SciPy transforms, including SHIFT's normalisation.
* MPI collective wrapper time, including byte-view/count preparation.
* Packing/unpacking, allocation and decomposition bookkeeping together,
  calculated as redistribution time minus collective time.

Phase timings are maxima across ranks for each call; their maxima need not
come from the same rank and therefore need not sum to total time. The benchmark
adds a barrier before each complete transform but none inside it. Instrumentation
only wraps the actual transform/redistribution/collective functions; it does not
replace their algorithms. It also reports retained bytes globally and on the
largest rank, plus the maximum absolute reconstruction error. It generates only
local inputs and never gathers a global mesh. Small local runs validate the
benchmark, not the COSMA8 communication-time target of approximately 0.4--0.5
seconds at 256 ranks.

Regression tests
----------------

Run the standard suite and MPI suite with every rank executing the same tests::

    python -m pytest -q tests/normal_tests
    mpiexec -n 1 python -m pytest -q tests/mpi_tests
    mpiexec -n 3 python -m pytest -q tests/mpi_tests

The workspace lifecycle tests do not require mpi4py. MPI tests compare actual
redistributions with known global slices and FFT/DCT/DST results with serial
SciPy references, including repeated calls, alternating resolutions/precisions,
noncontiguous inputs, empty redistribution slabs and output ownership.
