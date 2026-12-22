"""
Batched matrix multiplication with local-memory tiling (PyOpenCL).

    A : (batch, M, K) float32
    B : (batch, K, N) float32
    C : (batch, M, N) float32        C[b] = A[b] @ B[b]

Two kernels are compared:

    1. bmm_naive      every operand is read straight from global memory
    2. bmm_optimized  coalesced loads into TILE x TILE local-memory tiles

Launch configuration
--------------------
    bmm_naive      local size (16, 16, 1) dim 0 -> rows of C, 1 -> columns, 2 -> batch
    bmm_optimized  local size (TILE, TILE, 1)  dim 0 -> columns of C, 1 -> rows, 2 -> batch

TILE is a compile-time constant: the source is built once per tile size
(8, 16, 32) with -DTILE=<value>.

Correctness is checked against a float64 reference with rtol=1e-5 and
atol=1e-6 * K, because float32 rounding error grows with K.

Usage
-----
    python3 bmm_tiling_pyopencl.py -m test
    python3 bmm_tiling_pyopencl.py -m bench
    python3 bmm_tiling_pyopencl.py -m shapes
    python3 bmm_tiling_pyopencl.py -m tile
"""

import time
import argparse
import subprocess
import numpy as np
import pyopencl as cl

import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt


# Tile sizes the optimized kernel is built for, and the default one.
TILES = (8, 16, 32)
DEFAULT_TILE = 16

# Local work size edge of the naive kernel.
NAIVE_BLOCK = 16

# Size limits enforced by check_inputs(): at most 512 matrices, no matrix
# dimension above 1024, and no tensor above 2^27 elements (512 MiB).
MAX_BATCH = 512
MAX_DIM = 1024
MAX_ELEMS = 2 ** 27


# ===================== OPENCL KERNELS ====================
KERNEL_CODE = """
// TILE is supplied at build time with -DTILE=<value>. This default only
// applies if the source is built without that option.
#ifndef TILE
#define TILE 16
#endif

// ===================== bmm_naive =====================
// C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]
__kernel void bmm_naive(
    __global float* C, __global const float* A, __global const float* B,
    const unsigned int batch, const unsigned int M,
    const unsigned int K, const unsigned int N
) {

    unsigned int m = get_global_id(0);   // row of C (dim 0 -> rows)
    unsigned int n = get_global_id(1);   // column of C (dim 1 -> columns)
    unsigned int b = get_global_id(2);   // batch index
    float sum = 0.0f;                    // accumulator

    if (n < N && m < M){                 // bounds check
        for (unsigned int k = 0; k < K; ++k) {                           // dot product over K
            sum += A[b * M * K + m * K + k] * B[b * K * N + k * N + n];  // A[b,m,k] * B[b,k,n]
        }
        C[b * M * N + m * N + n] = sum;  // write C[b,m,n]
    }

}


// ===================== bmm_optimized =====================
// C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]
__kernel void bmm_optimized(
    __global float* C, __global const float* A, __global const float* B,
    const unsigned int batch, const unsigned int M,
    const unsigned int K, const unsigned int N
) {

    __local float As[TILE][TILE];                          // tile of A in local memory
    __local float Bs[TILE][TILE];                            // tile of B in local memory

    const unsigned int tx = get_local_id(0);                 // column within the tile
    const unsigned int ty = get_local_id(1);                 // row within the tile
    const unsigned int n  = get_group_id(0) * TILE + tx;     // column of C (dim 0, coalesced)
    const unsigned int m  = get_group_id(1) * TILE + ty;     // row of C    (dim 1)
    const unsigned int b  = get_group_id(2);                 // batch index

    __global const float* Ab = A + b * M * K;                // start of A[b]
    __global const float* Bb = B + b * K * N;                // start of B[b]

    float sum = 0.0f;                                        // accumulator

    for (unsigned int t = 0; t < K; t += TILE) {             // loop over K-tiles

        const unsigned int aCol = t + tx;                    // column of A to load
        if (m < M && aCol < K) {
            As[ty][tx] = Ab[m * K + aCol];                   // load A element
        }
        else {
            As[ty][tx] = 0.0f;                               // zero-pad outside A
        }

        const unsigned int bRow = t + ty;                    // row of B to load
        if (bRow < K && n < N) {
            Bs[ty][tx] = Bb[bRow * N + n];                   // load B element
        }
        else {
            Bs[ty][tx] = 0.0f;                               // zero-pad outside B
        }

        barrier(CLK_LOCAL_MEM_FENCE);                        // wait until tile is loaded

        for (unsigned int k = 0; k < TILE; ++k)              // partial dot product
            sum += As[ty][k] * Bs[k][tx];

        barrier(CLK_LOCAL_MEM_FENCE);                        // wait before overwriting tile
    }

    if (m < M && n < N){                                     // bounds check
        C[b * M * N + m * N + n] = sum;                      // write C[b,m,n]
    }


}
"""


class clModule:
    def __init__(self):
        """
        Attributes for an instance of clModule: the OpenCL context, a command
        queue with profiling enabled, the program built for the naive kernel,
        and one program per tile size built with -DTILE=<value>, so that TILE
        is a compile-time constant inside bmm_optimized.

        The kernel handles are retrieved once here. self.tiled_kernels[tile]
        is bmm_optimized from the program built for that tile.
        """
        NAME = 'NVIDIA CUDA'
        platforms = cl.get_platforms()
        devs = None
        for platform in platforms:
            if platform.name == NAME:
                devs = platform.get_devices()

        self.ctx = cl.Context(devs)
        self.queue = cl.CommandQueue(
            self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.naive_prg = cl.Program(self.ctx, KERNEL_CODE).build()
        self.tiled_prgs = {
            t: cl.Program(self.ctx, KERNEL_CODE).build(
                options=["-DTILE=%d" % t])
            for t in TILES
        }
        self.naive_kernel = cl.Kernel(self.naive_prg, "bmm_naive")
        self.tiled_kernels = {
            t: cl.Kernel(prg, "bmm_optimized")
            for t, prg in self.tiled_prgs.items()
        }
        self.naive_local = (NAIVE_BLOCK, NAIVE_BLOCK, 1)

    def check_inputs(self, A, B):
        """
        Validates the inputs and returns (batch, M, K, N).
        """
        assert A.dtype == np.float32 and B.dtype == np.float32, \
            "A and B must be float32"
        assert A.ndim == 3 and B.ndim == 3, "A and B must be 3D"
        assert A.flags['C_CONTIGUOUS'] and B.flags['C_CONTIGUOUS'], \
            "A and B must be C-contiguous"
        batch, M, K = A.shape
        assert B.shape[0] == batch and B.shape[1] == K, \
            "shape mismatch: A is (batch, M, K), B must be (batch, K, N)"
        N = B.shape[2]
        assert 1 <= batch <= MAX_BATCH, "batch must be in [1, %d]" % MAX_BATCH
        assert all(1 <= d <= MAX_DIM for d in (M, K, N)), \
            "M, K and N must be in [1, %d]" % MAX_DIM
        assert max(batch * M * K, batch * K * N, batch * M * N) <= MAX_ELEMS, \
            "each of A, B and C must have at most %d elements" % MAX_ELEMS
        return batch, M, K, N

    # ------------------------------------------------------------------
    # Naive kernel
    # ------------------------------------------------------------------
    def naive(self, A, B):
        """
        Compute C[b] = A[b] @ B[b] for every b with bmm_naive.

            buffers + H2D:  A, B
            buffer:         C
            run:            bmm_naive  ->  C on device
            D2H:            C  ->  host

        Time the operation twice:
          - kernel_time: the kernel duration ONLY, from OpenCL event profiling.
          - total_time : the whole sequence above, end to end, including
            every buffer creation and both transfers, using time.time().

        Arguments:
            A           :   3D numpy array of np.float32, shape (batch, M, K),
                            C-contiguous
            B           :   3D numpy array of np.float32, shape (batch, K, N),
                            C-contiguous
        Returns:
            C           :   3D numpy array of np.float32, shape (batch, M, N)
            kernel_time :   kernel-only execution time, in seconds
            total_time  :   total end-to-end execution time, in seconds
        """
        batch, M, K, N = self.check_inputs(A, B)
        batch_u, M_u, K_u, N_u = (np.uint32(batch), np.uint32(M),
                                  np.uint32(K), np.uint32(N))
        total_start = time.time()                                       # total timer start

        # alloc + H2D: A, B (COPY_HOST_PTR allocates and copies in one step)
        A_d = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=A)
        B_d = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=B)

        # alloc: C (host array to return + device buffer the kernel fills)
        C = np.zeros((batch, M, N), dtype=np.float32)                   # host output
        C_d = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, size=C.nbytes)  # device output

        # run: local size 16 x 16 x 1
        # global size counts work-items (not groups), so round up to a multiple of 16
        local_size = self.naive_local                                   # 16 x 16 work-items
        global_size = (((M + 16 - 1) // 16) * 16,     # dim 0: rows of C
                       ((N + 16 - 1) // 16) * 16,     # dim 1: columns of C
                       batch)                         # dim 2: batch

        kernel_event = self.naive_kernel(self.queue, global_size, local_size,
                                         C_d, A_d, B_d, batch_u, M_u, K_u, N_u)  # launch naive kernel
        kernel_event.wait()                                             # wait for kernel

        # D2H: C
        cl.enqueue_copy(self.queue, C, C_d)                             # copy C back (blocking)

        total_end = time.time()                                         # total timer end

        # event profiling reports nanoseconds; return seconds
        kernel_time = (kernel_event.profile.end - kernel_event.profile.start) * 1e-9  # ns -> s
        total_time = total_end - total_start                            # seconds

        # free device memory (after timing)
        A_d.release()
        B_d.release()
        C_d.release()


        return C, kernel_time, total_time

    # ------------------------------------------------------------------
    # Optimized kernel: coalesced + local-memory tiled
    # ------------------------------------------------------------------
    def optimized(self, A, B, tile=DEFAULT_TILE):
        """
        Compute C[b] = A[b] @ B[b] for every b with bmm_optimized, built for
        the given tile size.

            buffers + H2D:  A, B
            buffer:         C
            run:            bmm_optimized  ->  C on device
            D2H:            C  ->  host

        Time the operation twice:
          - kernel_time: the kernel duration ONLY, from OpenCL event profiling.
          - total_time : the whole sequence above, end to end, including
            every buffer creation and both transfers, using time.time().

        Arguments:
            A           :   3D numpy array of np.float32, shape (batch, M, K),
                            C-contiguous
            B           :   3D numpy array of np.float32, shape (batch, K, N),
                            C-contiguous
            tile        :   one of TILES (8, 16, 32)
        Returns:
            C           :   3D numpy array of np.float32, shape (batch, M, N)
            kernel_time :   kernel-only execution time, in seconds
            total_time  :   total end-to-end execution time, in seconds
        """
        batch, M, K, N = self.check_inputs(A, B)
        if tile not in self.tiled_kernels:
            raise ValueError("tile must be one of %s" % (TILES,))
        batch_u, M_u, K_u, N_u = (np.uint32(batch), np.uint32(M),
                                  np.uint32(K), np.uint32(N))
        total_start = time.time()                                       # total timer start

        # alloc + H2D: A, B (COPY_HOST_PTR allocates and copies in one step)
        A_d = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=A)
        B_d = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=B)

        # alloc: C (host array to return + device buffer the kernel fills)
        C = np.zeros((batch, M, N), dtype=np.float32)                   # host output
        C_d = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, size=C.nbytes)  # device output

        # run: local size tile x tile x 1
        # dims swapped vs. naive: dim 0 spans columns, dim 1 spans rows
        local_size = (tile, tile, 1)                                    # TILE x TILE work-items
        global_size = (((N + tile - 1) // tile) * tile,   # dim 0: columns of C (rounded up)
                       ((M + tile - 1) // tile) * tile,   # dim 1: rows of C (rounded up)
                       batch)                             # dim 2: batch

        kernel_event = self.tiled_kernels[tile](self.queue, global_size, local_size,
                                                C_d, A_d, B_d, batch_u, M_u, K_u, N_u)  # launch tiled kernel
        kernel_event.wait()                                             # wait for kernel

        # D2H: C
        cl.enqueue_copy(self.queue, C, C_d)                             # copy C back (blocking)

        total_end = time.time()                                         # total timer end

        kernel_time = (kernel_event.profile.end - kernel_event.profile.start) * 1e-9  # ns -> s
        total_time = total_end - total_start                            # seconds

        A_d.release()                                                   # free device memory
        B_d.release()
        C_d.release()
        return C, kernel_time, total_time

    # ------------------------------------------------------------------
    # CPU baseline
    # ------------------------------------------------------------------
    def cpu(self, A, B):
        """
        The numpy baseline used in the timing plots. np.matmul on 3D arrays
        is a batched matmul in float32, backed by a multithreaded BLAS.

        Arguments:
            A       :   3D numpy array of np.float32, shape (batch, M, K)
            B       :   3D numpy array of np.float32, shape (batch, K, N)
        Returns:
            C       :   3D numpy array of np.float32, shape (batch, M, N)
            time    :   execution time in seconds
        """
        start = time.time()
        C = np.matmul(A, B)
        end = time.time()
        return C, end - start


# ===================== TESTS AND BENCHMARKS ====================

# Correctness tolerance against the float64 reference. The absolute part
# scales with K because float32 accumulation error grows with the number of
# products summed.
RTOL = 1e-5
ATOL_PER_K = 1e-6

# Every timed point is the MEDIAN of REPS runs, after one discarded warm-up.
REPS = 5

# -m bench: square matrices at a fixed batch.
BENCH_BATCH = 16
BENCH_SIZES = [32, 64, 128, 256, 512, 1024]

# -m shapes, left panel: four configurations that all perform exactly 2^31
# FLOPs (2 * batch * n^3 = 2^31).
EQUAL_FLOPS_SHAPES = [(512, 128), (64, 256), (8, 512), (1, 1024)]

# -m shapes, right panel: the batch sweep at a fixed matrix size.
BATCH_SWEEP_N = 256
BATCH_SWEEP = [1, 2, 4, 8, 16, 32, 64]

# -m tile: the tile-size sweep. Same batch and sizes as the PyCUDA sweep.
TILE_SWEEP_BATCH = 32
TILE_SWEEP_SIZES = [128, 256, 512, 1024]


# Plot colours: one per implementation; dashed lines and hatched bars are
# end-to-end totals, solid ones are kernel-only.
NAIVE_C, OPT_C, CPU_C = 'tab:blue', 'tab:orange', 'tab:green'


def set_log_ticks(ax, values):
    """Label a log x axis at exactly the swept values."""
    ax.set_xticks(values)
    ax.set_xticklabels([str(v) for v in values])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def gflops(batch, M, K, N, seconds):
    """Achieved GFLOP/s for one batched matmul that took `seconds`."""
    return 2.0 * batch * M * N * K / seconds / 1e9


def make_inputs(rng, batch, M, K, N):
    """Random inputs in [0, 1)."""
    A = rng.random((batch, M, K), dtype=np.float32)
    B = rng.random((batch, K, N), dtype=np.float32)
    return A, B


def reference(A, B):
    """float64 reference result, used only for the correctness check."""
    return np.matmul(A.astype(np.float64), B.astype(np.float64))


def is_correct(C, ref, K):
    return (C.shape == ref.shape and C.dtype == np.float32
            and np.allclose(C, ref, rtol=RTOL, atol=ATOL_PER_K * K))


def time_median(fn):
    """
    Call fn() once as a warm-up and discard it, then REPS more times.
    fn returns (result, kernel_time, total_time). Returns the medians.
    """
    fn()
    ks, ts = [], []
    for _ in range(REPS):
        _, k, t = fn()
        ks.append(k)
        ts.append(t)
    return float(np.median(ks)), float(np.median(ts))


def time_cpu_median(module, A, B):
    module.cpu(A, B)
    return float(np.median([module.cpu(A, B)[1] for _ in range(REPS)]))


def report_gpu_clocks(tag):
    """
    Print the GPU name, current SM / memory clocks, temperature and power.
    GPU clocks drop under sustained load as the card reaches its power and
    thermal limits, so they are recorded next to the timings.
    """
    query = ("name,clocks.sm,clocks.max.sm,clocks.mem,"
             "temperature.gpu,power.draw")
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        print("[nvidia-smi %s] %s" % (tag, out.stdout.strip()))
    except Exception as exc:
        print("[nvidia-smi %s] unavailable (%s)" % (tag, exc))


def make_test_cases():
    """
    Build the correctness test suite: (name, A, B) tuples.

    The shapes cover the degenerate case, dimensions that are not multiples
    of 8, 16 or 32, M != K != N (which catches swapped dimensions and wrong
    batch offsets), K = 1, a single row, the largest batch, and the largest
    matrix.
    """
    rng = np.random.default_rng(4750)
    tests = []

    # The worked example straight out of the assignment text.
    A = np.array([[[1, 2, 3], [4, 5, 6]],
                  [[1, 0, 0], [0, 1, 0]]], dtype=np.float32)
    B = np.array([[[1, 0], [0, 1], [1, 1]],
                  [[1, 2], [3, 4], [5, 6]]], dtype=np.float32)
    tests.append(("worked_example", A, B))

    for batch, M, K, N in [
        (1,    1,    1,    1),
        (1,   17,   33,    9),
        (3,   31,   64,   47),
        (4,  100,  129,   77),
        (2,  257,  255,  256),
        (128,  16,   16,   16),
        (5,    1,  300,    7),
        (2,   64,    1,   64),
        (1, 1024, 1024, 1024),
    ]:
        name = "b%d_m%d_k%d_n%d" % (batch, M, K, N)
        tests.append((name, *make_inputs(rng, batch, M, K, N)))

    return tests


def run_tests(module):
    """Run the correctness suite against the naive kernel and every tile."""
    print("=" * 100)
    print("Part 1: Correctness tests (PyOpenCL)")
    print("        tolerance: np.allclose(rtol=%g, atol=%g * K) against a "
          "float64 reference" % (RTOL, ATOL_PER_K))
    print("=" * 100)

    all_passed = True
    for name, A, B in make_test_cases():
        batch, M, K = A.shape
        N = B.shape[2]
        ref = reference(A, B)

        results = [("naive", module.naive(A, B)[0])]
        for t in TILES:
            results.append(("tile%d" % t, module.optimized(A, B, tile=t)[0]))

        oks = [(label, is_correct(C, ref, K)) for label, C in results]
        ok = all(o for _, o in oks)
        all_passed = all_passed and ok

        detail = "   ".join("%s: %s" % (label, "PASS" if o else "FAIL")
                            for label, o in oks)
        print("[%s] %-22s %s" % ("PASS" if ok else "FAIL", name, detail))

    print("-" * 100)
    if all_passed:
        print("All correctness tests PASSED.")
    else:
        print("Some correctness tests FAILED.")
    print()
    return all_passed


def run_bench(module):
    """
    Square matrices n x n x n at a fixed batch, n swept from 32 to 1024.
    Saves bench_opencl.png: runtime on the left, achieved GFLOP/s on the
    right.
    """
    print("=" * 100)
    print("Part 2: Size sweep (PyOpenCL), batch = %d, M = N = K = n, "
          "tile = %d" % (BENCH_BATCH, DEFAULT_TILE))
    print("=" * 100)
    report_gpu_clocks("before")

    rng = np.random.default_rng(2026)
    nv_k, nv_t, op_k, op_t, cpu_t = [], [], [], [], []
    for n in BENCH_SIZES:
        A, B = make_inputs(rng, BENCH_BATCH, n, n, n)
        k, t = time_median(lambda: module.naive(A, B))
        nv_k.append(k); nv_t.append(t)
        k, t = time_median(lambda: module.optimized(A, B, DEFAULT_TILE))
        op_k.append(k); op_t.append(t)
        cpu_t.append(time_cpu_median(module, A, B))

        print("n=%5d | naive %.3e/%.3es (%7.1f GFLOP/s) | optimized "
              "%.3e/%.3es (%7.1f GFLOP/s) | cpu %.3e s   (kernel/total)"
              % (n, nv_k[-1], nv_t[-1],
                 gflops(BENCH_BATCH, n, n, n, nv_k[-1]),
                 op_k[-1], op_t[-1],
                 gflops(BENCH_BATCH, n, n, n, op_k[-1]), cpu_t[-1]))

    report_gpu_clocks("after")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.set_title('Batched matmul runtime, batch=%d (PyOpenCL)' % BENCH_BATCH)
    ax1.loglog(BENCH_SIZES, nv_k, 'o-', color=NAIVE_C, label='naive (kernel only)')
    ax1.loglog(BENCH_SIZES, nv_t, 'o--', color=NAIVE_C, label='naive (total)')
    ax1.loglog(BENCH_SIZES, op_k, 's-', color=OPT_C,
               label='optimized, tile %d (kernel only)' % DEFAULT_TILE)
    ax1.loglog(BENCH_SIZES, op_t, 's--', color=OPT_C,
               label='optimized, tile %d (total)' % DEFAULT_TILE)
    ax1.loglog(BENCH_SIZES, cpu_t, '^-', color=CPU_C, label='CPU (numpy)')
    ax1.set_xlabel('n  (M = N = K = n)')
    ax1.set_ylabel('Median runtime over %d runs (seconds)' % REPS)
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, which='both', alpha=0.3)

    ax2.set_title('Achieved throughput, batch=%d (PyOpenCL)' % BENCH_BATCH)
    ax2.semilogx(BENCH_SIZES,
                 [gflops(BENCH_BATCH, n, n, n, s)
                  for n, s in zip(BENCH_SIZES, nv_k)],
                 'o-', color=NAIVE_C, label='naive (kernel only)')
    ax2.semilogx(BENCH_SIZES,
                 [gflops(BENCH_BATCH, n, n, n, s)
                  for n, s in zip(BENCH_SIZES, op_k)],
                 's-', color=OPT_C, label='optimized, tile %d (kernel only)' % DEFAULT_TILE)
    ax2.semilogx(BENCH_SIZES,
                 [gflops(BENCH_BATCH, n, n, n, s)
                  for n, s in zip(BENCH_SIZES, op_t)],
                 's--', color=OPT_C, label='optimized, tile %d (total)' % DEFAULT_TILE)
    ax2.semilogx(BENCH_SIZES,
                 [gflops(BENCH_BATCH, n, n, n, s)
                  for n, s in zip(BENCH_SIZES, cpu_t)],
                 '^-', color=CPU_C, label='CPU (numpy)')
    ax2.set_xlabel('n  (M = N = K = n)')
    set_log_ticks(ax1, BENCH_SIZES)
    set_log_ticks(ax2, BENCH_SIZES)
    ax2.set_ylabel('GFLOP/s')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.savefig('bench_opencl.png', dpi=300)
    print("\nPlot saved as 'bench_opencl.png'.")
    print()


def run_shapes(module):
    """
    Left panel: four shapes with exactly the same FLOP count (2^31), from
    many small matrices to one large one. Right panel: a batch sweep at a
    fixed matrix size, from a single matmul up to batch = 64. Saves
    shapes_opencl.png.
    """
    print("=" * 100)
    print("Part 3: Shape sweeps (PyOpenCL), tile = %d" % DEFAULT_TILE)
    print("=" * 100)
    report_gpu_clocks("before")

    rng = np.random.default_rng(2026)

    print("Equal-FLOPs configurations (2 * batch * n^3 = 2^31 FLOPs):")
    eq = []
    for batch, n in EQUAL_FLOPS_SHAPES:
        A, B = make_inputs(rng, batch, n, n, n)
        nk, nt = time_median(lambda: module.naive(A, B))
        ok, ot = time_median(lambda: module.optimized(A, B, DEFAULT_TILE))
        eq.append((nk, nt, ok, ot))
        print("batch=%4d n=%5d | naive %.3e/%.3es (%7.1f GFLOP/s) | "
              "optimized %.3e/%.3es (%7.1f GFLOP/s)   (kernel/total)"
              % (batch, n, nk, nt, gflops(batch, n, n, n, nk),
                 ok, ot, gflops(batch, n, n, n, ok)))

    print("\nBatch sweep at n = %d:" % BATCH_SWEEP_N)
    n = BATCH_SWEEP_N
    sw_nk, sw_ok = [], []
    for batch in BATCH_SWEEP:
        A, B = make_inputs(rng, batch, n, n, n)
        nk, _ = time_median(lambda: module.naive(A, B))
        ok, _ = time_median(lambda: module.optimized(A, B, DEFAULT_TILE))
        sw_nk.append(nk); sw_ok.append(ok)
        print("batch=%4d n=%5d | naive kernel %.3e s (%7.1f GFLOP/s) | "
              "optimized kernel %.3e s (%7.1f GFLOP/s)"
              % (batch, n, nk, gflops(batch, n, n, n, nk),
                 ok, gflops(batch, n, n, n, ok)))

    report_gpu_clocks("after")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    labels = ['batch=%d\nn=%d' % s for s in EQUAL_FLOPS_SHAPES]
    x = np.arange(len(EQUAL_FLOPS_SHAPES))
    w = 0.2
    ax1.bar(x - 1.5 * w, [e[0] for e in eq], w, color=NAIVE_C, label='naive (kernel only)')
    ax1.bar(x - 0.5 * w, [e[1] for e in eq], w, color=NAIVE_C,
            alpha=0.45, hatch='//', label='naive (total)')
    ax1.bar(x + 0.5 * w, [e[2] for e in eq], w, color=OPT_C,
            label='optimized, tile %d (kernel only)' % DEFAULT_TILE)
    ax1.bar(x + 1.5 * w, [e[3] for e in eq], w, color=OPT_C,
            alpha=0.45, hatch='//',
            label='optimized, tile %d (total)' % DEFAULT_TILE)
    ax1.set_yscale('log')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title('Equal FLOPs (2^31), different shapes (PyOpenCL)')
    ax1.set_ylabel('Median runtime over %d runs (seconds)' % REPS)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, which='both', axis='y', alpha=0.3)

    ax2.semilogx(BATCH_SWEEP,
                 [gflops(b, n, n, n, s) for b, s in zip(BATCH_SWEEP, sw_nk)],
                 'o-', color=NAIVE_C, label='naive (kernel only)')
    ax2.semilogx(BATCH_SWEEP,
                 [gflops(b, n, n, n, s) for b, s in zip(BATCH_SWEEP, sw_ok)],
                 's-', color=OPT_C, label='optimized, tile %d (kernel only)' % DEFAULT_TILE)
    set_log_ticks(ax2, BATCH_SWEEP)
    ax2.set_title('Batch sweep at n=%d (PyOpenCL)' % n)
    ax2.set_xlabel('batch')
    ax2.set_ylabel('GFLOP/s')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.savefig('shapes_opencl.png', dpi=300)
    print("\nPlot saved as 'shapes_opencl.png'.")
    print()


def run_tile(module):
    """
    Tile-size sweep: the optimized kernel at every tile size, plus the naive
    kernel, at batch = 32 and square n from 128 to 1024. Saves
    tile_opencl.png.
    """
    print("=" * 100)
    print("Part 4: Tile-size sweep (PyOpenCL), batch = %d" % TILE_SWEEP_BATCH)
    print("=" * 100)
    report_gpu_clocks("before")

    rng = np.random.default_rng(2026)
    batch = TILE_SWEEP_BATCH
    naive_k = []
    tile_k = {t: [] for t in TILES}
    for n in TILE_SWEEP_SIZES:
        A, B = make_inputs(rng, batch, n, n, n)
        k, _ = time_median(lambda: module.naive(A, B))
        naive_k.append(k)
        line = "n=%5d | naive %.3e s (%7.1f GFLOP/s)" % (
            n, k, gflops(batch, n, n, n, k))
        for t in TILES:
            k, _ = time_median(lambda: module.optimized(A, B, t))
            tile_k[t].append(k)
            line += " | tile %2d %.3e s (%7.1f GFLOP/s)" % (
                t, k, gflops(batch, n, n, n, k))
        print(line + "   (kernel only)")

    report_gpu_clocks("after")

    plt.figure(figsize=(8, 6))
    plt.title('Tile-size sweep, batch=%d (PyOpenCL)' % batch)
    plt.semilogx(TILE_SWEEP_SIZES,
                 [gflops(batch, n, n, n, s)
                  for n, s in zip(TILE_SWEEP_SIZES, naive_k)],
                 'o-', color=NAIVE_C, label='naive')
    tile_colors = {8: 'tab:red', 16: OPT_C, 32: 'tab:purple'}
    for t, marker in zip(TILES, ['s-', 'd-', '^-']):
        plt.semilogx(TILE_SWEEP_SIZES,
                     [gflops(batch, n, n, n, s)
                      for n, s in zip(TILE_SWEEP_SIZES, tile_k[t])],
                     marker, color=tile_colors[t],
                     label='optimized, tile %d' % t)
    set_log_ticks(plt.gca(), TILE_SWEEP_SIZES)
    plt.xlabel('n  (M = N = K = n)')
    plt.ylabel('GFLOP/s (kernel only, median over %d runs)' % REPS)
    plt.legend(loc='upper left', fontsize=8)
    plt.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig('tile_opencl.png', dpi=300)
    print("\nPlot saved as 'tile_opencl.png'.")
    print()


if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser(
        description="PyOpenCL: batched "
                    "matrix multiplication with local-memory tiling")
    arg_parser.add_argument(
        '-m', '--mode', required=True,
        choices=['test', 'bench', 'shapes', 'tile'],
        help="test: correctness suite. bench: size sweep at batch=16. "
             "shapes: equal-FLOPs shapes and batch sweep. "
             "tile: tile-size sweep.")
    args = arg_parser.parse_args()

    module = clModule()

    if args.mode == 'test':
        run_tests(module)
    elif args.mode == 'bench':
        run_bench(module)
    elif args.mode == 'shapes':
        run_shapes(module)
    elif args.mode == 'tile':
        run_tile(module)
