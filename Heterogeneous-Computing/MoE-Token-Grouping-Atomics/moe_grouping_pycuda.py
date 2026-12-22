"""
Grouping Mixture-of-Experts token assignments by expert (PyCUDA).

A router sends each token to a few experts. Before the experts can run, the
assignments must be grouped so that each expert reads one contiguous segment.
This is a counting sort:

    1. histogram  counts[e]  = number of assignments routed to expert e
    2. scan       offsets[e] = counts[0] + ... + counts[e-1]   (on the host)
    3. scatter    write every index i into the segment of its expert

    expert_ids : (N,) int32, values in [0, E)
    counts     : (E,) uint32
    sorted_idx : (N,) int32, expert_ids[sorted_idx] is non-decreasing

Example (N = 6, E = 3): expert_ids = [2, 0, 2, 1, 0, 2] gives
counts = [2, 1, 3], offsets = [0, 2, 3], sorted_idx = [1, 4, 3, 0, 2, 5].
The order inside one expert's segment is not specified.

Two versions of the histogram and scatter steps are compared:

    naive       one global atomic per assignment
    privatized  shared-memory atomics inside each block, then one global
                atomic per (block, expert)

Every kernel uses blocks of 256 threads. count_privatized launches
blocks_per_sm * (number of SMs) blocks and walks the input with a grid-stride
loop; the other kernels use one thread per assignment.

Usage
-----
    python3 moe_grouping_pycuda.py -m test
    python3 moe_grouping_pycuda.py -m bench
    python3 moe_grouping_pycuda.py -m experts
    python3 moe_grouping_pycuda.py -m grid
    ncu --set full -o ncu_report python3 moe_grouping_pycuda.py -m profile-ncu
"""

import time
import argparse
import subprocess
import numpy as np

import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt


# Block size of every kernel.
BLOCK = 256

# Size limits enforced by check_inputs(). MAX_EXPERTS must match the
# #define in CUDA_CODE and must not exceed BLOCK.
MAX_EXPERTS = 256
MAX_N = 2 ** 25

# count_privatized launches blocks_per_sm * (number of SMs) blocks.
# 6 blocks of 256 threads fill the 1536 resident threads of one L4 SM; use
# (max resident threads per SM) / 256 on other GPUs (4 on a Tesla T4).
DEFAULT_BLOCKS_PER_SM = 6
MAX_BLOCKS_PER_SM = 64


# ===================== CUDA KERNELS ====================
CUDA_CODE = """
// The largest number of experts. Size every shared array with it.
// It equals the block size (256).
#define MAX_EXPERTS 256

// ===================== count_naive =====================
// counts[e] = number of i in [0, N) with expert_ids[i] == e
__global__ void count_naive(
    unsigned int* counts, const int* expert_ids,
    const unsigned int N
) {
    // One thread per assignment; the last block may run past N.
    const unsigned int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < N){
        // Global atomic: +1 in the bin of this assignment's expert.
        int val = expert_ids[idx];
        atomicAdd(&counts[val], 1);
    }
}


// ===================== count_privatized =====================
// Same result as count_naive.
__global__ void count_privatized(
    unsigned int* counts, const int* expert_ids,
    const unsigned int N, const unsigned int E
) {
    __shared__ unsigned int histo_s[MAX_EXPERTS];

    // Zero the first E private bins in parallel; shared memory starts uninitialized.
    for (unsigned int bin = threadIdx.x; bin < E; bin += blockDim.x) {
        histo_s[bin] = 0;
    }
    __syncthreads();

    // Grid-stride loop: shared atomics build the block's private histogram.
    const unsigned int idx = blockDim.x * blockIdx.x + threadIdx.x;
    for (unsigned int i = idx; i < N; i += blockDim.x * gridDim.x) {
        int val = expert_ids[i];
        atomicAdd(&histo_s[val], 1u);
    }
    __syncthreads();

    // Merge: one global atomic per non-zero bin.
    for (unsigned int bin = threadIdx.x; bin < E; bin += blockDim.x) {
        unsigned int binValue = histo_s[bin];
        if (binValue > 0) {
            atomicAdd(&counts[bin], binValue);
        }
    }
}


// ===================== scatter_naive =====================
// For every assignment i, with e = expert_ids[i]:
//     claim the next free slot in expert e's segment, which starts at
//     offsets[e], and write i into it:  sorted_idx[slot] = i
__global__ void scatter_naive(
    int* sorted_idx, unsigned int* cursor,
    const int* expert_ids, const unsigned int* offsets,
    const unsigned int N
) {
    // One thread per assignment; the last block may run past N.
    const unsigned int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < N){
        // Claim the next free slot of this expert (old value = rank).
        int val = expert_ids[idx];
        unsigned int tmp = atomicAdd(&cursor[val], 1);
        // Write the index at segment start + rank.
        unsigned int pos = offsets[val] + tmp;
        sorted_idx[pos] = idx;
    }
}


// ===================== scatter_privatized =====================
// Same result as scatter_naive: every i is written into one slot of the
// segment of its expert.
__global__ void scatter_privatized(
    int* sorted_idx, unsigned int* cursor,
    const int* expert_ids, const unsigned int* offsets,
    const unsigned int N, const unsigned int E
) {
    __shared__ unsigned int count_s[MAX_EXPERTS];
    __shared__ unsigned int block_start_s[MAX_EXPERTS];

    // Zero the first E private bins in parallel; shared memory starts uninitialized.
    const unsigned int tid = threadIdx.x;
    for (unsigned int bin = tid; bin < E; bin += blockDim.x) {
        count_s[bin] = 0;
    }
    __syncthreads();

    // Rank: position among same-expert threads in this block (shared atomic).
    int val = 0;
    unsigned int tmp1 = 0;
    const unsigned int idx = blockDim.x * blockIdx.x + tid;
    if (idx < N) {
        val = expert_ids[idx];
        tmp1 = atomicAdd(&count_s[val], 1);
    }
    __syncthreads();

    // Reserve: one global atomic per expert present in the block.
    if (tid < E && count_s[tid] > 0) {
        unsigned int tmp2 = atomicAdd(&cursor[tid], count_s[tid]);
        block_start_s[tid] = offsets[tid] + tmp2;
    }
    __syncthreads();

    // Write: block's start for my expert + my rank.
    if (idx < N) {
        sorted_idx[block_start_s[val] + tmp1] = idx;
    }
}
"""


class cudaModule:
    def __init__(self):
        """
        CUDA_CODE is compiled once here, and the four kernel handles are
        retrieved once. self.num_sms is the number of streaming
        multiprocessors (SMs) of the GPU; count_privatized() sizes its grid
        from it.
        """
        self.mod = SourceModule(CUDA_CODE)
        self.count_naive_kernel = self.mod.get_function("count_naive")
        self.count_privatized_kernel = self.mod.get_function("count_privatized")
        self.scatter_naive_kernel = self.mod.get_function("scatter_naive")
        self.scatter_privatized_kernel = self.mod.get_function(
            "scatter_privatized")
        self.block = (BLOCK, 1, 1)
        self.num_sms = cuda.Context.get_device().get_attribute(
            cuda.device_attribute.MULTIPROCESSOR_COUNT)

    def check_inputs(self, expert_ids, E):
        """
        Validates the inputs and returns N.
        """
        assert expert_ids.dtype == np.int32, "expert_ids must be int32"
        assert expert_ids.ndim == 1, "expert_ids must be 1D"
        assert expert_ids.flags['C_CONTIGUOUS'], \
            "expert_ids must be C-contiguous"
        N = expert_ids.shape[0]
        assert 1 <= N <= MAX_N, "N must be in [1, %d]" % MAX_N
        assert 1 <= E <= MAX_EXPERTS, "E must be in [1, %d]" % MAX_EXPERTS
        assert expert_ids.min() >= 0 and expert_ids.max() < E, \
            "every entry of expert_ids must be in [0, E)"
        return N

    def exclusive_scan(self, counts):
        """
        Step 2, on the host: offsets[e] = counts[0] + ... + counts[e-1],
        with offsets[0] = 0. Call this in naive() and privatized() on the
        counts copied back from the device.

        Arguments:
            counts  :   1D numpy array of np.uint32, shape (E,)
        Returns:
            offsets :   1D numpy array of np.uint32, shape (E,)
        """
        offsets = np.zeros_like(counts)
        np.cumsum(counts[:-1], out=offsets[1:])
        return offsets

    # ------------------------------------------------------------------
    # Naive pipeline: global atomics only
    # ------------------------------------------------------------------
    def naive(self, expert_ids, E):
        """
        Group the assignments by expert with count_naive and scatter_naive.

            alloc + H2D:   expert_ids
            alloc + zero:  counts, cursor
            run:           count_naive    ->  counts on device
            D2H:           counts  ->  host
            host:          offsets = self.exclusive_scan(counts)
            alloc + H2D:   offsets
            alloc:         sorted_idx
            run:           scatter_naive  ->  sorted_idx on device
            D2H:           sorted_idx  ->  host

        Time the operation twice, both with CUDA events:
          - kernel_time: the SUM of the two kernel durations ONLY. No copies,
            no allocations, no memsets, no host scan.
          - total_time : the whole sequence above, end to end, including
            every allocation, memset and transfer, and the host scan.

        Arguments:
            expert_ids  :   1D numpy array of np.int32, shape (N,), values in
                            [0, E)
            E           :   number of experts, in [1, 256]
        Returns:
            counts      :   1D numpy array of np.uint32, shape (E,)
            sorted_idx  :   1D numpy array of np.int32, shape (N,)
            kernel_time :   summed kernel-only execution time, in seconds
            total_time  :   total end-to-end execution time, in seconds
        """
        N = self.check_inputs(expert_ids, E)
        N_u, E_u = np.uint32(N), np.uint32(E)
        # expert_ids is the data: N values, and each value is a bin number in [0, E).
        # E is the number of bins.

        total_start, total_end, kernel_start_1, kernel_end_1, kernel_start_2, kernel_end_2 = \
            cuda.Event(), cuda.Event(), cuda.Event(), cuda.Event(), cuda.Event(), cuda.Event()
        total_start.record()                                      # start end-to-end timer

        # alloc + H2D: expert_ids
        expert_ids_d = cuda.mem_alloc(expert_ids.nbytes)
        cuda.memcpy_htod(expert_ids_d, expert_ids)

        # alloc + zero: counts
        counts = np.zeros(E_u, dtype=np.uint32)                   # host buffer for D2H
        counts_d = cuda.mem_alloc(counts.nbytes)
        cuda.memset_d32(counts_d, 0, E)                           # E 32-bit words

        # --- scatter_naive --- #
        cursor = np.zeros(E_u, dtype=np.uint32)                   # host buffer for D2H
        cursor_d = cuda.mem_alloc(cursor.nbytes)
        cuda.memset_d32(cursor_d, 0, E)                           # E 32-bit words
        # --- scatter_naive --- #

        grid = ((N + BLOCK - 1) // BLOCK, 1, 1)                   # ceil(N / 256)

        # run count_naive: one thread per assignment
        kernel_start_1.record()
        self.count_naive_kernel(counts_d, expert_ids_d, N_u,
            block=self.block, grid=grid)
        kernel_end_1.record()

        # D2H: counts
        cuda.memcpy_dtoh(counts, counts_d)

        # --- scatter_naive --- #
        # alloc + H2D: offsets & sorted_idx
        offsets = self.exclusive_scan(counts)
        offsets_d = cuda.mem_alloc(offsets.nbytes)
        cuda.memcpy_htod(offsets_d, offsets)

        sorted_idx = np.zeros(N_u, dtype=np.int32)
        sorted_idx_d = cuda.mem_alloc(sorted_idx.nbytes)

        # run scatter_naive: one thread per assignment
        kernel_start_2.record()
        self.scatter_naive_kernel(sorted_idx_d, cursor_d, expert_ids_d,
            offsets_d, N_u, block=self.block, grid=grid)
        kernel_end_2.record()

        # D2H: counts
        cuda.memcpy_dtoh(sorted_idx, sorted_idx_d)
        # --- scatter_naive --- #

        total_end.record()                                      # end-to-end timer stop
        total_end.synchronize()                                 # wait for all GPU work
        kernel_time_1 = kernel_start_1.time_till(kernel_end_1) / 1e3
        kernel_time_2 = kernel_start_2.time_till(kernel_end_2) / 1e3
        kernel_time = kernel_time_1 + kernel_time_2
        total_time = total_start.time_till(total_end) / 1e3          # ms -> s
        return counts, sorted_idx, kernel_time, total_time

    # ------------------------------------------------------------------
    # Privatized pipeline: shared-memory atomics, few global atomics
    # ------------------------------------------------------------------
    def privatized(self, expert_ids, E, blocks_per_sm=DEFAULT_BLOCKS_PER_SM):
        """
        Group the assignments by expert with count_privatized and
        scatter_privatized.

            alloc + H2D:   expert_ids
            alloc + zero:  counts, cursor
            run:           count_privatized    ->  counts on device
            D2H:           counts  ->  host
            host:          offsets = self.exclusive_scan(counts)
            alloc + H2D:   offsets
            alloc:         sorted_idx
            run:           scatter_privatized  ->  sorted_idx on device
            D2H:           sorted_idx  ->  host

        Time the operation twice, both with CUDA events:
          - kernel_time: the SUM of the two kernel durations ONLY. No copies,
            no allocations, no memsets, no host scan.
          - total_time : the whole sequence above, end to end, including
            every allocation, memset and transfer, and the host scan.

        Arguments:
            expert_ids    :   1D numpy array of np.int32, shape (N,), values
                              in [0, E)
            E             :   number of experts, in [1, 256]
            blocks_per_sm :   count_privatized grid size per SM, in [1, 64]
        Returns:
            counts        :   1D numpy array of np.uint32, shape (E,)
            sorted_idx    :   1D numpy array of np.int32, shape (N,)
            kernel_time   :   summed kernel-only execution time, in seconds
            total_time    :   total end-to-end execution time, in seconds
        """
        N = self.check_inputs(expert_ids, E)
        if not 1 <= blocks_per_sm <= MAX_BLOCKS_PER_SM:
            raise ValueError("blocks_per_sm must be in [1, %d]"
                             % MAX_BLOCKS_PER_SM)
        N_u, E_u = np.uint32(N), np.uint32(E)
        num_blocks = blocks_per_sm * self.num_sms
        total_start, total_end, kernel_start_1, kernel_end_1, kernel_start_2, kernel_end_2 = \
    cuda.Event(), cuda.Event(), cuda.Event(), cuda.Event(), cuda.Event(), cuda.Event()
        total_start.record()                                      # start end-to-end timer

        # alloc + H2D: expert_ids
        expert_ids_d = cuda.mem_alloc(expert_ids.nbytes)
        cuda.memcpy_htod(expert_ids_d, expert_ids)

        # alloc + zero: counts
        counts = np.zeros(E_u, dtype=np.uint32)                   # host buffer for D2H
        counts_d = cuda.mem_alloc(counts.nbytes)
        cuda.memset_d32(counts_d, 0, E)                           # E 32-bit words

        # --- scatter_privatized --- #
        cursor = np.zeros(E_u, dtype=np.uint32)                   # host buffer (size only)
        cursor_d = cuda.mem_alloc(cursor.nbytes)
        cuda.memset_d32(cursor_d, 0, E)                           # E 32-bit words
        # --- scatter_privatized --- #

        grid = (num_blocks, 1, 1)                                 # blocks_per_sm * num_SMs

        # run count_privatized: grid-stride loop
        kernel_start_1.record()
        self.count_privatized_kernel(counts_d, expert_ids_d,
            N_u, E_u, block=self.block, grid=grid)
        kernel_end_1.record()

        # D2H: counts
        cuda.memcpy_dtoh(counts, counts_d)

        # --- scatter_privatized --- #
        # alloc + H2D: offsets & sorted_idx
        offsets = self.exclusive_scan(counts)
        offsets_d = cuda.mem_alloc(offsets.nbytes)
        cuda.memcpy_htod(offsets_d, offsets)

        sorted_idx = np.zeros(N_u, dtype=np.int32)
        sorted_idx_d = cuda.mem_alloc(sorted_idx.nbytes)

        grid = ((N + BLOCK - 1) // BLOCK, 1, 1)                   # ceil(N / 256)

        # run scatter_privatized: one thread per assignment
        kernel_start_2.record()
        self.scatter_privatized_kernel(sorted_idx_d, cursor_d, expert_ids_d,
            offsets_d, N_u, E_u, block=self.block, grid=grid)
        kernel_end_2.record()

        # D2H: sorted_idx
        cuda.memcpy_dtoh(sorted_idx, sorted_idx_d)
        # --- scatter_privatized --- #

        total_end.record()                                      # end-to-end timer stop
        total_end.synchronize()                                 # wait for all GPU work
        kernel_time_1 = kernel_start_1.time_till(kernel_end_1) / 1e3
        kernel_time_2 = kernel_start_2.time_till(kernel_end_2) / 1e3
        kernel_time = kernel_time_1 + kernel_time_2
        total_time = total_start.time_till(total_end) / 1e3          # ms -> s
        return counts, sorted_idx, kernel_time, total_time

    # ------------------------------------------------------------------
    # CPU baseline
    # ------------------------------------------------------------------
    def cpu(self, expert_ids, E):
        """
        The numpy baseline used in the timing plots. np.bincount is the
        histogram; a stable argsort groups the indices by expert (and, being
        stable, also keeps them in increasing order inside each segment).

        Arguments:
            expert_ids  :   1D numpy array of np.int32, shape (N,)
            E           :   number of experts
        Returns:
            counts      :   1D numpy array of np.uint32, shape (E,)
            sorted_idx  :   1D numpy array of np.int32, shape (N,)
            time        :   execution time in seconds
        """
        start = time.perf_counter()
        counts = np.bincount(expert_ids, minlength=E).astype(np.uint32)
        sorted_idx = np.argsort(expert_ids, kind='stable').astype(np.int32)
        end = time.perf_counter()
        return counts, sorted_idx, end - start


# ===================== TESTS AND BENCHMARKS ====================

# Every timed point is the MEDIAN of REPS runs, after one discarded warm-up.
REPS = 5

# Compulsory DRAM traffic per assignment for the two-kernel pipeline:
# expert_ids is read once by the count kernel (4 B) and once by the scatter
# kernel (4 B), and sorted_idx is written once (4 B). counts, cursor and
# offsets are at most 1 KiB each and are ignored.
BYTES_PER_ASSIGNMENT = 12

# The fixed shape used by the NSight Compute mode.
PROFILE_N = 2 ** 22
PROFILE_E = 64

# -m bench: N sweep at a fixed number of experts.
BENCH_E = 64
BENCH_SIZES = [2 ** p for p in range(10, 25, 2)]

# -m experts: number-of-experts sweep at a fixed N. 8 to 256 experts spans
# the MoE models in use today.
EXPERTS_N = 2 ** 22
EXPERTS_SWEEP = [8, 16, 32, 64, 128, 256]

# -m grid: count_privatized grid-size sweep, at the profiling shape.
GRID_N = PROFILE_N
GRID_E = PROFILE_E
BLOCKS_PER_SM_SWEEP = [1, 2, 4, 8, 16, 32, 64]

# -m test: the privatized pipeline is tested at these grid sizes.
TEST_BLOCKS_PER_SM = (1, DEFAULT_BLOCKS_PER_SM, MAX_BLOCKS_PER_SM)


# Plot colours: one per implementation; dashed lines are end-to-end totals,
# solid ones are kernel-only.
NAIVE_C, PRIV_C, CPU_C = 'tab:blue', 'tab:orange', 'tab:green'


def set_log_ticks(ax, values):
    """Label a log x axis at exactly the swept values."""
    ax.set_xticks(values)
    ax.set_xticklabels([str(v) for v in values])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def gbps(N, seconds):
    """
    Effective bandwidth over the compulsory bytes, in GB/s. A time below the
    timer's resolution can read as 0; that point is left out of the plot.
    """
    if seconds <= 0:
        return float('nan')
    return BYTES_PER_ASSIGNMENT * N / seconds / 1e9


def make_uniform_ids(rng, N, E):
    """Every assignment routed to a uniformly random expert."""
    return rng.integers(0, E, size=N, dtype=np.int32)


def make_routing(rng, num_tokens, top_k, E):
    """
    A router-like input: every token picks top_k DISTINCT experts (the
    top_k largest of E random scores), flattened to N = num_tokens * top_k.
    """
    scores = rng.random((num_tokens, E), dtype=np.float32)
    top = np.argpartition(-scores, top_k - 1, axis=1)[:, :top_k]
    return np.ascontiguousarray(top.ravel().astype(np.int32))


def check(counts, sorted_idx, expert_ids, E):
    """
    Returns "" if the result is correct, otherwise the first failed check.
    The order inside each expert's segment is NOT checked.
    """
    N = expert_ids.shape[0]
    ref = np.bincount(expert_ids, minlength=E).astype(np.uint32)
    if counts.shape != (E,) or counts.dtype != np.uint32:
        return "counts must be uint32 of shape (E,)"
    if not np.array_equal(counts, ref):
        return "counts differ from np.bincount"
    if sorted_idx.shape != (N,) or sorted_idx.dtype != np.int32:
        return "sorted_idx must be int32 of shape (N,)"
    if sorted_idx.min() < 0 or sorted_idx.max() >= N:
        return "sorted_idx has an entry outside [0, N)"
    if not np.all(np.bincount(sorted_idx, minlength=N) == 1):
        return "sorted_idx is not a permutation (an index is missing/repeated)"
    grouped = expert_ids[sorted_idx]
    if not np.all(grouped[1:] >= grouped[:-1]):
        return "sorted_idx is not grouped by expert"
    return ""


def time_median(fn):
    """
    Call fn() once as a warm-up and discard it, then REPS more times.
    fn returns (counts, sorted_idx, kernel_time, total_time). Returns the
    medians of kernel_time and total_time.
    """
    fn()
    ks, ts = [], []
    for _ in range(REPS):
        _, _, k, t = fn()
        ks.append(k)
        ts.append(t)
    return float(np.median(ks)), float(np.median(ts))


def time_cpu_median(module, expert_ids, E):
    module.cpu(expert_ids, E)
    return float(np.median([module.cpu(expert_ids, E)[2]
                            for _ in range(REPS)]))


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
    Build the correctness test suite: (name, expert_ids, E) tuples.

    The cases cover the degenerate sizes, N that is not a multiple of 256,
    experts that receive no assignment at all, every assignment on a single
    expert, a router-like input with distinct experts per token, the
    profiling shape, and the largest input.
    """
    rng = np.random.default_rng(4750)
    tests = []

    # The worked example straight out of the assignment text.
    tests.append(("worked_example",
                  np.array([2, 0, 2, 1, 0, 2], dtype=np.int32), 3))
    tests.append(("n1_e1", np.array([0], dtype=np.int32), 1))
    tests.append(("n1_e256", np.array([255], dtype=np.int32), 256))

    for N, E in [(255, 8), (257, 7), (100, 256), (100003, 64),
                 (PROFILE_N, PROFILE_E), (MAX_N, 256)]:
        tests.append(("n%d_e%d" % (N, E), make_uniform_ids(rng, N, E), E))

    tests.append(("one_hot_expert_n10000_e64",
                  np.full(10000, 5, dtype=np.int32), 64))
    tests.append(("router_t4096_k8_e128", make_routing(rng, 4096, 8, 128),
                  128))

    return tests


def run_tests(module):
    """Run the correctness suite against both pipelines."""
    print("=" * 100)
    print("Part 1: Correctness tests (PyCUDA)")
    print("        counts must equal np.bincount; sorted_idx must be a "
          "permutation grouped by expert")
    print("=" * 100)

    all_passed = True
    for name, ids, E in make_test_cases():
        results = [("naive", module.naive(ids, E))]
        for b in TEST_BLOCKS_PER_SM:
            results.append(("priv_b%d" % b, module.privatized(ids, E, b)))

        fails = [(label, check(r[0], r[1], ids, E)) for label, r in results]
        ok = all(msg == "" for _, msg in fails)
        all_passed = all_passed and ok

        detail = "   ".join("%s: %s" % (label, "PASS" if msg == "" else "FAIL")
                            for label, msg in fails)
        print("[%s] %-28s %s" % ("PASS" if ok else "FAIL", name, detail))
        for label, msg in fails:
            if msg:
                print("       %s: %s" % (label, msg))

    print("-" * 100)
    if all_passed:
        print("All correctness tests PASSED.")
    else:
        print("Some correctness tests FAILED.")
    print()
    return all_passed


def run_bench(module):
    """
    N swept from 2^10 to 2^24 at E = 64. Saves bench_cuda.png: runtime on
    the left, effective bandwidth over the compulsory bytes on the right.
    """
    print("=" * 100)
    print("Part 2: Size sweep (PyCUDA), E = %d, blocks_per_sm = %d"
          % (BENCH_E, DEFAULT_BLOCKS_PER_SM))
    print("=" * 100)
    report_gpu_clocks("before")

    rng = np.random.default_rng(2026)
    nv_k, nv_t, pv_k, pv_t, cpu_t = [], [], [], [], []
    for N in BENCH_SIZES:
        ids = make_uniform_ids(rng, N, BENCH_E)
        k, t = time_median(lambda: module.naive(ids, BENCH_E))
        nv_k.append(k); nv_t.append(t)
        k, t = time_median(lambda: module.privatized(ids, BENCH_E))
        pv_k.append(k); pv_t.append(t)
        cpu_t.append(time_cpu_median(module, ids, BENCH_E))

        print("N=%9d | naive %.3e/%.3es (%6.1f GB/s) | privatized "
              "%.3e/%.3es (%6.1f GB/s) | cpu %.3e s   (kernel/total)"
              % (N, nv_k[-1], nv_t[-1], gbps(N, nv_k[-1]),
                 pv_k[-1], pv_t[-1], gbps(N, pv_k[-1]), cpu_t[-1]))

    report_gpu_clocks("after")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.set_title('Group by expert, E=%d (PyCUDA)' % BENCH_E)
    ax1.loglog(BENCH_SIZES, nv_k, 'o-', color=NAIVE_C, label='naive (kernel only)')
    ax1.loglog(BENCH_SIZES, nv_t, 'o--', color=NAIVE_C, label='naive (total)')
    ax1.loglog(BENCH_SIZES, pv_k, 's-', color=PRIV_C,
               label='privatized (kernel only)')
    ax1.loglog(BENCH_SIZES, pv_t, 's--', color=PRIV_C, label='privatized (total)')
    ax1.loglog(BENCH_SIZES, cpu_t, '^-', color=CPU_C, label='CPU (numpy)')
    ax1.set_xlabel('N  (number of assignments)')
    ax1.set_ylabel('Median runtime over %d runs (seconds)' % REPS)
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, which='both', alpha=0.3)

    ax2.set_title('Effective bandwidth, %d B per assignment (PyCUDA)'
                  % BYTES_PER_ASSIGNMENT)
    ax2.semilogx(BENCH_SIZES, [gbps(N, s) for N, s in zip(BENCH_SIZES, nv_k)],
                 'o-', color=NAIVE_C, label='naive (kernel only)')
    ax2.semilogx(BENCH_SIZES, [gbps(N, s) for N, s in zip(BENCH_SIZES, pv_k)],
                 's-', color=PRIV_C, label='privatized (kernel only)')
    ax2.semilogx(BENCH_SIZES, [gbps(N, s) for N, s in zip(BENCH_SIZES, pv_t)],
                 's--', color=PRIV_C, label='privatized (total)')
    ax2.semilogx(BENCH_SIZES, [gbps(N, s) for N, s in zip(BENCH_SIZES, cpu_t)],
                 '^-', color=CPU_C, label='CPU (numpy)')
    ax2.set_xlabel('N  (number of assignments)')
    ax2.set_ylabel('GB/s')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.savefig('bench_cuda.png', dpi=300)
    print("\nPlot saved as 'bench_cuda.png'.")
    print()


def run_experts(module):
    """
    Number-of-experts sweep at N = 2^22, E from 8 to 256, uniform routing.
    Saves experts_cuda.png.
    """
    print("=" * 100)
    print("Part 3: Number-of-experts sweep (PyCUDA), N = %d, blocks_per_sm = %d"
          % (EXPERTS_N, DEFAULT_BLOCKS_PER_SM))
    print("=" * 100)
    report_gpu_clocks("before")

    rng = np.random.default_rng(2026)
    nv_k, nv_t, pv_k, pv_t = [], [], [], []
    for E in EXPERTS_SWEEP:
        ids = make_uniform_ids(rng, EXPERTS_N, E)
        k, t = time_median(lambda: module.naive(ids, E))
        nv_k.append(k); nv_t.append(t)
        k, t = time_median(lambda: module.privatized(ids, E))
        pv_k.append(k); pv_t.append(t)
        mark = "   <-- profiling shape" if E == PROFILE_E else ""
        print("E=%4d | naive %.3e/%.3es | privatized %.3e/%.3es   "
              "(kernel/total)%s" % (E, nv_k[-1], nv_t[-1], pv_k[-1], pv_t[-1],
                                    mark))

    report_gpu_clocks("after")

    plt.figure(figsize=(8, 6))
    plt.title('Number-of-experts sweep, N=%d (PyCUDA)' % EXPERTS_N)
    plt.loglog(EXPERTS_SWEEP, nv_k, 'o-', color=NAIVE_C, label='naive (kernel only)')
    plt.loglog(EXPERTS_SWEEP, nv_t, 'o--', color=NAIVE_C, label='naive (total)')
    plt.loglog(EXPERTS_SWEEP, pv_k, 's-', color=PRIV_C,
               label='privatized (kernel only)')
    plt.loglog(EXPERTS_SWEEP, pv_t, 's--', color=PRIV_C, label='privatized (total)')
    set_log_ticks(plt.gca(), EXPERTS_SWEEP)
    plt.xlabel('E  (number of experts)')
    plt.ylabel('Median runtime over %d runs (seconds)' % REPS)
    plt.legend(loc='best', fontsize=8)
    plt.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig('experts_cuda.png', dpi=300)
    print("\nPlot saved as 'experts_cuda.png'.")
    print()


def run_grid(module):
    """
    count_privatized grid-size sweep at the profiling shape (N = 2^22,
    E = 64), blocks_per_sm from 1 to 64. scatter_privatized does not depend
    on blocks_per_sm. Saves
    grid_cuda.png.
    """
    print("=" * 100)
    print("Part 4: Grid-size sweep (PyCUDA), N = %d, E = %d, %d SMs"
          % (GRID_N, GRID_E, module.num_sms))
    print("=" * 100)
    report_gpu_clocks("before")

    rng = np.random.default_rng(2026)
    ids = make_uniform_ids(rng, GRID_N, GRID_E)
    naive_k, _ = time_median(lambda: module.naive(ids, GRID_E))
    print("naive                              | kernel %.3e s" % naive_k)

    pv_k = []
    for b in BLOCKS_PER_SM_SWEEP:
        k, _ = time_median(lambda: module.privatized(ids, GRID_E, b))
        pv_k.append(k)
        blocks = b * module.num_sms
        mark = "   <-- default" if b == DEFAULT_BLOCKS_PER_SM else ""
        print("privatized blocks_per_sm=%3d (%5d blocks, %7.1f assignments "
              "per block) | kernel %.3e s%s"
              % (b, blocks, GRID_N / blocks, k, mark))

    report_gpu_clocks("after")

    plt.figure(figsize=(8, 6))
    plt.title('count_privatized grid-size sweep, N=%d, E=%d (PyCUDA)'
              % (GRID_N, GRID_E))
    plt.semilogx(BLOCKS_PER_SM_SWEEP, pv_k, 's-', color=PRIV_C,
                 label='privatized (kernel only)')
    plt.axhline(naive_k, color=NAIVE_C, linestyle='--',
                label='naive (kernel only)')
    set_log_ticks(plt.gca(), BLOCKS_PER_SM_SWEEP)
    plt.xlabel('blocks_per_sm  (count_privatized grid = blocks_per_sm x %d SMs)'
               % module.num_sms)
    plt.ylabel('Median kernel time over %d runs (seconds)' % REPS)
    plt.legend(loc='best', fontsize=8)
    plt.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig('grid_cuda.png', dpi=300)
    print("\nPlot saved as 'grid_cuda.png'.")
    print()


def run_profile_ncu(module):
    """
    NSight Compute mode. Runs each pipeline EXACTLY ONCE at the fixed
    profiling shape, in this order, with no warm-up:

        ID 0  count_naive          grid ceil(N / 256)
        ID 1  scatter_naive        grid ceil(N / 256)
        ID 2  count_privatized     grid DEFAULT_BLOCKS_PER_SM x (number of SMs)
        ID 3  scatter_privatized   grid ceil(N / 256)

    Profile this with:

        ncu --set full -o ncu_report python3 moe_grouping_pycuda.py -m profile-ncu

    then open ncu_report.ncu-rep in the NSight Compute GUI.
    """
    N, E = PROFILE_N, PROFILE_E
    print("=" * 100)
    print("NSight Compute profiling run: N=%d, E=%d, blocks_per_sm=%d, %d SMs"
          % (N, E, DEFAULT_BLOCKS_PER_SM, module.num_sms))
    print("        compulsory bytes = %s"
          % format(BYTES_PER_ASSIGNMENT * N, ','))
    print("=" * 100)

    rng = np.random.default_rng(2026)
    ids = make_uniform_ids(rng, N, E)

    _, _, k, t = module.naive(ids, E)
    print("ID 0+1  naive      (count_naive + scatter_naive)          : "
          "kernel %.6e s   total %.6e s" % (k, t))
    _, _, k, t = module.privatized(ids, E)
    print("ID 2+3  privatized (count_privatized + scatter_privatized): "
          "kernel %.6e s   total %.6e s" % (k, t))
    print()
    print("These timings are taken while NSight Compute is attached. Use the")
    print("E = %d row of -m experts, run WITHOUT ncu, for event timings." % E)
    print()


if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser(
        description="PyCUDA: grouping "
                    "MoE token assignments by expert with atomics")
    arg_parser.add_argument(
        '-m', '--mode', required=True,
        choices=['test', 'bench', 'experts', 'grid', 'profile-ncu'],
        help="test: correctness suite. bench: N sweep at E=64. "
             "experts: number-of-experts sweep. "
             "grid: count_privatized grid-size sweep. "
             "profile-ncu: fixed shape for NSight Compute.")
    args = arg_parser.parse_args()

    module = cudaModule()

    if args.mode == 'test':
        run_tests(module)
    elif args.mode == 'bench':
        run_bench(module)
    elif args.mode == 'experts':
        run_experts(module)
    elif args.mode == 'grid':
        run_grid(module)
    elif args.mode == 'profile-ncu':
        run_profile_ncu(module)
