# CUDA Kernels: Coalescing, Tiling, Unified Memory, and Attention

*HW3 of [High Performance Machine Learning (COMS 6998)](../README.md)*

## Abstract

This project writes and benchmarks CUDA kernels on an NVIDIA L4, measuring how memory access patterns and launch overhead affect performance. It covers:

- **Memory coalescing:** the same vector add with a non-coalesced and a coalesced index mapping
- **Shared-memory tiling:** a tiled matrix multiply where each thread computes one output, and a version where each thread computes a 2×2 group
- **Unified memory:** `cudaMalloc` with explicit copies vs. `cudaMallocManaged`, under three launch patterns
- **Attention:** one head of scaled dot-product attention written three ways: naive, tiled in the FlashAttention style, and with cuBLAS

Coalescing speeds up the vector add by 3.05×, and the 2×2 tiling speeds up the matrix multiply by 1.85× at 1024 × 1024. All three attention versions produce the same checksum. The naive version is the fastest at N = 2048.

The full analysis is in the [report](report.pdf).

## Experimental setup

| Item | Value |
|---|---|
| GPU | NVIDIA L4 (Ada Lovelace, compute capability 8.9, 24 GB GDDR6) |
| CPU | Intel Xeon @ 2.20 GHz (2 cores, 4 vCPUs) |
| Platform | GCP VM, Linux 6.8 |

### Software stack

| Component | Version / details |
|---|---|
| CUDA toolkit (`nvcc`) | 12.6 |
| NVIDIA driver | 580.178.04 |
| Compiler flags | `-O3 -std=c++14 -arch=sm_89` (GPU), `-O2 -std=c++14` (CPU baseline) |
| BLAS | cuBLAS (ships with the CUDA toolkit) |
| Python | 3.10, with `matplotlib` for the plots |

### Environment setup

1. Install the CUDA 12.x toolkit on a machine with an NVIDIA GPU.
2. Build everything. Set `ARCH` to match your GPU (`sm_89` for L4, `sm_75` for T4, `sm_80` for A100):
   ```bash
   cd src && make ARCH=sm_89
   ```
3. Run vector add and matrix multiply (from `src/parta`):
   ```bash
   ./vecadd00 500 && ./vecadd01 500      # values per thread: 500, 1000, 2000
   ./matmult00 64 && ./matmult01 32      # both are 1024 x 1024
   ```
4. Run the unified memory sweep and make the plots (from the project folder):
   ```bash
   pip install matplotlib
   python src/partb/q4_plot.py --bindir src/partb --out-dir results
   ```
5. Run attention at N = 2048, d = 64 (from `src/partc`):
   ```bash
   ./c1_naive && ./c2_tiled && ./c3_cublas
   ```

### Methodology

- **Timing:** kernel time only, measured with CUDA events. Data generation, allocation, and explicit copies are not timed.
- **Unified memory:** data is initialized on the host, so moving pages to the GPU happens inside the timed region.
- **Runs:** vector add, matrix multiply, and unified memory are single runs. Attention is the mean of three runs. There is no warm-up pass.
- **Correctness:** vector add and matrix multiply are checked against the expected result. Attention is checked element by element against an independent reference at N = 8, 129, and 257.

## Results

### 1. Memory coalescing (vector add)

| Values per thread | Non-coalesced (ms) | Coalesced (ms) | Speedup |
|---|---|---|---|
| 500 | 10.225 | 3.356 | 3.05× |
| 1000 | 19.931 | 6.700 | 2.97× |
| 2000 | 40.543 | 13.276 | 3.05× |

Both versions do the same work per thread. In the coalesced version, neighbouring threads read neighbouring addresses, so the GPU serves a warp with a few wide memory transactions instead of one per thread.

### 2. Shared-memory tiling (matrix multiply)

| Matrix size | 1 output per thread (ms) | 2×2 outputs per thread (ms) | Speedup |
|---|---|---|---|
| 256 | 0.122 | 0.126 | 0.97× |
| 512 | 0.180 | 0.135 | 1.33× |
| 1024 | 0.977 | 0.528 | 1.85× |

Each value loaded into shared memory is reused for more multiply-adds, so the matrix is read from global memory fewer times. At size 256 there is no gain, because the larger tiles leave too few blocks (64) to keep the GPU busy.

### 3. Unified memory and launch overhead (vector add, time in ms)

| Elements (millions) | CPU | Explicit: 1 thread per launch | Explicit: 256 threads per launch | Explicit: single launch | Unified: single launch |
|---|---|---|---|---|---|
| 1 | 2.880 | 2,569.4 | 10.000 | 0.015 | 2.078 |
| 10 | 28.532 | 25,643.9 | 99.681 | 0.458 | 17.960 |
| 100 | 285.798 | – | 1,008.601 | 5.007 | 172.477 |

![Explicit copies](results/partb_without_unified.png)

![Unified memory](results/partb_with_unified.png)

- **Launch overhead:** each kernel launch costs about 2.6 µs, so many small launches are slower than the CPU. A single launch is 57× faster than the CPU at 100 million elements.
- **Page migration:** the single launch is 34× slower with unified memory (172.5 ms vs. 5.0 ms), because pages move to the GPU during the timed region. The explicit version copies its data before the timer starts.

### 4. Attention (N = 2048, d = 64, float64)

| Implementation | Mean time (ms) | Checksum |
|---|---|---|
| Naive (three kernels) | 7.75 | 623032.963445 |
| Tiled (FlashAttention style) | 40.09 | 623032.963445 |
| cuBLAS + softmax kernel | 42.69 | 623032.963445 |

- **Naive:** stores the full N × N score matrix (32 MiB) in global memory, then reads it back.
- **Tiled:** processes keys and values in tiles of 32 and carries the softmax max, denominator, and output across tiles, so the N × N scores are never stored. It is slower here because it uses only 64 threads per block, repeats the max and accumulate loops in every thread, and reloads the keys and values for every query row.
- **cuBLAS:** the time includes cuBLAS's one-time initialization on the first call, which dominates at this size.

## Attribution

This work was completed as a homework assignment for COMS 6998: High Performance Machine Learning at Columbia University, taught by Dr. Kaoutar El Maghraoui. The benchmark drivers, baseline kernels (`vecaddKernel00.cu`, `matmultKernel00.cu`), Makefiles, timing helper, and plotting script were provided by the course. The coalesced and 2×2 tiled kernels, the CPU baseline, the launch scenarios, and the three attention implementations were developed by the author. AI assistants (Claude) were used to help explain concepts, debug code, and edit the writing; all results are from the author's own measurements.

---

*Nrushad Joshi, Columbia University*
