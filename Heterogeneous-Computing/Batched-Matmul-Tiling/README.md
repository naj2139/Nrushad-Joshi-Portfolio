# Batched Matrix Multiplication with Shared-Memory Tiling

*HW3 of [Heterogeneous Computing (EECS E4750)](../README.md)*

## Abstract

This project implements batched matrix multiplication (`C[b] = A[b] @ B[b]`) in both CUDA (via PyCUDA) and OpenCL (via PyOpenCL), and uses Nsight Compute to explain where the speedup comes from. Two kernels are compared against a NumPy baseline:

- **Naive:** every operand is read straight from global memory
- **Tiled:** operands are loaded into shared memory in coalesced tiles of 8, 16, or 32

Tiling with 16 × 16 tiles is about 5.5× faster at n = 1024, reaching 2,417 GFLOP/s in PyCUDA against about 440 GFLOP/s for the naive kernel. It issues 16× fewer global loads, but the speedup is smaller than that because 97% of the naive kernel's loads already hit the L1 cache.

The full analysis is in the [report](report.pdf).

## Experimental setup

| Item | Value |
|---|---|
| GPU | 1× NVIDIA L4 (Ada Lovelace, 58 SMs, 24 GB GDDR6, 300 GB/s peak) |
| Platform | GCP VM |

### Software stack

| Component | Version / details |
|---|---|
| CUDA Toolkit | 12.6.1 |
| Profiler | Nsight Compute 2024.3.1 |
| Python | 3.10, with `pycuda`, `pyopencl`, `numpy`, `matplotlib` |

### Environment setup

1. Install CUDA Toolkit 12.6.1 with NVIDIA's runfile installer. Verify the driver with `nvidia-smi`.
2. Create a virtual environment and install the dependencies:
   ```bash
   python3 -m venv cuda_cl && source cuda_cl/bin/activate
   pip install numpy matplotlib pycuda pyopencl
   ```
3. Run the tests, then the sweeps. The PyOpenCL script takes the same modes:
   ```bash
   python3 bmm_tiling_pycuda.py -m test
   python3 bmm_tiling_pycuda.py -m bench     # matrix size
   python3 bmm_tiling_pycuda.py -m shapes    # equal-work shapes and batch size
   python3 bmm_tiling_pycuda.py -m tile      # tile size
   ```
4. Profile with Nsight Compute (PyCUDA only):
   ```bash
   ncu --set full -o ncu_report python3 bmm_tiling_pycuda.py -m profile-ncu
   ```

### Methodology

- **Timing:** median of 5 runs after one warm-up. Kernel-only and end-to-end times are measured separately; end-to-end includes allocation and both transfers.
- **Size sweep:** batch 16, square matrices from n = 32 to 1024, tile 16.
- **Profiling shape:** batch 32, n = 256.
- **Correctness:** checked against a float64 reference for the naive kernel and all three tile sizes, in both APIs.

## Results

### Size sweep (batch 16)

![PyCUDA size sweep](results/bench_cuda.png)

![PyOpenCL size sweep](results/bench_opencl.png)

Both APIs give nearly the same kernel times; PyOpenCL peaks at 2,342 GFLOP/s. End to end, transfers take most of the time, so the tiled version only clearly beats NumPy from n = 512.

### Tile size (batch 32, n = 256, PyCUDA)

| | Naive | Tile 8 | Tile 16 | Tile 32 |
|---|---|---|---|---|
| Kernel time (ms) | 2.526 | 0.670 | **0.506** | 0.545 |
| Speedup over naive | 1.0× | 3.8× | **5.0×** | 4.6× |
| Global loads (per warp) | 33,554,432 | 4,194,304 | 2,097,152 | 1,048,576 |
| Achieved occupancy | 98.4% | 97.9% | 97.9% | 66.5% |
| Main stall | Global load queue | Shared-memory pipe | Shared-memory pipe | Shared-memory pipe |

| PyCUDA | PyOpenCL |
|---|---|
| ![PyCUDA tile sweep](results/tile_cuda.png) | ![PyOpenCL tile sweep](results/tile_opencl.png) |

Tile 16 is the fastest at every size. Tile 8 issues twice as many global loads. Tile 32 issues half as many, but only one of its 1,024-thread blocks fits on each SM, so fewer threads run at once.

### Same work, different shapes (2³¹ FLOPs each, tile 16, PyCUDA)

| Batch | n | Data moved (MB) | Kernel (ms) | Total (ms) |
|---|---|---|---|---|
| 512 | 128 | 100.7 | 0.999 | 29.72 |
| 64 | 256 | 50.3 | 0.965 | 14.25 |
| 8 | 512 | 25.2 | 0.955 | 7.79 |
| 1 | 1024 | 12.6 | 0.947 | 4.51 |

![PyCUDA shape sweeps](results/shapes_cuda.png)

Kernel time barely changes because the work is the same. Total time follows the amount of data moved. Throughput also grows with batch size, from 594 GFLOP/s for a single 256 × 256 multiply to 2,223 GFLOP/s at batch 64.

### Profiling (batch 32, n = 256, PyCUDA)

| Metric | Naive | Tile 16 |
|---|---|---|
| Sectors per global load | 8.5 | 4.0 |
| L1 hit rate | 97.2% | 1.5% |
| DRAM read (MB) | 33.5 | 24.8 |
| Shared-memory loads | 0 | 20,971,520 |
| Share of peak FP32 throughput | 1.4% | 7.0% |

Tiling moves the bottleneck from global loads to the shared-memory pipe. The metrics for all four kernels are in [`results/metrics.csv`](results/metrics.csv).

## Attribution

This work was completed as a homework assignment for EECS E4750: Heterogeneous Computing for Signal and Data Processing at Columbia University, taught by Prof. Zoran Kostić. The assignment template, test harness, and benchmarking code were provided by the course. The CUDA and OpenCL kernels and the host code for both versions were developed by the author. All results are from the author's own measurements.

---

*Nrushad Joshi, Columbia University*
