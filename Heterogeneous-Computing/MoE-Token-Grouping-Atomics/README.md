# Grouping Mixture-of-Experts Tokens with Atomics and Privatized Histograms

*HW4 of [Heterogeneous Computing (EECS E4750)](../README.md)*

## Abstract

In a Mixture-of-Experts (MoE) model, a router sends each token to a few experts, and the tokens must be grouped by expert before the experts can run. This project does that grouping on the GPU as a counting sort (histogram, scan, scatter), in both CUDA (via PyCUDA) and OpenCL (via PyOpenCL). Two versions are compared against a CPU baseline:

- **Naive:** one global atomic per token assignment, in both the histogram and the scatter
- **Privatized:** each block of 256 threads counts in its own shared memory first, then uses one global atomic per expert

The privatized version cuts kernel time by 8.2× in PyCUDA and 8.8× in PyOpenCL at N = 2²⁴ assignments. In the histogram step alone, it replaces 131,072 atomic instructions with 696 and runs 39× faster under the profiler.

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
   python3 moe_grouping_pycuda.py -m test
   python3 moe_grouping_pycuda.py -m bench      # number of assignments
   python3 moe_grouping_pycuda.py -m experts    # number of experts
   python3 moe_grouping_pycuda.py -m grid       # blocks per SM
   ```
4. Profile with Nsight Compute (PyCUDA only):
   ```bash
   ncu --set full -o ncu_report python3 moe_grouping_pycuda.py -m profile-ncu
   ```

### Methodology

- **Kernel time** is the histogram plus the scatter. **Total time** also includes allocation, transfers, and the scan, which runs on the host.
- **Defaults:** E = 64 experts and 6 blocks per SM, which fills the L4 exactly once.
- **Correctness:** 11 test cases in both APIs, including N = 1, sizes that are not multiples of 256, all tokens going to one expert, and N = 2²⁵. Outputs are in [`results/`](results).

## Results

### Size sweep (E = 64, kernel time in ms)

| N | PyCUDA naive | PyCUDA privatized | Speedup | PyOpenCL naive | PyOpenCL privatized | Speedup |
|---|---|---|---|---|---|---|
| 2¹⁰ | 0.061 | 0.088 | 0.7× | 0.011 | 0.013 | 0.8× |
| 2¹⁴ | 0.068 | 0.060 | 1.1× | 0.022 | 0.012 | 1.7× |
| 2¹⁸ | 0.208 | 0.057 | 3.6× | 0.182 | 0.030 | 6.1× |
| 2²² | 2.816 | 0.340 | 8.3× | 2.714 | 0.262 | 10.4× |
| 2²⁴ | 10.930 | 1.332 | 8.2× | 10.820 | 1.235 | 8.8× |

![PyCUDA size sweep](results/bench_cuda.png)

![PyOpenCL size sweep](results/bench_opencl.png)

The naive version stays at about 18 GB/s for large inputs because every assignment waits on global atomics. The privatized version reaches 151 to 192 GB/s. End to end the gap is smaller (52.6 ms vs. 43.2 ms at N = 2²⁴ in PyCUDA), because transfers take most of the time.

### Number of experts (N = 2²², PyCUDA, kernel time in ms)

| Experts | Naive | Privatized |
|---|---|---|
| 8 | 2.173 | 0.159 |
| 16 | 2.072 | 0.180 |
| 32 | 2.211 | 0.252 |
| 64 | 2.794 | 0.339 |
| 128 | 1.951 | 0.363 |
| 256 | 2.584 | 0.469 |

| PyCUDA | PyOpenCL |
|---|---|
| ![PyCUDA experts sweep](results/experts_cuda.png) | ![PyOpenCL experts sweep](results/experts_opencl.png) |

The privatized version slows down with more experts, because each block needs more global atomics and its writes are more spread out. It is still at least 5× faster than naive.

### Number of blocks (N = 2²², E = 64)

| PyCUDA | PyOpenCL |
|---|---|
| ![PyCUDA grid sweep](results/grid_cuda.png) | ![PyOpenCL grid sweep](results/grid_opencl.png) |

Kernel time changes by only about 10% between 1 and 64 blocks per SM in PyCUDA, and is nearly flat from 4 to 32.

### Profiling (N = 2²², E = 64, PyCUDA)

| Kernel | Duration (ms) | Global atomics (per warp) |
|---|---|---|
| Histogram, naive | 2.74 | 131,072 |
| Histogram, privatized | 0.070 | 696 |
| Scatter, naive | 3.11 | 131,072 |
| Scatter, privatized | 0.518 | 32,768 |

- **Histogram:** 188× fewer global atomics, 39× faster. It then becomes limited by memory bandwidth, using 87% of what the GPU offers.
- **Scatter:** 4× fewer global atomics, 6× faster. Its atomics are more expensive because each thread needs the returned value, so removing them saves more.

Nsight Compute locks the GPU to about 795 MHz, so these durations are longer than the sweep timings above.

## Attribution

This work was completed as a homework assignment for EECS E4750: Heterogeneous Computing for Signal and Data Processing at Columbia University, taught by Prof. Zoran Kostić. The assignment template, test harness, and benchmarking code were provided by the course. The CUDA and OpenCL kernels and the host code for both versions were developed by the author. All results are from the author's own measurements.

---

*Nrushad Joshi, Columbia University*
