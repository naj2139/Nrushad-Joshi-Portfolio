# Heterogeneous Computing (EECS E4750)

Projects from EECS E4750: Heterogeneous Computing for Signal and Data Processing at Columbia University (Fall 2026), taught by Prof. Zoran Kostić. Each homework project implements the same GPU kernels in CUDA (PyCUDA) and OpenCL (PyOpenCL), compares them with a CPU baseline, and measures where the time goes: the kernel itself, or moving data to and from the GPU. The final project moves an existing graph algorithm to the GPU.

| # | Project | Topics | Hardware | Key result |
|---|---|---|---|---|
| HW1 | [ReLU on the GPU](GPU-ReLU-Benchmark) | CUDA vs. OpenCL, memory management, transfer cost | NVIDIA Tesla P4 | Kernel is about 45× faster than NumPy at N = 10⁸, but data transfers make it slower end to end |
| HW2 | [Kernel Fusion: Transpose + Affine](Kernel-Fusion-Transpose-Affine) | Kernel fusion, DRAM traffic, coalescing, Nsight Systems and Compute | NVIDIA L4 | Fusion cuts kernel time by 1.62× and roughly halves DRAM traffic |
| HW3 | [Batched Matmul with Tiling](Batched-Matmul-Tiling) | Shared-memory tiling, tile size, occupancy, Nsight Compute | NVIDIA L4 | Tiled kernel is about 5.5× faster than naive at n = 1024 (2,417 GFLOP/s) |
| HW4 | [Grouping MoE Tokens](MoE-Token-Grouping-Atomics) | Atomics, privatized histograms, counting sort | NVIDIA L4 | Privatizing the atomics makes the kernels 8.2× faster at N = 2²⁴ |
| Final | [GPU Graph Sparsification](GPU-Graph-Sparsification) | PyCUDA, batched BFS, cuGraph, Nsight Systems and Compute | NVIDIA A100 | SCAFFOLD-Batch runs 17–19× faster than 8 CPU threads on a 250,000-edge graph |

## Structure

Every project folder has its code, its results, a report, and a README with the same sections: Abstract, Experimental setup, Results, and Attribution.

---

*Nrushad Joshi, Columbia University*
