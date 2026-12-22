# GPU Graph Sparsification: Accelerating SCAFFOLD-Batch with CUDA

*Final project of [Heterogeneous Computing (EECS E4750)](../README.md)*

## Abstract

Graph sparsification removes edges from a large graph while keeping it connected and keeping its important paths short. This makes later work, such as training a graph neural network, cheaper. SCAFFOLD-Batch ([paper](https://arxiv.org/abs/2609.31466)) does this in rounds: it samples candidate edges, runs a breadth-first search (BFS) for them, scores them, and adds the best ones. On a graph with 250,000 edges, the original CPU code takes up to about 6 minutes.

This project moves SCAFFOLD-Batch to the GPU without changing the algorithm, datasets, or parameters:

- **Backbone:** the starting spanning forest is built with NVIDIA cuGraph
- **Scoring:** four PyCUDA kernels run the searches, build the paths, count congestion, and compute the scores
- **Batched BFS:** one kernel launch runs hundreds of searches at once, with one thread block per search

On an NVIDIA A100, the full run is 17–19× faster than the 8-thread CPU code on the largest graph, and up to 23× faster on PubMed. All 84 of the original SCAFFOLD-Batch tests pass on the GPU.

The full analysis is in the [report](report.pdf).

## Experimental setup

| Item | Value |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB (Lambda Cloud) |
| CPU baseline | The original Numba code with 8 threads, on the same machine |
| OS | Ubuntu 24.04 |

### Software stack

| Component | Version |
|---|---|
| CUDA | 12.6 |
| PyCUDA | 2026.1 |
| cuGraph | 26.12 |
| Python | 3.12 |

### Datasets

| Graph | Nodes | Edges |
|---|---|---|
| Cora | 2,708 | 5,278 |
| CiteSeer | 3,327 | 4,552 |
| PubMed | 19,717 | 44,324 |
| Grid64 | 4,096 | 8,064 |
| Synthetic (from the SCAFFOLD benchmark) | 10,000 | 250,000 |

### Files

| File | What it does |
|---|---|
| [`src/scaffold/gpu/scoring.py`](src/scaffold/gpu/scoring.py) | The CUDA kernels and the GPU scorer |
| [`src/scaffold/gpu/mst.py`](src/scaffold/gpu/mst.py) | Spanning forest with cuGraph |
| [`src/scaffold/algorithms/batch_gpu.py`](src/scaffold/algorithms/batch_gpu.py) | GPU version of the main loop, adapted from the original `batch.py` |
| [`scaffold_changes.patch`](scaffold_changes.patch) | Small edits to the original files: a `device` option, stage timers, and running the tests on the GPU |
| [`benchmarks/profile/`](benchmarks/profile) | Benchmark and profiling scripts |

### Environment setup

This folder holds only the GPU additions. The rest of the library comes from the SCAFFOLD authors.

1. Get the [original SCAFFOLD code](https://github.com/siddhartha047/Scaffold) and add these files to it:
   ```bash
   git clone https://github.com/siddhartha047/Scaffold && cd Scaffold
   git checkout 511fd50
   cp -r /path/to/GPU-Graph-Sparsification/{src,benchmarks} .
   git apply /path/to/GPU-Graph-Sparsification/scaffold_changes.patch
   ```
2. Install on Linux with an NVIDIA GPU and CUDA 12:
   ```bash
   python3 -m venv venv && source venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   pip install -e ".[speed,pyg]" pytest pycuda cudf-cu12 cugraph-cu12 --extra-index-url=https://pypi.nvidia.com
   ```
3. Run it:
   ```python
   import scaffold
   result = scaffold.sparsify(edge_index, method="batch", keep_ratio=0.5,
                              device="cuda", block_size=1024)
   ```
4. Run the tests and benchmarks:
   ```bash
   SCAFFOLD_DEVICE=cuda python -m pytest -q tests
   cd benchmarks/profile
   python bench.py          # CPU vs. GPU, all graphs and block sizes
   python bench_stages.py   # time per stage
   python bfs_compare.py    # batched BFS vs. cuGraph
   ```

### Methodology

- **Timing:** wall-clock time for the full run, median of 3 runs after a warm-up. Kernel times come from CUDA events.
- **Parameters:** the SCAFFOLD authors' benchmark settings, keeping 20%, 50%, 70%, or 90% of the edges.
- **Block size:** 1,024 threads per block unless stated.

## Results

### 1. End-to-end speedup

| Graph | Edges kept | CPU (s) | GPU (s) | Speedup |
|---|---|---|---|---|
| Synthetic | 20% | 44.98 | 2.66 | 16.9× |
| Synthetic | 50% | 166.00 | 8.98 | 18.5× |
| Synthetic | 70% | 270.02 | 14.18 | 19.0× |
| Synthetic | 90% | 381.30 | 20.62 | 18.5× |
| PubMed | 20% | 0.122 | 0.070 | 1.7× |
| PubMed | 50% | 3.416 | 0.262 | 13.0× |
| PubMed | 70% | 18.668 | 0.921 | 20.3× |
| PubMed | 90% | 37.063 | 1.597 | 23.2× |

An earlier sweep on another A100 machine, where the CPU was faster, gave 12–16× on the synthetic graph and up to 16.8× on PubMed ("paper" is the synthetic graph, and δ is the share of edges kept):

![CPU vs. GPU run time in the earlier sweep](results/cpu_vs_gpu.png)

Small graphs gain less: at best 4.5× on Grid64, 3.2× on Cora, and 1.7× on CiteSeer. When few edges are kept, the CPU is as fast or faster on these graphs, because there is too little work to cover the cost of using the GPU.

### 2. Where the time goes (synthetic graph, 50% kept)

| Stage | CPU | GPU | Speedup |
|---|---|---|---|
| Backbone | 4.1 ms | 41.9 ms | 0.1× |
| Setup | 41.8 ms | 42.0 ms | 1.0× |
| Scoring | 164.60 s | 7.70 s | 21.4× |
| Other | 1.35 s | 1.20 s | 1.1× |

All of the speedup comes from scoring. Building the backbone on the GPU is slower than on the CPU, but it takes under 2% of the run time here. Over half of the GPU scoring time is Python work between kernels, not the kernels themselves.

### 3. Batched BFS vs. cuGraph (256 searches)

| Graph | This project (ms) | cuGraph (ms) | Speedup |
|---|---|---|---|
| Synthetic | 3.9 | 1,788.7 | 457× |
| PubMed | 1.9 | 2,649.1 | 1,359× |

The distances match exactly. This is not a like-for-like test of the BFS itself: cuGraph is called once per search, so its time includes Python overhead for every call, while this project's time is for the kernel only. cuGraph is designed for one search on a very large graph, not hundreds on a medium one.

### 4. Block size and profiling

![GPU run time by threads per block](results/block_size.png)

| BFS kernel (Nsight Compute) | 128 threads per block | 1,024 threads per block |
|---|---|---|
| Time per launch | 3.07–3.48 ms | 1.19–1.21 ms |
| Achieved occupancy | 25–26% | 93–95% |
| Compute throughput | 12–13% | 34–35% |

Each search can only use the threads in its own block, so larger blocks finish sooner and fill the GPU. Even then, the kernel uses only about a third of the GPU's compute, because it spends most of its time waiting for scattered memory reads.

### 5. Correctness and limits

- For the same graph and candidates, the GPU scores match the CPU scores (largest difference 1.4 × 10⁻¹⁷).
- Over a full run, the outputs can differ slightly: on PubMed with 50% kept, 96.4% of the output edges are the same. When several shortest paths have the same length, the CPU and GPU may pick different ones, and both are valid.
- Only unweighted graphs run on the GPU. Weighted graphs use the original CPU code.

## Attribution

This was the final project for EECS E4750: Heterogeneous Computing for Signal and Data Processing at Columbia University, taught by Prof. Zoran Kostić. The SCAFFOLD algorithm, CPU code, tests, and benchmark settings are by the SCAFFOLD authors ([paper](https://arxiv.org/abs/2609.31466), [code](https://github.com/siddhartha047/Scaffold)), under the BSD 3-Clause [license](LICENSE). This project added the GPU backbone, the CUDA kernels, the GPU version of the main loop, and the benchmarking and profiling. All results are from the author's own measurements.

---

*Nrushad Joshi, Columbia University*
