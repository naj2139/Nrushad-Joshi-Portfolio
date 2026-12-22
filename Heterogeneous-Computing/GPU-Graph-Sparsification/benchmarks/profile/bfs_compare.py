# added: our bfs_multi kernel vs NVIDIA cuGraph BFS (time + distance check)
# python bfs_compare.py   -> writes bfs_compare_<GPU>.csv
import csv
import time

import cudf
import cugraph
import cupy
import numpy as np
import pycuda.driver as cuda
from pycuda import gpuarray

from scaffold.api import _prepare
from scaffold.gpu.scoring import INF, PathScorerGPU

from bench import gpu_name, load_graph

DATASETS = ["paper", "pubmed"]
NUM_SOURCES = 256       # about one scoring round of distinct sources
BLOCK_SIZE = 1024
REPEATS = 3


def ours(scorer, sources):
    """All BFS in one bfs_multi launch. Returns (kernel ms, distances k x n)."""
    n, k = scorer.num_nodes, len(sources)
    d_src = gpuarray.to_gpu(sources.astype(np.int32))
    d_start = gpuarray.to_gpu(np.arange(k + 1, dtype=np.int32))   # one candidate per source
    d_dst = gpuarray.to_gpu(np.zeros(k, dtype=np.int32))          # target unused here
    d_level = gpuarray.empty(k * n, dtype=np.int32)
    d_parent = gpuarray.empty(k * n, dtype=np.int32)
    d_hops = gpuarray.empty(k, dtype=np.int32)
    start, end = cuda.Event(), cuda.Event()
    start.record()
    scorer._bfs_multi_kernel(
        np.int32(n), d_level, scorer.d_rowptr, scorer.d_col, d_parent,
        d_src, d_start, d_dst, d_hops,
        block=(BLOCK_SIZE, 1, 1), grid=(k, 1),
    )
    end.record()
    end.synchronize()
    return start.time_till(end), d_level.get().reshape(k, n)


def theirs(G, n, sources):
    """One cugraph.bfs call per source. Returns (wall ms, distances k x n)."""
    dist = np.full((len(sources), n), INF, dtype=np.int64)
    cupy.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()
    frames = [cugraph.bfs(G, start=int(s)) for s in sources]
    cupy.cuda.runtime.deviceSynchronize()
    ms = (time.perf_counter() - t0) * 1e3
    for i, df in enumerate(frames):
        v = df["vertex"].to_numpy()
        d = df["distance"].to_numpy().astype(np.int64)
        d[d >= np.iinfo(np.int32).max] = INF     # cuGraph marks unreachable with int32 max
        dist[i, v] = d
    return ms, dist


def median_run(fn, *args):
    fn(*args)                                    # warm-up
    runs = [fn(*args) for _ in range(REPEATS)]
    times = [r[0] for r in runs]
    return float(np.median(times)), runs[-1][1]


def main():
    with open(f"bfs_compare_{gpu_name()}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "nodes", "edges", "sources", "block_size",
                    "ours_ms", "cugraph_ms", "speedup",
                    "ours_1src_ms", "cugraph_1src_ms", "distances_match"])
        for name in DATASETS:
            g, _, _ = _prepare(load_graph(name), {})
            n = g.num_nodes

            # our kernel on the full graph
            scorer = PathScorerGPU(n, g.src, g.dst,
                                   support_mask=np.ones(g.num_edges, dtype=bool),
                                   block_size=BLOCK_SIZE)
            scorer._ensure_csr()

            # cuGraph on the same graph (undirected)
            df = cudf.DataFrame({"src": g.src.astype(np.int32), "dst": g.dst.astype(np.int32)})
            G = cugraph.Graph(directed=False)
            G.from_cudf_edgelist(df, source="src", destination="dst")

            rng = np.random.default_rng(0)
            sources = rng.choice(np.unique(np.concatenate((g.src, g.dst))),
                                 NUM_SOURCES, replace=False)

            ours_ms, ours_d = median_run(ours, scorer, sources)
            cg_ms, cg_d = median_run(theirs, G, n, sources)
            ours1, _ = median_run(ours, scorer, sources[:1])
            cg1, _ = median_run(theirs, G, n, sources[:1])
            match = float(np.mean(ours_d.astype(np.int64) == cg_d))

            row = [name, n, g.num_edges, NUM_SOURCES, BLOCK_SIZE,
                   round(ours_ms, 3), round(cg_ms, 3), round(cg_ms / ours_ms, 2),
                   round(ours1, 3), round(cg1, 3), round(match, 6)]
            w.writerow(row)
            f.flush()
            print(f"{name}: {NUM_SOURCES} BFS  ours={ours_ms:.1f} ms  cuGraph={cg_ms:.1f} ms  "
                  f"speedup={cg_ms / ours_ms:.1f}x | 1 BFS ours={ours1:.2f} ms "
                  f"cuGraph={cg1:.2f} ms | distances match={match:.4f}", flush=True)


if __name__ == "__main__":
    main()