# added: per-stage CPU vs GPU times (backbone, setup, scoring, update)
# python bench_stages.py   -> writes stages_<GPU>.csv and prints per-stage speedups
import csv
import gc
import time

import numpy as np

import scaffold
from scaffold.api import _prepare

# reuse the sweep's loaders and the developers' budget / options
from bench import WORKERS, budget, gpu_name, load_graph, options, warm_up

DATASETS = ["paper", "pubmed"]
DELTAS = [0.2, 0.5, 0.7, 0.9]
# best block size from the sweep
BLOCK_SIZE = 1024
STAGES = ["backbone", "setup", "scoring", "update"]
KERNELS = ["bfs", "path_fill", "count_load", "path_norms"]


def run_once(graph, raw, device, delta):
    q, _, _ = budget(graph, delta)
    kwargs = options("batch", WORKERS)
    if device == "cuda":
        kwargs["block_size"] = BLOCK_SIZE
    gc.collect()
    start = time.perf_counter()
    result = scaffold.sparsify(raw, method="batch", num_edges=q, device=device, **kwargs)
    total = time.perf_counter() - start
    meta = result.metadata
    return total, meta["stage_s"], meta.get("kernel_ms", {}), result.edge_index


def edge_set(edge_index):
    # undirected edges as a sorted array, to compare CPU and GPU outputs
    a = np.sort(np.asarray(edge_index), axis=0)
    return np.unique(a, axis=1)


def main():
    for device in ("cpu", "cuda"):
        warm_up(device)

    rows = []
    with open(f"stages_{gpu_name()}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "nodes", "edges", "delta", "device", "block_size", "total_s"]
                   + [f"{s}_s" for s in STAGES] + ["other_s"]
                   + [f"{k}_ms" for k in KERNELS] + ["output_matches_cpu", "runs"])
        for name in DATASETS:
            graph, _, _ = _prepare(load_graph(name), {})
            raw = np.concatenate((graph.edge_index, graph.edge_index[::-1]), axis=1)
            for delta in DELTAS:
                cpu_edges = None
                for device in ("cpu", "cuda"):
                    out = [run_once(graph, raw, device, delta) for _ in range(3)]
                    totals = [o[0] for o in out]
                    # report the stages of the median run
                    total, st, k, edges = out[int(np.argsort(totals)[1])]
                    other = total - sum(st[s] for s in STAGES)
                    if device == "cpu":
                        cpu_edges = edge_set(edges)
                        match = ""
                    else:
                        match = bool(np.array_equal(cpu_edges, edge_set(edges)))
                    row = [name, graph.num_nodes, graph.num_edges, delta, device,
                           BLOCK_SIZE if device == "cuda" else "", total] \
                        + [st[s] for s in STAGES] + [other] \
                        + [k.get(x, 0) for x in KERNELS] \
                        + [match, [round(float(t), 4) for t in totals]]
                    w.writerow(row)
                    f.flush()
                    rows.append(row)
                    print(name, delta, device, f"total={total:.3f}s",
                          {s: round(st[s], 4) for s in STAGES}, f"other={other:.4f}", match,
                          flush=True)

    # per-stage speedup = CPU time / GPU time
    print("\nspeedup (CPU / GPU)")
    print("dataset delta " + " ".join(STAGES) + " total")
    by_key = {(r[0], r[3], r[4]): r for r in rows}
    for name in DATASETS:
        for delta in DELTAS:
            c, g = by_key[(name, delta, "cpu")], by_key[(name, delta, "cuda")]
            ratios = [c[7 + i] / g[7 + i] if g[7 + i] > 0 else float("nan")
                      for i in range(len(STAGES))]
            print(name, delta, " ".join(f"{x:.1f}x" for x in ratios), f"{c[6] / g[6]:.1f}x")


if __name__ == "__main__":
    main()