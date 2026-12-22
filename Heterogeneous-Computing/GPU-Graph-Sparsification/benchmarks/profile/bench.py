# added
import csv
import gc
# added
import os
# added
import subprocess
# added
import sys
import time

import numpy as np
# added
from torch_geometric.datasets import Planetoid

import scaffold
# added
from scaffold.api import _prepare

# added: put benchmarks/ on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bench_runtime_audit import budget, exact_graph, options, original_graph  # noqa: E402

# added
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATASETS = ["cora", "citeseer", "pubmed", "grid64", "paper"]
DELTAS = [0.2, 0.5, 0.7, 0.9]
# added: threads per block for the GPU kernels (128 is the scorer default)
BLOCK_SIZES = [32, 64, 128, 256, 512, 1024]
# added: Slurm cores if set, else 8 (developers' value)
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))


# added
def load_graph(name):
    # validation/compare_research.py
    if name in ("cora", "citeseer", "pubmed"):
        return Planetoid(DATA_DIR, name.capitalize())[0]
    # bench_runtime_audit.py
    if name == "paper":
        return exact_graph()
    # bench_methods.py
    if name.startswith("grid"):
        side = int(name[4:])
        return scaffold.grid_graph(side, side)
    raise ValueError(name)


# added: device, delta, block_size
def construction(graph, raw, method, workers, device, delta, block_size=128):
    q, _, _ = budget(graph, delta)
    kwargs = options(method, workers)
    # added: block size only matters on the GPU
    if device == "cuda":
        kwargs["block_size"] = block_size
    gc.collect()
    start = time.perf_counter()
    # added: device
    result = scaffold.sparsify(raw, method=method, num_edges=q,
                               device=device, **kwargs)
    output = result.edge_index
    stop = time.perf_counter()
    assert output.shape == (2, 2 * q)
    # added: per-kernel ms from CUDA events (empty on CPU)
    return stop - start, result.metadata.get("kernel_ms", {})


def warm_up(device):
    warm = original_graph(300, 8)
    kwargs = options("batch", WORKERS)
    kwargs["clusters"] = 1
    # added: device
    scaffold.sparsify(warm, method="batch", keep_ratio=0.3,
                      device=device, **kwargs)


# added
def gpu_name():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  text=True)
    return out.splitlines()[0].replace(" ", "_")


# added
def main():
    for device in ("cpu", "cuda"):
        warm_up(device)

    # one CSV per GPU so A6000 / A100 runs don't overwrite each other
    with open(f"results_{gpu_name()}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "nodes", "edges", "delta", "device", "workers", "block_size",
                    "median_s", "runs",
                    "bfs_ms", "path_fill_ms", "count_load_ms", "path_norms_ms"])
        for name in DATASETS:
            graph, _, _ = _prepare(load_graph(name), {})
            raw = np.concatenate((graph.edge_index, graph.edge_index[::-1]), axis=1)
            for delta in DELTAS:
                # CPU once, GPU once per block size
                runs = [("cpu", "")] + [("cuda", bs) for bs in BLOCK_SIZES]
                for device, bs in runs:
                    out = [construction(graph, raw, "batch", WORKERS, device, delta, bs or 128)
                           for _ in range(3)]
                    times = [t for t, _ in out]
                    # kernel times from the last run
                    k = out[-1][1]
                    w.writerow([name, graph.num_nodes, graph.num_edges, delta, device, WORKERS, bs,
                                np.median(times), [round(float(t), 4) for t in times],
                                k.get("bfs", 0), k.get("path_fill", 0),
                                k.get("count_load", 0), k.get("path_norms", 0)])
                    # write each row right away
                    f.flush()
                    print(name, delta, device, bs, np.median(times), flush=True)


# added: one GPU run only, for nsys / ncu
# added: block_size (default 128, the scorer default)
def one(name, delta, block_size=128):
    graph, _, _ = _prepare(load_graph(name), {})
    raw = np.concatenate((graph.edge_index, graph.edge_index[::-1]), axis=1)
    warm_up("cuda")
    t, k = construction(graph, raw, "batch", WORKERS, "cuda", delta, block_size)
    print(name, delta, block_size, f"{t:.3f}s", k)


# added
# python bench.py              -> full CPU vs GPU sweep, writes results_<GPU>.csv
# python bench.py paper 0.2    -> one GPU run (used by profile.sh)
# python bench.py paper 0.5 1024 -> one GPU run at block size 1024
if __name__ == "__main__":
    # added: optional 3rd argument = block size
    if len(sys.argv) in (3, 4):
        one(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) == 4 else 128)
    else:
        main()