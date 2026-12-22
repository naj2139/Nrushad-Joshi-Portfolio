"""SCAFFOLD -- GPU scoring kernels (BFS paths + congestion) for SCAFFOLD-Batch."""

from __future__ import annotations

import numpy as np
import pycuda.autoprimaryctx  # noqa: F401
import pycuda.driver as cuda
import pycuda.gpuarray as gpuarray
from pycuda.compiler import SourceModule

from ..kernels import build_csr
from ..scoring import combine_terms

INF = 0x3f3f3f3f

CUDA_CODE = r"""
#define INF 0x3f3f3f3f

// Kernel 1: BFS (PMPP 15.3 push). One thread per vertex, one launch per level.
__global__ void bfs_kernel(
        const int numVertices,
        int *level,
        const int currLevel,
        const int *srcPtrs,
        const int *dst,
        int *newVertexVisited,
        int *parentSlot
    )
{
    int vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex < numVertices) {
        if (level[vertex] == currLevel - 1) {
            for (int edge = srcPtrs[vertex]; edge < srcPtrs[vertex + 1]; edge++) {
                int neighbor = dst[edge];
                if (level[neighbor] >= currLevel) {
                    level[neighbor] = currLevel;
                    atomicMin(&parentSlot[neighbor], edge);
                    *newVertexVisited = 1;
                }
            }
        }
    }
}

// Kernel 1b: multi-source version of bfs_kernel. Same variables and same body;
// differences: one block per source, the level loop runs inside the kernel
// (PMPP: multi-level single-block BFS to cut launch overhead), stride loop
// over vertices, and the flag lives in shared memory.
__global__ void bfs_multi_kernel(
        const int numVertices,
        int *level,
        const int *srcPtrs,
        const int *dst,
        int *parentSlot,
        const int *groupSource,
        const int *groupStart,
        const int *candDst,
        int *hops
    )
{
    int g = blockIdx.x;
    level += (size_t)g * numVertices;
    parentSlot += (size_t)g * numVertices;
    __shared__ int newVertexVisited;

    for (int vertex = threadIdx.x; vertex < numVertices; vertex += blockDim.x) {
        level[vertex] = INF;
        parentSlot[vertex] = INF;
    }
    __syncthreads();
    if (threadIdx.x == 0) level[groupSource[g]] = 0;

    for (int currLevel = 1; ; currLevel++) {
        if (threadIdx.x == 0) newVertexVisited = 0;
        __syncthreads();
        for (int vertex = threadIdx.x; vertex < numVertices; vertex += blockDim.x) {
            if (level[vertex] == currLevel - 1) {
                for (int edge = srcPtrs[vertex]; edge < srcPtrs[vertex + 1]; edge++) {
                    int neighbor = dst[edge];
                    if (level[neighbor] >= currLevel) {
                        level[neighbor] = currLevel;
                        atomicMin(&parentSlot[neighbor], edge);
                        newVertexVisited = 1;
                    }
                }
            }
        }
        __syncthreads();
        int done = !newVertexVisited;
        __syncthreads();
        if (done) break;
    }

    for (int i = groupStart[g] + threadIdx.x; i < groupStart[g + 1]; i += blockDim.x)
        hops[i] = level[candDst[i]];
}

// Kernel 2: same as CPU _path_fill_body (kernels.py). One thread per candidate.
__global__ void path_fill_kernel(
        const int n_cand,
        const int n,
        const int *cand_dst,
        const int *cand_group,
        const int *reached,
        const int *parent_slot,
        const int *row_of,
        const int *eid,
        const int *edge_offset,
        const int *node_offset,
        int *edge_flat,
        int *node_flat
    )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_cand) {
        if (!reached[i]) return;
        const int *parent = parent_slot + (size_t)cand_group[i] * n;
        int node = cand_dst[i];
        int e_at = edge_offset[i];
        int n_at = node_offset[i];
        while (parent[node] != INF) {
            edge_flat[e_at] = eid[parent[node]];
            e_at += 1;
            node = row_of[parent[node]];
            if (parent[node] != INF) {
                node_flat[n_at] = node;
                n_at += 1;
            }
        }
    }
}

// Kernel 3a: same as CPU np.bincount. One thread per entry (histogram).
__global__ void count_load_kernel(
        const int n_flat,
        const int *flat,
        int *load
    )
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_flat) {
        atomicAdd(&load[flat[j]], 1);
    }
}

// Kernel 3b: same as CPU _path_norms_body (kernels.py). For order 2 it uses
// x*x and sqrt (cheap even with weak FP64); other orders fall back to pow().
__global__ void path_norms_kernel(
        const int n,
        const int *flat,
        const int *offset,
        const int *count,
        const int *load,
        const double order,
        const double eps,
        double *out
    )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int k = count[i];
        if (k <= 0) {
            out[i] = 0.0;
            return;
        }
        double total = 0.0;
        int base = offset[i];
        for (int j = 0; j < k; j++) {
            double x = load[flat[base + j]] + eps;
            // __dadd_rn/__dmul_rn: round like the CPU (no fused multiply-add)
            total = __dadd_rn(total, (order == 2.0) ? __dmul_rn(x, x) : pow(x, order));
        }
        double mean = total / (k + eps);
        out[i] = (order == 2.0) ? sqrt(mean) : pow(mean, 1.0 / order);
    }
}
"""


def _gpu(a):
    """Copy a host array to the GPU as int32 (at least 1 element, never empty)."""
    a = np.asarray(a, dtype=np.int32)
    return gpuarray.to_gpu(a if a.size else np.zeros(1, dtype=np.int32))


class PathScorerGPU:
    """GPU version of ``PathScorer`` (scoring.py) for unweighted graphs."""

    def __init__(
        self, num_nodes, src, dst, support_mask, block_size=128, multi_source=True
    ):
        self.num_nodes = int(num_nodes)
        self.src = np.ascontiguousarray(src, dtype=np.int64)
        self.dst = np.ascontiguousarray(dst, dtype=np.int64)
        self.num_edges = int(self.src.shape[0])
        self.support_mask = np.ascontiguousarray(support_mask, dtype=bool)
        self._dirty = True
        self.block_size = int(block_size)
        self.multi_source = bool(multi_source)
        self.kernel_ms = {}   # GPU time per kernel (ms), measured with CUDA events
        mod = SourceModule(CUDA_CODE)
        self._bfs_kernel = mod.get_function("bfs_kernel")
        self._bfs_multi_kernel = mod.get_function("bfs_multi_kernel")
        self._path_fill_kernel = mod.get_function("path_fill_kernel")
        self._count_load_kernel = mod.get_function("count_load_kernel")
        self._path_norms_kernel = mod.get_function("path_norms_kernel")

    def add_edges(self, edge_ids):
        self.support_mask[np.asarray(edge_ids, dtype=np.int64)] = True
        self._dirty = True

    def _ensure_csr(self):
        if not self._dirty:
            return
        ids = np.flatnonzero(self.support_mask)
        rowptr, col, local = build_csr(self.num_nodes, self.src[ids], self.dst[ids])
        eid = ids[local]
        row_of = np.repeat(np.arange(self.num_nodes), np.diff(rowptr))
        self.d_rowptr = _gpu(rowptr)
        self.d_col = _gpu(col)
        self.d_eid = _gpu(eid)
        self.d_row_of = _gpu(row_of)
        self._dirty = False

    def _grid(self, count):
        return ((count + self.block_size - 1) // self.block_size, 1)

    def _timed(self, name, kernel, *args, **kwargs):
        """Launch ``kernel`` and add its GPU time (CUDA events) to kernel_ms[name]."""
        start, end = cuda.Event(), cuda.Event()
        start.record()
        kernel(*args, **kwargs)
        end.record()
        end.synchronize()
        self.kernel_ms[name] = self.kernel_ms.get(name, 0.0) + start.time_till(end)

    def _bfs(self, source, d_parent):
        """BFS from ``source``; parent slots go into ``d_parent`` (stays on GPU)."""
        n = self.num_nodes
        level = np.full(n, INF, dtype=np.int32)
        level[source] = 0
        d_level = gpuarray.to_gpu(level)
        d_flag = gpuarray.zeros(1, dtype=np.int32)
        d_parent.fill(INF)

        curr_level = 1
        while True:
            d_flag.fill(0)
            self._timed(
                "bfs", self._bfs_kernel,
                np.int32(n), d_level.gpudata, np.int32(curr_level),
                self.d_rowptr.gpudata, self.d_col.gpudata, d_flag.gpudata,
                d_parent,
                block=(self.block_size, 1, 1), grid=self._grid(n),
            )
            if d_flag.get()[0] == 0:
                break
            curr_level += 1
        return d_level.get()

    def _norms(self, d_flat, d_offset, d_count, n_cand, n_flat, n_bins, order, eps):
        """Kernel 3a (count loads) then kernel 3b (path norms)."""
        block = (self.block_size, 1, 1)
        d_load = gpuarray.zeros(n_bins, dtype=np.int32)
        if n_flat > 0:
            self._timed(
                "count_load", self._count_load_kernel,
                np.int32(n_flat), d_flat.gpudata, d_load.gpudata,
                block=block, grid=self._grid(n_flat),
            )
        d_out = gpuarray.empty(n_cand, dtype=np.float64)
        self._timed(
            "path_norms", self._path_norms_kernel,
            np.int32(n_cand), d_flat.gpudata, d_offset.gpudata, d_count.gpudata,
            d_load.gpudata, np.float64(order), np.float64(eps), d_out.gpudata,
            block=block, grid=self._grid(n_cand),
        )
        return d_out.get()

    def evaluate(self, candidate_ids, params, need_paths=False):
        candidate_ids = np.asarray(candidate_ids, dtype=np.int64).reshape(-1)
        n_cand = candidate_ids.size
        n = self.num_nodes
        dil = np.full(n_cand, np.inf, dtype=np.float64)
        econ_path = np.zeros(n_cand, dtype=np.float64)
        vcon_path = np.zeros(n_cand, dtype=np.float64)
        connected = np.zeros(n_cand, dtype=bool)
        if n_cand == 0:
            return {"dil": dil, "econ_path": econ_path, "vcon_path": vcon_path,
                    "score": np.zeros(0), "mandatory": connected}
        self._ensure_csr()

        # Same as CPU: group candidates by source; one BFS per distinct source.
        sources = self.src[candidate_ids]
        order = np.argsort(sources, kind="stable")
        ordered_src = sources[order]
        ordered_dst = self.dst[candidate_ids[order]]
        boundary = np.flatnonzero(np.diff(ordered_src)) + 1
        group_start = np.concatenate(([0], boundary, [n_cand]))
        group_source = ordered_src[group_start[:-1]]
        n_groups = group_source.size
        cand_group = np.repeat(np.arange(n_groups), np.diff(group_start))

        d_cand_dst = _gpu(ordered_dst)
        d_parent_all = gpuarray.empty(n_groups * n, dtype=np.int32)
        if self.multi_source:
            # Kernel 1b: every BFS in one launch, one block per source.
            d_group_source = _gpu(group_source)
            d_group_start = _gpu(group_start)
            d_level = gpuarray.empty(n_groups * n, dtype=np.int32)
            d_hops = gpuarray.empty(n_cand, dtype=np.int32)
            self._timed(
                "bfs", self._bfs_multi_kernel,
                np.int32(n), d_level, self.d_rowptr, self.d_col, d_parent_all,
                d_group_source, d_group_start, d_cand_dst, d_hops,
                block=(self.block_size, 1, 1), grid=(n_groups, 1),
            )
            hops = d_hops.get().astype(np.int64)
        else:
            # Kernel 1: one BFS per source, one launch per level.
            hops = np.empty(n_cand, dtype=np.int64)
            for g in range(n_groups):
                level = self._bfs(group_source[g], d_parent_all[g * n:(g + 1) * n])
                lo, hi = group_start[g], group_start[g + 1]
                hops[lo:hi] = level[ordered_dst[lo:hi]]

        reached = hops != INF
        connected[order] = reached
        dil[order[reached]] = hops[reached] / max(1.0, params.eps)

        if not params.congestion_free:
            # Same as CPU: path lengths -> offsets into one flat buffer.
            edge_count = np.where(reached, hops, 0)
            node_count = np.maximum(edge_count - 1, 0)
            edge_offset = np.concatenate(([0], np.cumsum(edge_count)[:-1]))
            node_offset = np.concatenate(([0], np.cumsum(node_count)[:-1]))
            n_edge_flat = int(edge_count.sum())
            n_node_flat = int(node_count.sum())

            # Kernel 2: fill every candidate's path (stays on GPU).
            d_edge_count = _gpu(edge_count)
            d_node_count = _gpu(node_count)
            d_edge_offset = _gpu(edge_offset)
            d_node_offset = _gpu(node_offset)
            d_edge_flat = gpuarray.empty(max(n_edge_flat, 1), dtype=np.int32)
            d_node_flat = gpuarray.empty(max(n_node_flat, 1), dtype=np.int32)
            d_cand_group = _gpu(cand_group)
            d_reached = _gpu(reached)
            self._timed(
                "path_fill", self._path_fill_kernel,
                np.int32(n_cand), np.int32(n),
                d_cand_dst.gpudata, d_cand_group.gpudata, d_reached.gpudata,
                d_parent_all.gpudata, self.d_row_of.gpudata, self.d_eid.gpudata,
                d_edge_offset.gpudata, d_node_offset.gpudata,
                d_edge_flat.gpudata, d_node_flat.gpudata,
                block=(self.block_size, 1, 1), grid=self._grid(n_cand),
            )

            # Kernel 3a + 3b: loads (histogram) then norms, for edges and nodes.
            econ_path[order] = self._norms(
                d_edge_flat, d_edge_offset, d_edge_count, n_cand, n_edge_flat,
                self.num_edges, params.edge_norm_p, params.eps,
            )
            vcon_path[order] = self._norms(
                d_node_flat, d_node_offset, d_node_count, n_cand, n_node_flat,
                n, params.node_norm_q, params.eps,
            )

        # Same as CPU.
        score, _ = combine_terms(dil, econ_path, vcon_path, params, finite_mask=connected)
        return {
            "dil": dil,
            "econ_path": econ_path,
            "vcon_path": vcon_path,
            "score": score,
            "mandatory": ~connected,
        }
