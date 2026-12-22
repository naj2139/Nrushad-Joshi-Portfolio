r"""SCAFFOLD-Batch: sample candidates, score the batch, keep its top edges.

This is the original sampled-growth variant that preceded
:mod:`scaffold.algorithms.fast`.  Unlike Fast, it does not score the complete
candidate set once.  Each round it:

1. draws a degree-weighted candidate batch in every cluster;
2. evaluates dilation, edge congestion, and node congestion against the
   current support graph, using only that batch as the congestion population;
3. commits the best ``add_per_round`` candidates per cluster; and
4. updates the support graph before drawing the next batch.

The repeated shortest-path evaluations make Batch slower than Fast, but its
sampling spreads additions through the graph and its scores can react to edges
added in earlier rounds.

GPU: same as ``batch.py``, except the default backbone runs on the GPU
(cuGraph Borůvka) and scoring uses ``PathScorerGPU``. Unweighted graphs only;
weighted graphs run the CPU Batch unchanged.
"""

from __future__ import annotations

# added
import time
from typing import Optional

import numpy as np

from ..backbone import DEFAULT_BACKBONE, canonical_backbone_name
from ..clustering import assign_clusters, cluster_edges
from ..gpu.mst import boruvka_forest_gpu  # GPU
from ..gpu.scoring import PathScorerGPU  # GPU
from ..graph import Graph
from ..scoring import ScoreParams
from ..utils.workers import resolve_workers
from .base import GrowthContext, degree_weighted_sample, selected_degrees


def run(
    graph: Graph,
    keep_ratio: Optional[float] = None,
    num_edges: Optional[int] = None,
    backbone=DEFAULT_BACKBONE,
    params: Optional[ScoreParams] = None,
    seed=None,
    clusters=None,
    cluster_method: str = "bfs",
    sample_size: Optional[int] = None,
    add_per_round: Optional[int] = None,
    backbone_options=None,
    workers=None,
    verbose: bool = False,
    return_trace: bool = False,
    weighted_paths: Optional[bool] = None,
    block_size: int = 128,  # GPU: threads per block for the scoring kernels
):
    """Grow a support graph with sampled-batch dilation/congestion scoring.

    ``sample_size`` candidates are drawn per cluster and scored together;
    only the best ``add_per_round`` are added.  Keep
    ``add_per_round < sample_size`` so the score actually affects selection.

    With neither size specified, use 64/8 on inputs below 1,024 edges and
    256/64 on larger inputs. Larger batches amortize searches and enable the
    parallel path kernel, at the cost of less frequent support updates.
    If either option is explicit, the omitted option keeps its legacy default
    (64 sampled candidates or 8 insertions).

    ``return_trace=True`` records ``added_edge_ids`` and
    ``addition_round_sizes`` in metadata, grouping all clusters per round.
    """
    # GPU: unweighted only. Weighted graphs run the CPU Batch unchanged.
    if graph.is_weighted or weighted_paths:
        from . import batch as _cpu_batch

        return _cpu_batch.run(
            graph, keep_ratio=keep_ratio, num_edges=num_edges, backbone=backbone,
            params=params, seed=seed, clusters=clusters, cluster_method=cluster_method,
            sample_size=sample_size, add_per_round=add_per_round,
            backbone_options=backbone_options, workers=workers, verbose=verbose,
            return_trace=return_trace, weighted_paths=weighted_paths,
        )

    automatic = sample_size is None and add_per_round is None
    large_batch = automatic and graph.num_edges >= 1024
    if sample_size is None:
        sample_size = 256 if large_batch else 64
    if add_per_round is None:
        add_per_round = 64 if large_batch else 8
    sample_size = int(sample_size)
    add_per_round = int(add_per_round)
    if sample_size < 2:
        raise ValueError("sample_size must be at least 2")
    if add_per_round < 1:
        raise ValueError("add_per_round must be at least 1")
    if add_per_round >= sample_size:
        raise ValueError(
            "add_per_round must be smaller than sample_size; otherwise the "
            "whole sampled batch is committed and scoring has no effect"
        )

    workers = resolve_workers(workers)
    # added: per-stage wall time in seconds
    stage_s = {"backbone": 0.0, "setup": 0.0, "scoring": 0.0, "update": 0.0}
    # GPU: Borůvka builds the same forest as fast-maxst (the default), so use it
    # for that backbone; any other backbone goes to the usual CPU builders.
    use_gpu_backbone = (
        isinstance(backbone, str)
        and canonical_backbone_name(backbone) == DEFAULT_BACKBONE
    )
    # added
    t0 = time.perf_counter()
    ctx = GrowthContext(
        graph,
        keep_ratio=keep_ratio,
        num_edges=num_edges,
        backbone=boruvka_forest_gpu if use_gpu_backbone else backbone,
        params=params,
        seed=seed,
        backbone_options=backbone_options,
    )
    # added
    stage_s["backbone"] = time.perf_counter() - t0
    if use_gpu_backbone:
        ctx.backbone_name = DEFAULT_BACKBONE  # same forest, so report the same name
    trace = {"added_edge_ids": [], "addition_round_sizes": []} if return_trace else {}
    if graph.num_edges == 0 or ctx.remaining_budget <= 0:
        return ctx.finish(
            "batch",
            rounds=0,
            sampled_candidates=0,
            scored_candidates=0,
            sample_size=sample_size,
            add_per_round=add_per_round,
            score_scope="sampled_batch",
            weighted_paths=False,
            workers=workers,
            **trace,
        )

    # added
    t0 = time.perf_counter()
    node_labels = assign_clusters(graph, clusters, method=cluster_method, seed=seed)
    edge_cluster = cluster_edges(graph, node_labels)
    cluster_ids = np.unique(edge_cluster)
    # Partition once instead of scanning all m edges for each cluster in
    # every round. Stable ordering preserves seeded sampling and tie breaks.
    edge_order = np.argsort(edge_cluster, kind="stable")
    boundaries = np.flatnonzero(np.diff(edge_cluster[edge_order])) + 1
    cluster_pools = np.split(edge_order, boundaries)
    cluster_pools = [pool[~ctx.mask[pool]] for pool in cluster_pools]
    degree = selected_degrees(graph.num_nodes, graph.src, graph.dst, ctx.mask)
    # GPU: PathScorerGPU replaces PathScorer (same evaluate / add_edges).
    scorer = PathScorerGPU(
        graph.num_nodes,
        graph.src,
        graph.dst,
        support_mask=ctx.mask.copy(),
        block_size=block_size,  # GPU
    )
    # added
    stage_s["setup"] = time.perf_counter() - t0

    rounds = 0
    sampled_total = 0
    scored_total = 0
    mandatory_total = 0
    while True:
        remaining = ctx.remaining_budget
        if remaining <= 0:
            break
        rounds += 1
        rng = np.random.default_rng(
            None if seed is None else np.random.SeedSequence([int(seed), rounds])
        )
        selected = []
        for index, pool in enumerate(cluster_pools):
            if len(selected) >= remaining:
                break
            pool = pool[~ctx.mask[pool]]
            cluster_pools[index] = pool
            if pool.size == 0:
                continue
            batch = degree_weighted_sample(
                pool, graph.src, graph.dst, degree, sample_size, rng
            )
            # Only the scores are read here; skip building the path lists.
            # added
            t0 = time.perf_counter()
            metrics = scorer.evaluate(batch, ctx.params, need_paths=False)
            # added
            stage_s["scoring"] += time.perf_counter() - t0
            sampled_total += int(batch.size)
            scored_total += int(batch.size)
            mandatory_total += int(metrics["mandatory"].sum())

            # Scores are local to this batch.  Sort by descending score with a
            # stable global-edge-id tie break, matching the other variants.
            order = np.lexsort((batch, -metrics["score"]))
            limit = min(
                add_per_round,
                int(batch.size),
                remaining - len(selected),
            )
            selected.extend(batch[order[:limit]].tolist())

        if not selected:
            break
        chosen = np.asarray(selected, dtype=np.int64)
        added = ctx.add(chosen)
        if added == 0:
            break
        # added
        t0 = time.perf_counter()
        scorer.add_edges(chosen)
        # added
        stage_s["update"] += time.perf_counter() - t0
        if return_trace:
            trace["added_edge_ids"].extend(chosen.tolist())
            trace["addition_round_sizes"].append(int(chosen.size))
        np.add.at(degree, graph.src[chosen], 1)
        np.add.at(degree, graph.dst[chosen], 1)
        if verbose:
            print(
                f"[scaffold.batch] round={rounds} sampled={sampled_total} "
                f"added={added} edges={ctx.selected}/{ctx.target_edges}"
            )

    return ctx.finish(
        "batch",
        rounds=rounds,
        clusters=int(cluster_ids.size),
        cluster_method=cluster_method,
        sample_size=sample_size,
        add_per_round=add_per_round,
        sampled_candidates=sampled_total,
        scored_candidates=scored_total,
        mandatory_candidates=mandatory_total,
        score_scope="sampled_batch",
        selection="sampled_topk",
        # added: per-stage times
        stage_s=stage_s,
        weighted_paths=False,
        workers=workers,
        kernel_ms=dict(scorer.kernel_ms),  # GPU: time per kernel (CUDA events)
        block_size=block_size,  # GPU
        **trace,
    )


__all__ = ["run"]