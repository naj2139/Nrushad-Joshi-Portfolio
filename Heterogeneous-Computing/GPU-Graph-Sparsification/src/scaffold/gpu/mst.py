from typing import Optional

import cudf
import cugraph
import numpy as np

from ..backbone import _limit
from ..graph import Graph


def boruvka_forest_gpu(graph: Graph, max_edges: Optional[int] = None, seed=None, **options) -> np.ndarray:

    # CPU #
    limit = _limit(graph, max_edges)
    mask = np.zeros(graph.num_edges, dtype=bool)
    if graph.num_edges == 0 or limit == 0:
        return mask
    # CPU #

    # cuGraph MST only accepts int32 vertex ids.
    # Weight = edge id, (same as CPU).
    df = cudf.DataFrame({
        "src": graph.src.astype(np.int32),
        "dst": graph.dst.astype(np.int32),
        "weight": np.arange(graph.num_edges, dtype=np.float64),
    })

    # GPU #
    G = cugraph.Graph()
    G.from_cudf_edgelist(df, source="src", destination="dst", edge_attr="weight")
    tree = cugraph.minimum_spanning_tree(G).view_edge_list()
    # GPU #

    # _forest_mask_kernel builds mask = np.zeros(m, bool) and sets mask[i] = True
    # for each kept edge. Here mask[ids] = True

    # GPU column:  [3.0, 0.0, 5.0]
    # copy to CPU: [3.0, 0.0, 5.0]
    # to ints:     [3, 0, 5]   → ids
    ids = tree["weight"].to_numpy().astype(np.int64)

    # mask was [F, F, F, F, F, F]
    # now      [T, F, F, T, F, T]
    mask[ids] = True

    return mask
