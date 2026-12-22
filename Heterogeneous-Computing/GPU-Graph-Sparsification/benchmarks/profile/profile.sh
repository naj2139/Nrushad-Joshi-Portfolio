#!/bin/bash
# added: nsys + ncu reports. Run from benchmarks/profile on a GPU node.
mkdir -p reports
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')

# nsys: whole-run timeline (launches, memcpys, kernel times) on the dataset
nsys profile -o reports/nsys_${GPU}_paper --force-overwrite true --stats=true \
    python bench.py paper 0.2

# ncu: bfs_multi_kernel on the paper graph at block 128 and 1024.
# added: --launch-skip 20 skips the warm-up launches (bench.py runs a tiny warm-up graph first)
for B in 128 1024; do
    sudo -E env "PATH=$PATH" ncu --set full -k regex:bfs_multi_kernel \
        --launch-skip 20 -c 3 -f -o reports/ncu_${GPU}_paper_b${B} \
        python bench.py paper 0.5 ${B}
done
