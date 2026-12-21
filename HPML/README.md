# High Performance Machine Learning (COMS 6998)

Four projects from COMS 6998: High Performance Machine Learning at Columbia University (Fall 2026), taught by Dr. Kaoutar El Maghraoui. They move from CPU microbenchmarks, to profiling a training loop, to writing CUDA kernels, to building LLM inference optimizations. Each asks the same question: what limits performance here, and what fixes it?

| # | Project | Topics | Hardware | Key result |
|---|---|---|---|---|
| HW1 | [Dot Product Microbenchmarks](Dot-Product-Roofline-Benchmarks) | C, Intel MKL, NumPy, roofline model, float32 accuracy | GCP e2-standard-8 (CPU) | MKL is 5.1× faster than a simple C loop at N = 3×10⁸ |
| HW2 | [DistilBERT Training Profiling](DistilBERT-Training-Profiling) | PyTorch Profiler, data loading, `torch.compile`, mixed precision | NVIDIA T4 | Small-model step is launch-bound (about 9% GPU occupancy); `torch.compile` gives 1.29× |
| HW3 | [CUDA Kernels, Tiling, and Attention](CUDA-Kernels-Tiling-Attention) | Memory coalescing, shared-memory tiling, unified memory, attention, cuBLAS | NVIDIA L4 | Coalescing gives 3.05×; tiled matmul gives 1.85× |
| HW4 | [Efficient LLM Inference](Efficient-LLM-Inference) | Quantization, pruning, KV cache, paged attention, batching | CPU | int4 is 2.6× smaller than fp16 for +0.007 eval loss; prefix sharing saves 52% of KV memory |

## Structure

Every project folder has its code, its results, and a README with the same sections: Abstract, Experimental setup, Results, and Attribution.

## AI use

AI assistants were used across these projects. All results are from the author's own runs.

- **HW1:** ChatGPT and Claude helped develop and review the benchmark, build, and plotting code, explain concepts, generate the report, and edit the writing.
- **HW2:** Claude helped debug code, explain concepts, and draft and edit the written analysis.
- **HW3:** Claude helped explain concepts, debug code, and edit the writing.
- **HW4:** Claude guided the quantization functions, co-wrote the roofline, pruning, KV cache, paging, and scheduling functions, and helped draft the written analysis.

---

*Nrushad Joshi, Columbia University*
