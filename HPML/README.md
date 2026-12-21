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

AI tools were used extensively for drafting the written analysis, understanding concepts, solving code errors, and generating code. All results are from the author's own runs.

---

*Nrushad Joshi, Columbia University*
