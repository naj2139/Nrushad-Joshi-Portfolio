# Why Is Fused RMSNorm + INT8 Quantization Slow in vLLM?

*Final team project of [High Performance Machine Learning (COMS 6998)](../README.md)*

**Full code and data:** [HPML-PROJECT/HPML-INT8-PROJECT](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT) (MIT License)

## Abstract

When vLLM runs INT8 models, every layer normalizes its input (RMSNorm) and then quantizes it to INT8. Merging both steps into one GPU kernel should be faster, because less data moves through memory. Yet vLLM's own fused kernel was reported to be up to 2× slower ([vLLM issue #60499](https://github.com/vllm-project/vllm/issues/60499)), with no explanation.

This project finds the cause, tests a fix, and measures what a better kernel gains inside vLLM:

- **When it is slow:** only while the data fits in the GPU's L2 cache. Once the data comes from main GPU memory, the fused kernel is faster.
- **Why it is slow:** extra instructions and large 1,024-thread blocks that wait on each other, not memory traffic.
- **The fix:** 256-thread blocks and wider loads remove the slowdown on all four GPUs tested.
- **A new kernel:** the team's fused Triton kernel is 1.3–2.0× faster than the unfused pair on the L4. Inside vLLM, it improves prefill throughput by 1.7% and decode latency by up to 1.5%, with accuracy unchanged.

The full analysis is in the [report](report.pdf).

### My contribution

This was a four-person project. My part was performance measurement across GPUs:

- Ran all the cross-GPU experiments on the L4, L40S, RTX A6000, and A100, on Google Cloud, Columbia's Insomnia cluster, and Lambda Cloud
- Ran the kernel benchmarks on a CUDA 12.9 software stack, which made a comparison across those GPUs possible
- Profiled the kernels with Nsight Compute on the L4 and A100
- Produced the end-to-end vLLM results on the L4: INT8 vs. BF16 throughput, perplexity, and time breakdown

## Experimental setup

| GPU | L2 cache | Platform |
|---|---|---|
| NVIDIA L4 | 48 MiB | Google Cloud |
| NVIDIA L40S | 96 MiB | Insomnia (Columbia) |
| NVIDIA RTX A6000 | 6 MiB | Insomnia (Columbia) |
| NVIDIA A100 40 GB | 40 MiB | Lambda Cloud |

### Software stack

| Component | L4 (main results) | Cross-GPU runs |
|---|---|---|
| vLLM | 0.34.0 | 0.23.0 |
| PyTorch | 2.14.0 (CUDA 13.0) | 2.11.0 (CUDA 12.9) |
| Triton | 3.8.0 | 3.6.0 |

### Environment setup

The code, configs, and run scripts are in the [team repository](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT). To rebuild the main result table from the saved data, with no GPU needed:

```bash
git clone https://github.com/HPML-PROJECT/HPML-INT8-PROJECT.git
cd HPML-INT8-PROJECT
bash scripts/quickstart.sh
```

### Methodology

- **Model:** Qwen3-1.7B with INT8 weights and activations.
- **Kernels compared:** the unfused pair, vLLM's fused kernel, a fixed copy of vLLM's fused kernel, and the team's Triton kernel.
- **Cache state:** each kernel is timed with its data already in L2 (warm) and after clearing L2 (cold).
- **Across GPUs:** only ratios are compared, never absolute times.
- **Accuracy:** WikiText-2 perplexity for the model, and comparison with an FP32 reference for each kernel.

## Results

### 1. The slowdown is a cache effect

![Fused vs. unfused time against data size on the L4](results/l2_crossover.png)

Above 1, the fused kernel is slower. On the L4, the slowdown ends close to the 48 MiB L2 size.

### 2. It ends at a different point on each GPU (hidden size 2048, warm cache)

| GPU | L2 cache | Worst slowdown | Slowdown ends at | Predicted |
|---|---|---|---|---|
| RTX A6000 | 6 MiB | 1.75× | 1,208 tokens | 614 tokens |
| L4 | 48 MiB | 2.15× | 5,971 tokens | 4,915 tokens |
| L40S | 96 MiB | 2.15× | 10,622 tokens | 9,830 tokens |

![Slow zone across GPUs](results/slow_zone_vs_working_set.png)

The prediction is the number of tokens whose data fills the L2 cache. It is right to within about 2×.

### 3. Fixing vLLM's kernel (hidden size 2048, 2,048 tokens, warm cache)

Time relative to the unfused pair; lower is better.

| GPU | vLLM's fused kernel | Fixed copy | Triton kernel |
|---|---|---|---|
| L4 | 3.00× | 0.86× | 0.60× |
| L40S | 2.01× | 0.76× | 0.63× |
| RTX A6000 | 0.89× | 0.73× | 0.65× |
| A100 | 2.06× | 0.91× | 0.69× |

Smaller blocks do most of the work; wider loads alone do not help. The A6000 is not slow at this size because its L2 cache is too small to hold the data. On the A6000 at hidden size 4096, the fixed copy is up to 1.2× slower than the unfused pair for large inputs, where the original is already fast. The L4 clock was locked at 1200 MHz in these runs, so its slowdown is larger than in the table above.

Results for every size: [L4](results/v1_fix_l4.md), [L40S](results/v1_fix_l40s.md), [RTX A6000](results/v1_fix_a6000.md), [A100](results/v1_fix_a100.md).

### 4. Inside vLLM (L4)

| Metric | vLLM | With the Triton kernel | Change |
|---|---|---|---|
| Prefill, 8 × 512 tokens (tokens/s) | 20,570 | 20,919 | +1.7% |
| Prefill, 1 × 2,048 tokens (tokens/s) | 18,906 | 19,292 | +2.0% |
| Decode, batch 1 (ms per token) | 10.72 | 10.59 | 1.2% faster |
| Decode, batch 8 (ms per token) | 11.66 | 11.49 | 1.5% faster |
| Decode, batch 64 (ms per token) | 19.31 | 19.28 | 0.2% faster |
| Perplexity | 16.40 | 16.41 | Unchanged |

![Measured gain next to the estimate](results/measured_vs_estimate.png)

The gain is small because these steps take only 7.6% of prefill time on the GPU. Most of the rest is INT8 matrix multiplication.

## Attribution

This was the final project for COMS 6998: High Performance Machine Learning at Columbia University, taught by Dr. Kaoutar El Maghraoui, by Toshini Agrawal, Anisha Gupta, Akriti Agarwal, and Nrushad Joshi.

- **Toshini Agrawal:** the Triton kernel, the vLLM plugin, and its end-to-end evaluation
- **Anisha Gupta:** the baseline benchmark, the bottleneck and roofline analysis, and the cross-GPU analysis and charts
- **Akriti Agarwal:** the profiling and vLLM evaluation toolkits, and the fixed version of vLLM's kernel
- **Nrushad Joshi:** the cross-GPU runs, Nsight Compute profiling runs, and L4 end-to-end results listed above

---

*Nrushad Joshi, Columbia University*
