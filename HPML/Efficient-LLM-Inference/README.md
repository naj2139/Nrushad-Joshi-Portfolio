# Efficient LLM Inference: Quantization, Pruning, and Paged KV Caching

*HW4 of [High Performance Machine Learning (COMS 6998)](../README.md)*

## Abstract

This project builds the main techniques that make LLM inference cheaper from scratch in PyTorch, and measures what each one costs and saves. It covers:

- **Quantization:** group-wise int8 to int2 weights, int4 packing, and quantization-aware training (QAT)
- **Roofline model:** predicting when fewer bytes per weight make inference faster
- **Pruning:** magnitude, Wanda, and 2:4 sparsity, plus dense vs. CSR speed
- **KV cache:** cached generation, and profiling of prefill and decode
- **Paged attention:** a block allocator, a paged KV cache, and prefix sharing with copy-on-write
- **Serving simulation:** continuous batching under a fixed KV memory budget

int4 weights in groups of 16 are 2.6× smaller than fp16 and raise the eval loss only from 0.294 to 0.301. Sharing a common prompt between four sequences cuts KV cache memory by 52%.

All code, outputs, and the full analysis are in the [notebook](efficient_llm_inference.ipynb).

## Experimental setup

| Item | Value |
|---|---|
| Platform | Google Colab |
| Hardware | CPU only, one thread (no GPU needed) |

### Software stack

| Component | Version / details |
|---|---|
| Python | 3.11 or newer |
| PyTorch | 2.9.1 |
| NumPy | 2.x |

### Environment setup

1. Install the dependencies:
   ```bash
   pip install torch==2.9.1 numpy jupyterlab
   ```
2. Open `efficient_llm_inference.ipynb` and run all cells. There are no model or dataset downloads; the small model trains in a few seconds.

### Models and data

- **Tiny model:** a 2-layer decoder-only transformer with 102,144 parameters and grouped-query attention (4 query heads, 2 key/value heads), trained for 300 steps on short generated sentences. Used for all accuracy results.
- **Timing model:** an untrained version of the same architecture with about 100 million parameters (about 380 MiB). Used for the prefill and decode timings.

### Methodology

- **Accuracy:** eval loss on held-out text, and KL divergence from the original model's predictions (0 means identical).
- **Size:** estimated storage, counting packed codes, 16-bit scales, and fp16 for all other parameters.
- **Quantization:** weights are rounded and converted back to float32, so this measures the accuracy cost, not a speedup.
- **Timing:** median of repeated runs after a warm-up run.

## Results

### 1. Quantization

| Configuration | Eval loss | KL | Estimated bytes |
|---|---|---|---|
| fp16 (not quantized) | 0.294 | 0.0000 | 204,288 |
| int8, one scale per row | 0.294 | 0.0000 | 114,674 |
| int4, one scale per row | 0.313 | 0.0135 | 68,818 |
| int4, groups of 32 | 0.308 | 0.0098 | 72,452 |
| **int4, groups of 16** | **0.301** | **0.0088** | **78,184** |
| int3, groups of 16 | 0.399 | 0.0907 | 66,720 |
| int2, groups of 16 | 2.113 | 1.8173 | 55,256 |

Smaller groups help because each scale only has to cover a few weights, so one large weight does less damage.

### 2. Quantization-aware training (150 extra steps)

| Configuration | Eval loss before | Eval loss after QAT | KL before | KL after QAT |
|---|---|---|---|---|
| int3, groups of 16 | 0.399 | 0.287 | 0.0907 | 0.0558 |
| int2, groups of 16 | 2.113 | 0.391 | 1.8173 | 0.1469 |

QAT recovers most of the loss at 2 and 3 bits. There is no float32 model trained for the same extra steps, so part of the gain may come from the extra training itself.

### 3. Pruning

| Sparsity | Magnitude KL | Wanda KL |
|---|---|---|
| 30% | 0.0298 | **0.0266** |
| 50% | **0.2708** | 0.3202 |
| 70% | **1.4369** | 1.6020 |

| Zeros in the matrix | Dense (ms) | CSR (ms) |
|---|---|---|
| 50% | 1.80 | 4.51 |
| 90% | 1.88 | 1.02 |
| 99% | 1.70 | 0.14 |

Sparse storage only pays off when most weights are zero. CSR reads an index for every weight it keeps, so at 50% zeros it is 2.5× slower than dense.

### 4. Prefill vs. decode (timing model, batch 8, 128-token prompt)

| Phase | Throughput (tokens/s) | FLOP/byte | Limited by |
|---|---|---|---|
| Prefill | 549 | 512 | Compute |
| Decode | 70 | 4 | Memory |

The measured ridge point of this CPU is about 9 FLOP/byte. Prefill reuses each weight for 1,024 tokens, but decode reuses it for only 8, so decode is limited by memory traffic. One decode step takes 113.6 ms against a weights-only estimate of 35.0 ms, which leaves out KV cache handling and the lower efficiency of small matrix multiplies.

### 5. KV cache memory

| Three sequences of 37 tokens | Bytes |
|---|---|
| Data actually stored | 56,832 |
| Paged cache, blocks in use | 61,440 |
| Reserving the full 128 tokens per sequence | 196,608 |

| Four sequences sharing a 30-token prompt | Bytes in use |
|---|---|
| Separate copies | 81,920 |
| Prefix sharing with copy-on-write | 38,912 (−52%) |

### 6. Serving simulation (100 requests, 768 KV token slots, at most 8 at a time)

| Block size | Tokens per step | p99 latency (steps) | Wasted slots per request |
|---|---|---|---|
| **16** | **3.19** | **1,169.2** | **7.1** |
| 128 | 2.66 | 1,444.3 | 54.3 |

Smaller blocks waste less memory, so more requests fit at once: about 20% more throughput and 19% lower p99 latency.

## Attribution

This work was completed as a homework assignment for COMS 6998: High Performance Machine Learning at Columbia University, taught by Dr. Kaoutar El Maghraoui. The notebook template, the models, the training and evaluation code, and the experiment harness were provided by the course. All results are from the author's own runs.

---

*Nrushad Joshi, Columbia University*
