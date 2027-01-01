# RLP 0.5 benchmark on a 4 GiB laptop GPU

[Project](../README.md) · [Japanese edition](benchmark-ja.md) · [Run summary](../results/summary.json) · [Raw data](../results/)

## Findings

With a 12 GiB host expert pool, the GPU served **2,054 of 5,280 requests (38.90%)** during decoding. Host RAM served another 1,860 and local files supplied 1,366. The two memory tiers together served **74.13%**. The run passed a 70% two-tier target and fell short of 70% for GPU memory alone. The earlier RLP 0.4 metric counted only GPU hits.

The laptop generated 12 tokens by fetching selected weights from a remote checkpoint. Later runs reproduced the same tokens and expert choices with remote fetching disabled. Only the weights needed for this prompt were available locally.

## Workload and hardware

- ThinkPad, NVIDIA GeForce GTX 1650 Ti Max-Q with 4 GiB GDDR6, 64 GiB system RAM, Windows x64 and Python 3.12.13.
- [Qwen3-Next-80B-A3B-Instruct, pinned revision](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/tree/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7). The 41 shard headers matched the index. The checkpoint contains 162,649,725,440 bytes. Excluding the optional multi-token prediction module leaves 159,348,782,592 bytes (148.41 GiB), 2.18 times the combined 68 GiB.
- The CPU ran attention, routing and the shared experts. CUDA evaluated the selected experts using BF16 weights and FP32 arithmetic. Each of 48 layers selected 10 of 512 experts.
- The application used 480 GPU slots of 6 MiB each (2.81 GiB). The frequency-aware policy reserved ten temporary slots and retained up to 470 experts based on frequency and recency.

The five-token prompt was `The capital of France is`. Greedy decoding stopped at the 12-token limit. The leading space and unfinished clause are part of the output.

```text
 Paris. The capital of Germany is Berlin. The capital of
```

## Results

| Run | GPU hits | Additional RAM hits | External reads | Combined hit rate | First token (s) | Decode (tokens/s) |
|---|---:|---:|---:|---:|---:|---:|
| [Cold, online LRU](../results/cold.json) | 1,611 (30.51%) | 2,494 | 1,175 network | 77.75% | 607.95 | 0.021 |
| [Local, 30 GiB pool limit](../results/local.json) | 2,054 (38.90%) | 2,051 | 1,175 file | 77.75% | 25.95 | 0.418 |
| [Warm, repeated prompt](../results/warm.json) | 2,360 (44.70%) | 2,920 | 0 | 100% | 6.92 | 0.766 |
| [Local, 12 GiB pool limit](../results/ram12.json) | 2,054 (38.90%) | 1,860 | 1,366 file | 74.13% | 18.38 | 0.549 |
| [12 GiB replay](../results/replay-20270101-144007.json) | 2,054 (38.90%) | 1,860 | 1,366 file | 74.13% | 19.09 | 0.578 |

Each row represents one run. The denominator is 11 decode steps × 48 layers × 10 requests = 5,280. A GPU hit requires the entire expert to be resident when requested. Each request counts once. Host hits count only after a GPU miss. File and network reads count as misses in both metrics. Including the 2,400 prefill requests, the cold two-tier rate was 4,827 / 7,680 = 62.85%.

First-token time includes expert fetches inside the forward pass. It excludes initial downloads of shared weights, CUDA setup, and input embedding and output head loading. An application file read may hit the Windows page cache. These counts cannot establish physical SSD bandwidth. The different startup times do not establish an advantage for the smaller pool.

## Validation and limits

The cache occupied about 22.69 GB, including 4.73 GB of shared weights and 17.95 GB for 2,853 distinct experts. Only 2,048 experts fit the 12 GiB host pool, so eviction occurred. The limit applies to the expert pool alone. The experiment did not demonstrate an active working set above 68 GiB or unrestricted offline inference.

The [numerical checks](../results/ram12-checks.json) compared one routed expert per layer against NumPy. Maximum relative L2 error was 1.19 × 10⁻⁶. The full model was not independently cross-checked against another inference engine. Repetitive text limits generalization to other tasks and longer contexts.

On this trace the frequency-aware policy increased GPU hits by 8.39 percentage points over LRU. An [offline simulation](../results/bound.json) allowed knowledge of future requests and bypass on misses. Its optimistic GPU hit ceiling was 57.01% at 480 slots. At 960 slots the simulated ceiling was 71.91%, requiring 5.625 GiB for expert weights alone. These are demand-only bounds for this trace. Changing precision, routing or prefetching changes the assumptions.

See the [reproduction instructions](../README.md#verify-the-published-results) for the audit and execution commands.
