# RLP-Flash 0.6.0 | GPU expert cache benchmark

[Project](../README.md) · [Japanese edition](benchmark-ja.md) · [Original summary](../results/v0.6/summary.json) · [Raw traces](../results/v0.6/)

## What passed

The default configuration served **3,874 of 5,280 decode requests from GPU memory (73.37%)**, exceeding the 70% target by 3.37 percentage points. Six of eleven steps reached 70%. Prefill scored 718/2,400 (29.92%). Including prefill gives 4,592/7,680 (59.79%).

Each run started with an empty GPU pool. Only complete experts resident before the request count as hits. Host RAM, files, downloads and on-demand packing count as misses. Prefill populates the cache and produces the first token. This leaves 11 decode steps × 48 layers × 10 experts. The auditor reconstructs residency from the trace after inference.

## Workload

ThinkPad, Windows x64, 64 GiB RAM, GTX 1650 Ti Max-Q (4 GiB GDDR6), Python 3.12.13. Qwen3-Next-80B-A3B-Instruct has 159.35 GB of BF16 weights excluding the optional multi-token prediction module. Shared tensors retain their precision. The CPU handles routing, attention and shared experts. CUDA evaluates routed experts.

The five-token prompt was `The capital of France is`. Greedy generation stopped at 12 tokens. All five archived runs and the release replay matched the BF16 token IDs.

```text
 Paris. The capital of Germany is Berlin. The capital of
```

## Results

| Run | Slots | GPU hits | First token (s) | Decode (tokens/s) | Expert MB/step |
|---|---:|---:|---:|---:|---:|
| 0.5 [BF16](../results/v0.5/local.json) | 480 | 2,054 (38.90%) | 25.95 | 0.418 | 1,845.11 |
| [INT4 480](../results/v0.6/replay-20270101-153147.json) | 480 | 1,862 (35.27%) | 16.80 | 0.834 | 519.28 |
| [INT4 LRU](../results/v0.6/lru.json) | 1,920 | 3,848 (72.88%) | 16.54 | 0.937 | 217.56 |
| [q4](../results/v0.6/q4.json) | 1,920 | 3,874 (73.37%) | 53.98 | 0.141 | 213.61* |
| [offline1](../results/v0.6/offline1.json) | 1,920 | 3,874 (73.37%) | 18.82 | 1.031 | 213.61 |
| [offline2](../results/v0.6/offline2.json) | 1,920 | 3,874 (73.37%) | 16.48 | 0.969 | 213.61 |
| [release06check](../results/v0.6/release06check.json) | 1,920 | 3,874 (73.37%) | 14.73 | 0.850 | 213.61 |

*The upload column counts expert-pool copies only. The online q4 run started with a populated cache and fetched 102 extra BF16 experts, including 69 during decode. Packing those 69 also uploaded 6 MiB each. The default offline runs had 227 host hits and 1,179 file reads during decode. Windows can cache file reads. First-token timing excludes setup. The 0.5 and 0.6 timings were collected separately.*

## Interpretation

Each group of 64 weights uses signed 4-bit values and one FP16 scale. Each packed expert occupies 1,671,168 bytes. Explicit CUDA allocations totaled 3,242,217,512 bytes excluding driver overhead. The policy protects the current ten experts and adds 100 priority units per reuse, capped at 300. Increasing capacity at fixed INT4 precision gained 38.10 percentage points. The frequency bonus gained 0.49 points over group LRU. Offline expert uploads fell 88.42% relative to 0.5.

One expert per layer was checked against CPU computation on unpacked INT4 weights. Maximum relative error was about 1.10 × 10⁻⁶. Expert selection overlapped BF16 by 95.36% at matching positions. Parameters were explored on the earlier trace. One short prompt cannot establish general quality or sustained hit rates. The estimated full model with packed experts is about 45.80 GB. A working set above 68 GiB remains unverified.

Run `python verify.py` from the repository root to audit all six traces. See the [setup instructions](../README.md#run-on-windows) for hardware reproduction.
