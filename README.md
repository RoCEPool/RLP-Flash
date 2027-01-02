# RLP-Flash 0.6.0

Run Qwen3-Next-80B-A3B-Instruct on a Windows laptop with a 4 GiB NVIDIA GPU. RLP-Flash fetches routed experts on demand, packs them into INT4 and keeps frequently reused experts in GPU memory. The CPU handles attention, routing and shared experts. CUDA evaluates the routed experts with FP32 accumulation.

[English benchmark](reports/benchmark-en.md) · [Japanese benchmark](reports/benchmark-ja.md) · [Raw records](results/v0.6/) · [Release notes](RELEASE.md) · [Apache-2.0](LICENSE)

## GPU cache milestone

**73.37% of decode requests hit GPU memory** on the tested ThinkPad. The GPU served 3,874 of 5,280 requests before any transfer for the current request. Host RAM, file reads, downloads and newly packed experts all count as misses. Including prefill gives 59.79%. The result covers one short prompt.

| Configuration | GPU slots | Decode GPU hits | Expert uploads per step | Decode tokens/s |
|---|---:|---:|---:|---:|
| 0.5 BF16 local | 480 | 38.90% | 1,845.11 MB | 0.418 |
| 0.6 INT4 capacity control | 480 | 35.27% | 519.28 MB | 0.834 |
| 0.6 INT4 group LRU | 1,920 | 72.88% | 217.56 MB | 0.937 |
| 0.6 INT4 frequency bonus, offline | 1,920 | 73.37% | 213.61 MB | 1.031, 0.969 |
| 0.6 release replay, offline | 1,920 | 73.37% | 213.61 MB | 0.850 |

## Verify the records

Run `python verify.py` from the project root with Python 3.12. The standard-library verifier reconstructs GPU residency from the traces, checks the published summary and compares token IDs against the BF16 baseline. This step needs no weights, GPU or network.

## Run on Windows

The tested setup used 64-bit Python 3.12.13, 64 GiB RAM and a GTX 1650 Ti Max-Q. Use an NVIDIA driver compatible with CUDA 12.6. The kernel targets compute capability 7.5. Close GPU-heavy applications if the reported slot count falls below 1,920.

**Plan disk space and network usage.** The loader uses the [pinned official checkpoint](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/tree/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7). An empty cache needs about 4.73 GB of shared weights plus 6 MiB per selected expert and a separate packed copy. Allow at least 40 GB free for this example, including the loader's 9 GB reserve. The persistent cache grows with new prompts. Use a trusted local cache.

Run from the repository root in PowerShell. Change the cache drive as needed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:RLP_CACHE = 'D:\RLP05-9c7f2fbe'
Set-Location src
$py = '..\.venv\Scripts\python.exe'
& $py source.py
& $py run.py --online --tag first
```

Preparation downloads the tokenizer, index, headers and shared tensors. Online inference downloads missing experts and caches packed copies. The original online benchmark started with a populated 0.5 cache, so a fresh run can take longer. To convert previously cached BF16 experts in bulk, run `& $py packing.py` after preparation if the experts directory exists.

Run these commands from the same directory after the default prompt has completed. Each command launches a fresh GPU pool. Missing experts stop offline inference.

```powershell
.\replay.ps1
.\replay.ps1 -Bonus 0
.\replay.ps1 -Slots 480
```

Use a unique tag for each custom run, for example `& $py run.py --online --tag custom1 --prompt "Explain gravity" --tokens 32`. Reports and traces are written under `src`. The default cache is `~/.cache/rlp/9c7f2fbe`. The host pool holds up to 4,096 packed experts.

## 0.7 work in progress

Measured on the tested ThinkPad with the default prompt, offline. Output token IDs match 0.6 in every row.

**Time to first token.** Shared weights load in parallel before the prompt runs (about 5.5 s), and prefill handles every prompt token of a layer together. Load plus first token fell from 15.0 to 16.7 s to 9.6 to 9.9 s. `--prefill seq` keeps the 0.6 token-by-token path.

**Decode speed against GPU hit rate.** `--dense linear` moves the linear-attention projection matrices from NumPy to the GPU, packed to INT4 or INT8 (`--dense-bits`). Those matrices take GPU memory from the expert cache. Medians of three runs each:

| Configuration | Expert slots | Decode tokens/s | First token (s) | Load (s) | Decode GPU hits | Expert MB/token |
|---|---:|---:|---:|---:|---:|---:|
| `--cap 0` | 1,945 | 1.10 | 4.03 | 5.29 | 73.62% | 211.6 |
| `--cap 0 --dense linear` | 1,490 | 1.49 | 2.85 | 3.45 | 61.59% | 308.1 |
| `--cap 0 --dense linear --dense-bits 8` | 1,128 | 1.48 | 2.83 | 3.53 | 53.43% | 373.6 |

Packed shared matrices differ from BF16 by about 4% of the output norm at INT4 and 0.2% at INT8. They changed a few routes on this prompt, so a prompt cached by an earlier run may fetch some experts again. Moving the attention projections as well (`--dense all`) was slower than `linear`. The default stays `--dense none` with 1,920 slots.

**Recurrence on the GPU.** `--dense fused` also runs the linear-attention recurrence on the GPU, between its two projections, with the convolution history and recurrent state kept in GPU memory. With `--cap 0 --warm`, four runs each in alternating order:

| Recurrence | Expert slots | Decode tokens/s | Median | First token (s) | Decode GPU hits | Expert MB/token |
|---|---:|---|---:|---:|---:|---:|
| CPU (`--dense linear`) | 1,490 | 1.53, 1.56, 1.77, 1.79 | 1.66 | 2.26 | 61.59% | 308.1 |
| GPU (`--dense fused`) | 1,424 | 1.89, 2.04, 2.05, 2.15 | 2.04 | 1.90 | 59.92% | 321.5 |

The GPU recurrence matches NumPy on the same packed weights to about 1e-6, and `diag.py` checks that on the local GPU.

**Prefill while typing.** `python chat.py` is an interactive mode. Weights, the GPU pool and the expert pack load before the first prompt, and the part of the prompt that will not change runs while the rest is still being typed. A correction rolls the state back to a snapshot. With the default prompt replayed at five characters a second, three runs each:

| Mode | Prompt tokens run before Enter | First token after Enter (s) | Median |
|---|---:|---|---:|
| Whole prompt at Enter, experts read from disk | 0 of 5 | 2.76, 2.78, 2.95 | 2.78 |
| Whole prompt at Enter, expert pack in RAM | 0 of 5 | 2.33, 2.43, 2.55 | 2.43 |
| Prefill while typing, expert pack in RAM | 4 of 5 | 0.74, 0.84, 1.22 | 0.84 |

These rows use `--dense linear` and exclude startup (about 5 s). Keeping the pack in RAM also raised decode from 1.40 to 1.54 tokens/s. `chat.py` stays offline unless started with `--online`, and says so when a prompt needs experts that are not cached. `bench.py --typing` reproduces the table.

**Prefetch.** The router applied to a layer's input, before attention has run, names 87.7% of that layer's ten experts in its first ten guesses and 97.1% in sixteen. `--prefetch K` uploads the K best guesses that are in host memory while attention is computed. With `--dense linear --warm` and ten guesses, 93.79% of decode requests found their expert on the GPU, against 61.59% without. It did not raise decode speed on this laptop: the guessing and queueing cost about as much as the uploads they move off the critical path, and expert traffic rose from 308.1 to 348.5 MB per token. Prefetch is off by default. The auditor reports hits with and without guesses.

Every step records seconds for `read`, `pack`, `upload`, `gpu`, `dense`, `head` and `cpu`. Packed experts live in one append-only file, `experts.pack`; experts saved one file each by 0.6 are adopted on the first run.

`python tests/test_prefill.py` checks both prefill paths, eviction and the packed shared-matrix path on synthetic weights without a GPU. On the laptop, `& $py bench.py --base` compares the prefill paths, `& $py bench.py --sweep` compares GPU memory splits, and `& $py diag.py` checks the shared-matrix kernels against NumPy.

## Implementation

- [Loader](src/source.py) and [cache](src/cache.py) fetch selected byte ranges.
- [Runner](src/run.py) manages GPU slots and protects each active group of ten experts.
- [Packing](src/packing.py) and [CUDA kernels](src/q4.cu) use one FP16 scale per 64 weights.
- [Decoder](src/next.py) implements the 48-layer forward pass. [Transformers](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_next/modeling_qwen3_next.py) served as an architecture reference.
- [Auditor](src/audit.py) uses saved traces only after inference.

The [0.5 source and reports](https://github.com/RoCEPool/RLP-Flash/tree/046debec9d2032fc2677b231d7721e1c99806bb7) remain available. This package excludes model weights, tokenizer assets and third-party binaries. Their respective licenses apply.
