# RLP-Flash (RLP 0.5)

RLP runs the [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/tree/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7) forward pass on a Windows laptop with a 4 GiB NVIDIA GPU. It fetches selected BF16 experts from the official checkpoint, caches them on disk and in host memory, and evaluates them with CUDA. The CPU handles attention, routing and shared experts.

[English benchmark](reports/benchmark-en.md) · [Japanese benchmark](reports/benchmark-ja.md) · [Raw results](results/) · [Apache-2.0](LICENSE)

## What the experiment showed

The test system had 64 GiB of RAM and a 4 GiB GTX 1650 Ti Max-Q. The main model contains 148.41 GiB of weights. One short generation exercised 2,853 distinct experts and left about 22.69 GB of data on disk. Offline runs reproduced this cached path. Other prompts can require additional downloads.

| Configuration | GPU hits | GPU + RAM hits | Decode tokens/s |
|---|---:|---:|---:|
| Online, empty expert caches | 30.51% | 77.75% | 0.021 |
| Offline, 30 GiB host pool limit | 38.90% | 77.75% | 0.418 |
| Offline, repeated prompt with retained caches | 44.70% | 100% | 0.766 |
| Offline, 12 GiB host pool limit | 38.90% | 74.13% | 0.549 |

The 70% threshold was met across GPU and host memory combined. GPU-only hits remained below 70%. Each row measures 11 decode steps after the first generated token. The short, repetitive prompt limits comparisons with other models and workloads.

## Verify the published results

Run this from the repository root with Python 3.12. The verifier uses the standard library and makes no network requests.

```sh
python verify.py
```

It recomputes the metrics from the raw traces, checks token and routing agreement across five runs, and checks the offline cache bound. It reads the published numerical errors without rerunning CUDA.

## Run inference on Windows

Use 64-bit Python 3.12 and an NVIDIA driver compatible with CUDA 12.6. The CUDA kernel targets compute capability 7.5. This prototype is specific to the pinned Qwen checkpoint. Only run with trusted weights and cache files.

**Plan storage and bandwidth before running.** The initial download includes approximately 4.73 GB of shared weights. Selected experts are 6 MiB each. A new prompt can fetch many more experts. The disk cache persists and has no automatic size cap. The RAM budget applies only to the expert pool. Choose an absolute cache path on a drive with sufficient free space.

From the repository root in PowerShell, set up an isolated environment. The following example uses the D drive.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:RLP_CACHE = 'D:\RLP05-9c7f2fbe'
Set-Location src
$py = '..\.venv\Scripts\python.exe'
& $py source.py
& $py next.py --tokens 12 --ram 30 --tag cold
```

The first script fetches the tokenizer, index, shard headers and shared tensors. The second uses the default prompt and downloads missing experts as needed. The default cache directory is `~/.cache/rlp/9c7f2fbe` if `RLP_CACHE` is unset. For a cold comparison start with a new cache directory. Keep the same path across subsequent runs.

After completing the online run, run these commands from `src` to exercise the cached route without remote weight reads.

```powershell
& $py local.py
& $py limited.py
& $py metrics.py
& $py bound.py
.\replay.ps1
```

The scripts write local measurements to `src`, separate from the published files under `results`. Same-name runs replace local measurements. The replay script uses timestamped filenames. With `RLP_OFFLINE=1`, inference stops when a selected expert is missing. The preparation script still requires a network connection.

## Repository guide

- [Source and cache loader](src/source.py) reads byte ranges at a pinned revision and validates shard metadata.
- [Model](src/next.py) runs the 48-layer decoder. [CUDA kernels](src/bf.cu) evaluate the routed experts.
- [LRU cache](src/cache.py) and [frequency-aware cache](src/local.py) implement the two policies.
- [Metrics](src/metrics.py) classifies each request once. [Offline bound](src/bound.py) estimates an optimistic hit ceiling given the future trace.
- Each trace entry contains ten global expert IDs and their request sources. Prefill is ordered by layer then position. Decode is ordered by step then layer.

## Provenance and license

This release is based on the RLP 0.5 source archive. Packaging changes replace machine-specific paths, add environment setup and separate measurements from source. The original JSON and log files are preserved. The [Transformers Qwen3-Next implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_next/modeling_qwen3_next.py) served as an architecture reference.

RLP source and documentation are distributed under the [Apache License 2.0](LICENSE). Model weights, tokenizer files and third-party binaries are excluded. Their respective licenses apply.
