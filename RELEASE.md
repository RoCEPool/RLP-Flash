# RLP-Flash 0.6.0

This stable release adds an INT4 expert cache for Qwen3-Next-80B-A3B-Instruct on a 4 GiB laptop GPU.

- The default GPU pool grew from 480 BF16 slots to 1,920 INT4 slots.
- **73.37% GPU-only decode hit rate** on one fixed prompt, exceeding the 70% target. Including prefill gives 59.79%.
- Offline expert uploads fell from 1,845.11 to 213.61 MB per decode step against the 0.5 local baseline. Timings varied between runs.
- All 12 generated token IDs matched the BF16 baseline. INT4 is lossy and quality on other prompts remains unverified.

Run `python verify.py` to audit the bundled traces without downloading model weights. The source archive includes English and Japanese reports and a separate offline replay of the release code.

[English report](https://github.com/RoCEPool/RLP-Flash/blob/v0.6.0/reports/benchmark-en.md) · [Japanese report](https://github.com/RoCEPool/RLP-Flash/blob/v0.6.0/reports/benchmark-ja.md)
