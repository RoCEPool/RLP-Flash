"""Verify the published RLP 0.6 traces without a GPU or network access."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from audit import audit, load

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    os.chdir(ROOT / "results/v0.6")
    tags = ["q4", "offline1", "offline2", "lru", "replay-20270101-153147"]
    summary = load("summary")
    assert [row["tag"] for row in summary] == tags
    for tag, expected in zip(tags, summary):
        row = audit(tag)
        # The auditor has gained fields since 0.6. Every published field must still match.
        assert {k: row[k] for k in expected} == expected, tag
        assert row["same_prompt"] and row["same_tokens"]
        assert row["requests"] == 5280
        if tag != "q4":
            assert all("network" not in src for _, src in load(tag + "-trace"))
        if tag in tags[:3]:
            assert row["gpu_slots"] == 1920 and row["gpu_hits"] == 3874
        print(f"{tag}: {row['gpu_hits']}/5280 GPU hits ({row['vram_pct']:.2f}%), "
              f"{row['all_gpu_pct']:.2f}% including prefill")

    check = audit("release06check")
    assert check["gpu_hits"] == 3874 and check["requests"] == 5280
    assert check["same_tokens"] and check["same_prompt"] and check["pack_count"] == 0
    assert load("release06check-trace") == load("offline1-trace")
    print(f"Release replay matched offline1 at {check['decode_tps']:.3f} tokens/s.")
