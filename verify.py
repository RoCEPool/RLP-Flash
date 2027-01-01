"""Recompute the published metrics and route checks without downloading weights."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from bound import upper
from metrics import load, metrics


def verify():
    if not __debug__:
        raise RuntimeError("Enable Python assertions to audit the traces.")
    os.chdir(ROOT / "results")
    cold = load("cold")
    routes = [keys for keys, _ in load("cold-trace")]
    reports = load("summary")
    tags = ["cold", "local", "warm", "ram12", "replay-20270101-144007"]
    assert [r["tag"] for r in reports] == tags[:4]
    for i, tag in enumerate(tags):
        row = metrics(tag)
        if i < len(reports):
            assert row == reports[i], tag
        assert row["requests"] == 5280
        assert load(tag)["tokens"] == cold["tokens"]
        assert [keys for keys, _ in load(tag + "-trace")] == routes
        if tag != "cold":
            assert all("network" not in src for _, src in load(tag + "-trace"))
        print(f"{tag}: GPU {row['vram_pct']:.2f}% | GPU + RAM {row['memory_pct']:.2f}% | {row['decode_tps']:.3f} tokens/s")
    assert json.loads(json.dumps(upper())) == load("bound")
    for name in ["checks", "ram12-checks"]:
        errors = load(name)["cpu_relative_errors"]
        assert len(errors) == 48 and max(errors) < 1e-4
    print("Verified five runs, output tokens, routes, simulation and numerical checks.")


if __name__ == "__main__":
    verify()
