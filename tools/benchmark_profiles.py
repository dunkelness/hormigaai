#!/usr/bin/env python3
"""Benchmark/emulation profiles for M1 8 GB and M1 16 GB.

This VM is not an M1. It cannot truly emulate Apple Silicon Metal, unified
memory bandwidth or macOS paging. What it can do honestly:
  - apply the same RAM budgets/context/cache sizes as M1 8/16 profiles;
  - simulate expert-cache hit rates and network/SSD bytes;
  - run tiny-model inference under constrained context/threads;
  - produce a report Santos can compare with real Mac runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import dynamic_cache
import memory_policy

PROFILES = {
    "m1-8gb": {"ram_gb": 8, "disk_free_gb": 60, "context": 4096, "network_mbps": 300},
    "m1-16gb": {"ram_gb": 16, "disk_free_gb": 100, "context": 8192, "network_mbps": 300},
    "creator-32gb": {"ram_gb": 32, "disk_free_gb": 200, "context": 16384, "network_mbps": 600},
    "workstation-128gb": {"ram_gb": 128, "disk_free_gb": 1000, "context": 65536, "network_mbps": 1000},
}

MODELS = {
    "qwen2.5-0.5b-q4": 0.398,
    "deepseek-v2-lite-q4": 9.653,
    "qwen3-30b-a3b-ud-iq1-s": 9.04,
    "qwen3-30b-a3b-q4": 18.56,
    "huge-400gb-moe": 400,
}


def profile_report(profile_name: str, model_name: str) -> dict[str, Any]:
    profile = PROFILES[profile_name]
    model_gb = MODELS[model_name]
    policy = memory_policy.automatic_policy(
        ram_gb=profile["ram_gb"],
        disk_free_gb=profile["disk_free_gb"],
        model_gb=model_gb,
        context_tokens=profile["context"],
    )
    hot_gb = policy["ram_budget_gb"]["hot_weights_cap"]
    cache = dynamic_cache.DynamicExpertCache(
        ram_budget_bytes=int(hot_gb * 1024**3),
        ssd_budget_bytes=int(policy["ssd_cache_budget_gb"] * 1024**3),
        network_mbps=profile["network_mbps"],
    )
    simulation = dynamic_cache.simulate(dynamic_cache.synthetic_trace(tokens=200), cache)
    return {
        "profile": profile_name,
        "model": model_name,
        "model_gb": model_gb,
        "policy": policy,
        "cache_simulation": simulation,
        "honesty": "Budget/cache emulation only; not a true Apple M1/Metal emulation.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HormigaAI M1 profile benchmark emulation")
    parser.add_argument("--output", type=Path, default=Path(".hormiga/benchmark-profiles.json"))
    args = parser.parse_args(argv)
    reports = [
        profile_report(profile, model)
        for profile in ("m1-8gb", "m1-16gb")
        for model in MODELS
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    for report in reports:
        sim = report["cache_simulation"]
        policy = report["policy"]
        print(
            f"{report['profile']:8} {report['model']:28} "
            f"ctx={policy['context_tokens']:5} hot={policy['ram_budget_gb']['hot_weights_cap']}GiB "
            f"storage={policy['storage_mode']:20} ram_hit={sim['ram_hit_rate']} "
            f"net_MB={sim['network_bytes_read'] / 1e6:.1f} net_s={sim['network_seconds_estimate']}"
        )
    print(f"Wrote: {args.output}")
    print("Note: budget/cache emulation, not true M1/Metal emulation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
