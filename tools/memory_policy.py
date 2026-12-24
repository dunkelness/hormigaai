#!/usr/bin/env python3
"""Automatic memory policy: RAM for context/operations, weights elsewhere.

Philosophy:
  - Do not fill RAM with the whole model.
  - Reserve RAM for OS, context/KV, activations, tools and user apps.
  - Keep only a bounded hot expert set in RAM.
  - Use SSD as temporary weight storage/cache.
  - Fetch cold chunks from CDN directly into memory/SSD on demand.
  - Prefer finishing correctly over answering instantly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def automatic_policy(
    *,
    ram_gb: float,
    disk_free_gb: float,
    model_gb: float,
    context_tokens: int | None = None,
    priority: str = "correctness",
) -> dict[str, Any]:
    if ram_gb <= 10:
        context = context_tokens or 4096
        os_reserve = 2.5
        ops_reserve = 1.0
        kv_reserve = 0.75
        hot_weights = 1.5
    elif ram_gb <= 20:
        context = context_tokens or 8192
        os_reserve = 3.5
        ops_reserve = 1.5
        kv_reserve = 1.5
        hot_weights = 4.0
    elif ram_gb <= 40:
        context = context_tokens or 16384
        os_reserve = 5.0
        ops_reserve = 2.5
        kv_reserve = 3.0
        hot_weights = 10.0
    elif ram_gb <= 80:
        context = context_tokens or 32768
        os_reserve = 8.0
        ops_reserve = 4.0
        kv_reserve = 6.0
        hot_weights = 24.0
    else:
        context = context_tokens or 65536
        os_reserve = 12.0
        ops_reserve = 8.0
        kv_reserve = 12.0
        hot_weights = 48.0

    reserved = os_reserve + ops_reserve + kv_reserve
    max_hot = max(0.5, ram_gb - reserved)
    hot_weights = min(hot_weights, max_hot)
    safety_margin = max(0.0, ram_gb - reserved - hot_weights)
    ssd_cache = min(disk_free_gb * 0.7, max(model_gb, hot_weights * 4))
    fits_disk = model_gb <= disk_free_gb * 0.85
    storage_mode = "local-ssd" if fits_disk else "ssd-cache-plus-cdn"

    return {
        "format": "hormiga-memory-policy-v1",
        "priority": priority,
        "ram_gb": ram_gb,
        "disk_free_gb": disk_free_gb,
        "model_gb": model_gb,
        "context_tokens": context,
        "ram_budget_gb": {
            "os_and_apps_reserve": os_reserve,
            "operations_and_tools_reserve": ops_reserve,
            "context_kv_reserve": kv_reserve,
            "hot_weights_cap": round(hot_weights, 2),
            "safety_margin": round(safety_margin, 2),
        },
        "ssd_cache_budget_gb": round(ssd_cache, 2),
        "storage_mode": storage_mode,
        "rules": [
            "RAM is for context, operations and a bounded hot set; not for the whole model.",
            "Weights live on SSD when they fit; otherwise SSD is a cache and CDN is cold storage.",
            "Fetch only routed chunks; promote reused chunks to SSD, then RAM.",
            "Never plan sustained swap. If memory pressure rises, shrink hot weights before context.",
            "Correctness over speed: programming tasks may take minutes if files and tests pass.",
            "Quantize on download only from higher-precision source packs; Q4 cannot become true FP16.",
        ],
        "precision_policy": precision_policy(ram_gb, disk_free_gb, model_gb),
    }


def precision_policy(ram_gb: float, disk_free_gb: float, model_gb: float) -> dict[str, Any]:
    """Choose per-chunk precision from space and importance.

    Real requantization needs source tensors in FP16/BF16/FP32 or a pack format
    with per-expert precision variants. A Q4 GGUF chunk cannot recover lost
    precision; it can only be dequantized for compute.
    """
    if ram_gb <= 10:
        default = "Q3/Q4"
        critical = "Q5/Q8"
    elif ram_gb <= 20:
        default = "Q4"
        critical = "Q8/FP16"
    elif ram_gb <= 40:
        default = "Q5/Q8"
        critical = "FP16"
    else:
        default = "Q8/FP16"
        critical = "FP16/BF16"
    return {
        "default_chunk_precision": default,
        "critical_chunk_precision": critical,
        "cold_chunk_precision": "remote-only or Q3/Q4 cache",
        "source_requirement": "CDN should publish precision packs or original tensors for true requantization.",
        "warning": "Downloading Q4 and expanding it does not restore FP16 accuracy.",
    }


def estimate_time(
    *,
    cold_gb_per_answer: float,
    network_mbps: float,
    ssd_gb_per_answer: float = 0,
    ssd_gbps: float = 2.0,
) -> dict[str, float]:
    network_seconds = cold_gb_per_answer * 8192 / network_mbps if network_mbps else 0
    ssd_seconds = ssd_gb_per_answer / ssd_gbps if ssd_gbps else 0
    return {
        "network_seconds": round(network_seconds, 2),
        "ssd_seconds": round(ssd_seconds, 2),
        "io_seconds_total": round(network_seconds + ssd_seconds, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Automatic HormigaAI memory policy")
    parser.add_argument("--ram-gb", type=float, required=True)
    parser.add_argument("--disk-free-gb", type=float, required=True)
    parser.add_argument("--model-gb", type=float, default=9.653)
    parser.add_argument("--output", type=Path, default=Path(".hormiga/memory-policy.json"))
    args = parser.parse_args(argv)
    policy = automatic_policy(
        ram_gb=args.ram_gb,
        disk_free_gb=args.disk_free_gb,
        model_gb=args.model_gb,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(policy, indent=2) + "\n")
    print(json.dumps(policy, indent=2))
    print(f"Wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
