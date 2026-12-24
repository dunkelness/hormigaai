#!/usr/bin/env python3
"""Chunk planner: download only needed MoE chunks, quantize by importance.

Objective: make monster models usable without monster disk/RAM.
  - Map remote GGUF experts first.
  - Classify chunks: resident base, hot, warm, cold, never-yet.
  - Assign precision by importance and space: critical Q8/FP16, hot Q4/Q5,
    warm Q3/Q4, cold remote-only or IQ1/IQ2 cache.
  - Plan cache admission: do not cache one-off cold chunks if they evict hot
    profile experts.
  - Prefetch by transition prediction and next-layer router approximation.

TODO:
  - Connect to llama.cpp router traces.
  - Implement true requantization from FP16/BF16 source packs.
  - Learn per-profile heat from real sessions with opt-in sharing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ChunkPlan:
    key: str
    layer: int
    expert: int
    bytes: int
    heat: float
    tier: str
    precision: str
    action: str


def classify_heat(heat: float) -> str:
    if heat >= 0.80:
        return "critical"
    if heat >= 0.50:
        return "hot"
    if heat >= 0.20:
        return "warm"
    if heat > 0:
        return "cold"
    return "never-yet"


def precision_for(tier: str, ram_gb: float, disk_free_gb: float) -> str:
    if tier == "critical":
        return "Q8/FP16" if ram_gb >= 16 else "Q5/Q8"
    if tier == "hot":
        return "Q4/Q5" if disk_free_gb >= 40 else "Q3/Q4"
    if tier == "warm":
        return "Q3/Q4"
    if tier == "cold":
        return "IQ1/IQ2 cache or remote-only"
    return "remote-only"


def action_for(tier: str) -> str:
    return {
        "critical": "pin RAM/SSD",
        "hot": "cache SSD + RAM LRU",
        "warm": "cache SSD",
        "cold": "fetch on demand, admit only if reused",
        "never-yet": "do not download",
    }[tier]


def plan_chunks(
    experts: list[dict[str, Any]],
    *,
    ram_gb: float,
    disk_free_gb: float,
    heat_by_key: dict[str, float] | None = None,
) -> list[ChunkPlan]:
    heat_by_key = heat_by_key or {}
    plans = []
    for expert in experts:
        layer = int(expert.get("layer", 0))
        expert_id = int(expert.get("expert", 0))
        key = f"L{layer}:E{expert_id}:{expert.get('kind', 'expert')}"
        heat = float(heat_by_key.get(key, heat_by_key.get(f"L{layer}:E{expert_id}", 0)))
        tier = classify_heat(heat)
        plans.append(
            ChunkPlan(
                key=key,
                layer=layer,
                expert=expert_id,
                bytes=int(expert.get("total_bytes") or expert.get("bytes") or 0),
                heat=heat,
                tier=tier,
                precision=precision_for(tier, ram_gb, disk_free_gb),
                action=action_for(tier),
            )
        )
    return sorted(plans, key=lambda p: (-p.heat, p.layer, p.expert))


def summarize(plans: list[ChunkPlan]) -> dict[str, Any]:
    by_tier: dict[str, dict[str, int]] = {}
    for plan in plans:
        bucket = by_tier.setdefault(plan.tier, {"chunks": 0, "bytes": 0})
        bucket["chunks"] += 1
        bucket["bytes"] += plan.bytes
    return {
        "chunks": len(plans),
        "total_bytes": sum(p.bytes for p in plans),
        "by_tier": by_tier,
        "download_now_bytes": sum(p.bytes for p in plans if p.tier in {"critical", "hot"}),
        "cache_later_bytes": sum(p.bytes for p in plans if p.tier == "warm"),
        "remote_only_bytes": sum(p.bytes for p in plans if p.tier in {"cold", "never-yet"}),
    }
