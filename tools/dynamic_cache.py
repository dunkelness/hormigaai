#!/usr/bin/env python3
"""Dynamic expert-cache policy and simulator for HormigaAI.

Policy goals:
  - adapt to RAM/VRAM/SSD/network budgets;
  - learn from use: frequency, recency and layer-to-layer transitions;
  - predict likely next experts and prefetch before they are needed;
  - keep cold experts on SSD/network instead of evicting useful hot experts.

This module is deliberately runtime-independent. A llama.cpp patch can feed it
router events; the simulator lets us tune budgets before touching kernels.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

ExpertKey = tuple[int, int]  # (layer, expert)


@dataclass
class CacheEntry:
    key: ExpertKey
    size_bytes: int
    hits: int = 0
    last_seen: int = 0
    source: str = "ssd"  # ram, ssd, network


@dataclass
class DynamicExpertCache:
    ram_budget_bytes: int
    ssd_budget_bytes: int = 0
    network_mbps: float | None = None
    default_expert_bytes: int = 5 * 1024 * 1024
    ram: OrderedDict[ExpertKey, CacheEntry] = field(default_factory=OrderedDict)
    ssd: OrderedDict[ExpertKey, CacheEntry] = field(default_factory=OrderedDict)
    frequency: Counter[ExpertKey] = field(default_factory=Counter)
    transitions: dict[ExpertKey, Counter[ExpertKey]] = field(default_factory=lambda: defaultdict(Counter))
    last_key: ExpertKey | None = None
    clock: int = 0
    stats: Counter[str] = field(default_factory=Counter)
    _ram_used: int = 0
    _ssd_used: int = 0

    @property
    def ram_used(self) -> int:
        return self._ram_used

    @property
    def ssd_used(self) -> int:
        return self._ssd_used

    def _score(self, entry: CacheEntry) -> float:
        age = max(1, self.clock - entry.last_seen)
        return (entry.hits + 1) / math.sqrt(age) / max(1, entry.size_bytes)

    def _evict_ram(self, needed: int) -> None:
        while self.ram and self.ram_used + needed > self.ram_budget_bytes:
            victim_key = min(self.ram, key=lambda k: self._score(self.ram[k]))
            victim = self.ram.pop(victim_key)
            self._ram_used -= victim.size_bytes
            self.stats["ram_evictions"] += 1
            self._put_ssd(victim)

    def _put_ssd(self, entry: CacheEntry) -> None:
        if self.ssd_budget_bytes <= 0:
            return
        entry.source = "ssd"
        if entry.key in self.ssd:
            self._ssd_used -= self.ssd[entry.key].size_bytes
        self.ssd[entry.key] = entry
        self._ssd_used += entry.size_bytes
        self.ssd.move_to_end(entry.key)
        while self.ssd and self.ssd_used > self.ssd_budget_bytes:
            _key, evicted = self.ssd.popitem(last=False)
            self._ssd_used -= evicted.size_bytes
            self.stats["ssd_evictions"] += 1

    def access(self, layer: int, expert: int, size_bytes: int | None = None) -> str:
        """Record one routed expert access. Returns ram/ssd/network."""
        key = (layer, expert)
        size = size_bytes or self.default_expert_bytes
        self.clock += 1
        self.frequency[key] += 1
        if self.last_key is not None:
            self.transitions[self.last_key][key] += 1
        self.last_key = key

        if key in self.ram:
            entry = self.ram[key]
            entry.hits += 1
            entry.last_seen = self.clock
            self.ram.move_to_end(key)
            self.stats["ram_hits"] += 1
            return "ram"

        if key in self.ssd:
            entry = self.ssd.pop(key)
            self._ssd_used -= entry.size_bytes
            source = "ssd"
            self.stats["ssd_hits"] += 1
            self.stats["ssd_bytes_read"] += entry.size_bytes
        else:
            entry = CacheEntry(key=key, size_bytes=size, hits=0, last_seen=self.clock, source="network")
            source = "network"
            self.stats["network_misses"] += 1
            self.stats["network_bytes_read"] += size

        entry.hits += 1
        entry.last_seen = self.clock
        if size <= self.ram_budget_bytes:
            self._evict_ram(size)
            entry.source = "ram"
            self.ram[key] = entry
            self._ram_used += entry.size_bytes
        else:
            self._put_ssd(entry)
        return source

    def predict_next(self, layer: int, expert: int, limit: int = 6) -> list[ExpertKey]:
        """Predict likely experts after this one from observed transitions."""
        counter = self.transitions.get((layer, expert), Counter())
        if counter:
            return [key for key, _ in counter.most_common(limit)]
        # Fallback: hottest experts in the next layer.
        next_layer = [(key, count) for key, count in self.frequency.items() if key[0] == layer + 1]
        next_layer.sort(key=lambda item: item[1], reverse=True)
        return [key for key, _ in next_layer[:limit]]

    def prefetch_plan(self, layer: int, expert: int, limit: int = 6) -> list[dict[str, Any]]:
        plan = []
        for key in self.predict_next(layer, expert, limit):
            if key in self.ram:
                action = "already-ram"
            elif key in self.ssd:
                action = "prefetch-ssd-to-ram"
            else:
                action = "prefetch-network-to-ssd-or-ram"
            plan.append({"layer": key[0], "expert": key[1], "action": action})
        return plan

    def report(self) -> dict[str, Any]:
        total = self.stats["ram_hits"] + self.stats["ssd_hits"] + self.stats["network_misses"]
        network_seconds = None
        if self.network_mbps:
            network_seconds = round(self.stats["network_bytes_read"] * 8 / (self.network_mbps * 1_000_000), 3)
        return {
            "accesses": total,
            "ram_hits": self.stats["ram_hits"],
            "ssd_hits": self.stats["ssd_hits"],
            "network_misses": self.stats["network_misses"],
            "ram_hit_rate": round(self.stats["ram_hits"] / total, 3) if total else None,
            "ssd_bytes_read": self.stats["ssd_bytes_read"],
            "network_bytes_read": self.stats["network_bytes_read"],
            "network_seconds_estimate": network_seconds,
            "ram_used_bytes": self.ram_used,
            "ram_budget_bytes": self.ram_budget_bytes,
            "ssd_used_bytes": self.ssd_used,
            "ssd_budget_bytes": self.ssd_budget_bytes,
            "ram_evictions": self.stats["ram_evictions"],
            "ssd_evictions": self.stats["ssd_evictions"],
            "hottest_experts": [
                {"layer": k[0], "expert": k[1], "uses": v}
                for k, v in self.frequency.most_common(20)
            ],
        }


def simulate(events: Iterable[ExpertKey], cache: DynamicExpertCache) -> dict[str, Any]:
    for layer, expert in events:
        cache.access(layer, expert)
    return cache.report()


def synthetic_trace(tokens: int = 1000, layers: int = 26, experts: int = 64, used: int = 6) -> list[ExpertKey]:
    """Deterministic skewed trace: a profile heats a subset of experts."""
    events: list[ExpertKey] = []
    for token in range(tokens):
        for layer in range(1, layers + 1):
            for j in range(used):
                # Zipf-like skew without randomness: low expert ids are hotter,
                # with layer/token drift so prediction has something to learn.
                expert = (int((token * 7 + layer * 13 + j * 17) ** 0.72) + j * 3) % experts
                if token % 97 == 0 and j == 0:
                    expert = (expert + 31) % experts  # rare cold expert
                events.append((layer, expert))
    return events


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simulate HormigaAI dynamic expert cache")
    parser.add_argument("--ram-gb", type=float, default=4)
    parser.add_argument("--ssd-gb", type=float, default=20)
    parser.add_argument("--network-mbps", type=float, default=300)
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path(".hormiga/cache-simulation.json"))
    args = parser.parse_args(argv)

    cache = DynamicExpertCache(
        ram_budget_bytes=int(args.ram_gb * 1024**3),
        ssd_budget_bytes=int(args.ssd_gb * 1024**3),
        network_mbps=args.network_mbps,
    )
    report = simulate(synthetic_trace(tokens=args.tokens), cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
