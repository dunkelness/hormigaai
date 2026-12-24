#!/usr/bin/env python3
"""Deep GGUF/MoE analysis and SSD expert-cache builder for HormigaAI.

Outputs:
  - model-analysis.json / .md: layers, experts, base/resident needs, cache scenarios
  - router-index.json: per-layer expert locations for a future llama.cpp router patch
  - expert-cache.hcache: optional contiguous SSD arena with gate/up/down per expert

The cache file does not prune the model. It reorganizes routed experts so a
runtime can load one expert with one sequential read, keep hot experts in RAM,
and leave cold experts on SSD.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_gguf

MAGIC = b"HORMIGA1"
ALIGNMENT = 16 * 1024
LAYER_RE = re.compile(r"^blk\.(\d+)\.")


def gib(value: int | float | None) -> float | None:
    return round(value / 1024**3, 3) if value is not None else None


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def analyze_model(
    model_path: Path,
    *,
    target_ram_gb: float | None = None,
    profile: str = "general",
    context: int = 4096,
) -> dict[str, Any]:
    inspected = inspect_gguf.inspect_gguf(model_path)
    tensors = inspected["tensors"]
    experts = inspected["experts"]
    metadata = inspected["metadata"]

    total_tensor_bytes = sum(t["bytes"] or 0 for t in tensors)
    routed_bytes = sum(
        t["bytes"] or 0 for t in tensors if inspect_gguf.EXPERT_RE.match(t["name"])
    )
    resident_base_bytes = total_tensor_bytes - routed_bytes

    by_layer: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"layer": None, "tensor_bytes": 0, "routed_expert_bytes": 0, "experts": 0, "tensors": []}
    )
    for tensor in tensors:
        match = LAYER_RE.match(tensor["name"])
        if not match:
            continue
        layer = int(match.group(1))
        entry = by_layer[layer]
        entry["layer"] = layer
        entry["tensor_bytes"] += tensor["bytes"] or 0
        entry["tensors"].append(tensor["name"])
        if inspect_gguf.EXPERT_RE.match(tensor["name"]):
            entry["routed_expert_bytes"] += tensor["bytes"] or 0

    expert_sizes = [e["total_bytes"] for e in experts if e.get("total_bytes")]
    experts_by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for expert in experts:
        experts_by_layer[expert["layer"]].append(expert)
    for layer, layer_experts in experts_by_layer.items():
        by_layer[layer]["experts"] = len(layer_experts)

    moe_layers = sorted(experts_by_layer)
    experts_per_layer = max((len(v) for v in experts_by_layer.values()), default=0)
    avg_expert = sum(expert_sizes) / len(expert_sizes) if expert_sizes else 0

    # Metadata keys vary by architecture. Report what exists; do not invent.
    arch = metadata.get("general.architecture")
    def meta(suffix: str) -> Any:
        if arch and f"{arch}.{suffix}" in metadata:
            return metadata[f"{arch}.{suffix}"]
        for key, value in metadata.items():
            if key.endswith("." + suffix):
                return value
        return None

    experts_used = meta("expert_used_count") or meta("experts_used") or meta("expert_count_used")
    expert_count = meta("expert_count") or experts_per_layer or None
    block_count = meta("block_count") or (max(by_layer) + 1 if by_layer else None)
    embedding_length = meta("embedding_length")

    budgets = [1, 2, 4, 6, 8, 12]
    if target_ram_gb:
        budgets = sorted(set(budgets + [target_ram_gb]))
    scenarios = []
    for budget_gb in budgets:
        budget_bytes = int(budget_gb * 1024**3)
        cache_bytes = max(0, budget_bytes - resident_base_bytes)
        cached_experts = int(cache_bytes // avg_expert) if avg_expert else 0
        scenarios.append(
            {
                "target_resident_gb": budget_gb,
                "resident_base_gb": gib(resident_base_bytes),
                "expert_cache_gb": gib(cache_bytes),
                "experts_that_fit_in_cache": min(cached_experts, len(experts)),
                "expert_cache_coverage": (
                    round(min(cached_experts, len(experts)) / len(experts), 3)
                    if experts
                    else None
                ),
                "note": "KV cache, activations, runtime and OS memory are extra.",
            }
        )

    router_index = {
        "format": "hormiga-router-index-v1",
        "model": str(model_path),
        "architecture": arch,
        "profile": profile,
        "moe_layers": moe_layers,
        "experts_per_layer": experts_per_layer,
        "experts_used_per_token": experts_used,
        "layers": [
            {
                "layer": layer,
                "experts": [
                    {
                        "expert": e["expert"],
                        "bytes": e["total_bytes"],
                        "gate": e["gate"],
                        "up": e["up"],
                        "down": e["down"],
                        "priority": None,
                        "priority_source": "needs router trace for this profile",
                    }
                    for e in sorted(experts_by_layer[layer], key=lambda x: x["expert"])
                ],
            }
            for layer in moe_layers
        ],
    }

    analysis = {
        "format": "hormiga-model-analysis-v1",
        "model": str(model_path),
        "file_size_gb": gib(inspected["file_size"]),
        "architecture": arch,
        "name": metadata.get("general.name"),
        "profile": profile,
        "context_tokens": context,
        "layers": block_count,
        "embedding_length": embedding_length,
        "moe_layers": moe_layers,
        "moe_layer_count": len(moe_layers),
        "experts_per_layer": experts_per_layer,
        "expert_count_metadata": expert_count,
        "experts_used_per_token": experts_used,
        "expert_slices": len(experts),
        "expert_bytes_avg": int(avg_expert) if avg_expert else None,
        "expert_mb_avg": round(avg_expert / 1024**2, 2) if avg_expert else None,
        "tensor_bytes_gb": gib(total_tensor_bytes),
        "routed_expert_bytes_gb": gib(routed_bytes),
        "routed_expert_share": round(routed_bytes / total_tensor_bytes, 3) if total_tensor_bytes else None,
        "resident_base_bytes": resident_base_bytes,
        "resident_base_bytes_gb": gib(resident_base_bytes),
        "resident_base_note": "Everything except routed experts: embeddings, attention, routers, shared experts, dense layers, output. KV/activations extra.",
        "cold_expert_bytes_per_token_if_all_miss_gb": (
            gib(avg_expert * len(moe_layers) * int(experts_used))
            if avg_expert and experts_used
            else None
        ),
        "cache_scenarios": scenarios,
        "layers_detail": [by_layer[layer] for layer in sorted(by_layer)],
        "checks": inspected["checks"],
        "metadata": metadata,
        "optimization": {
            "principle": "Prune in memory, not necessarily on disk.",
            "resident": "Always-active base tensors.",
            "ram_cache": "Hot routed experts selected by router trace/profile.",
            "ssd_arena": "Cold routed experts in contiguous expert-cache.hcache.",
            "never_loaded": "Experts a profile never routes to can stay on SSD indefinitely.",
            "precision": "Q4 cannot recover FP16 precision. Optional FP16/BF16 packs must come from original weights.",
            "next_step": "Patch llama.cpp to trace router selections for the chosen profile, then rank experts by frequency and recency.",
        },
    }
    return {"analysis": analysis, "router_index": router_index, "inspected": inspected}


def write_analysis(result: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis = result["analysis"]
    paths = {
        "analysis_json": output_dir / "model-analysis.json",
        "analysis_md": output_dir / "model-analysis.md",
        "router_index": output_dir / "router-index.json",
    }
    paths["analysis_json"].write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n")
    paths["router_index"].write_text(json.dumps(result["router_index"], indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# HormigaAI model analysis",
        "",
        f"Model: `{analysis['model']}`",
        f"Architecture: {analysis['architecture']}",
        f"File size: {analysis['file_size_gb']} GiB",
        f"Layers: {analysis['layers']}",
        f"MoE layers: {analysis['moe_layer_count']} ({analysis['moe_layers']})",
        f"Experts per layer: {analysis['experts_per_layer']}",
        f"Experts used per token: {analysis['experts_used_per_token']}",
        f"Expert slices: {analysis['expert_slices']}",
        f"Average expert size: {analysis['expert_mb_avg']} MiB",
        f"Routed expert bytes: {analysis['routed_expert_bytes_gb']} GiB ({analysis['routed_expert_share']})",
        f"Resident base estimate: {analysis['resident_base_bytes_gb']} GiB",
        f"Cold expert read per token if every expert misses: {analysis['cold_expert_bytes_per_token_if_all_miss_gb']} GiB",
        "",
        "## Cache scenarios",
        "",
        "| Target resident | Base | Expert cache | Experts cached | Coverage |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s in analysis["cache_scenarios"]:
        lines.append(
            f"| {s['target_resident_gb']} GiB | {s['resident_base_gb']} GiB | "
            f"{s['expert_cache_gb']} GiB | {s['experts_that_fit_in_cache']} | {s['expert_cache_coverage']} |"
        )
    lines += [
        "",
        "## Optimization principle",
        "",
        analysis["optimization"]["principle"],
        "",
        f"- Resident: {analysis['optimization']['resident']}",
        f"- RAM cache: {analysis['optimization']['ram_cache']}",
        f"- SSD arena: {analysis['optimization']['ssd_arena']}",
        f"- Never loaded: {analysis['optimization']['never_loaded']}",
        f"- Precision: {analysis['optimization']['precision']}",
        f"- Next step: {analysis['optimization']['next_step']}",
        "",
    ]
    if analysis["checks"].get("warnings"):
        lines += ["## Warnings", "", *[f"- {w}" for w in analysis["checks"]["warnings"]], ""]
    paths["analysis_md"].write_text("\n".join(lines))
    return paths


def build_expert_cache(model_path: Path, output_path: Path) -> dict[str, Any]:
    """Copy routed expert slices into one contiguous, aligned SSD arena."""
    inspected = inspect_gguf.inspect_gguf(model_path)
    experts = sorted(inspected["experts"], key=lambda e: (e["layer"], e["expert"]))
    if not experts:
        raise ValueError("No routed expert tensors found in this GGUF.")

    # First pass: assign arena offsets. Header is JSON with a fixed magic and
    # 8-byte little-endian JSON length, then aligned payload.
    entries = []
    offset = 0
    # Reserve a generous header area; final JSON is padded to this size.
    header_reserve = align_up(1024 * 1024)
    offset = header_reserve
    for expert in experts:
        parts = []
        expert_offset = align_up(offset)
        cursor = expert_offset
        for kind in ("gate", "up", "down"):
            part = expert.get(kind)
            if not part or part.get("offset") is None or part.get("bytes") is None:
                raise ValueError(f"Missing {kind} slice for layer {expert['layer']} expert {expert['expert']}")
            parts.append(
                {
                    "kind": kind,
                    "source_offset": part["offset"],
                    "arena_offset": cursor,
                    "bytes": part["bytes"],
                    "type": part["type"],
                    "tensor": part["tensor"],
                }
            )
            cursor += part["bytes"]
        entries.append(
            {
                "layer": expert["layer"],
                "expert": expert["expert"],
                "arena_offset": expert_offset,
                "bytes": cursor - expert_offset,
                "parts": parts,
            }
        )
        offset = cursor

    manifest = {
        "format": "hormiga-expert-cache-v1",
        "source_model": str(model_path),
        "alignment": ALIGNMENT,
        "header_reserve": header_reserve,
        "experts": entries,
    }
    header_json = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode()
    if len(header_json) + len(MAGIC) + 8 > header_reserve:
        raise ValueError("Expert cache manifest exceeds reserved header; increase header_reserve.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("rb") as source, output_path.open("wb") as out:
        out.write(MAGIC)
        out.write(struct.pack("<Q", len(header_json)))
        out.write(header_json)
        out.write(b"\0" * (header_reserve - len(MAGIC) - 8 - len(header_json)))
        for entry in entries:
            if out.tell() < entry["arena_offset"]:
                out.write(b"\0" * (entry["arena_offset"] - out.tell()))
            for part in entry["parts"]:
                source.seek(part["source_offset"])
                remaining = part["bytes"]
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("Unexpected EOF while copying expert slice.")
                    out.write(chunk)
                    remaining -= len(chunk)
    manifest["cache_file"] = str(output_path)
    manifest["cache_file_bytes"] = output_path.stat().st_size
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze a GGUF MoE model for HormigaAI")
    parser.add_argument("model", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(".hormiga"))
    parser.add_argument("--target-ram-gb", type=float)
    parser.add_argument("--profile", default="general")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--build-cache", action="store_true", help="build contiguous SSD expert arena")
    parser.add_argument("--cache-file", type=Path, help="expert cache path; default .hormiga/expert-cache.hcache")
    args = parser.parse_args(argv)

    result = analyze_model(
        args.model,
        target_ram_gb=args.target_ram_gb,
        profile=args.profile,
        context=args.context,
    )
    paths = write_analysis(result, args.output_dir)
    analysis = result["analysis"]
    print(f"Model: {analysis['model']}")
    print(f"Architecture: {analysis['architecture']} | layers {analysis['layers']} | MoE layers {analysis['moe_layer_count']}")
    print(f"Experts: {analysis['expert_slices']} slices | {analysis['experts_per_layer']}/layer | used/token {analysis['experts_used_per_token']}")
    print(f"Average expert: {analysis['expert_mb_avg']} MiB")
    print(f"Resident base estimate: {analysis['resident_base_bytes_gb']} GiB")
    print(f"Routed experts on SSD: {analysis['routed_expert_bytes_gb']} GiB")
    for name, path in paths.items():
        print(f"{name}: {path}")

    if args.build_cache:
        cache_file = args.cache_file or (args.output_dir / "expert-cache.hcache")
        manifest = build_expert_cache(args.model, cache_file)
        manifest_path = args.output_dir / "expert-cache-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        print(f"expert_cache: {cache_file} ({manifest['cache_file_bytes']} bytes)")
        print(f"expert_cache_manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
