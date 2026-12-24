#!/usr/bin/env python3
"""Adaptive HormigaAI planner for 8 GB laptops to 128 GB workstations.

The planner chooses a memory hierarchy instead of assuming one machine:
  L0 VRAM / unified-memory hot set
  L1 RAM expert cache
  L2 SSD expert arena
  L3 network expert packs fetched by HTTP Range from Hugging Face or a mirror

Network is a cold tier, not a magic RAM replacement. It democratizes access to
huge MoE models when disk is scarce, at the cost of latency and bandwidth.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import hormiga  # noqa: E402


def tier_for_ram(ram_gb: float, vram_gb: float = 0) -> dict[str, Any]:
    effective = ram_gb + vram_gb
    if effective <= 10:
        return {
            "tier": "tiny-8gb",
            "context": 2048,
            "kv_quant": "q4_0/q8_0",
            "strategy": "small MoE or aggressive expert streaming; resident base + tiny hot cache; SSD/network cold experts",
            "recommended_models": ["DeepSeek-V2-Lite Q3/Q4 with short context", "small dense 3B-8B Q4", "Qwen MoE only as streaming experiment"],
            "warning": "8 GB can run useful local AI, but not every MoE fluidly. Avoid swap; close apps; short context.",
        }
    if effective <= 20:
        return {
            "tier": "laptop-16gb",
            "context": 4096,
            "kv_quant": "q8_0",
            "strategy": "DeepSeek-V2-Lite resident base + RAM expert cache + SSD arena",
            "recommended_models": ["DeepSeek-V2-Lite Q4_K_M", "Qwen3-30B-A3B low quant as SSD-streaming experiment"],
            "warning": "Good first HormigaAI target.",
        }
    if effective <= 40:
        return {
            "tier": "creator-32gb",
            "context": 8192,
            "kv_quant": "q8_0/f16",
            "strategy": "larger MoE resident or mostly cached; SSD for cold experts",
            "recommended_models": ["Qwen3-30B-A3B Q4_K_M", "Mixtral-8x7B Q4_K_M", "DeepSeek-V2-Lite Q8_0"],
            "warning": "Comfortable local MoE tier.",
        }
    if effective <= 80:
        return {
            "tier": "workstation-64gb",
            "context": 16384,
            "kv_quant": "f16/q8_0",
            "strategy": "large MoE with RAM expert cache; network only for rare packs",
            "recommended_models": ["larger Qwen/DeepSeek MoE quants", "Mixtral variants"],
            "warning": "Benchmark prefill separately; it touches many experts.",
        }
    return {
        "tier": "server-128gb-plus",
        "context": 32768,
        "kv_quant": "f16",
        "strategy": "keep most experts resident; use SSD/network as archive and sharing layer",
        "recommended_models": ["large MoE quants", "multi-model expert-pack library"],
        "warning": "Memory stops being the main limit; bandwidth and kernels dominate.",
    }


def storage_strategy(model_gb: float, disk_free_gb: float, network_mbps: float | None) -> dict[str, Any]:
    if model_gb <= disk_free_gb * 0.8:
        mode = "local-ssd"
        note = "Model fits on disk. Download once, build expert arena, cache hot experts in RAM."
    elif model_gb <= disk_free_gb * 2.5:
        mode = "partial-ssd-plus-network"
        note = "Keep base + hot experts on SSD; fetch cold experts by HTTP Range and cache the useful ones."
    else:
        mode = "network-cold-tier"
        note = "Model is far larger than local disk. Keep index/base/hot packs locally; cold experts come from network."
    seconds_per_gb = None
    if network_mbps:
        seconds_per_gb = round(8192 / network_mbps, 1)
    return {
        "mode": mode,
        "model_gb": model_gb,
        "disk_free_gb": disk_free_gb,
        "network_mbps": network_mbps,
        "seconds_per_gb_at_network_speed": seconds_per_gb,
        "note": note,
        "hierarchy": ["VRAM/unified hot set", "RAM expert cache", "SSD expert arena", "HTTP Range network packs"],
    }


def make_plan(
    *,
    ram_gb: float | None = None,
    vram_gb: float = 0,
    disk_free_gb: float | None = None,
    model_gb: float = 9.653,
    network_mbps: float | None = None,
    profile: str = "general",
) -> dict[str, Any]:
    hw = hormiga.detect_hardware()
    ram = ram_gb if ram_gb is not None else (hw.ram_gb or 16)
    disk = disk_free_gb if disk_free_gb is not None else hw.disk_free_gb
    if not vram_gb and hw.nvidia:
        vram_gb = max(g["vram_total_gb"] for g in hw.nvidia)
    tier = tier_for_ram(ram, vram_gb)
    storage = storage_strategy(model_gb, disk, network_mbps)
    return {
        "format": "hormiga-adaptive-plan-v1",
        "profile": profile,
        "hardware_detected": hormiga.asdict(hw),
        "assumed_ram_gb": ram,
        "assumed_vram_gb": vram_gb,
        "tier": tier,
        "storage": storage,
        "rules": [
            "Never plan for sustained swap.",
            "Resident base first; expert cache second; KV cache is not free.",
            "Prefill and decode are different workloads; measure both.",
            "Network experts are cold-tier only unless latency is proven acceptable.",
            "Cache by profile: coding, Spanish, industrial, documents and chat may heat different experts.",
            "Share expert-pack indexes, not private prompts or traces, unless the user opts in.",
        ],
    }


def hf_resolve_url(repo: str, filename: str, revision: str = "main") -> str:
    return (
        "https://huggingface.co/"
        + urllib.parse.quote(repo, safe="/")
        + "/resolve/"
        + urllib.parse.quote(revision, safe="")
        + "/"
        + urllib.parse.quote(filename, safe="/")
        + "?download=true"
    )


def fetch_range(url: str, start: int, length: int, timeout: int = 60) -> bytes:
    """Fetch one byte range. Raises if the server ignores Range and sends all."""
    if start < 0 or length <= 0:
        raise ValueError("start must be >= 0 and length > 0")
    end = start + length - 1
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "HormigaAI/0.4", "Range": f"bytes={start}-{end}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 206:
            raise RuntimeError(f"Server did not honor HTTP Range; status={response.status}")
        data = response.read(length + 1)
    if len(data) != length:
        raise RuntimeError(f"Range length mismatch: wanted {length}, got {len(data)}")
    return data


def remote_header_plan(repo: str, filename: str, revision: str = "main") -> dict[str, Any]:
    return {
        "repo": repo,
        "filename": filename,
        "revision": revision,
        "url": hf_resolve_url(repo, filename, revision),
        "method": "HTTP Range",
        "steps": [
            "Fetch GGUF header ranges only; do not download tensor data.",
            "Parse metadata and tensor table to build expert index with remote offsets.",
            "Download resident base tensors and hot expert packs into SSD cache.",
            "Fetch cold experts on demand by range; store them in SSD arena if reused.",
            "Verify sizes and hashes where the source provides them; pin revision/commit for reproducibility.",
        ],
        "warning": "Pin a commit revision for serious use. Branch names can move.",
    }


def write_plan(plan: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "adaptive-plan.json"
    md_path = output_dir / "adaptive-plan.md"
    json_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    tier = plan["tier"]
    storage = plan["storage"]
    lines = [
        "# HormigaAI adaptive plan",
        "",
        f"Profile: {plan['profile']}",
        f"Assumed RAM: {plan['assumed_ram_gb']} GiB",
        f"Assumed VRAM: {plan['assumed_vram_gb']} GiB",
        f"Tier: {tier['tier']}",
        f"Context: {tier['context']}",
        f"KV quant: {tier['kv_quant']}",
        f"Strategy: {tier['strategy']}",
        f"Storage mode: {storage['mode']}",
        f"Storage note: {storage['note']}",
        "",
        "## Recommended models",
        "",
        *[f"- {m}" for m in tier["recommended_models"]],
        "",
        "## Hierarchy",
        "",
        *[f"- {h}" for h in storage["hierarchy"]],
        "",
        "## Rules",
        "",
        *[f"- {r}" for r in plan["rules"]],
        "",
        f"> {tier['warning']}",
        "",
    ]
    md_path.write_text("\n".join(lines))
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Adaptive HormigaAI planner")
    parser.add_argument("--ram-gb", type=float)
    parser.add_argument("--vram-gb", type=float, default=0)
    parser.add_argument("--disk-free-gb", type=float)
    parser.add_argument("--model-gb", type=float, default=9.653)
    parser.add_argument("--network-mbps", type=float)
    parser.add_argument("--profile", default="general")
    parser.add_argument("--output-dir", type=Path, default=Path(".hormiga"))
    parser.add_argument("--remote-repo", help="Hugging Face repo for remote range plan")
    parser.add_argument("--remote-file", help="GGUF filename in the remote repo")
    parser.add_argument("--remote-revision", default="main")
    args = parser.parse_args(argv)

    plan = make_plan(
        ram_gb=args.ram_gb,
        vram_gb=args.vram_gb,
        disk_free_gb=args.disk_free_gb,
        model_gb=args.model_gb,
        network_mbps=args.network_mbps,
        profile=args.profile,
    )
    if args.remote_repo and args.remote_file:
        plan["remote"] = remote_header_plan(args.remote_repo, args.remote_file, args.remote_revision)
    json_path, md_path = write_plan(plan, args.output_dir)
    print(f"Tier: {plan['tier']['tier']} | context {plan['tier']['context']} | storage {plan['storage']['mode']}")
    print(plan["tier"]["strategy"])
    print(f"Plan: {md_path}")
    print(f"JSON: {json_path}")
    if "remote" in plan:
        print(f"Remote URL: {plan['remote']['url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
