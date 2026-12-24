#!/usr/bin/env python3
"""llama.cpp settings catalog and AUTO optimizer for HormigaAI.

Objective: show every important llama.cpp knob in the web console, explain it,
fill optimal values automatically from hardware/memory policy, and launch
llama.cpp with those parameters.

TODO:
  - Parse the full `llama-cli --help` output for the installed build and merge
    it with this curated catalog.
  - Add per-model learned settings from benchmark history.
  - Add Metal/CUDA/Vulkan specific tuning after real-machine tests.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import hormiga  # noqa: E402
import memory_policy  # noqa: E402

SETTINGS = [
    {"key": "model", "flag": "-m", "label": "Model GGUF", "type": "path", "help": "Model file. Weights page from SSD with mmap."},
    {"key": "context", "flag": "-c", "label": "Context tokens", "type": "number", "help": "RAM reserved for context/KV. Larger is slower and heavier."},
    {"key": "predict", "flag": "-n", "label": "Predict tokens", "type": "number", "help": "Maximum generated tokens."},
    {"key": "gpu_layers", "flag": "-ngl", "label": "GPU layers", "type": "number", "help": "Layers offloaded to GPU/Metal. 99 means all possible."},
    {"key": "threads", "flag": "-t", "label": "Threads", "type": "number", "help": "CPU generation threads."},
    {"key": "threads_batch", "flag": "-tb", "label": "Batch threads", "type": "number", "help": "Prompt-processing threads."},
    {"key": "batch", "flag": "-b", "label": "Batch size", "type": "number", "help": "Logical prompt batch."},
    {"key": "ubatch", "flag": "-ub", "label": "Micro-batch", "type": "number", "help": "Physical micro-batch; affects memory and prefill."},
    {"key": "temp", "flag": "--temp", "label": "Temperature", "type": "number", "help": "Lower for coding/correctness, higher for creativity."},
    {"key": "top_k", "flag": "--top-k", "label": "Top K", "type": "number", "help": "Sampling candidate limit."},
    {"key": "top_p", "flag": "--top-p", "label": "Top P", "type": "number", "help": "Nucleus sampling."},
    {"key": "min_p", "flag": "--min-p", "label": "Min P", "type": "number", "help": "Minimum probability filter."},
    {"key": "repeat_penalty", "flag": "--repeat-penalty", "label": "Repeat penalty", "type": "number", "help": "Discourage repetition."},
    {"key": "seed", "flag": "--seed", "label": "Seed", "type": "number", "help": "Reproducibility seed."},
    {"key": "flash_attn", "flag": "-fa", "label": "Flash attention", "type": "select", "options": ["auto", "on", "off"], "help": "Faster attention and lower KV memory when supported."},
    {"key": "cache_type_k", "flag": "-ctk", "label": "KV cache K type", "type": "select", "options": ["f16", "q8_0", "q4_0"], "help": "Quantize K cache to save RAM."},
    {"key": "cache_type_v", "flag": "-ctv", "label": "KV cache V type", "type": "select", "options": ["f16", "q8_0", "q4_0"], "help": "Quantize V cache to save RAM."},
    {"key": "mmap", "flag": "--mmap", "label": "Memory-map weights", "type": "boolean", "help": "Page weights from SSD instead of copying all into RAM."},
    {"key": "mlock", "flag": "--mlock", "label": "Lock model in RAM", "type": "boolean", "help": "Usually OFF in HormigaAI: RAM is for context/operations."},
    {"key": "cpu_moe", "flag": "--cpu-moe", "label": "CPU MoE experts", "type": "boolean", "help": "Keep MoE expert weights in CPU/system memory; attention can use GPU."},
    {"key": "n_cpu_moe", "flag": "--n-cpu-moe", "label": "CPU MoE layers", "type": "number", "help": "Keep experts of first N layers on CPU. 0 means use cpu-moe policy."},
    {"key": "override_tensor", "flag": "-ot", "label": "Override tensor placement", "type": "text", "help": "Regex placement, e.g. experts to CPU. Advanced."},
    {"key": "split_mode", "flag": "-sm", "label": "Split mode", "type": "select", "options": ["none", "layer", "row"], "help": "Multi-GPU split strategy."},
    {"key": "main_gpu", "flag": "-mg", "label": "Main GPU", "type": "number", "help": "Primary GPU index."},
    {"key": "tensor_split", "flag": "-ts", "label": "Tensor split", "type": "text", "help": "Comma-separated GPU proportions."},
    {"key": "rope_scaling", "flag": "--rope-scaling", "label": "RoPE scaling", "type": "select", "options": ["none", "linear", "yarn"], "help": "Long-context scaling method."},
    {"key": "rope_scale", "flag": "--rope-scale", "label": "RoPE scale", "type": "number", "help": "Context extension factor."},
    {"key": "yarn_orig_ctx", "flag": "--yarn-orig-ctx", "label": "YaRN original context", "type": "number", "help": "Original context for YaRN."},
    {"key": "defrag_thold", "flag": "--defrag-thold", "label": "KV defrag threshold", "type": "number", "help": "KV cache defragmentation threshold."},
    {"key": "parallel", "flag": "-np", "label": "Parallel sequences", "type": "number", "help": "Server parallel slots; 1 for local correctness."},
    {"key": "cont_batching", "flag": "-cb", "label": "Continuous batching", "type": "boolean", "help": "Server throughput feature."},
    {"key": "no_kv_offload", "flag": "-nkvo", "label": "No KV offload", "type": "boolean", "help": "Keep KV on CPU if GPU memory is scarce."},
    {"key": "warmup", "flag": "--warmup", "label": "Warmup", "type": "boolean", "help": "Run warmup generation."},
]


def auto_settings(model_gb: float = 9.653, model_path: str = "models/model.gguf") -> dict[str, Any]:
    hw = hormiga.detect_hardware()
    ram = hw.ram_gb or 16
    policy = memory_policy.automatic_policy(
        ram_gb=ram,
        disk_free_gb=hw.disk_free_gb,
        model_gb=model_gb,
    )
    is_apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    has_nvidia = bool(hw.nvidia)
    values = {
        "model": model_path,
        "context": policy["context_tokens"],
        "predict": 512,
        "gpu_layers": 99 if (is_apple or has_nvidia) else 0,
        "threads": max(1, (hw.cpu_cores or 4) - 1),
        "threads_batch": hw.cpu_cores or 4,
        "batch": 512 if ram <= 16 else 1024,
        "ubatch": 128 if ram <= 8 else 256 if ram <= 16 else 512,
        "temp": 0.2,
        "top_k": 40,
        "top_p": 0.9,
        "min_p": 0.05,
        "repeat_penalty": 1.05,
        "seed": 42,
        "flash_attn": "auto",
        "cache_type_k": "q8_0" if ram <= 16 else "f16",
        "cache_type_v": "q8_0" if ram <= 16 else "f16",
        "mmap": True,
        "mlock": False,
        "cpu_moe": True,
        "n_cpu_moe": 0,
        "override_tensor": "",
        "split_mode": "layer" if has_nvidia else "none",
        "main_gpu": 0,
        "tensor_split": "",
        "rope_scaling": "none",
        "rope_scale": 1,
        "yarn_orig_ctx": 0,
        "defrag_thold": 0.1,
        "parallel": 1,
        "cont_batching": False,
        "no_kv_offload": False,
        "warmup": True,
    }
    return {
        "hardware": hormiga.asdict(hw),
        "policy": policy,
        "settings": SETTINGS,
        "values": values,
        "command": build_command(values),
        "notes": [
            "AUTO reserves RAM for context/operations and caps hot weights.",
            "mmap ON, mlock OFF: weights page from SSD/CDN cache.",
            "cpu-moe ON when supported: experts stay in system memory/SSD hierarchy.",
            "KV q8_0 on 8/16 GB to protect context space.",
        ],
    }


def build_command(values: dict[str, Any], prompt: str = "Hola, preséntate en una frase.") -> list[str]:
    command = ["llama-cli"]
    for setting in SETTINGS:
        key = setting["key"]
        flag = setting["flag"]
        value = values.get(key)
        if value in (None, "", False):
            continue
        if setting["type"] == "boolean":
            if value is True:
                command.append(flag)
            continue
        if key == "n_cpu_moe" and not value:
            continue
        if key == "yarn_orig_ctx" and not value:
            continue
        command.extend([flag, str(value)])
    command.extend(["-p", prompt, "--single-turn", "--no-display-prompt"])
    return command
