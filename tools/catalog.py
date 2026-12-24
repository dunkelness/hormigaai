#!/usr/bin/env python3
"""Search Hugging Face for many GGUF models and quantizations.

HormigaAI goal: any GGUF model can be adapted.
  - MoE models: expert map, dynamic expert cache, SSD/CDN cold experts.
  - Dense models: layer/tensor map, mmap paging, quantization choice, context
    and KV budgets; optional future MoEfication.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from typing import Any

SEARCHES = [
    "GGUF MoE",
    "Qwen3 GGUF",
    "DeepSeek GGUF",
    "Mixtral GGUF",
    "GLM GGUF",
    "Kimi GGUF",
    "Llama GGUF",
    "Gemma GGUF",
    "Phi GGUF",
    "Mistral GGUF",
]


def hf_json(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "HormigaAI/0.8"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def search_models(query: str, limit: int = 20) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {"search": query, "library": "gguf", "sort": "downloads", "direction": -1, "limit": limit}
    )
    data = hf_json(f"https://huggingface.co/api/models?{params}")
    return [
        {
            "repo": item.get("id"),
            "downloads": item.get("downloads"),
            "likes": item.get("likes"),
            "tags": item.get("tags", []),
        }
        for item in data
    ]


def model_files(repo: str) -> list[dict[str, Any]]:
    data = hf_json(f"https://huggingface.co/api/models/{repo}?blobs=true")
    files = []
    for sibling in data.get("siblings", []):
        name = sibling.get("rfilename", "")
        if name.endswith(".gguf"):
            size = sibling.get("size") or sibling.get("lfs", {}).get("size")
            files.append({"filename": name, "size_bytes": size, "size_gb": round((size or 0) / 1e9, 2)})
    return sorted(files, key=lambda f: f["size_bytes"] or 0)


def classify(repo: str, tags: list[str]) -> str:
    text = (repo + " " + " ".join(tags)).lower()
    if any(word in text for word in ["moe", "mixtral", "deepseek-v2", "deepseek-v3", "qwen3-30b-a3b", "a3b", "a22b"]):
        return "moe"
    return "dense-or-unknown"


def adaptation_mode(kind: str) -> str:
    if kind == "moe":
        return "expert map + dynamic RAM/SSD/CDN expert cache"
    return "tensor/layer map + mmap paging + quant/context/KV adaptation; MoEfication lab later"


def discover(limit_per_search: int = 8) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for query in SEARCHES:
        try:
            for item in search_models(query, limit_per_search):
                repo = item["repo"]
                if repo and repo not in seen:
                    kind = classify(repo, item["tags"])
                    seen[repo] = {**item, "kind": kind, "adaptation": adaptation_mode(kind)}
        except Exception as exc:
            seen[f"error:{query}"] = {"repo": query, "error": str(exc)}
    return sorted(seen.values(), key=lambda x: x.get("downloads") or 0, reverse=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Discover GGUF models for HormigaAI")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--files", help="repo to list GGUF quantizations")
    args = parser.parse_args(argv)
    if args.files:
        print(json.dumps(model_files(args.files), indent=2))
        return 0
    models = discover(args.limit)
    for model in models:
        if "error" in model:
            print(f"Search failed: {model['repo']} - {model['error']}")
        else:
            print(f"{model['downloads'] or 0:>9} downloads | {model['kind']:16} | {model['repo']}")
            print(f"           {model['adaptation']}")
    print(f"\nTotal unique repos: {len(models)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
