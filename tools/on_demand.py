#!/usr/bin/env python3
"""On-demand chunk download orchestration for HormigaAI.

Objective: prepare everything so only necessary chunks are downloaded.
  - map remote GGUF;
  - plan chunks by heat/precision;
  - fetch gate/up/down for selected experts into SSD chunk store;
  - report bytes, time, cache state and what was intentionally not downloaded.

TODO:
  - Connect selected experts to llama.cpp router traces during generation.
  - Fetch in parallel with admission control and bandwidth budget.
  - Requantize from higher-precision source packs when available.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import chunk_planner
import chunk_store
import remote_gguf


def fetch_expert_chunks(
    *,
    repo: str,
    filename: str,
    experts: list[tuple[int, int]],
    cache_dir: Path | None = None,
    budget_bytes: int = 20 * 1024**3,
) -> dict[str, Any]:
    started = time.time()
    remote = remote_gguf.build_remote_map(repo, filename)
    map_seconds = time.time() - started
    plans = chunk_planner.plan_chunks(
        remote["experts"],
        ram_gb=16,
        disk_free_gb=60,
        heat_by_key={f"L{layer}:E{expert}": 0.9 for layer, expert in experts},
    )
    store = chunk_store.ChunkStore(cache_dir or ROOT / ".hormiga" / "chunk-store", budget_bytes)
    fetched = []
    for layer, expert_id in experts:
        expert = next(e for e in remote["experts"] if e["layer"] == layer and e["expert"] == expert_id)
        for kind in ("gate", "up", "down"):
            part = expert[kind]
            t0 = time.time()
            path = store.get_or_fetch(
                key=f"{repo}:{filename}:L{layer}:E{expert_id}:{kind}",
                url=remote["url"],
                start=remote["tensor_data_start"] + part["offset"],
                length=part["bytes"],
                precision=part["type"],
            )
            fetched.append(
                {
                    "layer": layer,
                    "expert": expert_id,
                    "kind": kind,
                    "bytes": part["bytes"],
                    "precision": part["type"],
                    "seconds": round(time.time() - t0, 3),
                    "path": str(path),
                }
            )
    return {
        "repo": repo,
        "filename": filename,
        "remote_header_bytes": remote["header_bytes_fetched"],
        "remote_ranges": remote["header_ranges_fetched"],
        "tensor_count": remote["tensor_count"],
        "expert_slices": remote["summary"]["expert_slices"],
        "map_seconds": round(map_seconds, 3),
        "plan": chunk_planner.summarize(plans),
        "fetched": fetched,
        "fetched_bytes": sum(f["bytes"] for f in fetched),
        "store": store.report(),
        "total_seconds": round(time.time() - started, 3),
        "not_downloaded": "All non-selected experts and tensors remain remote.",
    }
