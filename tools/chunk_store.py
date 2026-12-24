#!/usr/bin/env python3
"""SSD chunk cache for remote model weights.

Chunks are fetched by HTTP Range from CDN/Hugging Face, stored on SSD with a
manifest, reused by profile, and evicted by size/use. This is the storage layer
under the dynamic expert cache.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ChunkRecord:
    key: str
    url: str
    start: int
    length: int
    precision: str
    path: str
    sha256: str
    uses: int = 0
    last_used: float = 0.0


class ChunkStore:
    def __init__(self, root: Path, budget_bytes: int):
        self.root = root
        self.budget_bytes = budget_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.records: dict[str, ChunkRecord] = {}
        self._load()

    def _load(self) -> None:
        if self.manifest_path.exists():
            data = json.loads(self.manifest_path.read_text())
            self.records = {k: ChunkRecord(**v) for k, v in data.items()}

    def _save(self) -> None:
        self.manifest_path.write_text(
            json.dumps({k: asdict(v) for k, v in self.records.items()}, indent=2) + "\n"
        )

    @property
    def used_bytes(self) -> int:
        return sum(r.length for r in self.records.values())

    def _evict(self, needed: int) -> None:
        while self.records and self.used_bytes + needed > self.budget_bytes:
            victim = min(
                self.records.values(),
                key=lambda r: (r.uses + 1) / max(1.0, time.time() - r.last_used) / max(1, r.length),
            )
            Path(victim.path).unlink(missing_ok=True)
            del self.records[victim.key]

    def get_or_fetch(
        self,
        *,
        key: str,
        url: str,
        start: int,
        length: int,
        precision: str = "Q4",
        timeout: int = 120,
    ) -> Path:
        if key in self.records:
            record = self.records[key]
            record.uses += 1
            record.last_used = time.time()
            self._save()
            return Path(record.path)

        end = start + length - 1
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "HormigaAI/0.6", "Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 206:
                raise RuntimeError(f"CDN did not honor HTTP Range; status={response.status}")
            data = response.read(length + 1)
        if len(data) != length:
            raise RuntimeError(f"Chunk length mismatch: wanted {length}, got {len(data)}")

        self._evict(length)
        digest = hashlib.sha256(data).hexdigest()
        safe_key = hashlib.sha256(key.encode()).hexdigest()[:24]
        path = self.root / f"{safe_key}.chunk"
        path.write_bytes(data)
        self.records[key] = ChunkRecord(
            key=key,
            url=url,
            start=start,
            length=length,
            precision=precision,
            path=str(path),
            sha256=digest,
            uses=1,
            last_used=time.time(),
        )
        self._save()
        return path

    def report(self) -> dict[str, Any]:
        return {
            "chunks": len(self.records),
            "used_bytes": self.used_bytes,
            "budget_bytes": self.budget_bytes,
            "hottest": [
                {"key": r.key, "uses": r.uses, "length": r.length, "precision": r.precision}
                for r in sorted(self.records.values(), key=lambda x: x.uses, reverse=True)[:20]
            ],
        }
