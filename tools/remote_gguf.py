#!/usr/bin/env python3
"""Remote GGUF map builder using HTTP Range requests.

This is the key to trying models that do not fit on local disk:
  1. fetch only the GGUF header ranges from Hugging Face/CDN;
  2. parse metadata and tensor table;
  3. build a remote expert map with byte offsets;
  4. later fetch resident tensors and routed experts on demand.

No tensor data is downloaded while building the map.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_gguf

RangeFetcher = Callable[[int, int], bytes]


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


def http_range_fetcher(url: str, timeout: int = 60) -> RangeFetcher:
    def fetch(start: int, length: int) -> bytes:
        end = start + length - 1
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "HormigaAI/0.5", "Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 206:
                raise RuntimeError(
                    f"Server did not honor HTTP Range; status={response.status}. "
                    "Refusing to download the whole model."
                )
            data = response.read(length + 1)
        if len(data) > length:
            raise RuntimeError(f"Range length mismatch: wanted {length}, got {len(data)}")
        # Split GGUF first shards can be only a few MiB; pad short final ranges.
        return data.ljust(length, b"\0")

    return fetch


class RemoteReader(io.RawIOBase):
    """Seekable reader that fetches missing byte ranges on demand."""

    def __init__(self, fetcher: RangeFetcher, chunk_size: int = 1024 * 1024):
        self.fetcher = fetcher
        self.chunk_size = chunk_size
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        self.bytes_fetched = 0
        self.ranges_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            raise ValueError("SEEK_END is not supported for remote GGUF header parsing")
        return self.pos

    def _chunk(self, index: int) -> bytes:
        if index not in self.cache:
            data = self.fetcher(index * self.chunk_size, self.chunk_size)
            self.cache[index] = data
            self.bytes_fetched += len(data)
            self.ranges_fetched += 1
        return self.cache[index]

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            raise ValueError("RemoteReader requires bounded reads")
        out = bytearray()
        while len(out) < size:
            index = self.pos // self.chunk_size
            within = self.pos % self.chunk_size
            chunk = self._chunk(index)
            take = min(size - len(out), len(chunk) - within)
            if take <= 0:
                break
            out.extend(chunk[within : within + take])
            self.pos += take
        return bytes(out)


def parse_remote_gguf(fetcher: RangeFetcher) -> dict[str, Any]:
    reader = RemoteReader(fetcher)
    magic = inspect_gguf._read_exact(reader, 4)
    if magic != inspect_gguf.GGUF_MAGIC:
        raise inspect_gguf.GGUFError(f"not a GGUF file: magic={magic!r}")
    (version,) = inspect_gguf._unpack(reader, "I")
    if version not in (2, 3):
        raise inspect_gguf.GGUFError(f"unsupported GGUF version: {version}")
    (tensor_count,) = inspect_gguf._unpack(reader, "Q")
    (metadata_count,) = inspect_gguf._unpack(reader, "Q")

    metadata: dict[str, Any] = {}
    for _ in range(metadata_count):
        key = inspect_gguf._read_string(reader)
        (value_type,) = inspect_gguf._unpack(reader, "I")
        metadata[key] = inspect_gguf._read_metadata_value(reader, value_type, keep_arrays=False)

    raw_tensors = []
    for _ in range(tensor_count):
        name = inspect_gguf._read_string(reader)
        (n_dims,) = inspect_gguf._unpack(reader, "I")
        dimensions = [int(inspect_gguf._unpack(reader, "Q")[0]) for _ in range(n_dims)]
        (type_id,) = inspect_gguf._unpack(reader, "I")
        (offset,) = inspect_gguf._unpack(reader, "Q")
        raw_tensors.append(
            {"name": name, "dimensions": dimensions, "type_id": int(type_id), "offset": int(offset)}
        )

    header_end = reader.tell()
    alignment = int(metadata.get("general.alignment", 32) or 32)
    data_start = inspect_gguf.align_up(header_end, alignment)

    tensors: list[inspect_gguf.TensorInfo] = []
    for raw in raw_tensors:
        elements = 1
        for dim in raw["dimensions"]:
            elements *= dim
        type_name = inspect_gguf.GGML_TYPES.get(raw["type_id"], (f"TYPE_{raw['type_id']}", 0, 0))[0]
        tensors.append(
            inspect_gguf.TensorInfo(
                name=raw["name"],
                dimensions=raw["dimensions"],
                type_id=raw["type_id"],
                type_name=type_name,
                offset=raw["offset"],
                absolute_offset=data_start + raw["offset"],
                elements=int(elements),
                bytes=inspect_gguf.tensor_bytes(raw["type_id"], int(elements)),
            )
        )

    experts = inspect_gguf.build_expert_index(tensors)
    return {
        "format": "hormiga-remote-gguf-map-v1",
        "gguf_version": version,
        "tensor_count": tensor_count,
        "metadata_count": metadata_count,
        "alignment": alignment,
        "header_end": header_end,
        "tensor_data_start": data_start,
        "header_bytes_fetched": reader.bytes_fetched,
        "header_ranges_fetched": reader.ranges_fetched,
        "metadata": metadata,
        "tensors": [inspect_gguf.asdict(t) for t in tensors],
        "experts": [inspect_gguf.asdict(e) for e in experts],
        "summary": inspect_gguf.summarize(metadata, tensors, experts),
        "checks": inspect_gguf.build_checks(metadata, tensors, experts),
        "fetch_policy": {
            "resident": "Fetch non-routed tensors once into SSD cache.",
            "hot_experts": "Fetch routed experts on first use; keep in RAM/SSD by profile heat.",
            "cold_experts": "Leave remote until routed; fetch gate/up/down ranges on demand.",
            "integrity": "Pin revision/commit and verify file size/hash from source metadata when available.",
        },
    }


def build_remote_map(repo: str, filename: str, revision: str = "main") -> dict[str, Any]:
    url = hf_resolve_url(repo, filename, revision)
    result = parse_remote_gguf(http_range_fetcher(url))
    result["repo"] = repo
    result["filename"] = filename
    result["revision"] = revision
    result["url"] = url
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a remote GGUF expert map by HTTP Range")
    parser.add_argument("repo")
    parser.add_argument("filename")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, default=Path(".hormiga/remote-map.json"))
    args = parser.parse_args(argv)

    result = build_remote_map(args.repo, args.filename, args.revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    summary = result["summary"]
    print(f"Remote map: {args.repo} :: {args.filename}")
    print(f"Header fetched: {result['header_bytes_fetched']} bytes in {result['header_ranges_fetched']} range(s)")
    print(f"Architecture: {summary['architecture']} | tensors {result['tensor_count']} | expert slices {summary['expert_slices']}")
    print(f"Routed expert bytes: {summary['routed_expert_tensor_bytes']}")
    print(f"Wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
