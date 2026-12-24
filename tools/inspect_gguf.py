#!/usr/bin/env python3
"""Inspect a GGUF file and build a HormigaAI expert index.

No third-party dependencies. Reads only the GGUF header, metadata and tensor
info table; it does not load model weights into memory.

Examples:
    python3 tools/inspect_gguf.py model.gguf
    python3 tools/inspect_gguf.py model.gguf --experts --json experts.json
    python3 tools/inspect_gguf.py model.gguf --metadata --tensors
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types.
META_TYPES = {
    0: "UINT8",
    1: "INT8",
    2: "UINT16",
    3: "INT16",
    4: "UINT32",
    5: "INT32",
    6: "FLOAT32",
    7: "BOOL",
    8: "STRING",
    9: "ARRAY",
    10: "UINT64",
    11: "INT64",
    12: "FLOAT64",
}

# ggml tensor types: id -> (name, block_size_elements, block_bytes)
# Enough for common GGUF quantizations. Unknown types are reported with
# bytes=None instead of guessing.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
}

EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


@dataclass
class TensorInfo:
    name: str
    dimensions: list[int]
    type_id: int
    type_name: str
    offset: int  # relative to tensor data start
    absolute_offset: int
    elements: int
    bytes: int | None


@dataclass
class ExpertSlice:
    layer: int
    expert: int
    gate: dict[str, Any] | None = None
    up: dict[str, Any] | None = None
    down: dict[str, Any] | None = None
    total_bytes: int | None = None


class GGUFError(ValueError):
    pass


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise GGUFError(f"unexpected end of file: wanted {n} bytes, got {len(data)}")
    return data


def _unpack(f: BinaryIO, fmt: str) -> tuple[Any, ...]:
    return struct.unpack("<" + fmt, _read_exact(f, struct.calcsize("<" + fmt)))


def _read_string(f: BinaryIO) -> str:
    (length,) = _unpack(f, "Q")
    if length > 100_000_000:
        raise GGUFError(f"implausible GGUF string length: {length}")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _read_metadata_value(f: BinaryIO, value_type: int, *, keep_arrays: bool) -> Any:
    if value_type == 0:
        return _unpack(f, "B")[0]
    if value_type == 1:
        return _unpack(f, "b")[0]
    if value_type == 2:
        return _unpack(f, "H")[0]
    if value_type == 3:
        return _unpack(f, "h")[0]
    if value_type == 4:
        return _unpack(f, "I")[0]
    if value_type == 5:
        return _unpack(f, "i")[0]
    if value_type == 6:
        return _unpack(f, "f")[0]
    if value_type == 7:
        return bool(_unpack(f, "B")[0])
    if value_type == 8:
        return _read_string(f)
    if value_type == 9:
        (elem_type,) = _unpack(f, "I")
        (length,) = _unpack(f, "Q")
        if length > 10_000_000:
            raise GGUFError(f"implausible GGUF array length: {length}")
        values = [
            _read_metadata_value(f, elem_type, keep_arrays=keep_arrays)
            for _ in range(length)
        ]
        if keep_arrays:
            return values
        return {
            "array_type": META_TYPES.get(elem_type, str(elem_type)),
            "length": length,
            "preview": values[:8],
        }
    if value_type == 10:
        return _unpack(f, "Q")[0]
    if value_type == 11:
        return _unpack(f, "q")[0]
    if value_type == 12:
        return _unpack(f, "d")[0]
    raise GGUFError(f"unknown GGUF metadata type: {value_type}")


def tensor_bytes(type_id: int, elements: int) -> int | None:
    info = GGML_TYPES.get(type_id)
    if info is None:
        return None
    _name, block_elems, block_bytes = info
    blocks = math.ceil(elements / block_elems)
    return blocks * block_bytes


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def inspect_gguf(path: Path, *, keep_arrays: bool = False) -> dict[str, Any]:
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError(f"not a GGUF file: magic={magic!r}")
        (version,) = _unpack(f, "I")
        if version not in (2, 3):
            raise GGUFError(f"unsupported GGUF version: {version}")
        (tensor_count,) = _unpack(f, "Q")
        (metadata_count,) = _unpack(f, "Q")

        metadata: dict[str, Any] = {}
        for _ in range(metadata_count):
            key = _read_string(f)
            (value_type,) = _unpack(f, "I")
            metadata[key] = _read_metadata_value(
                f, value_type, keep_arrays=keep_arrays
            )

        raw_tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = _read_string(f)
            (n_dims,) = _unpack(f, "I")
            if n_dims > 8:
                raise GGUFError(f"implausible tensor rank for {name}: {n_dims}")
            dimensions = [int(_unpack(f, "Q")[0]) for _ in range(n_dims)]
            (type_id,) = _unpack(f, "I")
            (offset,) = _unpack(f, "Q")
            raw_tensors.append(
                {
                    "name": name,
                    "dimensions": dimensions,
                    "type_id": int(type_id),
                    "offset": int(offset),
                }
            )

        header_end = f.tell()

    alignment = int(metadata.get("general.alignment", 32) or 32)
    data_start = align_up(header_end, alignment)

    tensors: list[TensorInfo] = []
    for raw in raw_tensors:
        elements = math.prod(raw["dimensions"]) if raw["dimensions"] else 1
        type_name = GGML_TYPES.get(raw["type_id"], (f"TYPE_{raw['type_id']}", 0, 0))[0]
        tensors.append(
            TensorInfo(
                name=raw["name"],
                dimensions=raw["dimensions"],
                type_id=raw["type_id"],
                type_name=type_name,
                offset=raw["offset"],
                absolute_offset=data_start + raw["offset"],
                elements=int(elements),
                bytes=tensor_bytes(raw["type_id"], int(elements)),
            )
        )

    experts = build_expert_index(tensors)
    checks = build_checks(metadata, tensors, experts)

    return {
        "file": str(path),
        "file_size": file_size,
        "gguf_version": version,
        "tensor_count": tensor_count,
        "metadata_count": metadata_count,
        "alignment": alignment,
        "header_end": header_end,
        "tensor_data_start": data_start,
        "metadata": metadata,
        "tensors": [asdict(t) for t in tensors],
        "experts": [asdict(e) for e in experts],
        "checks": checks,
        "summary": summarize(metadata, tensors, experts),
    }


def build_expert_index(tensors: list[TensorInfo]) -> list[ExpertSlice]:
    by_key: dict[tuple[int, int], ExpertSlice] = {}

    for tensor in tensors:
        match = EXPERT_RE.match(tensor.name)
        if not match:
            continue
        layer = int(match.group(1))
        kind = match.group(2)
        if len(tensor.dimensions) < 3:
            continue
        n_expert = tensor.dimensions[2]
        if n_expert <= 0:
            continue
        slice_bytes = None
        if tensor.bytes is not None and tensor.bytes % n_expert == 0:
            slice_bytes = tensor.bytes // n_expert

        for expert in range(n_expert):
            entry = by_key.setdefault(
                (layer, expert), ExpertSlice(layer=layer, expert=expert)
            )
            part = {
                "tensor": tensor.name,
                "type": tensor.type_name,
                "offset": (
                    tensor.absolute_offset + expert * slice_bytes
                    if slice_bytes is not None
                    else None
                ),
                "bytes": slice_bytes,
                "dimensions": tensor.dimensions[:2],
            }
            setattr(entry, kind, part)

    experts = [by_key[key] for key in sorted(by_key)]
    for entry in experts:
        parts = [entry.gate, entry.up, entry.down]
        if all(part and part["bytes"] is not None for part in parts):
            entry.total_bytes = sum(part["bytes"] for part in parts if part)
    return experts


def build_checks(
    metadata: dict[str, Any], tensors: list[TensorInfo], experts: list[ExpertSlice]
) -> dict[str, Any]:
    names = {t.name for t in tensors}
    has_attn_k_b = any(name.endswith(".attn_k_b.weight") for name in names)
    has_attn_v_b = any(name.endswith(".attn_v_b.weight") for name in names)
    has_attn_kv_b = any(name.endswith(".attn_kv_b.weight") for name in names)
    architecture = metadata.get("general.architecture")
    warnings: list[str] = []

    if architecture and "deepseek" in str(architecture).lower():
        if has_attn_kv_b and not (has_attn_k_b and has_attn_v_b):
            warnings.append(
                "DeepSeek MLA tensors look like an old conversion: attn_kv_b "
                "without attn_k_b/attn_v_b may disable compact MLA KV cache."
            )
    if experts and any(e.total_bytes is None for e in experts):
        warnings.append("Some expert slice sizes could not be calculated exactly.")
    unknown = sorted({t.type_name for t in tensors if t.bytes is None})
    if unknown:
        warnings.append(f"Unknown tensor types, byte sizes omitted: {', '.join(unknown)}")

    return {
        "architecture": architecture,
        "has_attn_k_b": has_attn_k_b,
        "has_attn_v_b": has_attn_v_b,
        "has_attn_kv_b": has_attn_kv_b,
        "warnings": warnings,
    }


def summarize(
    metadata: dict[str, Any], tensors: list[TensorInfo], experts: list[ExpertSlice]
) -> dict[str, Any]:
    known_bytes = sum(t.bytes or 0 for t in tensors)
    expert_tensor_bytes = sum(
        t.bytes or 0 for t in tensors if EXPERT_RE.match(t.name)
    )
    layers = sorted({e.layer for e in experts})
    expert_sizes = [e.total_bytes for e in experts if e.total_bytes is not None]
    return {
        "architecture": metadata.get("general.architecture"),
        "name": metadata.get("general.name"),
        "tensor_bytes_known": known_bytes,
        "routed_expert_tensor_bytes": expert_tensor_bytes,
        "routed_expert_share": (
            expert_tensor_bytes / known_bytes if known_bytes else None
        ),
        "moe_layers": layers,
        "expert_slices": len(experts),
        "expert_bytes_min": min(expert_sizes) if expert_sizes else None,
        "expert_bytes_max": max(expert_sizes) if expert_sizes else None,
        "expert_bytes_avg": (
            sum(expert_sizes) / len(expert_sizes) if expert_sizes else None
        ),
    }


def human_bytes(value: int | float | None) -> str:
    if value is None:
        return "unknown"
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TiB"


def print_report(result: dict[str, Any], args: argparse.Namespace) -> None:
    summary = result["summary"]
    print(f"File: {result['file']}")
    print(f"Size: {human_bytes(result['file_size'])}")
    print(f"GGUF version: {result['gguf_version']}")
    print(f"Architecture: {summary['architecture']}")
    print(f"Name: {summary['name']}")
    print(f"Tensors: {result['tensor_count']}")
    print(f"Tensor data start: {result['tensor_data_start']}")
    print(f"Known tensor bytes: {human_bytes(summary['tensor_bytes_known'])}")
    print(
        "Routed expert tensors: "
        f"{human_bytes(summary['routed_expert_tensor_bytes'])}"
        + (
            f" ({summary['routed_expert_share']:.1%})"
            if summary["routed_expert_share"] is not None
            else ""
        )
    )
    print(f"MoE layers: {summary['moe_layers']}")
    print(f"Expert slices: {summary['expert_slices']}")
    print(
        "Expert size avg/min/max: "
        f"{human_bytes(summary['expert_bytes_avg'])} / "
        f"{human_bytes(summary['expert_bytes_min'])} / "
        f"{human_bytes(summary['expert_bytes_max'])}"
    )

    for warning in result["checks"]["warnings"]:
        print(f"WARNING: {warning}")

    if args.metadata:
        print("\nMetadata:")
        for key in sorted(result["metadata"]):
            print(f"  {key} = {result['metadata'][key]!r}")

    if args.tensors:
        print("\nTensors:")
        for tensor in result["tensors"]:
            print(
                f"  {tensor['name']} {tensor['dimensions']} "
                f"{tensor['type_name']} offset={tensor['absolute_offset']} "
                f"bytes={human_bytes(tensor['bytes'])}"
            )

    if args.experts:
        print("\nFirst expert slices:")
        for expert in result["experts"][: args.expert_limit]:
            print(
                f"  layer={expert['layer']} expert={expert['expert']} "
                f"bytes={human_bytes(expert['total_bytes'])}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a GGUF model for HormigaAI")
    parser.add_argument("model", type=Path, help="path to .gguf file")
    parser.add_argument("--metadata", action="store_true", help="print metadata")
    parser.add_argument("--tensors", action="store_true", help="print tensor table")
    parser.add_argument("--experts", action="store_true", help="print expert slices")
    parser.add_argument("--expert-limit", type=int, default=20)
    parser.add_argument("--json", type=Path, help="write full JSON index to this path")
    parser.add_argument(
        "--keep-arrays",
        action="store_true",
        help="keep full metadata arrays in JSON instead of previews",
    )
    args = parser.parse_args(argv)

    try:
        result = inspect_gguf(args.model, keep_arrays=args.keep_arrays)
    except (OSError, GGUFError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print_report(result, args)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"\nWrote JSON index: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
