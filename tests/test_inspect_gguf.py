import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inspect_gguf


def gguf_string(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def make_synthetic_gguf(path: Path) -> None:
    metadata = [
        ("general.architecture", 8, gguf_string("deepseek2")),
        ("general.name", 8, gguf_string("Synthetic DeepSeek")),
        ("general.alignment", 4, struct.pack("<I", 32)),
    ]
    tensors = [
        ("blk.0.attn_k_b.weight", [4, 4], 0, 0),
        ("blk.0.attn_v_b.weight", [4, 4], 0, 64),
        # 2 experts, each gate slice: 32*32 F32 = 4096 bytes
        ("blk.1.ffn_gate_exps.weight", [32, 32, 2], 0, 128),
        ("blk.1.ffn_up_exps.weight", [32, 32, 2], 0, 8320),
        ("blk.1.ffn_down_exps.weight", [32, 32, 2], 0, 16512),
    ]

    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, value_type, value in metadata:
        out += gguf_string(key)
        out += struct.pack("<I", value_type)
        out += value
    for name, dims, type_id, offset in tensors:
        out += gguf_string(name)
        out += struct.pack("<I", len(dims))
        for dim in dims:
            out += struct.pack("<Q", dim)
        out += struct.pack("<IQ", type_id, offset)

    data_start = inspect_gguf.align_up(len(out), 32)
    out += b"\0" * (data_start - len(out))
    out += b"\0" * 24704
    path.write_bytes(out)


class InspectGGUFTest(unittest.TestCase):
    def test_expert_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "synthetic.gguf"
            make_synthetic_gguf(model)
            result = inspect_gguf.inspect_gguf(model)

            self.assertEqual(result["summary"]["architecture"], "deepseek2")
            self.assertEqual(result["summary"]["moe_layers"], [1])
            self.assertEqual(result["summary"]["expert_slices"], 2)
            self.assertEqual(result["experts"][0]["total_bytes"], 12288)
            self.assertEqual(result["experts"][1]["gate"]["offset"], result["tensor_data_start"] + 128 + 4096)
            self.assertTrue(result["checks"]["has_attn_k_b"])
            self.assertTrue(result["checks"]["has_attn_v_b"])
            self.assertEqual(result["checks"]["warnings"], [])


if __name__ == "__main__":
    unittest.main()
