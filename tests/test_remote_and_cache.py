import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import dynamic_cache
import remote_gguf
from test_inspect_gguf import make_synthetic_gguf


class RemoteAndCacheTest(unittest.TestCase):
    def test_remote_map_from_range_fetcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "synthetic.gguf"
            make_synthetic_gguf(model)
            data = model.read_bytes()

            def fetch(start: int, length: int) -> bytes:
                return data[start : start + length].ljust(length, b"\0")

            result = remote_gguf.parse_remote_gguf(fetch)
            self.assertEqual(result["summary"]["expert_slices"], 2)
            self.assertGreater(result["header_bytes_fetched"], 0)

    def test_dynamic_cache_learns_and_predicts(self):
        cache = dynamic_cache.DynamicExpertCache(
            ram_budget_bytes=20 * 1024 * 1024,
            ssd_budget_bytes=100 * 1024 * 1024,
            network_mbps=300,
            default_expert_bytes=5 * 1024 * 1024,
        )
        report = dynamic_cache.simulate(dynamic_cache.synthetic_trace(tokens=100), cache)
        self.assertGreater(report["accesses"], 0)
        self.assertIsNotNone(report["ram_hit_rate"])
        self.assertTrue(cache.predict_next(1, 0))


if __name__ == "__main__":
    unittest.main()
