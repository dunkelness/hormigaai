import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hormiga


class HormigaBootstrapTest(unittest.TestCase):
    def test_fit_and_score_for_16gb_mac(self):
        hw = hormiga.Hardware(
            os="Darwin test",
            machine="arm64",
            cpu="Apple M1",
            cpu_cores=8,
            ram_gb=16,
            disk_free_gb=100,
            apple_silicon=True,
            mlx_available=False,
            metal_available=True,
            nvidia=[],
            backend="metal",
            usable_memory_gb=11.52,
        )
        candidates = hormiga.collect_candidates(hw, None, offline=True)
        self.assertEqual(candidates[0]["name"], "DeepSeek-V2-Lite-Chat Q4_K_M")
        self.assertIn("fits", candidates[0]["fit"])
        self.assertGreater(candidates[0]["score"], candidates[-1]["score"])


if __name__ == "__main__":
    unittest.main()
