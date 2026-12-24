import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import adaptive_plan


class AdaptivePlanTest(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(adaptive_plan.tier_for_ram(8)["tier"], "tiny-8gb")
        self.assertEqual(adaptive_plan.tier_for_ram(16)["tier"], "laptop-16gb")
        self.assertEqual(adaptive_plan.tier_for_ram(32)["tier"], "creator-32gb")
        self.assertEqual(adaptive_plan.tier_for_ram(128)["tier"], "server-128gb-plus")

    def test_storage_modes(self):
        self.assertEqual(adaptive_plan.storage_strategy(10, 100, 100)["mode"], "local-ssd")
        self.assertEqual(
            adaptive_plan.storage_strategy(500, 100, 100)["mode"],
            "network-cold-tier",
        )

    def test_remote_url(self):
        url = adaptive_plan.hf_resolve_url("org/repo", "model Q4.gguf")
        self.assertIn("org/repo/resolve/main/model%20Q4.gguf", url)


if __name__ == "__main__":
    unittest.main()
