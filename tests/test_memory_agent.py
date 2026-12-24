import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import agent_harness
import memory_policy


class MemoryAgentTest(unittest.TestCase):
    def test_ram_reserved_for_context_and_ops(self):
        policy = memory_policy.automatic_policy(ram_gb=16, disk_free_gb=60, model_gb=400)
        self.assertEqual(policy["storage_mode"], "ssd-cache-plus-cdn")
        self.assertLess(policy["ram_budget_gb"]["hot_weights_cap"], 16)
        self.assertGreater(policy["ram_budget_gb"]["context_kv_reserve"], 0)

    def test_agent_harness_creates_and_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = agent_harness.demo(Path(tmp))
            self.assertTrue(report["ok"])


if __name__ == "__main__":
    unittest.main()
