import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import model_analysis
import web_console
from test_inspect_gguf import make_synthetic_gguf


class ModelAnalysisTest(unittest.TestCase):
    def test_analysis_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "synthetic.gguf"
            make_synthetic_gguf(model)
            result = model_analysis.analyze_model(model, target_ram_gb=8)
            analysis = result["analysis"]
            self.assertEqual(analysis["moe_layers"], [1])
            self.assertEqual(analysis["expert_slices"], 2)
            self.assertGreater(analysis["resident_base_bytes"], 0)

            cache = Path(tmp) / "expert-cache.hcache"
            manifest = model_analysis.build_expert_cache(model, cache)
            self.assertTrue(cache.exists())
            self.assertEqual(len(manifest["experts"]), 2)
            self.assertEqual(cache.read_bytes()[:8], model_analysis.MAGIC)

    def test_web_chat_tools(self):
        self.assertEqual(web_console.chat("hardware")["tool"], "hardware")
        self.assertEqual(web_console.chat("hello")["tool"], "hello-project")


if __name__ == "__main__":
    unittest.main()
