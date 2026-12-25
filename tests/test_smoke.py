"""End-to-end checks using only generated synthetic images."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

class SmokeTests(unittest.TestCase):
    def test_saved_model_and_prediction(self):
        output = ROOT / "artifacts/smoke"
        self.assertTrue((output / "classifier.keras").is_file())
        meta = json.loads((output / "metadata.json").read_text())
        self.assertEqual(meta["classes"], ["circles", "squares"])
        self.assertIn("synthetic smoke", meta["scope"])
        self.assertTrue((output / "training_curves.png").read_bytes().startswith(b"\x89PNG"))
        image = ROOT / "artifacts/smoke_examples/circles/000.png"
        proc = subprocess.run([sys.executable, str(ROOT / "predict.py"), str(image),
                               "--model-dir", str(output)], check=True, capture_output=True, text=True)
        predictions = json.loads(proc.stdout)
        self.assertIn(predictions[0]["label"], meta["classes"])
        self.assertTrue(0.5 <= predictions[0]["model_score"] <= 1.0)

if __name__ == "__main__":
    unittest.main()
