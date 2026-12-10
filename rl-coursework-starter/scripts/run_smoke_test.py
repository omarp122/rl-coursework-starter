"""One-minute check that the classifier pipeline works on this computer (3 epochs on 10,000 beats).

Right-click this file in PyCharm -> Run. It should end with "Smoke test passed".
Nothing is kept: the run goes to a temporary folder.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with tempfile.TemporaryDirectory() as tmp:
    result = subprocess.run([sys.executable, str(ROOT / "src" / "run_experiment.py"),
                             "--config", str(ROOT / "configs" / "smoke_adaptive.yaml"), "--seed", "0", "--out", tmp])
print("\nSmoke test passed" if result.returncode == 0 else "\nSmoke test FAILED: copy the red text above into the chat")
sys.exit(result.returncode)
