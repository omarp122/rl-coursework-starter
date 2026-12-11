"""Pilot run: train the authors' adaptive classifier for up to 150 epochs (seed 0) and log validation F1 per epoch.

Right-click this file in PyCharm -> Run. Expect several hours on a laptop CPU; leave the computer on and plugged in.
Results go to results/raw/pilot-adaptive-seed0/ (progress.csv is updated every epoch, so you can push it at any time).
If the run stops part-way (sleep, crash, closing PyCharm), run this file again: it continues from the last
finished epoch, using the checkpoint saved in results/raw/pilot-adaptive-seed0/checkpoint/.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.exit(subprocess.run([sys.executable, str(ROOT / "scripts" / "run_all.py"), "--seeds", "0",
                         "--configs", str(ROOT / "configs" / "pilot_adaptive.yaml")]).returncode)
