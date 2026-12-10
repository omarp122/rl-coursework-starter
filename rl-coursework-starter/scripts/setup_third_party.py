"""Fetch the original authors' code at the exact commit this project builds on.

    python scripts/setup_third_party.py

Clones https://github.com/Berken-demirel/AdaptiveSampling-DRL into third_party/AdaptiveSampling-DRL and checks out
the pinned commit. The repository has no licence file, so it is not redistributed here or in the supplementary zip:
third_party/ is in .gitignore and this script recreates it. Needs git on the PATH.
"""
import subprocess
import sys
from pathlib import Path

URL = "https://github.com/Berken-demirel/AdaptiveSampling-DRL.git"
COMMIT = "ef5c35c97e3470705cb898125082e0ee00e9e277"  # last commit on main, 21 Jan 2023
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "third_party" / "AdaptiveSampling-DRL"


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main():
    if not DEST.exists():
        DEST.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {URL} ...")
        git("clone", URL, str(DEST))
    git("checkout", "--quiet", COMMIT, cwd=DEST)
    head = git("rev-parse", "HEAD", cwd=DEST)
    if head != COMMIT:
        sys.exit(f"expected commit {COMMIT}, found {head}")
    print(f"third_party/AdaptiveSampling-DRL is at commit {head}")


if __name__ == "__main__":
    main()
