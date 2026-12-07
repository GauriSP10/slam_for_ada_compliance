"""Run before anything else: make the package importable and, on a fresh clone, put the sample frames in place."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = Path(__file__).resolve().parent / "sample_data"

sys.path.insert(0, str(ROOT / "src"))


def install_sample_data() -> None:
    """Does nothing where the real frame cache exists, so local data is never overwritten."""
    cache, bags = ROOT / "data" / "cache", ROOT / "data" / "raw" / "bags"
    if (cache / "floor.json").exists():
        return
    shutil.copytree(SAMPLE, cache, dirs_exist_ok=True)
    # Annotations name recordings by file, so empty stand-ins are enough; the recordings themselves are never read.
    bags.mkdir(parents=True, exist_ok=True)
    for frames in (SAMPLE / "frames").iterdir():
        if json.loads((frames / "index.json").read_text(encoding="utf-8")):
            (bags / f"{frames.name}.bag").touch()


install_sample_data()
