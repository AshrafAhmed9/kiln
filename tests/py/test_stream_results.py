"""Check archived measurements and report tables without loading GPU models."""

from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("study", ["paired", "documents"])
def test_archived_stream_results(study):
    folder = ROOT / "bench" / study
    output = subprocess.check_output([sys.executable, str(folder / "analyze.py")], text=True)
    if study == "documents":
        assert output.strip() in (folder / "README.md").read_text()
