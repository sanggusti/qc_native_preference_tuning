"""Audit-trail regression test for the S01 pre-registration record (#109)."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ROOT / "docs" / "experiments.md"
METHODOLOGY = ROOT / "docs" / "methodology.md"
DATASETS = ROOT / "docs" / "datasets.md"


def test_prereg_hash_is_recorded_and_resolves():
    row = next(
        line
        for line in EXPERIMENTS.read_text().splitlines()
        if line.startswith("| S01 |")
    )
    match = re.search(r"\b[0-9a-f]{40}\b", row)
    assert match, "S01 pre-registration cell must hold a full commit hash"
    out = subprocess.run(
        ["git", "cat-file", "-t", match.group(0)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "commit"


def test_methodology_carries_freeze_banner():
    assert "> Frozen for S01 at commit" in METHODOLOGY.read_text()


def test_issue109_amendments_present():
    text = EXPERIMENTS.read_text()
    assert "truncated-reference bars" in text
    assert "Primary family (10.3) is 15 contrasts" in text
    assert "takes s_r as a fraction (points divided by 100)" in text


def test_incident6_points_at_amendment():
    text = DATASETS.read_text()
    assert "converted to an amendment" in text
    assert "bjn 0.42 (430/1012)" in text
