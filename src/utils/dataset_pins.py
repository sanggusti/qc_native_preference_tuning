"""Hub revision pins for sweep datasets (issue #180).

Inspect's hf_dataset snapshots Hub rows to its own disk cache on first read
and never revalidates without a revision pin: the pro1 v2 republish evaluated
as v1 and burned a 9-cell sweep. Every push records the per-split commit SHA
here; the planner threads it into the eval task as dataset_revision; a live
sweep refuses to run when a pin is missing or behind Hub HEAD.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_PINS_PATH = PROJECT_ROOT / "data" / "dataset_revisions.json"


def load_pins(path: str | Path = DEFAULT_PINS_PATH) -> dict[str, dict[str, str]]:
    """Pinned {repo: {split: sha}} (empty when the file does not exist yet)."""
    target = Path(path)
    if not target.exists():
        return {}
    with open(target, encoding="utf-8") as handle:
        return json.load(handle)


def save_pins(pins: dict[str, dict[str, str]], path: str | Path = DEFAULT_PINS_PATH) -> Path:
    """Persist pins sorted by repo for stable diffs."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ordered = {repo: pins[repo] for repo in sorted(pins)}
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(ordered, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return target


def record_pin(
    pins: dict[str, dict[str, str]], repo: str, split: str, sha: str
) -> dict[str, dict[str, str]]:
    """Upsert one per-split SHA (mutates and returns the mapping)."""
    pins.setdefault(repo, {})[split] = sha
    return pins


def revision_for(
    pins: dict[str, dict[str, str]], repo: str, split: str = "test"
) -> str | None:
    """Pinned SHA for a repo split, or None when unpinned."""
    return pins.get(repo, {}).get(split)


def hub_sha(repo: str) -> str:
    """Live HEAD commit SHA of a Hub dataset repo."""
    from huggingface_hub import dataset_info

    return str(dataset_info(repo).sha)


def check_pins_current(
    repos: list[str],
    pins: dict[str, dict[str, str]],
    split: str = "test",
    resolve: Callable[[str], str] = hub_sha,
) -> dict[str, str]:
    """Resolved {repo: sha} for a sweep, failing loudly on missing or stale pins.

    A republish without a pin update must never silently stale-read: re-run the
    derive/translate push (which records the new SHA) and commit the pins file.
    """
    missing = [repo for repo in repos if revision_for(pins, repo, split) is None]
    if missing:
        raise ValueError(
            f"no {split}-split pin for {missing}; re-run the derive/translate push "
            "to record it (src/utils/dataset_pins.py)"
        )
    stale = {}
    for repo in repos:
        head = resolve(repo)
        if head != pins[repo][split]:
            stale[repo] = {"pinned": pins[repo][split], "head": head}
    if stale:
        detail = ", ".join(
            f"{repo} pinned={info['pinned'][:8]} head={info['head'][:8]}"
            for repo, info in sorted(stale.items())
        )
        raise ValueError(
            f"Hub republish without pin update: {detail}; re-run the "
            "derive/translate push to record the new SHAs"
        )
    return {repo: str(pins[repo][split]) for repo in repos}


def check_revision_current(
    repo: str, revision: str, resolve: Callable[[str], str] = hub_sha
) -> str:
    """Hub HEAD for a repo, failing loudly when it moved past the pinned revision.

    A pasted plan command bakes its SHA, so a republish would otherwise evaluate
    the old snapshot without a word. Returns HEAD for the log record.
    """
    head = resolve(repo)
    if head != revision:
        raise ValueError(
            f"{repo} republished without pin update: pinned={revision[:8]} "
            f"head={head[:8]}; re-run the derive/translate push, or pass "
            "-T require_current_revision=false to evaluate the old snapshot on purpose"
        )
    return head


def record_live_pin(
    repo: str,
    split: str,
    path: str | Path = DEFAULT_PINS_PATH,
    resolve: Callable[[str], str] = hub_sha,
) -> str:
    """Resolve HEAD and persist one pin; returns the recorded SHA."""
    pins = load_pins(path)
    sha = resolve(repo)
    save_pins(record_pin(pins, repo, split, sha), path)
    return sha


def sweep_repos(cells: list[dict[str, Any]]) -> list[str]:
    """Unique eval repos a sweep reads (the pins it needs)."""
    return sorted({cell["eval_dataset"] for cell in cells if cell.get("eval_dataset")})
