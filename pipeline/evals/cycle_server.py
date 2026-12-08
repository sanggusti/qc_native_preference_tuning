"""Cycle one Modal vLLM server to a new checkpoint (vertical slice wrapper).

Stop-before-redeploy is load-bearing: Modal deploy does not refresh warm
containers, so redeploying a new SERVE_MODEL_ID over a live app keeps
serving the old checkpoint. Every cycle polls /v1/models until the exact
served id matches, then writes the endpoints map run_cells consumes.
Pure builders stay testable with no Modal dependency.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_NAME = "qc-native-preference-eval"
SERVE_MODULE = "pipeline/evals/serve_modal.py"
DEFAULT_SERVICE = "qwenprobe"


def build_stop_command(app_name: str = APP_NAME) -> list[str]:
    """Stop the live app so the next deploy starts cold."""
    return ["modal", "app", "stop", app_name, "--yes"]


def build_deploy_command(
    model_id: str, gpu: str | None = None, module: str = SERVE_MODULE
) -> tuple[list[str], dict[str, str]]:
    """Deploy argv plus the env baking the checkpoint into the image."""
    env = {
        "QC_SERVE_MODEL_ID": model_id,
        # Modal retired image builder 2024.10 (deploy fails without
        # this once the image cache misses; 2026-12-08).
        "MODAL_IMAGE_BUILDER_VERSION": "2025.06",
    }
    if gpu:
        env["QC_SERVE_GPU"] = gpu
    return ["modal", "deploy", module], env


def stop_quiet_if_stopped() -> None:
    """Stop the app, tolerating the already-stopped state."""
    try:
        run_command(build_stop_command())
    except RuntimeError as exc:
        if "already stopped" not in str(exc):
            raise
        print("app already stopped; deploying cold")


def served_model_id(models_payload: dict[str, Any]) -> str | None:
    """First model id from a /v1/models payload (None when empty/malformed)."""
    data = models_payload.get("data") or []
    if not data or not isinstance(data[0], dict) or "id" not in data[0]:
        return None
    return str(data[0]["id"])


def normalize_base_url(base_url: str) -> str:
    """Require the /v1 suffix the poll and the endpoints map both assume."""
    cleaned = base_url.rstrip("/")
    if not cleaned.endswith("/v1"):
        raise ValueError(
            f"base_url must end in /v1 (got {base_url!r}); "
            "the poll appends /models and run_cells appends chat paths"
        )
    return cleaned


def poll_served_model(
    expected_id: str,
    fetch: Callable[[], dict[str, Any]],
    timeout_seconds: float = 1800,
    interval_seconds: float = 15,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Poll until the endpoint serves exactly expected_id (raises on timeout)."""
    started = time.monotonic()
    while True:
        try:
            served = served_model_id(fetch())
        except Exception:  # noqa: BLE001 - cold endpoint, keep polling
            served = None
        if served == expected_id:
            return served
        if time.monotonic() - started >= timeout_seconds:
            raise TimeoutError(
                f"endpoint still serves {served!r} after {timeout_seconds}s, "
                f"expected {expected_id!r}"
            )
        sleep(interval_seconds)


def endpoints_entry(
    served_name: str, base_url: str, service: str = DEFAULT_SERVICE
) -> dict[str, str]:
    """One run_cells endpoint entry for a served checkpoint."""
    return {
        "api_model": f"openai-api/{service}/{served_name}",
        "base_url": base_url,
    }


def write_endpoints_json(
    path: str | Path, mapping: dict[str, dict[str, str]]
) -> Path:
    """Merge entries into the {planner model: entry} map run_cells reads.

    Cycles accumulate: each checkpoint adds its entry without wiping
    earlier ones, so one file can cover a multi-model sweep.
    """
    import json

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, str]] = {}
    if out.exists():
        merged.update(json.loads(out.read_text(encoding="utf-8")))
    merged.update(mapping)
    out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return out


def run_command(argv: list[str], extra_env: dict[str, str] | None = None) -> str:
    """Run one command, returning stdout (raises on failure)."""
    import os
    import subprocess

    env = None
    if extra_env:
        env = dict(os.environ)
        env.update(extra_env)
    completed = subprocess.run(
        argv, capture_output=True, text=True, check=False, env=env
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{' '.join(argv)} failed: {completed.stderr[-2000:]}")
    return completed.stdout


ATTEMPT_TIMEOUT_SECONDS = 60


def cycle(
    model_id: str,
    base_url: str,
    planner_model: str,
    endpoints_path: str | Path,
    gpu: str | None = None,
    timeout_seconds: float = 1800,
    service: str = DEFAULT_SERVICE,
) -> dict[str, str]:
    """Stop, redeploy on model_id, poll identity, merge the endpoints map."""
    import urllib.request

    url = normalize_base_url(base_url)
    print(f"stop: {' '.join(build_stop_command())}")
    stop_quiet_if_stopped()
    argv, env = build_deploy_command(model_id, gpu)
    print(f"deploy: QC_SERVE_MODEL_ID={model_id} {' '.join(argv)}")
    run_command(argv, env)

    def fetch() -> dict[str, Any]:
        import json

        with urllib.request.urlopen(
            url + "/models", timeout=ATTEMPT_TIMEOUT_SECONDS
        ) as handle:
            return json.load(handle)

    served = poll_served_model(model_id, fetch, timeout_seconds)
    print(f"serving: {served}")
    entry = endpoints_entry(model_id, url, service)
    write_endpoints_json(endpoints_path, {planner_model: entry})
    print(f"endpoints: {endpoints_path}")
    return entry


def main(argv: list[str] | None = None) -> None:
    """CLI: cycle the server and write endpoints for one planner model."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, help="checkpoint to serve")
    parser.add_argument("--base-url", required=True, help="deployed /v1 base URL")
    parser.add_argument("--planner-model", required=True, help="planner model key")
    parser.add_argument("--endpoints-json", required=True, help="map output path")
    parser.add_argument("--gpu", default=None, help="QC_SERVE_GPU override")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--service", default=DEFAULT_SERVICE,
                        help="Inspect openai-api service name for the entry")
    args = parser.parse_args(argv)
    cycle(
        args.model_id, args.base_url, args.planner_model,
        args.endpoints_json, args.gpu, args.timeout, args.service,
    )


if __name__ == "__main__":
    main()
