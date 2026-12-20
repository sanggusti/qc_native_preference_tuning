"""Serve one checkpoint per vLLM server on Modal (issue #55).

Pure builders (command, endpoint resolution) are tested with no Modal
dependency; the app definition below them follows the standard Modal
vLLM pattern and is exercised at deploy time, not in unit tests.
"""

import os
import sys
from pathlib import Path


def _project_root_for(module_file: str | Path) -> Path:
    """Repo root for local imports; the mount dir when Modal flattens the file."""
    resolved = Path(module_file).resolve()
    return resolved.parents[2] if len(resolved.parents) > 2 else resolved.parent


PROJECT_ROOT = _project_root_for(__file__)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

DEFAULT_GPU = "A10G"  # fits 3-4B instruct models with KV cache; size up per model


def resolve_gpu(default: str = DEFAULT_GPU) -> str:
    """Deploy GPU: QC_SERVE_GPU override or the default (issue #199)."""
    return os.environ.get("QC_SERVE_GPU", default)


def resolve_extra_args(env: str | None = None) -> tuple[str, ...]:
    """Extra vLLM server args from QC_SERVE_EXTRA_ARGS (space-separated).

    Deploys that need quantization or model-specific flags (e.g. FP8 on a
    24B judge) pass them here instead of hardcoding flags per model.
    """
    import shlex

    raw = env if env is not None else os.environ.get("QC_SERVE_EXTRA_ARGS", "")
    return tuple(shlex.split(raw))


GPU = resolve_gpu()
# One server lives for all of its checkpoint's cells: the 18-cell base sweep
# calibrates to ~3.5h at 60/min, so 6h bounds cost at ~$3.60 worst case.
TIMEOUT_SECONDS = 21600
SERVER_PORT = 8000


def build_vllm_command(
    model_id: str, port: int = SERVER_PORT, extra_args: tuple[str, ...] = ()
) -> list[str]:
    """vLLM OpenAI-compatible server command for one checkpoint."""
    return [
        "vllm", "serve", model_id,
        "--host", "0.0.0.0", "--port", str(port),
        "--trust-remote-code",
        # Cap context far above any prompt plus the pinned 2048 output
        # tokens: gemma-3 advertises 128k, whose KV cache does not fit A10G.
        "--max-model-len", "8192",
        *extra_args,
    ]


def resolve_endpoint(
    model_ref: str, endpoints: dict[str, dict[str, str]], provider: str = "openai-api"
) -> dict[str, str]:
    """Resolve {base_url, model_arg} for a model ref from the endpoints map.

    A single-entry map serves as the default for every model (base and
    finetuned share one harness); otherwise the ref must match exactly.
    """
    if model_ref in endpoints:
        entry = endpoints[model_ref]
    elif len(endpoints) == 1:
        entry = next(iter(endpoints.values()))
    else:
        raise ValueError(f"no endpoint for model {model_ref!r} in {sorted(endpoints)}")
    return {
        "base_url": entry["base_url"],
        "model_arg": f"{provider}/{entry.get('served_name', model_ref)}",
    }


if modal is not None:
    # One server per checkpoint: the model id is baked into the image env at
    # deploy time (QC_SERVE_MODEL_ID locally), so the endpoint URL needs no
    # parameters. Query-bound class parameters were tried first and dropped:
    # OpenAI-compatible clients concatenate base_url + path, which corrupts
    # a ?model_id= query into the model name (seen live).
    app = modal.App(name="qc-native-preference-eval")
    # CUDA devel base (nvcc present: 0.33.0's JIT fails without it) with a
    # cleared entrypoint (vllm-openai's ENTRYPOINT swallows Modal's runtime;
    # both seen live). 0.8.5 cannot load gemma-3 checkpoints (rope_scaling).
    vllm_image = (
        modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install("vllm==0.33.0", "huggingface_hub")
        .env({
            "SERVE_MODEL_ID": os.environ.get("QC_SERVE_MODEL_ID", "google/gemma-3-4b-it"),
            "SERVE_EXTRA_ARGS": os.environ.get("QC_SERVE_EXTRA_ARGS", ""),
        })
    )

    @app.cls(
        image=vllm_image,
        gpu=GPU,
        timeout=TIMEOUT_SECONDS,
        # Hard cap: concurrent requests at a cold endpoint otherwise scale
        # GPU containers toward the workspace limit instead of queueing (#137).
        max_containers=1,
        secrets=[modal.Secret.from_name("huggingface")],
    )
    @modal.concurrent(max_inputs=100)
    class VLLMServer:
        """One OpenAI-compatible endpoint per checkpoint (deploy per model)."""

        @modal.web_server(port=SERVER_PORT, startup_timeout=1800)
        def serve(self) -> None:
            import subprocess

            subprocess.Popen(
                build_vllm_command(
                    os.environ["SERVE_MODEL_ID"],
                    SERVER_PORT,
                    resolve_extra_args(os.environ.get("SERVE_EXTRA_ARGS", "")),
                )
            )

    def tunnel_url(app_name: str = "qc-native-preference-eval") -> str:
        """Look up the deployed tunnel URL for the checkpoint's server."""
        cls = modal.Cls.from_name(app_name, "VLLMServer")
        return str(cls().serve.get_web_url())
