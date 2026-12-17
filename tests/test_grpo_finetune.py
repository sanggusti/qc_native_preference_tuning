"""No-network tests for GRPO-lite: verifier predicate, args, remote guards."""

import json

import pytest

from pipeline.training import grpo_finetune as grpo


def test_reward_match_plain_and_locale_numerals():
    assert grpo.reward_match("... so the answer is 42", "42")
    assert not grpo.reward_match("... so the answer is 43", "42")
    assert not grpo.reward_match("no number here", "42")
    assert not grpo.reward_match("", "42")
    # Trailing punctuation after the number still matches.
    assert grpo.reward_match("Jawabannya adalah 120.", "120")
    # End means the last number-word scanning back, not the last token.
    assert grpo.reward_match("result 10 and 20", "20")
    assert not grpo.reward_match("result 10 and 20", "10")
    assert grpo.reward_match("ANSWER: 2 2/3", "2")
    # Indonesian thousands period with an integer target.
    assert grpo.reward_match("totalnya 1.500 rupiah", "1500")
    assert not grpo.reward_match("totalnya 1.500 rupiah", "15")
    # Decimal comma with a fractional target.
    assert grpo.reward_match("hasilnya 2,5", "2.5")
    # Guarded thousands rule leaves decimals alone (eval parity).
    assert not grpo.reward_match("value 3.14159", "314159")
    assert grpo.reward_match("value 314159", "314159")
    # Non-numeric target falls through to text endswith (eval parity).
    assert grpo.reward_match("ends with abc", "abc")
    assert not grpo.reward_match("ends with abd", "abc")


def test_reward_agrees_with_pairs_labels():
    """Parity proof: chosen scores 1 and rejected 0 on every committed row.

    The pairs sidecars were labeled by the eval's own trace_correct, so
    full agreement means the vendored verifier equals the eval predicate.
    """
    checked = 0
    paths = sorted(grpo.PROJECT_ROOT.glob("data/rft/*-rft-pairs.jsonl"))
    if not paths:
        pytest.skip("no local RFT pairs sidecars (git-ignored sampling output)")
    for path in paths:
        # Split on \n only: splitlines() also splits U+2028/U+2029, which
        # occur inside model text (bjn pairs row gsm8k-train-00271).
        for line in path.read_text().split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            target = row["target"]
            assert grpo.reward_match(row["chosen"], target), (path.name, row["id"], "chosen")
            assert not grpo.reward_match(row["rejected"], target), (path.name, row["id"], "rejected")
            checked += 1
    assert checked > 1000, f"expected all pairs rows, got {checked}"


def test_map_trainer_args_pilot_recipe():
    lora = {
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "lora_trainable_modules": "all-linear", "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03, "max_grad_norm": 1.0, "weight_decay": 0.0,
    }
    recipe = {
        "num_generations": 8, "temperature": 0.8, "beta": 0.0,
        "learning_rate": 5e-6, "n_epochs": 1, "per_device_batch_size": 16,
        "max_completion_length": 2048,
    }
    args = grpo.map_trainer_args(lora, recipe, 11, max_rows=32)
    assert args["num_generations"] == 8
    assert args["beta"] == 0.0
    assert args["seed"] == 11
    assert args["max_rows"] == 32
    assert args["lora_r"] == 16


def test_timeout_fits_stage2_dose():
    # 83 steps x 166s/step (stage-1 measured) + startup must fit.
    assert grpo.GRPO_TIMEOUT_SECONDS >= 83 * 166 + 1800


def test_batch_must_be_divisible_by_generations():
    assert grpo.prompts_per_step(32, 8) == 4
    assert grpo.prompts_per_step(16, 8) == 2
    with pytest.raises(ValueError, match="must be divisible"):
        grpo.prompts_per_step(4, 8)


def test_validate_grpo_schema_and_coverage():
    grpo.validate_grpo_schema(["id", "language", "target", "chosen"])
    with pytest.raises(ValueError, match="required columns"):
        grpo.validate_grpo_schema(["id", "language"])
    assert grpo.check_grpo_coverage(["a", "b"], {"a", "b"}, 0.3) == 1.0
    with pytest.raises(ValueError, match="below min_coverage"):
        grpo.check_grpo_coverage(["a", "b"], {"a"}, 0.9)
    grpo.check_grpo_language("min", ["min", "min"])
    with pytest.raises(ValueError, match="mixes languages"):
        grpo.check_grpo_language("min", ["min", "id"])


def test_resolve_pairs_repo_default_and_blank():
    assert grpo.resolve_pairs_repo(None, "sanggusti/gsm8k-min") == "sanggusti/gsm8k-min-rft-pairs"
    assert grpo.resolve_pairs_repo("x/y", "sanggusti/gsm8k-min") == "x/y"
    with pytest.raises(ValueError, match="blank"):
        grpo.resolve_pairs_repo("  ", "sanggusti/gsm8k-min")


def test_remote_function_references_no_pipeline_modules():
    import ast

    source = (grpo.PROJECT_ROOT / "pipeline/training/grpo_finetune.py").read_text()
    tree = ast.parse(source)
    remote = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "train_grpo"
    )
    imports = [
        node for node in ast.walk(remote)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert imports, "expected lazy heavy imports inside the remote function"
    for node in imports:
        modules = (
            [node.module] if isinstance(node, ast.ImportFrom)
            else [alias.name for alias in node.names]
        )
        for module in modules:
            assert module is not None and not module.startswith("pipeline"), module
    names = {
        node.id for node in ast.walk(remote) if isinstance(node, ast.Name)
    }
    assert "sft_finetune" not in names
    assert "preference_finetune" not in names


def test_remote_function_disables_vllm():
    import ast

    source = (grpo.PROJECT_ROOT / "pipeline/training/grpo_finetune.py").read_text()
    tree = ast.parse(source)
    remote = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "train_grpo"
    )
    keywords = {
        cast.value.value
        for node in ast.walk(remote)
        if isinstance(node, ast.Call)
        for cast in node.keywords
        if cast.arg == "use_vllm" and isinstance(cast.value, ast.Constant)
    }
    assert keywords == {False}, keywords
