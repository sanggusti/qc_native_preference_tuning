"""No-network tests for the preference backend: recipes, mapping, naming."""

import pytest

from pipeline.training import preference_finetune as pref
from pipeline.training.preference_finetune import (
    check_pairs_coverage,
    check_pairs_language,
    format_pref_prompt,
    map_trainer_args,
    parse_target_modules,
    require_method_hyperparams,
    resolve_pairs_repo,
    run_name_for,
    validate_coverage_floor,
    validate_pairs_schema,
    warmup_steps_for,
)


def _methods():
    return {
        "kto": {
            "learning_rate": 5e-7,
            "n_epochs": 1,
            "beta": 0.1,
            "loss_type": "kto",
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "max_length": 3072,
            "truncation_mode": "keep_end",
        },
        "dpo_discopop": {
            "learning_rate": 5e-7,
            "n_epochs": 1,
            "beta": 0.1,
            "loss_types": ["discopop", "sft"],
            "loss_weights": [1.0, 1.0],
            "discopop_tau": 0.05,
            "per_device_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "max_length": 3072,
            "truncation_mode": "keep_end",
        },
        "dpo_sigmoid": {
            "learning_rate": 5e-7,
            "n_epochs": 1,
            "beta": 0.1,
            "loss_types": ["sigmoid"],
            "per_device_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "max_length": 3072,
            "truncation_mode": "keep_end",
        },
    }


def _lora():
    return {
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_trainable_modules": "all-linear",
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "max_grad_norm": 1.0,
        "weight_decay": 0.0,
    }


def test_require_method_hyperparams_accepts_all_methods():
    for method in ("kto", "dpo_discopop", "dpo_sigmoid"):
        assert require_method_hyperparams(_methods(), method)["beta"] == 0.1


def test_require_method_hyperparams_refuses_unknown_null_partial():
    with pytest.raises(ValueError, match="unknown preference method"):
        require_method_hyperparams(_methods(), "orpo")
    with pytest.raises(ValueError, match="null"):
        require_method_hyperparams(None, "kto")
    with pytest.raises(ValueError, match="lacks required"):
        require_method_hyperparams({}, "kto")
    partial = _methods()
    del partial["kto"]["beta"]
    with pytest.raises(ValueError, match="beta"):
        require_method_hyperparams(partial, "kto")
    partial = _methods()
    del partial["kto"]["loss_type"]
    with pytest.raises(ValueError, match="loss_type"):
        require_method_hyperparams(partial, "kto")


def test_require_method_hyperparams_validates_dpo_losses():
    bad = _methods()
    bad["dpo_discopop"]["loss_weights"] = [1.0]
    with pytest.raises(ValueError, match="must match"):
        require_method_hyperparams(bad, "dpo_discopop")
    bad = _methods()
    del bad["dpo_discopop"]["discopop_tau"]
    with pytest.raises(ValueError, match="discopop_tau"):
        require_method_hyperparams(bad, "dpo_discopop")
    bad = _methods()
    bad["dpo_sigmoid"]["loss_types"] = []
    with pytest.raises(ValueError, match="loss_types"):
        require_method_hyperparams(bad, "dpo_sigmoid")


def test_format_pref_prompt_renders_without_completion():
    assert format_pref_prompt("I", "Q") == "I\n\nQ"


def test_validate_pairs_schema():
    validate_pairs_schema(["id", "language", "chosen", "rejected", "target"])
    with pytest.raises(ValueError, match="rejected"):
        validate_pairs_schema(["id", "language", "chosen"])


def test_check_pairs_coverage_floor():
    assert check_pairs_coverage(["a", "b"], {"a", "b"}) == 1.0
    assert check_pairs_coverage(["a", "b"], {"a"}, 0.5) == 0.5
    with pytest.raises(ValueError, match="0.500.*below min_coverage 0.9"):
        check_pairs_coverage(["a", "b"], {"a"}, 0.9)


def test_check_pairs_language_refuses_wrong_sidecar():
    check_pairs_language("min", ["min", "min"])
    with pytest.raises(ValueError, match="mixes languages"):
        check_pairs_language("min", ["min", "jv"])


def test_resolve_pairs_repo_explicit_and_default():
    assert resolve_pairs_repo("x/y", "sanggusti/gsm8k-min") == "x/y"
    assert (
        resolve_pairs_repo(None, "sanggusti/gsm8k-min")
        == "sanggusti/gsm8k-min-rft-pairs"
    )


def test_map_trainer_args_merges_lora_and_method():
    args = map_trainer_args(_lora(), _methods()["dpo_discopop"], 47)
    assert args["learning_rate"] == 5e-7 and args["seed"] == 47
    assert args["lora_r"] == 16 and args["loss_types"] == ["discopop", "sft"]
    assert args["loss_weights"] == [1.0, 1.0] and args["discopop_tau"] == 0.05
    assert args["loss_type"] is None and args["max_rows"] is None
    args = map_trainer_args(_lora(), _methods()["kto"], 47, max_rows=50, epochs=2,
                            learning_rate_override=1e-6)
    assert args["learning_rate"] == 1e-6 and args["num_train_epochs"] == 2.0
    assert args["max_rows"] == 50 and args["loss_type"] == "kto"
    assert args["loss_types"] is None and args["discopop_tau"] is None


def test_warmup_steps_for_uses_effective_batch():
    assert warmup_steps_for(0.1, 100, 10, 1) == 1
    assert warmup_steps_for(0.03, 400, 4, 1) == 3


def test_parse_target_modules_and_run_name():
    assert parse_target_modules("all-linear") == "all-linear"
    assert parse_target_modules("q_proj, v_proj") == ["q_proj", "v_proj"]
    assert run_name_for("gsm8k", "min", "primary", 1, "kto") == \
        "finetune-gsm8k-min-primary-r1-pref-kto"


def test_validate_coverage_floor_matches_sft_rule():
    assert validate_coverage_floor(1.0, False) == 1.0
    assert validate_coverage_floor(0.3, True) == 0.3
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        validate_coverage_floor(0.0, True)
    with pytest.raises(ValueError, match="deviation_note"):
        validate_coverage_floor(0.9, False)


def test_remote_function_references_no_pipeline_modules():
    import ast

    source = (pref.PROJECT_ROOT / "pipeline/training/preference_finetune.py").read_text()
    tree = ast.parse(source)
    remote = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "train_preference"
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
