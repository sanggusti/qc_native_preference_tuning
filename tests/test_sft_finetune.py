"""No-network tests for the SFT backend: mapping, seeds, naming."""

import json

import pytest

from pipeline.training.sft_finetune import (
    check_backend_slug,
    check_solutions_coverage,
    check_solutions_language,
    format_example,
    format_sft_example,
    format_sft_solution,
    get_with_spend,
    map_trainer_args,
    parse_target_modules,
    require_deviation_hub_id,
    require_pinned_hyperparams,
    resolve_sft_hyperparams,
    resolve_solutions_repo,
    resolve_train_repo,
    run_name_for,
    scheduler_deviations,
    select_seed,
    solutions_coverage_gaps,
    validate_coverage_floor,
    warmup_steps_for,
    write_call_handle,
)


def _hyperparams():
    return {
        "learning_rate": 0.0002,
        "n_epochs": 3,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lora_trainable_modules": "q_proj,v_proj",
        "batch_size": 4,
        "train_on_inputs": True,
        "lr_scheduler_type": "cosine",
        "min_lr_ratio": 0.0,
        "scheduler_num_cycles": 0.5,
        "warmup_ratio": 0.03,
        "max_grad_norm": 1.0,
        "weight_decay": 0.01,
    }


def test_select_seed_one_based_with_bounds_check():
    assert select_seed([11, 22, 33], 1) == 11
    assert select_seed([11, 22, 33], 3) == 33
    with pytest.raises(ValueError, match="out of range"):
        select_seed([11, 22, 33], 0)
    with pytest.raises(ValueError, match="out of range"):
        select_seed([11, 22, 33], 4)


def test_require_pinned_hyperparams_refuses_null_and_partial():
    with pytest.raises(ValueError, match="null"):
        require_pinned_hyperparams(None)
    partial = dict(_hyperparams())
    del partial["lora_alpha"]
    with pytest.raises(ValueError, match="lora_alpha"):
        require_pinned_hyperparams(partial)
    assert require_pinned_hyperparams(_hyperparams())["lora_r"] == 8


def test_resolve_sft_hyperparams_prefers_mapping_falls_back_to_managed():
    direct = {"sft": {"hyperparams": _hyperparams()}, "autoscientist": {"hyperparams": None}}
    assert resolve_sft_hyperparams(direct)["lora_r"] == 8
    copied = {
        "sft": {"hyperparams": "from_autoscientist"},
        "autoscientist": {"hyperparams": _hyperparams()},
    }
    assert resolve_sft_hyperparams(copied)["lora_r"] == 8
    empty = {
        "sft": {"hyperparams": "from_autoscientist"},
        "autoscientist": {"hyperparams": None},
    }
    with pytest.raises(ValueError, match="null"):
        resolve_sft_hyperparams(empty)
    weird = {"sft": {"hyperparams": "from_elsewhere"}, "autoscientist": {"hyperparams": None}}
    with pytest.raises(ValueError, match="unknown sft.hyperparams source"):
        resolve_sft_hyperparams(weird)


def test_map_trainer_args_copies_fields_and_applies_overrides():
    args = map_trainer_args(_hyperparams(), 22)
    assert args == {
        "learning_rate": 0.0002,
        "num_train_epochs": 3.0,
        "per_device_train_batch_size": 4,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lora_trainable_modules": "q_proj,v_proj",
        "lr_scheduler_type": "cosine",
        "min_lr_ratio": 0.0,
        "scheduler_num_cycles": 0.5,
        "warmup_ratio": 0.03,
        "max_grad_norm": 1.0,
        "weight_decay": 0.01,
        "train_on_inputs": True,
        "seed": 22,
        "max_rows": None,
    }
    smoke = map_trainer_args(_hyperparams(), 11, max_rows=50, epochs=1)
    assert smoke["num_train_epochs"] == 1.0
    assert smoke["max_rows"] == 50
    assert smoke["seed"] == 11


def test_map_trainer_args_max_batch_needs_override():
    fields = _hyperparams()
    fields["batch_size"] = "max"
    with pytest.raises(ValueError, match="set batch_size explicitly"):
        map_trainer_args(fields, 22)
    args = map_trainer_args(fields, 22, batch_size_override=4)
    assert args["per_device_train_batch_size"] == 4


def test_map_trainer_args_lr_override_defaults_to_pinned():
    assert map_trainer_args(_hyperparams(), 22)["learning_rate"] == 0.0002
    args = map_trainer_args(_hyperparams(), 22, learning_rate_override=0.00005)
    assert args["learning_rate"] == 0.00005


def test_parse_target_modules_all_linear_or_list():
    assert parse_target_modules("all-linear") == "all-linear"
    assert parse_target_modules("q_proj,v_proj") == ["q_proj", "v_proj"]


def test_scheduler_deviations_only_on_unsupported_values():
    assert scheduler_deviations(map_trainer_args(_hyperparams(), 22)) == []
    fields = _hyperparams()
    fields["scheduler_num_cycles"] = 1.0
    fields["min_lr_ratio"] = 0.1
    deviations = scheduler_deviations(map_trainer_args(fields, 22))
    assert len(deviations) == 2


def test_format_example_joins_instruction_question_target():
    assert format_example("Do x.", "What?", "7") == "Do x.\n\nWhat?\n\n7"


def test_resolve_train_repo_uses_naming_template():
    assert (
        resolve_train_repo("sanggusti/{benchmark}-{language}", "gsm8k", "id")
        == "sanggusti/gsm8k-id"
    )


def test_run_name_marks_sft_backend():
    assert run_name_for("gsm8k", "en", "primary", 1) == "finetune-gsm8k-en-primary-r1-sft"


def test_check_backend_slug_warns_only(capsys):
    check_backend_slug("m-sft", "-sft")
    assert capsys.readouterr().out == ""
    check_backend_slug("m", "-sft")
    assert "warning" in capsys.readouterr().out


def test_write_call_handle_persists_call_id(tmp_path):
    path = write_call_handle(
        tmp_path / "sft",
        "sft-gsm8k-en-primary-r1",
        {"call_id": "call_123", "gpu": "A100", "hub_model_id": "m"},
    )
    assert path.name == "sft-gsm8k-en-primary-r1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["call_id"] == "call_123"
    assert payload["handle_key"] == "sft-gsm8k-en-primary-r1"
    assert payload["written_at"]


class _Call:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def get(self):
        if self.error is not None:
            raise self.error
        return self.result


def test_format_sft_example_renders_one_row():
    row = {"instruction": "I", "question": "Q", "target": 42}
    assert format_sft_example(row) == "I\n\nQ\n\n42"


def test_format_sft_solution_renders_full_solution():
    row = {"instruction": "I", "question": "Q", "answer": "Why.\n#### 7"}
    assert format_sft_solution(row) == "I\n\nQ\n\nWhy.\n#### 7"


def test_check_solutions_coverage_refuses_missing_ids():
    assert check_solutions_coverage(["a", "b"], {"a": "x", "b": "y"}) == 1.0
    with pytest.raises(ValueError, match="s-9"):
        check_solutions_coverage(["a", "s-9"], {"a": "x"})


def test_validate_coverage_floor():
    assert validate_coverage_floor(1.0, False) == 1.0
    assert validate_coverage_floor(0.35, True) == 0.35
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        validate_coverage_floor(0.0, True)
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        validate_coverage_floor(1.5, True)
    with pytest.raises(ValueError, match="deviation_note"):
        validate_coverage_floor(0.9, False)


def test_validate_coverage_floor_enforces_series_pin():
    assert validate_coverage_floor(0.35, False, 0.35) == 0.35
    assert validate_coverage_floor(0.9, False, 0.35) == 0.9
    assert validate_coverage_floor(0.2, True, 0.35) == 0.2
    with pytest.raises(ValueError, match="below the series pin 0.35"):
        validate_coverage_floor(0.2, False, 0.35)


def test_check_solutions_coverage_returns_partial_above_floor():
    assert check_solutions_coverage(["a", "b"], {"a": "x"}, 0.5) == 0.5
    assert check_solutions_coverage(["a", "b"], {"a", "b"}, 1.0) == 1.0


def test_check_solutions_coverage_refuses_below_floor():
    with pytest.raises(ValueError, match="0.500.*below min_coverage 0.9"):
        check_solutions_coverage(["a", "b"], {"a": "x"}, 0.9)
    with pytest.raises(ValueError, match="below min_coverage 1.0"):
        check_solutions_coverage([], {}, 1.0)


def test_check_solutions_language_refuses_wrong_sidecar():
    check_solutions_language("jv", ["jv", "jv"])
    with pytest.raises(ValueError, match="mixes languages"):
        check_solutions_language("jv", ["jv", "id"])


def test_solutions_coverage_gaps_lists_missing_ids():
    assert solutions_coverage_gaps(["a", "b"], ["a", "b"]) == []
    assert solutions_coverage_gaps(["a", "b"], ["a"]) == ["b"]


def test_require_deviation_hub_id_enforces_dev_prefix():
    assert require_deviation_hub_id("sanggusti/dev-x") == "sanggusti/dev-x"
    with pytest.raises(ValueError, match="sanggusti/dev-"):
        require_deviation_hub_id("sanggusti/gsm8k-en-s01a_language_medium-qwen35-2b-sft-r1")
    with pytest.raises(ValueError, match="sanggusti/dev-"):
        require_deviation_hub_id(None)


def test_resolve_solutions_repo_explicit_wins_then_series_default():
    assert resolve_solutions_repo("custom/repo", "sanggusti/gsm8k-jv", True) == "custom/repo"
    assert resolve_solutions_repo(None, "sanggusti/gsm8k-jv", True) == "sanggusti/gsm8k-jv-solutions"
    assert resolve_solutions_repo(None, "sanggusti/gsm8k-jv", False) is None
    assert resolve_solutions_repo(None, "sanggusti/gsm8k-jv", True, "-rft") == "sanggusti/gsm8k-jv-rft"


def test_warmup_steps_for_scales_ratio_by_total_steps():
    assert warmup_steps_for(0.03, 1000, 4, 3) == 22
    assert warmup_steps_for(0.03, 50, 4, 1) == 0
    assert warmup_steps_for(0.0, 1000, 4, 3) == 0


def test_get_with_spend_records_on_success_and_failure():
    seen = []
    assert get_with_spend(_Call(result={"ok": True}), seen.append) == {"ok": True}
    assert len(seen) == 1 and seen[0] >= 0
    with pytest.raises(RuntimeError, match="boom"):
        get_with_spend(_Call(error=RuntimeError("boom")), seen.append)
    assert len(seen) == 2 and seen[1] >= 0


def test_modal_module_imports_resolve_remotely():
    """Every top-level local import must ship: Modal imports the module.

    Guards the 2026-12-31 crash loop (top-level `src.*` import with no
    mount). `pipeline.*` rides Modal's auto-packaged module tree;
    anything else local needs an add_local mount in this file.
    """
    import ast
    from pathlib import Path

    source = Path("pipeline/training/sft_finetune.py").read_text()
    tree = ast.parse(source)
    local_roots = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            root = node.module.split(".")[0]
            if root in ("pipeline", "src"):
                local_roots.add(node.module)
    assert local_roots, "guard broken: no local imports found"
    assert "add_local_dir" in source, "no mounts at all"
    mount_region = source.split("add_local_dir", 1)[1]
    for module in local_roots:
        if module.startswith("pipeline"):
            continue
        first, *rest = module.split(".")
        assert rest, f"bare {first} import is unshippable"
        needle = f'"{first}" / "{rest[0]}"'
        alt = f"'{first}' / '{rest[0]}'"
        assert needle in mount_region or alt in mount_region, (
            f"{module} has no add_local mount in sft_finetune.py")
