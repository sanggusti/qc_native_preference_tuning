"""No-network tests for the preference backend: recipes, mapping, naming."""

import pytest

from pipeline.training import preference_finetune as pref
from pipeline.training.preference_finetune import (
    build_trainer_kwargs,
    check_pairs_coverage,
    check_pairs_language,
    effective_rows,
    format_pref_prompt,
    map_trainer_args,
    parse_target_modules,
    require_method_hyperparams,
    resolve_pairs_repo,
    run_name_for,
    select_pref_backend,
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
    bad = _methods()
    bad["dpo_sigmoid"]["loss_types"] = ["orpo"]
    with pytest.raises(ValueError, match="unknown dpo loss_types"):
        require_method_hyperparams(bad, "dpo_sigmoid")
    bad = _methods()
    bad["kto"]["loss_type"] = "simpo"
    with pytest.raises(ValueError, match="unknown kto loss_type"):
        require_method_hyperparams(bad, "kto")
    bad = _methods()
    del bad["dpo_sigmoid"]["truncation_mode"]
    with pytest.raises(ValueError, match="truncation_mode"):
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
    with pytest.raises(ValueError, match="blank"):
        resolve_pairs_repo("  ", "sanggusti/gsm8k-min")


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
    assert args["truncation_mode"] is None


def test_effective_rows_doubles_for_kto():
    assert effective_rows("kto", 400) == 800
    assert effective_rows("dpo_sigmoid", 400) == 400


def test_build_trainer_kwargs_matches_trl_field_names():
    kto_args = map_trainer_args(_lora(), _methods()["kto"], 7)
    kwargs = build_trainer_kwargs("kto", kto_args, 3, "run")
    assert kwargs["loss_type"] == "kto" and kwargs["warmup_steps"] == 3
    assert kwargs["run_name"] == "run" and "truncation_mode" not in kwargs
    assert "loss_types" not in kwargs and "discopop_tau" not in kwargs
    dpo_args = map_trainer_args(_lora(), _methods()["dpo_discopop"], 7)
    kwargs = build_trainer_kwargs("dpo_discopop", dpo_args, 5, "run")
    assert kwargs["loss_type"] == ["discopop", "sft"]
    assert kwargs["loss_weights"] == [1.0, 1.0] and kwargs["discopop_tau"] == 0.05
    assert kwargs["truncation_mode"] == "keep_end" and "loss_types" not in kwargs
    sig_args = map_trainer_args(_lora(), _methods()["dpo_sigmoid"], 7)
    kwargs = build_trainer_kwargs("dpo_sigmoid", sig_args, 5, "run")
    assert kwargs["loss_type"] == ["sigmoid"] and "loss_weights" not in kwargs
    assert "discopop_tau" not in kwargs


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


def test_validate_coverage_floor_enforces_series_pin():
    assert validate_coverage_floor(0.3, False, 0.3) == 0.3
    assert validate_coverage_floor(0.9, False, 0.3) == 0.9
    with pytest.raises(ValueError, match="below the series pin 0.3"):
        validate_coverage_floor(0.2, False, 0.3)


def test_select_pref_backend_uses_method_cell_or_sft_fallback():
    from src.utils.registry import load_series

    s01b = load_series("s01b_language_medium")
    assert select_pref_backend(s01b, "gsm8k", "primary", "min", 1, "kto", False) == "kto"
    assert select_pref_backend(s01b, "gsm8k", "primary", "min", 1, "kto", True) == "kto"
    s01a = load_series("s01a_language_medium")
    assert select_pref_backend(s01a, "gsm8k", "primary", "min", 1, "kto", True) == "sft"
    assert select_pref_backend(s01a, "gsm8k", "primary", "min", 1, "kto", False) == "kto"


def test_s01b_pref_recipes_resolve_for_every_method():
    from omegaconf import OmegaConf

    from src.utils.registry import load_series

    series = load_series("s01b_language_medium")
    methods = OmegaConf.to_container(series.pref.methods, resolve=True)
    for method in ("kto", "dpo_sigmoid", "dpo_discopop"):
        params = require_method_hyperparams(methods, method)
        assert params["learning_rate"] == 5e-6 and params["n_epochs"] == 3


def _top_level_bound_names(tree):
    """Names bound at module top level (descending only into if/try blocks).

    Sibling function bodies do NOT contribute: their imports are local to
    them and unavailable inside the remote function.
    """
    import ast

    bound = set()
    def targets(target):
        if isinstance(target, ast.Name):
            bound.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                targets(elt)
    def visit_block(stmts):
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(node.name)
            elif isinstance(node, ast.Import):
                bound.update((a.asname or a.name.split(".")[0]) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                bound.update((a.asname or a.name) for a in node.names)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    targets(target)
            elif isinstance(node, ast.AnnAssign):
                targets(node.target)
            elif isinstance(node, ast.If):
                visit_block(node.body)
                visit_block(node.orelse)
            elif isinstance(node, ast.Try):
                visit_block(node.body)
                for handler in node.handlers:
                    visit_block(handler.body)
                visit_block(node.orelse)
                visit_block(node.finalbody)
    visit_block(tree.body)
    return bound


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


def test_remote_function_globals_all_resolve_in_file():
    import ast
    import builtins

    source = (pref.PROJECT_ROOT / "pipeline/training/preference_finetune.py").read_text()
    tree = ast.parse(source)
    remote = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "train_preference"
    )
    nested = [
        node for node in ast.walk(remote)
        if node is not remote
        and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    assert not nested, "nested scopes defeat the local/global split below"
    # Lambdas are allowed (row filters); the split stays sound while no
    # lambda reads a name bound only inside a sibling lambda.
    available = _top_level_bound_names(tree) | set(dir(builtins))
    local: set[str] = set()
    for node in ast.walk(remote):
        if isinstance(node, ast.arg):
            local.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = node.names
            local.update((a.asname or a.name.split(".")[0]) for a in names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local.add(node.id)
    free = {
        node.id for node in ast.walk(remote)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    } - local
    assert free <= available, f"remote globals missing from the app file: {free - available}"
