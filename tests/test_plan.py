"""No-network tests for the planner's backend routing and commands."""

import pytest
from omegaconf import OmegaConf

from pipeline.plan import FINETUNE_ENTRY_POINTS, PREF_ENTRY_POINT, render_commands
from src.utils.registry import expand_matrix, load_series, unique_finetunes


def test_every_s01b_backend_has_an_entry_point():
    series = load_series("s01b_language_medium")
    backends = {f["backend"] for f in unique_finetunes(expand_matrix(series))}
    assert backends >= {"sft", "kto", "dpo_sigmoid", "dpo_discopop"}
    for backend in backends:
        assert backend in FINETUNE_ENTRY_POINTS, backend


def test_pref_finetune_commands_carry_method():
    series = load_series("s01b_language_medium")
    cells = [c for c in expand_matrix(series) if c["tier"] <= 1]
    text = render_commands(series, cells, "finetune")
    kto = [line for line in text.splitlines() if "hub_model_id=" in line and "-kto-r" in line]
    assert kto and all("pipeline.training.preference_finetune" in line for line in kto)
    assert all("method=kto" in line for line in kto)
    dpo = [line for line in text.splitlines() if "hub_model_id=" in line and "-dpo-r" in line]
    assert dpo and all("method=dpo_sigmoid" in line for line in dpo)
    sft = [line for line in text.splitlines() if "hub_model_id=" in line and "-sft-r" in line]
    assert sft and all("method=" not in line for line in sft)


def test_pref_mapped_backends_are_real_methods():
    from pipeline.training.preference_finetune import METHODS

    pref_backends = [
        backend
        for backend, module in FINETUNE_ENTRY_POINTS.items()
        if module == PREF_ENTRY_POINT
    ]
    assert pref_backends
    assert set(pref_backends) <= set(METHODS)


def test_unknown_backend_finetune_command_raises():
    series = load_series("s01b_language_medium")
    raw = OmegaConf.to_container(series, resolve=True)
    raw["conditions"]["native"]["backend"] = "nope"
    broken = OmegaConf.create(raw)
    with pytest.raises(ValueError, match="no finetune entry point"):
        render_commands(broken, expand_matrix(broken), "finetune")
