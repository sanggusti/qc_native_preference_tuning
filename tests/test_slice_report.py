"""No-network tests for the vertical-slice report driver."""

from pipeline.evals.slice_report import (
    cell_row,
    contamination_did_slice,
    native_effect,
)


def _samples(values, start=0):
    return [
        {"source_id": f"s{i}", "scores": {"match": v},
         "completion_words": 10, "cap_hit_approx": False,
         "lid_label": "eng_Latn"}
        for i, v in enumerate(values, start)
    ]


def test_cell_row_accuracy_and_covariates():
    row = cell_row("native", _samples([1.0] * 90 + [0.0] * 10), 1000, 47)
    assert row["accuracy"] == 0.9
    assert row["wilson_lo"] < 0.9 < row["wilson_hi"]
    assert row["mean_words"] == 10.0
    assert row["cap_hit_share"] == 0.0
    assert row["fidelity"] == {"eng_Latn": 1.0}


def test_native_effect_sign_and_pairing():
    native = _samples([1.0] * 80 + [0.0] * 20)
    ref = _samples([1.0] * 70 + [0.0] * 30)
    effect = native_effect(native, ref, 47)
    assert effect["estimate_points"] == 10.0
    assert effect["n_shared"] == 100
    assert effect["lo95"] <= 10.0 <= effect["hi95"]


def test_did_zero_when_drops_match():
    native = _samples([1.0] * 80 + [0.0] * 20)
    native_pro1 = _samples([1.0] * 70 + [0.0] * 30)
    ref = _samples([1.0] * 60 + [0.0] * 40)
    ref_pro1 = _samples([1.0] * 50 + [0.0] * 50)
    did = contamination_did_slice(native, native_pro1, ref, ref_pro1, 47)
    assert did["estimate_points"] == 0.0
