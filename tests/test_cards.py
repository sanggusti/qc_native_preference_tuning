"""No-network tests for the Hub card generator (renderers + merge)."""

import pipeline.cards.cards as cards


def _model_info(**over):
    info = {
        "id": "sanggusti/gsm8k-bjn-s01c_language_medium-qwen35-2b-sft-r1",
        "benchmark": "gsm8k", "train_language": "bjn",
        "series": "s01c_language_medium", "base_model": "Qwen/Qwen3.5-2B",
        "method": "sft", "replicate": 1, "seed": 11,
        "train_dataset": "sanggusti/gsm8k-bjn-rft",
        "training_rows": [{
            "dataset": "sanggusti/gsm8k-bjn-rft", "revision": "abc123",
            "rows": 529, "coverage": "0.529",
        }],
        "hyperparams": {"learning_rate": 0.0002, "lora_r": 16},
        "lora_r": 16, "scorer": "numeric_match_locale",
        "temperature": 0.0, "max_tokens": 2048,
        "eval_rows": [{
            "eval": "bjn", "condition": "native",
            "accuracy": 0.4244, "ci": (0.415, 0.434), "n": 10552,
            "base": "0.3450", "delta": "+7.94",
            "dataset": "sanggusti/gsm8k-bjn", "revision": "def456789",
        }],
        "limitation_flags": ["Train language `bjn` is provisional."],
    }
    info.update(over)
    return info


def test_render_model_card_has_metadata_eval_and_lineage():
    text = cards.render_model_card(_model_info())
    assert text.startswith(cards.MARKER_BEGIN)
    assert "license: mit" in text
    assert "base_model: Qwen/Qwen3.5-2B" in text
    assert "datasets: [sanggusti/gsm8k-bjn-rft]" in text
    assert "0.4244 [0.415, 0.434]" in text
    assert "sanggusti/gsm8k-bjn@def45678" in text
    assert "seed 11" in text
    assert "provisional" in text
    assert text.rstrip().endswith(cards.MARKER_END)


def test_render_model_card_unevaluated_states_it():
    text = cards.render_model_card(_model_info(eval_rows=[]))
    assert "unevaluated" in text.lower()


def test_render_dataset_card_splits_pins_flags():
    text = cards.render_dataset_card({
        "id": "sanggusti/gsm8k-bjn-rft",
        "derivation": "RFT traces.",
        "splits": [{"name": "train", "rows": 529}],
        "pins": {"train": "abc123"},
        "flags": ["Coverage 0.529 vs floor 0.35 (CLEAR)."],
    })
    assert "| train | 529 |" in text
    assert "`abc123`" in text
    assert "CLEAR" in text
    assert text.rstrip().endswith(cards.MARKER_END)


def test_merge_card_replaces_stub_appends_substantive_regenerates():
    gen = f"{cards.MARKER_BEGIN}\nnew\n{cards.MARKER_END}"
    assert cards.merge_card("---\ntags: [trl]\n---\n" + "x" * 400
                            + "More Information Needed", gen) == gen
    assert cards.merge_card(None, gen) == gen
    long_body = "Provenance study.\n" + "y" * 400
    merged = cards.merge_card(f"---\ninfo: 1\n---\n{long_body}", gen)
    assert merged.startswith("---\ninfo: 1\n---")
    assert long_body in merged
    assert merged.count(cards.MARKER_BEGIN) == 1
    again = cards.merge_card(merged, gen)
    assert again == merged  # idempotent


def test_parse_model_id_matrix_and_dev():
    parsed = cards.parse_model_id(
        "sanggusti/gsm8k-bjn-s01c_language_medium-qwen35-2b-sft-r1")
    assert (parsed["benchmark"], parsed["train_language"], parsed["series"],
            parsed["base_slug"], parsed["method"], parsed["replicate"],
            parsed["dev"]) == (
        "gsm8k", "bjn", "s01c_language_medium", "qwen35-2b", "sft", 1, False)
    dev = cards.parse_model_id("sanggusti/dev-gsm8k-min-grpo-100-r1")
    assert (dev["train_language"], dev["method"], dev["replicate"],
            dev["dev"]) == ("min", "grpo", 1, True)
    assert dev["series"] is None
    kto = cards.parse_model_id("sanggusti/dev-gsm8k-en-kto-pref-r1")
    assert (kto["method"], kto["replicate"]) == ("kto", 1)
    unknown = cards.parse_model_id("sanggusti/dev-gsm8k-en-lr5e5-r1")
    assert unknown["method"] is None
    assert unknown["replicate"] == 1
    short = cards.parse_model_id(
        "sanggusti/dev-gsm8k-ban-rft-s01c-qwen35-2b-sft-r1")
    assert short["series"] == "s01c_language_medium"
    assert (short["method"], short["replicate"]) == ("sft", 1)


def test_hub_model_id_from_eval_model():
    assert cards.hub_model_id_from_eval_model(
        "openai-api/qwenprobe/sanggusti/dev-gsm8k-min-kto-smoke-pref-r1") == \
        "sanggusti/dev-gsm8k-min-kto-smoke-pref-r1"
    assert cards.hub_model_id_from_eval_model(
        "hf/sanggusti/gsm8k-en-s01b_language_medium-qwen35-2b-sft-r1") == \
        "sanggusti/gsm8k-en-s01b_language_medium-qwen35-2b-sft-r1"
    assert cards.hub_model_id_from_eval_model(
        "openai-api/qwenprobe/Qwen/Qwen3.5-2B") is None


def test_other_project_exclusions():
    assert not cards.in_scope_repo(
        "sanggusti/qwen38-flywheel-v2-dpo", cards.OTHER_PROJECT_MODEL_RES)
    assert not cards.in_scope_repo(
        "sanggusti/dmb-flywheel-v1", cards.OTHER_PROJECT_DATASET_RES)
    assert cards.in_scope_repo(
        "sanggusti/gsm8k-bjn-s01c_language_medium-qwen35-2b-sft-r1",
        cards.OTHER_PROJECT_MODEL_RES)


def test_dataset_derivation_key_suffixes():
    assert cards.dataset_derivation_key("sanggusti/gsm8k-bjn-rft-pairs") == \
        "gsm8k-rft-pairs"
    assert cards.dataset_derivation_key("sanggusti/gsm8k-jv-rt") == "gsm8k-rt"
    assert cards.dataset_derivation_key("sanggusti/medpool-en") == "medpool"
    assert cards.dataset_derivation_key(
        "sanggusti/flores200-calibration-su") == "flores200-calibration"
