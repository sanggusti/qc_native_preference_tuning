"""Zero-shot Belebele reading-comprehension probe (issue #130).

External exposure anchor for the baseline: native Belebele passages need no
translation, so these probes run without the translation pipeline. Deliberately
not a series benchmark (nothing to translate or finetune); run ad hoc against
a served base and record accuracy with Wilson intervals in the ledger.
"""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset, json_dataset
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

FLORES_CODES = {"id": "ind_Latn", "jv": "jav_Latn", "su": "sun_Latn"}
CHOICE_COLUMNS = ("mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4")


def belebele_record_to_sample(record: dict) -> Sample:
    """Map one Belebele row (native passage, 4 options) to a Sample."""
    choices = [str(record[column]) for column in CHOICE_COLUMNS]
    target = chr(ord("A") + int(record["correct_answer_num"]) - 1)
    # Several questions share one passage link; question_number disambiguates.
    source_id = f"{record.get('link', '')}#q{record.get('question_number', '')}"
    return Sample(
        id=source_id,
        input=f"{record['flores_passage']}\n\n{record['question']}",
        target=target,
        choices=choices,
        metadata={
            "source_id": source_id,
            "language": record.get("language"),
            "dialect": record.get("dialect"),
        },
    )


@task
def belebele_probe(language: str = "id", dataset_path: str | None = None) -> Task:
    """Belebele accuracy of a model in one language (900 native items).

    Args:
        language: Series code (id, jv, su).
        dataset_path: Local JSONL of Belebele-shaped rows for tests; when
            None the Hub config for the language is used.
    """
    if language not in FLORES_CODES:
        raise ValueError(f"unknown probe language {language!r}")
    if dataset_path is not None:
        dataset = json_dataset(dataset_path, belebele_record_to_sample)
        name = f"belebele_{language}_local"
    else:
        dataset = hf_dataset(
            "facebook/belebele", "test", name=FLORES_CODES[language],
            sample_fields=belebele_record_to_sample,
        )
        name = f"belebele_{language}"
    return Task(
        dataset=dataset,
        solver=[multiple_choice()],
        scorer=[choice()],
        metadata={"probe": "belebele", "language": language, "dataset": name},
    )
