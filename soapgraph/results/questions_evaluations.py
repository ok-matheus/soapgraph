# pylint: disable=too-many-nested-blocks,too-many-branches,too-many-statements
from itertools import islice
from pathlib import Path

from loguru import logger
import pandas as pd
from tqdm import tqdm
import typer

from soapgraph.config import Config
from soapgraph.config.models import ModelInventory, display_model_name
from soapgraph.config.paths import slugify_model_name
from soapgraph.modeling.evaluator.evaluator import Evaluator
from soapgraph.modeling.pipelines import CONDITIONS, get_pipeline
from soapgraph.modeling.pipelines.pipelines import Pipeline
from soapgraph.results.notes_schema import get_model_results

app = typer.Typer()


def build_soap_note(row):
    sections = ["subjective", "objective", "assessment", "plan"]
    soap_note = ""
    for section in sections:
        section_text = row.get(section, "")
        if pd.notna(section_text) and section_text.strip():
            soap_note += f"{section.capitalize()}:\n{section_text.strip()}\n\n"
        else:
            soap_note += f"{section.capitalize()}:Empty\n\n"
    return soap_note.strip()


def build_answer_path(evaluator_model_name: str, model_name: str, approach: str, results_path: Path) -> Path:
    parsed_model_name = slugify_model_name(model_name)
    return results_path / f"qa/{slugify_model_name(evaluator_model_name)}/{approach}/{parsed_model_name}.csv"


def get_model_questions_answers(answers_path):
    try:
        qa_df = pd.read_csv(answers_path, dtype={"hadm_id": str})
    except FileNotFoundError:
        logger.warning(f"No answers found for model at {answers_path}")
        qa_df = pd.DataFrame(
            columns=[
                "hadm_id",
                "question",
                "model",
                "approach",
                "predicted",
                "reasoning",
                "answer",
                "original_document_token_count",
                "soap_note_token_count",
                "source_document_type",
                "id",
            ]
        )
    return qa_df


def chunked(iterator, size):
    iterator = iter(iterator)
    while chunk := list(islice(iterator, size)):
        yield chunk


def build_work_units(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    hadm_id, golden_missing, pipeline_missing, soap_note, discharge_note, token_count, soap_note_token_count
):
    common = {
        "hadm_id": hadm_id,
        "original_document_token_count": token_count,
        "soap_note_token_count": soap_note_token_count,
    }
    units = []
    for document, doc_type, frame in (
        (discharge_note, "original_document", pipeline_missing),
        (soap_note, "generated_summary", golden_missing),
    ):
        for qa in frame.to_dict("records"):
            if not qa.get("id"):
                continue
            units.append(
                common
                | {
                    "document": document,
                    "doc_type": doc_type,
                    "question": qa["question"],
                    "id": qa["id"],
                    "reference_answer": qa["answer"],
                }
            )
    return units


@app.command()
def main(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    results_path: Path = Config.results_data_dir,
    interim_path: Path = Config.interim_data_dir,
    chunk_size: int = 16,
    pipelines: list[str] | None = None,
    models: list[str] | None = None,
    evaluators: list[str] | None = None,
    repeat_penalty: float | None = None,
):
    logger.info(f"Generating Results at {results_path}")
    pipeline_labels = [get_pipeline(name).label for name in pipelines or CONDITIONS]
    evaluated_models = [getattr(ModelInventory, name) for name in models] if models else Config.evaluated_models
    evaluators = [getattr(ModelInventory, name) for name in evaluators] if evaluators else Config.qa_evaluator_models
    try:
        source_document_questions = pd.read_csv(
            interim_path / "qa/golden_question_discharge.csv", dtype={"hadm_id": str}
        )
        raw_notes = pd.read_csv(interim_path / "note/discharge.csv", dtype={"hadm_id": str, "text": str})
        interim_data = pd.read_csv(interim_path / "test_admissions.csv", dtype={"hadm_id": str})
    except FileNotFoundError:
        logger.warning(
            "Necessary interim files are missing, make sure you ran the acquisition and generation pipelines first"
        )
        return
    all_hadm_ids = sorted(set(interim_data["hadm_id"]))
    for evaluator in evaluators:
        llm = evaluator.llm
        if repeat_penalty:
            llm = llm.model_copy(update={"extra_body": {**(llm.extra_body or {}), "repeat_penalty": repeat_penalty}})
        evaluator_pipeline = Evaluator(llm=llm)
        for pipeline_label in pipeline_labels:
            for evaluated_model in evaluated_models:
                parsed_model_name = slugify_model_name(evaluated_model.model_name)
                try:
                    current_answers = get_model_questions_answers(
                        build_answer_path(
                            evaluator.model_name, parsed_model_name, pipeline_label, results_path=results_path
                        )
                    )
                    base_questions = pd.read_csv(
                        interim_path / f"qa/{pipeline_label}/{parsed_model_name}.csv", dtype={"hadm_id": str}
                    )
                    results = get_model_results(results_path / f"notes/{pipeline_label}/{parsed_model_name}.parquet")
                except FileNotFoundError:
                    logger.error(f"Questions were not generated for {pipeline_label}")
                    continue
                if base_questions.empty or results.empty:
                    logger.error(f"Questions or results are empty, you need to run the full pipeline {pipeline_label}")
                    continue
                for chunk in tqdm(
                    list(chunked(all_hadm_ids, chunk_size)),
                    desc=f"Evaluating admissions for {parsed_model_name} QA",
                    unit="chunk",
                ):
                    work_units = []
                    for hadm_id in chunk:
                        try:
                            source_questions_to_ask = source_document_questions[
                                source_document_questions["hadm_id"] == hadm_id
                            ]
                            if source_questions_to_ask.empty:
                                logger.info(f"Skipping {hadm_id} as no source questions have been created.")
                                continue
                            questions = base_questions[base_questions["hadm_id"] == hadm_id]
                            if questions.empty:
                                logger.info(
                                    f"Skipping {hadm_id} for model {parsed_model_name} and pipeline {pipeline_label} as no questions were found"
                                )
                                continue

                            answered_ids = set(
                                current_answers.loc[current_answers["hadm_id"] == hadm_id, "id"]
                            )  # Hashing uses the method, the question so it's separated from the golden questions
                            golden_missing = source_questions_to_ask[~source_questions_to_ask["id"].isin(answered_ids)]
                            pipeline_missing = questions[~questions["id"].isin(answered_ids)]
                            if golden_missing.empty and pipeline_missing.empty:
                                logger.info(f"All questions have been answered for {hadm_id}")
                                continue
                            generated_note = results[results["hadm_id"] == hadm_id]
                            if generated_note.empty:
                                logger.info(f"Note for {hadm_id} has not been found, skipping")
                                continue
                            original_discharge_note = raw_notes[raw_notes["hadm_id"] == hadm_id]
                            if original_discharge_note.empty:
                                logger.warning(f"Admission {hadm_id} is not present in the raw notes dataset")
                                continue
                            original_discharge_note = original_discharge_note.iloc[0]["text"]
                            token_count = Pipeline.estimate_tokens(original_discharge_note)
                            soap_note = build_soap_note(generated_note.iloc[0])
                            soap_note_token_count = Pipeline.estimate_tokens(soap_note)
                            logger.info(
                                f"Evaluating hadm_id {hadm_id} for model {parsed_model_name} QA: ({len(golden_missing) + len(pipeline_missing)} questions missing)"
                            )
                            work_units.extend(
                                build_work_units(
                                    hadm_id,
                                    golden_missing,
                                    pipeline_missing,
                                    soap_note,
                                    original_discharge_note,
                                    token_count,
                                    soap_note_token_count,
                                )
                            )
                        except Exception as e:
                            logger.exception(
                                f"Error processing hadm_id {hadm_id} for model {parsed_model_name} and pipeline {pipeline_label}: {e}"
                            )
                            continue

                    if not work_units:
                        continue

                    # contiguous documents so the 10 questions sharing a prefix stay adjacent
                    work_units.sort(key=lambda unit: (unit["hadm_id"], unit["doc_type"]))
                    seen = set()
                    warm, hot = [], []
                    for unit in work_units:
                        key = (unit["hadm_id"], unit["doc_type"])
                        (hot if key in seen else warm).append(unit)
                        seen.add(key)
                    factuality_test = []
                    for phase in (warm, hot):
                        if not phase:
                            continue
                        factuality_test += evaluator_pipeline.question_answer_evaluation(
                            work_units=phase,
                            logger=logger,
                            question_answer_llm=evaluator.llm,
                        )
                    approach_answers = []
                    for qa_result in factuality_test:
                        approach_answers.append(
                            {
                                "hadm_id": qa_result["hadm_id"],
                                "question": qa_result["question"].strip(),
                                "model": display_model_name(evaluated_model.model_name),
                                "approach": pipeline_label,
                                "predicted": qa_result["answer"].strip(),
                                "reasoning": qa_result["reasoning"].strip(),
                                "answer": str(qa_result["reference_answer"]).strip(),
                                "original_document_token_count": qa_result["original_document_token_count"],
                                "soap_note_token_count": qa_result["soap_note_token_count"],
                                "source_document_type": (
                                    pipeline_label
                                    if qa_result["doc_type"] != "original_document"
                                    else "original_document"
                                ),
                                "id": qa_result["id"],
                            }
                        )
                    if not approach_answers:
                        continue
                    new_answers = pd.DataFrame(approach_answers)
                    answer_path = build_answer_path(
                        evaluator.model_name, parsed_model_name, pipeline_label, results_path
                    )
                    missing = set(new_answers.columns) - set(current_answers.columns)
                    if missing:
                        raise ValueError(f"{answer_path} has a schema mismatch, please verify")
                    file_exists = answer_path.exists()
                    if file_exists:
                        new_answers = new_answers.reindex(columns=list(current_answers.columns))
                    Path(answer_path).parent.mkdir(parents=True, exist_ok=True)
                    new_answers.to_csv(answer_path, mode="a", header=not file_exists, index=False)
                    current_answers = pd.concat(
                        [current_answers, new_answers],
                        ignore_index=True,
                    )

    logger.success("Finished Evaluating all the models.")


if __name__ == "__main__":
    app()
