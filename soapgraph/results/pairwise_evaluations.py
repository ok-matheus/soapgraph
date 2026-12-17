# pylint: disable=too-many-nested-blocks,too-many-branches,too-many-statements
from itertools import combinations
from pathlib import Path

from loguru import logger
import pandas as pd
from tqdm import tqdm
import typer

from soapgraph.config import Config
from soapgraph.config.models import ModelInventory, display_model_name
from soapgraph.config.paths import slugify_model_name
from soapgraph.modeling.evaluator.evaluator import Evaluator
from soapgraph.modeling.pipelines import (
    NaivePipeline,
    RAGPipeline,
    SOAPGraphPipeline,
    get_pipeline,
)
from soapgraph.modeling.pipelines.pipelines import Pipeline
from soapgraph.results.notes_schema import get_model_results

app = typer.Typer()

SECTIONS = ["subjective", "objective", "assessment", "plan"]
ORDERS = ["forward", "reversed"]
# The comparisons the dissertation reports
PAIRS = [
    "baseline,soapgraph",
    "per-section,soapgraph",
    "soapgraph-llmtyped,soapgraph",
    "baseline,soapgraph-llmtyped",
    "per-section,soapgraph-llmtyped",
    "baseline,soapgraph-summary",
    "rag,soapgraph-summary",
    "baseline,rag",
]
RESULT_COLUMNS = [
    "hadm_id",
    "model_a",
    "model_b",
    "section",
    "winner",
    "rationale",
    "evaluation_type",
    "approach",
    "model",
    "original_document_token_count",
    "order",
]


def get_model_pairwise_evaluations(evaluations_path):
    try:
        eval_df = pd.read_parquet(evaluations_path)
    except FileNotFoundError:
        logger.warning(f"No pairwise evaluations found for model at {evaluations_path}")
        eval_df = pd.DataFrame(columns=RESULT_COLUMNS)
    return eval_df


def atomic_evaluation(current_evaluations_pairwise, hadm_ids):
    done = (
        set()
        if current_evaluations_pairwise.empty
        else set(
            zip(
                current_evaluations_pairwise["hadm_id"],
                current_evaluations_pairwise["section"],
                current_evaluations_pairwise["order"],
            )
        )
    )
    return [
        (hadm_id, section, order)
        for hadm_id in hadm_ids
        for section in SECTIONS
        for order in ORDERS
        if (hadm_id, section, order) not in done
    ]


def pairwise_automated_evaluation(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    work_units, results, pipeline_1, pipeline_2, evaluator, max_concurrency
):
    evaluator.reset_branch()
    labels = {}
    for hadm_id, section, order in work_units:
        row_1 = results[pipeline_1][results[pipeline_1]["hadm_id"] == hadm_id]
        row_2 = results[pipeline_2][results[pipeline_2]["hadm_id"] == hadm_id]
        if row_1.empty or row_2.empty:
            logger.info("Note missing for one of the pipelines for admission" + hadm_id)
            continue
        if order == "forward":
            first_row, second_row = row_1.iloc[0], row_2.iloc[0]
            label_1, label_2 = pipeline_1, pipeline_2
        else:
            first_row, second_row = row_2.iloc[0], row_1.iloc[0]
            label_1, label_2 = pipeline_2, pipeline_1
        evaluator.add_pairwise_evaluation(
            section_name=section,
            answer_1=first_row[section],
            answer_2=second_row[section],
            prefix=f"{hadm_id}|{order}|",
        )
        labels[(hadm_id, order, section)] = (label_1, label_2)
    if not labels:
        return []
    response = evaluator.pairwise_evaluation(max_concurrency=max_concurrency)
    rows = []
    for branch_key, result in response.items():
        hadm_id, order, section, eval_type = branch_key.split("|")
        first_label, second_label = labels[(hadm_id, order, section)]
        winner_result = result.winner.lower()
        rationale = result.rationale
        if winner_result == "answer 1":
            winner = first_label
        elif winner_result == "answer 2":
            winner = second_label
        elif winner_result == "tie":
            winner = "tie"
        else:
            raise ValueError(f"Model returned an unexpected result: {result.winner!r}")
        rows.append(
            {
                "hadm_id": hadm_id,
                "model_a": first_label,
                "model_b": second_label,
                "section": section,
                "approach": "pairwise",
                "evaluation_type": eval_type,
                "winner": winner,
                "rationale": rationale,
                "order": order,
            }
        )
    return rows


def build_token_counter(interim_path: Path):
    """Memoised discharge-summary token count, keyed by hadm_id."""
    raw_notes = pd.read_csv(interim_path / "note/discharge.csv", dtype={"hadm_id": str, "text": str})
    cache = {}

    def token_count_for(hadm_id):
        if hadm_id not in cache:
            row = raw_notes[raw_notes["hadm_id"] == hadm_id]
            cache[hadm_id] = Pipeline.estimate_tokens(row.iloc[0]["text"]) if not row.empty else None
        return cache[hadm_id]

    return token_count_for


def run_pairwise_sweep(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    evaluator,
    hadm_ids,
    output_dir: Path,
    results_path: Path,
    token_count_for,
    extra_columns: dict | None = None,
    batch_units: int = 8,
    max_concurrency: int = 32,
    desc_prefix: str = "",
    pairs: list[tuple[str, str]] | None = None,
    evaluated_models: list | None = None,
):
    """Every pipeline pair x evaluated backbone, for one evaluator, over `hadm_ids`.

    One parquet per (backbone, pipeline pair) under `output_dir`. Resumable: `atomic_evaluation`
    re-derives only the missing (hadm_id, section, order) triples from what is already on disk.
    `extra_columns` is merged into every row, for callers that need to tag the rater.
    """
    extra_columns = extra_columns or {}
    pipeline_labels = [
        SOAPGraphPipeline.label,
        NaivePipeline.label,
        RAGPipeline.label,
    ]

    for pipeline_1, pipeline_2 in pairs or combinations(pipeline_labels, 2):
        pipeline_1, pipeline_2 = sorted([pipeline_1, pipeline_2])
        for evaluated_model in evaluated_models or Config.evaluated_models:
            parsed_model_name = slugify_model_name(evaluated_model.model_name)
            results = {
                pipeline_1: get_model_results(results_path / f"notes/{pipeline_1}/{parsed_model_name}.parquet"),
                pipeline_2: get_model_results(results_path / f"notes/{pipeline_2}/{parsed_model_name}.parquet"),
            }
            evaluations_path = output_dir / f"{pipeline_1}_vs_{pipeline_2}" / f"{parsed_model_name}.parquet"
            evaluations_path.parent.mkdir(parents=True, exist_ok=True)
            current_pairwise_evaluations = get_model_pairwise_evaluations(evaluations_path)
            if not current_pairwise_evaluations.empty and "order" not in current_pairwise_evaluations.columns:
                raise ValueError("Data predates dual-order schema, run backfill_order.py first")

            logger.info(
                f"{desc_prefix}Evaluating model {evaluated_model.model_name} " f"for pair {(pipeline_1, pipeline_2)}"
            )
            work_units = atomic_evaluation(current_pairwise_evaluations, hadm_ids)
            if not work_units:
                continue

            batches = [work_units[i : i + batch_units] for i in range(0, len(work_units), batch_units)]
            for batch in tqdm(
                batches,
                desc=f"{desc_prefix}{parsed_model_name} {pipeline_1}v{pipeline_2}",
                unit="batch",
            ):
                rows = []
                try:
                    rows = pairwise_automated_evaluation(
                        batch, results, pipeline_1, pipeline_2, evaluator, max_concurrency
                    )
                except Exception as e:  # pylint: disable=broad-except
                    logger.error(f"Batch failed({e}), retrying one by one")
                    for el in batch:
                        try:
                            rows.extend(
                                pairwise_automated_evaluation(
                                    [el], results, pipeline_1, pipeline_2, evaluator, max_concurrency
                                )
                            )
                        except Exception as es:  # pylint: disable=broad-except
                            logger.error(f"Failed evaluation on {es}")
                if not rows:
                    continue
                for row in rows:
                    row["original_document_token_count"] = token_count_for(row["hadm_id"])
                    row["model"] = display_model_name(evaluated_model.model_name)
                    row.update(extra_columns)
                current_pairwise_evaluations = pd.concat(
                    [current_pairwise_evaluations, pd.DataFrame(rows)], ignore_index=True
                )
                tmp = evaluations_path.with_suffix(".parquet.tmp")
                current_pairwise_evaluations.to_parquet(tmp, index=False)
                tmp.replace(evaluations_path)


@app.command()
def main(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    results_path: Path = Config.results_data_dir,
    interim_path: Path = Config.interim_data_dir,
    batch_units: int = 8,
    max_concurrency: int = 32,
    ties: bool = True,
    hadm_ids: list[str] | None = None,
    pairs: list[str] | None = None,
    models: list[str] | None = None,
    evaluators: list[str] | None = None,
):
    logger.info(f"Generating Results at {results_path}")
    if not Config.evaluated_models:
        return
    try:
        interim_data = pd.read_csv(interim_path / "test_admissions.csv", dtype={"hadm_id": str})
        token_count_for = build_token_counter(interim_path)
    except FileNotFoundError:
        logger.warning(f"No interim data found at {interim_path}")
        return

    with_ties_path = "" if ties else "no-ties"
    evaluator_models = [getattr(ModelInventory, name) for name in evaluators] if evaluators else Config.evaluator_models
    for model_evaluator in evaluator_models:
        output_dir = results_path / "evaluations" / with_ties_path / slugify_model_name(model_evaluator.model_name)
        run_pairwise_sweep(
            evaluator=Evaluator(llm=model_evaluator.llm, with_ties=ties),
            hadm_ids=hadm_ids or list(interim_data["hadm_id"].unique()),
            output_dir=output_dir,
            results_path=results_path,
            token_count_for=token_count_for,
            batch_units=batch_units,
            max_concurrency=max_concurrency,
            extra_columns={"judge": display_model_name(model_evaluator.model_name)},
            pairs=[tuple(get_pipeline(name).label for name in pair.split(",")) for pair in pairs or PAIRS],
            evaluated_models=[getattr(ModelInventory, name) for name in models] if models else None,
        )
    logger.success("Finished Evaluating all the models.")


if __name__ == "__main__":
    app()
