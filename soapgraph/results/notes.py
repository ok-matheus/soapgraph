from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import os
from pathlib import Path

from loguru import logger
import pandas as pd
from tqdm import tqdm
import typer

from soapgraph.config import Config
from soapgraph.config.models import ModelInventory, display_model_name
from soapgraph.config.paths import slugify_model_name
from soapgraph.data.mimic.questions import build_questions
from soapgraph.modeling.pipelines import (
    CONDITIONS,
    RAGPipeline,
    SummaryRoutingPipeline,
    get_pipeline,
)
from soapgraph.results.notes_schema import SCHEMA_COLUMNS, get_model_results

app = typer.Typer()
MAX_PROCESSES = multiprocessing.cpu_count() - 1 if multiprocessing.cpu_count() > 1 else 1

WORKER_PIPELINE_CLASS = None
NUMERIC_COLUMNS = set(
    [
        "num_tokens",
        "generation_time_seconds",
        "classification_input_tokens",
        "classification_output_tokens",
        "generation_input_tokens",
        "generation_output_tokens",
    ]
)
N_MAX_PARALLEL_PROCESSES = int(os.environ.get("SOAPGRAPH_PARALLEL_NOTES", 1))


def init_worker(pipeline_class, model, results_data_dir):
    global WORKER_PIPELINE_CLASS  # pylint: disable=global-statement
    budgeted = pipeline_class in (RAGPipeline, SummaryRoutingPipeline)
    WORKER_PIPELINE_CLASS = pipeline_class(model=model, **({"results_data_dir": results_data_dir} if budgeted else {}))


def run_worker(hadm_id):
    return WORKER_PIPELINE_CLASS.run(hadm_id=hadm_id)


EMPTY_SECTION = "No relevant information found."
SOAP_SECTIONS = ("subjective", "objective", "assessment", "plan")


def is_persistable(result, hadm_id) -> bool:
    if not result:
        return False
    got = str(result.get("hadm_id", "")).strip()
    if not got:
        logger.error(f"thre is no hadm_id for {hadm_id}, discarding")
        return False
    if got != str(hadm_id).strip():
        logger.error(f"Pipeline returned hadm_id {got} while processing {hadm_id}, discarding")
        return False
    sections = [str(result.get(s) or "").strip() for s in SOAP_SECTIONS]
    if all(not s or s == EMPTY_SECTION for s in sections):
        logger.error(f"All four sections empty for hadm_id {hadm_id}, discarding")
        return False
    return True


def run_pipeline_model(  # pylint: disable=too-many-locals,too-many-statements,too-many-arguments,too-many-positional-arguments
    pipeline_class,
    model,
    interim_data,
    interim_data_path: Path = Config.interim_data_dir,
    results_data_dir: Path = Config.results_data_dir,
    note_questions: bool = True,
):
    parsed_model_name = slugify_model_name(model.model_name)
    label = pipeline_class.label
    result_filename = results_data_dir / f"notes/{label}/{parsed_model_name}.parquet"
    results = get_model_results(result_filename)
    hadm_test = interim_data["hadm_id"].unique()
    hadm_test = interim_data.merge(results[["hadm_id"]], how="left", indicator=True)
    hadm_test = hadm_test[hadm_test["_merge"] == "left_only"]["hadm_id"]
    hadm_ids = set(hadm_test.tolist())
    max_parallel_processes = N_MAX_PARALLEL_PROCESSES
    executor_kwargs = {
        "max_workers": max_parallel_processes,
        "initializer": init_worker,
        "initargs": (pipeline_class, model, results_data_dir),
        "max_tasks_per_child": 90,
        "mp_context": multiprocessing.get_context("forkserver"),
    }

    def save(hadm_id, result):
        nonlocal results
        if not result:
            logger.info("Couldn't generate notes for the model, debugging is advised")
            return
        if not is_persistable(result, hadm_id):
            return
        results_row = {col: result.get(col, None if col in NUMERIC_COLUMNS else "") for col in SCHEMA_COLUMNS}
        result_row = results_row | {
            "model": {
                "model_title": display_model_name(model.model_name),
                "provider": model.provider,
                "model_name": model.model_name,
            },
        }
        results = pd.concat([results, pd.DataFrame([result_row])], ignore_index=True)
        Path(results_data_dir / f"notes/{label}").mkdir(exist_ok=True, parents=True)
        results.to_parquet(result_filename, index=False)
        logger.info(f"Saved results for hadm_id {hadm_id} and model {model.model_name}.")

    executor = ProcessPoolExecutor(**executor_kwargs)
    queue, running = list(hadm_ids), {}
    with tqdm(total=len(queue), desc=f"Processing hadm_ids for model {model.model_title}", unit="admission") as pg:
        while queue or running:
            while queue and len(running) < max_parallel_processes:
                hadm_id = queue.pop()
                running[executor.submit(run_worker, hadm_id=hadm_id)] = hadm_id
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                hadm_id = running.pop(future)
                pg.update()
                try:
                    save(hadm_id, future.result())
                except BrokenProcessPool as e:
                    logger.error(f"The process pool broke, restarting. Error: {e}")
                    executor.shutdown(wait=False)
                    executor = ProcessPoolExecutor(**executor_kwargs)
                    running.clear()  # lost notes are picked up by the next pass
                    break
                except Exception as e:
                    logger.error(f"Error processing hadm_id {hadm_id} with model {model}: {e}")
    if not note_questions:
        return
    build_questions(
        questions_path=interim_data_path / f"qa/{label}/{parsed_model_name}.csv",
        generated_text_path=result_filename,
        n_questions=Config.num_questions,
        label=label,
    )


@app.command()
def main(
    results_path: Path = Config.results_data_dir,
    interim_data_path: Path = Config.interim_data_dir,
    pipelines: list[str] | None = None,
    models: list[str] | None = None,
    note_questions: bool = True,
):
    logger.info(f"Generating Results at {results_path}")
    pipeline_classes = [get_pipeline(name) for name in pipelines or CONDITIONS]
    try:
        interim_data = pd.read_csv(interim_data_path / "test_admissions.csv", dtype={"hadm_id": str})
    except FileNotFoundError:
        logger.warning(f"No interim data found at {interim_data_path / 'test_admissions.csv'}")
        return  # Exit if no interim data found
    for model in [getattr(ModelInventory, name) for name in models] if models else Config.evaluated_models:
        for pipeline_class in pipeline_classes:
            run_pipeline_model(pipeline_class, model, interim_data, interim_data_path, results_path, note_questions)
        logger.success(f"Completed processing for model {model.model_name}.")


if __name__ == "__main__":
    app()
