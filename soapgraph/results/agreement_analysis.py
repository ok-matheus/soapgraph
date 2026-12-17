from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from soapgraph.config import Config
from soapgraph.config.models import display_model_name
from soapgraph.config.paths import slugify_model_name
from soapgraph.modeling.evaluator.evaluator import Evaluator
from soapgraph.results.pairwise_evaluations import (
    build_token_counter,
    run_pairwise_sweep,
)

app = typer.Typer()

PANEL_SAMPLE_FILE = Path("panel-evaluation") / "panel_sample_100.csv"


def load_panel_sample(interim_path: Path) -> list[str]:
    """Sampled admissions for the judge panel.

    hadm_id is forced to str: the sample CSV parses it as int64, while the notes and
    evaluations parquets store it as object. Without this the row lookups in
    pairwise_automated_evaluation silently miss on every admission.
    """
    sample_path = interim_path / PANEL_SAMPLE_FILE
    sample = pd.read_csv(sample_path, dtype={"hadm_id": str})
    hadm_ids = sample["hadm_id"].unique().tolist()
    logger.info(f"Loaded {len(hadm_ids)} sampled admissions from {sample_path}")
    return hadm_ids


@app.command()
def main(
    results_path: Path = Config.results_data_dir,
    interim_path: Path = Config.interim_data_dir,
    batch_units: int = 8,
    max_concurrency: int = 32,
    ties: bool = True,
):
    logger.info(f"Generating judge panel agreement results at {results_path}")
    if not Config.llm_judge_panel:
        logger.error("Config.llm_judge_panel is empty")
        return
    if not Config.evaluated_models:
        logger.error("Config.evaluated_models is empty")
        return

    try:
        hadm_sample = load_panel_sample(interim_path)
        token_count_for = build_token_counter(interim_path)
    except FileNotFoundError as e:
        logger.warning(f"No interim data found at {interim_path}: {e}")
        return

    with_ties_path = "" if ties else "no-ties"
    for judge in Config.llm_judge_panel:
        parsed_judge_name = slugify_model_name(judge.model_name)
        logger.info(f"Evaluating panel sample with judge {judge.model_title}")
        run_pairwise_sweep(
            evaluator=Evaluator(llm=judge.llm, with_ties=ties),
            hadm_ids=hadm_sample,
            output_dir=results_path / "agreement-evaluations" / with_ties_path / parsed_judge_name,
            results_path=results_path,
            token_count_for=token_count_for,
            extra_columns={"judge": display_model_name(judge.model_name)},
            batch_units=batch_units,
            max_concurrency=max_concurrency,
            desc_prefix=f"{parsed_judge_name}: ",
        )
        user_input = input("Press Enter to continue to the next judge or q to quit")
        if user_input == "q":
            break

    logger.success("Finished evaluating the panel sample with all judges.")


if __name__ == "__main__":
    app()
