from loguru import logger
import pandas as pd

SCHEMA_COLUMNS = [
    "hadm_id",
    "subject_id",
    "subjective",
    "objective",
    "assessment",
    "plan",
    "sectioned_soap_context",
    "sectioned_soap_context_tokens",
    "num_tokens",
    "generation_time_seconds",
    "classification_input_tokens",
    "classification_output_tokens",
    "generation_input_tokens",
    "generation_output_tokens",
    "model",
]


def get_model_results(results_path) -> pd.DataFrame:
    try:
        result_df = pd.read_parquet(results_path)
    except FileNotFoundError:
        logger.warning(f"No results found for model at {results_path}")
        result_df = pd.DataFrame(columns=SCHEMA_COLUMNS)
    return result_df
