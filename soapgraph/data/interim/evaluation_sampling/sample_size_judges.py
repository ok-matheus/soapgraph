from datetime import datetime, timezone
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import typer

from soapgraph.config import Config

app = typer.Typer()

ADMISSION_COL = "hadm_id"
PIPELINES = {"soapgraph", "naive", "rag_pipeline"}
OPTIONAL_DIMENSIONS = ["model", "section", "evaluation_type", "approach"]


def load_evaluations(results_dir: Path) -> pd.DataFrame:
    files = sorted(path for path in results_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under: {results_dir}")

    logger.info(f"Parquet files found: {len(files)}")
    dfs = []
    for file in files:
        logger.info(f"Loading: {file}")
        tmp = pd.read_parquet(file)
        tmp["source_file"] = file.name
        dfs.append(tmp)

    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Total rows loaded: {len(df):,}")
    return df


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {ADMISSION_COL, "model_a", "model_b", "winner"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    rows_before_cleaning = len(df)
    valid_comparison = df["model_a"].notna() & df["model_b"].notna() & df["winner"].notna()
    df = df[valid_comparison].copy()
    logger.info(f"Rows removed: {rows_before_cleaning - len(df):,}")
    logger.info(f"Rows remaining: {len(df):,}")

    for column in ["model_a", "model_b", "winner"]:
        df[column] = df[column].astype("string").str.strip().str.lower()

    observed_pipelines = set(pd.concat([df["model_a"], df["model_b"]]).dropna().unique())
    unexpected_pipelines = observed_pipelines - PIPELINES
    if unexpected_pipelines:
        raise ValueError(f"Unexpected pipeline labels found: {sorted(unexpected_pipelines)}")

    return df


def make_pipeline_pair(row: pd.Series) -> str:
    a, b = sorted([row["model_a"], row["model_b"]])
    return f"{a}__vs__{b}"


def sample_admissions(df: pd.DataFrame, sample_size: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    admissions = df[[ADMISSION_COL]].dropna().drop_duplicates().sort_values(ADMISSION_COL).reset_index(drop=True)
    population_size = len(admissions)
    logger.info(f"Total eligible admissions: {population_size:,}")

    if sample_size > population_size:
        raise ValueError(f"Requested sample size ({sample_size}) exceeds population size ({population_size})")

    rng = np.random.default_rng(seed)
    sampled_hadm_ids = np.sort(rng.choice(admissions[ADMISSION_COL].to_numpy(), size=sample_size, replace=False))

    sample = pd.DataFrame(
        {
            ADMISSION_COL: sampled_hadm_ids,
            "sample_size": sample_size,
            "random_seed": seed,
            "population_size": population_size,
            "sampling_method": "simple_random_sampling_without_replacement",
            "sample_created_utc": datetime.now(timezone.utc).isoformat(),
        }
    )

    if len(sample) != sample_size:
        raise ValueError(f"Expected {sample_size} admissions, but got {len(sample)}")
    if sample[ADMISSION_COL].duplicated().any():
        raise ValueError("Duplicate admissions found in the sample.")

    return sample, sampled_hadm_ids


def build_availability(df: pd.DataFrame, sampled_hadm_ids: np.ndarray) -> pd.DataFrame:
    sample_df = df[df[ADMISSION_COL].isin(sampled_hadm_ids)].copy()
    sample_df["pipeline_pair"] = sample_df.apply(make_pipeline_pair, axis=1)

    logger.info(f"Sampled admissions: {sample_df[ADMISSION_COL].nunique():,}")
    logger.info("\n" + sample_df.groupby("pipeline_pair")[ADMISSION_COL].nunique().to_string())

    for dimension in OPTIONAL_DIMENSIONS:
        if dimension in sample_df.columns:
            logger.info(
                f"\nAdmissions represented by {dimension}:\n{sample_df.groupby(dimension)[ADMISSION_COL].nunique()}"
            )

    availabilty_dimensions = [ADMISSION_COL]
    for dimension in [*OPTIONAL_DIMENSIONS, "pipeline_pair"]:
        if dimension in sample_df.columns:
            availabilty_dimensions.append(dimension)

    return sample_df[availabilty_dimensions].drop_duplicates()


@app.command()
def main(
    results_dir: Path | None = None,
    output_dir: Path = Config.interim_data_dir / "panel-evaluation",
    sample_size: int = 100,
    seed: int = Config.seed,
):
    results_dir = results_dir or Config.results_data_dir / "evaluations" / Config.main_initial_judge.model_name.replace(
        "/", "_"
    )
    df = load_evaluations(results_dir)
    df = validate_frame(df)
    sample, sampled_hadm_ids = sample_admissions(df, sample_size, seed)
    availability = build_availability(df, sampled_hadm_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_file = output_dir / f"panel_sample_{sample_size}.csv"
    availability_file = output_dir / f"panel_sample_{sample_size}_availability.csv"
    sample.to_csv(sample_file, index=False)
    availability.to_csv(availability_file, index=False)

    logger.success(f"Sample size: {sample_size}")
    logger.success(f"Population size: {sample['population_size'].iloc[0]}")
    logger.success(f"Random seed: {seed}")
    logger.success(f"Frozen sample file: {sample_file}")
    logger.success(f"Availability diagnostics: {availability_file}")


if __name__ == "__main__":
    app()
