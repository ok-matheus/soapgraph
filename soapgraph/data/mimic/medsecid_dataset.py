from pathlib import Path
from typing import Optional

from loguru import logger
import typer

from soapgraph.config import Config
from soapgraph.data.mimic.medsecid_pipeline import push_to_database

app = typer.Typer()


@app.command()
def main(
    notes_path: Path = Config.interim_data_dir / "note" / "discharge.csv",
    confidences_path: Optional[Path] = None,
    hadm_ids: Optional[list[str]] = None,
):
    logger.info(f"Inserting MedSecId graph from {notes_path}")
    push_to_database(logger, notes_path=notes_path, confidences_path=confidences_path, hadm_ids=hadm_ids)


if __name__ == "__main__":
    app()
