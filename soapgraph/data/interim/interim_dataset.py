"""
This module contains the main script for processing the dataset.
It uses the Typer library for command-line interface (CLI) functionality,
loguru for logging, and tqdm for progress tracking.
It is designed to be run as a standalone script via make or directly from the command line.
The script invokes different methods and helper classes located in the utils
folder for data acquisition and processing
"""

from pathlib import Path

from loguru import logger
import typer

from soapgraph.config import Config
from soapgraph.data.interim.sampling import generate_interim_dataset

app = typer.Typer()


@app.command()
def main(input_path: Path = Config.raw_data_dir, interim_data_location: Path = Config.interim_data_dir):
    logger.info(f"Generating sampled dataset for MIMIC-IV and MIMIC-IV-Note datasets into {interim_data_location}")
    generate_interim_dataset(raw_input_location=input_path, interim_data_location=interim_data_location)
    logger.success("Raw data collection completed.")
    logger.info("Building the intersection between MIMIC-IV and MIMIC-IV-Note datasets.")

    logger.success("Raw data collection completed.")


if __name__ == "__main__":
    app()
