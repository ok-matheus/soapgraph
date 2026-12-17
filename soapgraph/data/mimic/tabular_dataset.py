"""
This module contains the main script for processing the dataset.
It uses the Typer library for command-line interface (CLI) functionality,
loguru for logging, and tqdm for progress tracking.
It is designed to be run as a standalone script via make or directly from the command line.
The script invokes different methods and helper classes located in the utils
folder for data acquisition and processing
# It's not currently used for SOAPGraph, it will be used in future works
"""

from pathlib import Path

from loguru import logger
from requests.auth import HTTPBasicAuth
import typer

from soapgraph.config import Config
from soapgraph.data.mimic.tabular import GetMimic

app = typer.Typer()


@app.command()
def main(
    input_path: Path = Config.interim_data_dir,
):
    logger.info(f"Fetching MIMIC Dataset using the credentials from env file to {input_path}")
    auth = None
    if Config.physionet_username and Config.physionet_password:
        username = Config.physionet_username
        password = Config.physionet_password
        if username and password:
            auth = HTTPBasicAuth(username, password)
    else:
        raise ValueError(
            "PHYSIONET_USERNAME and PHYSIONET_PASSWORD are required to download MIMIC dataset from Physionet."
        )
    mimic = GetMimic(auth=auth, logger=logger)

    logger.info("Building the intersection between MIMIC-IV and MIMIC-IV-Note datasets.")

    logger.info(f"Inserting Data into Neo4j database from {input_path}")
    mimic.push_to_database(raw_input_location=input_path)

    logger.success("Raw data collection completed.")


if __name__ == "__main__":
    app()
