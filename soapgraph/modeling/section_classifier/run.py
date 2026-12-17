"""
Section classifier of SOAPGraph: builds the MedSecId training corpus, trains GLiNER2 with LoRA over its sections,
evaluates a trained model (chunk scores, NEXT HMM decoding) and profiles its inference on the evaluated notes.
"""

import json
from pathlib import Path
from typing import Optional

from loguru import logger
import pandas as pd
from requests.auth import HTTPBasicAuth
import typer

from soapgraph.config import Config
from soapgraph.data.mimic.medsecid_corpus import MedSecIdCorpus
from soapgraph.modeling.section_classifier.profiling import (
    profile_inference,
    save_profile,
)
from soapgraph.modeling.section_classifier.training import SectionClassifier

app = typer.Typer()
MODEL_DIR = Config.project_root / Config.gliner_medsecid_model_path
BASE_MODEL_DIR = Config.project_root / Config.gliner_model_path
EVALUATED_NOTES = Config.interim_data_dir / "qa" / "golden_question_discharge.csv"


def evaluated_notes() -> pd.DataFrame:
    hadm_ids = set(pd.read_csv(EVALUATED_NOTES, dtype=str)["hadm_id"])
    notes = pd.read_csv(Config.interim_data_dir / "note" / "discharge.csv", dtype=str, usecols=["hadm_id", "text"])
    return notes[notes["hadm_id"].isin(hadm_ids)].sort_values("hadm_id")


@app.command()
def corpus():
    auth = None
    if Config.physionet_username and Config.physionet_password:
        auth = HTTPBasicAuth(Config.physionet_username, Config.physionet_password)
    medsecid = MedSecIdCorpus(logger=logger)
    medsecid.download(auth=auth)
    medsecid.build()
    medsecid.shared_admissions(evaluated_notes())


@app.command()
def train(output_dir: Path = MODEL_DIR, micro_batch_size: int = 4, overwrite: bool = False):
    if (output_dir / "adapter").exists() and not overwrite:
        raise ValueError(f"{output_dir} already holds a model; pass --overwrite to replace it.")
    classifier = SectionClassifier(
        logger=logger, base_model_path=BASE_MODEL_DIR, output_dir=output_dir, micro_batch_size=micro_batch_size
    )
    classifier.train_curve(MedSecIdCorpus(logger=logger))
    evaluate(output_dir)


@app.command()
def evaluate(model_dir: Path = MODEL_DIR):
    classifier = SectionClassifier(logger=logger, base_model_path=BASE_MODEL_DIR, output_dir=model_dir)
    metrics = classifier.evaluate(MedSecIdCorpus(logger=logger), model_dir)
    test = metrics["scores"]["test"]
    logger.success(f"test exact {test['exact']:.3f}, macro-F1 {test['macro']:.3f} over {test['n_sections']} sections")
    if "decoding" in metrics:
        plain, decoded = metrics["decoding"]["test_plain"], metrics["decoding"]["test_decoded"]
        logger.success(f"primary section {plain['primary_top1']:.3f} -> {decoded['primary_decoded']:.3f} decoded")


@app.command()
def zero_shot(model_dir: Path = MODEL_DIR):
    classifier = SectionClassifier(logger=logger, base_model_path=BASE_MODEL_DIR, output_dir=model_dir)
    metrics = classifier.compare_zero_shot(MedSecIdCorpus(logger=logger), model_dir)
    for name, test in metrics["test"].items():
        logger.success(f"{name}: test exact {test['exact']:.3f}, macro-F1 {test['macro']:.3f}")


@app.command()
def profile(model_dir: Path = MODEL_DIR, cpu_notes: Optional[int] = 20):
    notes = evaluated_notes()
    profiles = {"cuda": profile_inference(logger, BASE_MODEL_DIR, model_dir, notes, "cuda")}
    if cpu_notes:
        profiles["cpu"] = profile_inference(logger, BASE_MODEL_DIR, model_dir, notes, "cpu", limit=cpu_notes)
    save_profile(model_dir, profiles)
    logger.success(json.dumps(profiles, indent=1))


if __name__ == "__main__":
    app()
