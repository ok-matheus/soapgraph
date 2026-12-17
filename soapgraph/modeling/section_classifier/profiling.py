import json
from pathlib import Path
import statistics
import time

from loguru import _Logger as Logger
import pandas as pd

from soapgraph.data.mimic.medsecid_pipeline import MedSecIdNotesTransformer
from soapgraph.modeling.wrappers.local_wrapper.gliner_wrapper import GlinerWrapper


def profile_inference(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    logger: Logger,
    base_model_path: Path,
    model_dir: Path,
    notes: pd.DataFrame,
    device: str,
    limit: int | None = None,
) -> dict:
    import torch  # pylint: disable=import-outside-toplevel

    wrapper = GlinerWrapper(str(base_model_path), Path(model_dir) / "adapter", Path(model_dir) / "head.pt")
    wrapper.model.to(device)
    transformer = MedSecIdNotesTransformer(logger=logger, gliner_model=wrapper, model_dir=model_dir)
    notes = notes.head(limit) if limit else notes
    seconds, chunks = [], []
    for text in [notes["text"].iloc[0]] + notes["text"].tolist():
        started = time.perf_counter()
        text_chunks = transformer.text_splitter.split_text(text)
        transformer.label_sections(transformer.classify(text_chunks))
        if device == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
        chunks.append(len(text_chunks))
    seconds, chunks = seconds[1:], chunks[1:]
    return {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else f"cpu ({torch.get_num_threads()} threads)",
        "n_notes": len(seconds),
        "n_chunks": sum(chunks),
        "median_seconds_per_note": statistics.median(seconds),
        "mean_seconds_per_note": statistics.fmean(seconds),
        "max_seconds_per_note": max(seconds),
        "total_minutes": sum(seconds) / 60,
    }


def save_profile(model_dir: Path, profiles: dict):
    path = Path(model_dir) / "inference.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps(saved | profiles, indent=1), encoding="utf-8")
