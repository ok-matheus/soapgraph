from pathlib import Path
from typing import Optional

from dotenv import dotenv_values, load_dotenv
from pydantic import BaseModel, FilePath

load_dotenv(override=True)
env = dotenv_values()


def slugify_model_name(model_name: str) -> str:
    return model_name.replace("/", "_")


def _find_proj_root() -> Path:
    env_root = env.get("PROJ_ROOT")
    if env_root:
        return Path(env_root).resolve()
    now = Path(__file__).resolve()
    for start in (Path.cwd(), now.parent):
        for p in [start, *start.parents]:
            if (p / "pyproject.toml").exists() or (p / ".git").exists():
                return p
    return now.parents[2]


PROJ_ROOT = _find_proj_root()


class Paths(BaseModel):
    project_root: FilePath = PROJ_ROOT
    data_dir: FilePath = PROJ_ROOT / "data"
    raw_data_dir: FilePath = PROJ_ROOT / "data" / "raw"
    interim_data_dir: FilePath = PROJ_ROOT / "data" / "interim"
    results_data_dir: FilePath = PROJ_ROOT / "data" / "results"
    validation_data_dir: FilePath = PROJ_ROOT / "data" / "validation"
    external_data_dir: FilePath = PROJ_ROOT / "data" / "external"
    models_dir: FilePath = PROJ_ROOT / "models"
    reports_dir: FilePath = PROJ_ROOT / "reports"
    figures_dir: FilePath = PROJ_ROOT / "reports" / "img"
    gliner_model_path: Optional[str] = env.get("GLINER_MODEL_PATH", "models/gliner2-large-v1")
    glirel_model_path: Optional[str] = env.get("GLIREL_MODEL_PATH", "models/glirel-large-v0")
    gliner_medsecid_model_path: Optional[str] = env.get(
        "GLINER_MEDSECID_MODEL_PATH", "models/gliner2-medsecid-native-25k"
    )
    embedding_model_path: Optional[str] = env.get("EMBEDDING_MODEL_PATH", "models/MedEmbed-large-v0.1")
    mimic_iii_notes_path: FilePath = PROJ_ROOT / "data" / "raw" / "MIMIC-III" / "NOTEEVENTS.csv.gz"
    medsecid_raw_dir: FilePath = PROJ_ROOT / "data" / "raw" / "MedSecId"
    medsecid_interim_dir: FilePath = PROJ_ROOT / "data" / "interim" / "medsecid"
    tables_export_path: Optional[str] = PROJ_ROOT / "reports" / "tables"
    image_export_path: Optional[str] = PROJ_ROOT / "reports" / "img"


PathConfigs = Paths()
