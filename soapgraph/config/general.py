from functools import cached_property

from dotenv import dotenv_values, load_dotenv
from loguru import logger
from pydantic import BaseModel, computed_field

from soapgraph.config.models import RANDOM_SEED, ModelInventory
from soapgraph.config.paths import Paths
from soapgraph.modeling.wrappers import LocalWrapper, RemoteWrapper

logger.info("Loading configuration based on environments")
load_dotenv(override=True)
env = dotenv_values()


class Neo4jSettings(BaseModel):
    connection_string: str = env.get("NEO4J_URI")  # bolt://username:password@host:port
    discharge_connection_string: str = env.get("NEO4J_DISCHARGE_URI")  # bolt://username:password@host:port
    discharge_connection_string_raw: str = env.get("NEO4J_RAW_URI")  # bolt://username:password@host:port
    medsecid_connection_string: str = env.get("NEO4J_MEDSECID_URI")  # bolt://username:password@host:port


class Configuration(Paths):
    seed: int = RANDOM_SEED
    num_questions: int = env.get("N_QUESTIONS", 10)
    # In case to be downloaded via physionet website
    physionet_username: str = env.get("PHYSIONET_USERNAME")
    physionet_password: str = env.get("PHYSIONET_PASSWORD")
    physionet_mimic_iv_dataset_properties: dict = {
        "hosp": {
            "base_url": "https://physionet.org/files/mimiciv/3.1/",
            "dataset_zip_url": "https://physionet.org/content/mimiciv/get-zip/3.1/",
        },
        "icu": {
            "base_url": "https://physionet.org/files/mimiciv/3.1/",
            "dataset_zip_url": "https://physionet.org/content/mimiciv/get-zip/3.1/",
        },
        "ed": {
            "base_url": "https://physionet.org/files/mimic-iv-ed/2.2/",
            "dataset_zip_url": "https://physionet.org/content/mimic-iv-ed/get-zip/2.2/",
        },
    }
    physionet_mimic_notes_dataset_properties: dict = {
        "note": {
            "base_url": "https://physionet.org/files/mimic-iv-note/2.2/",
            "dataset_zip_url": "https://physionet.org/content/mimic-iv-note/get-zip/2.2/",
        },
    }
    physionet_mimic_iii_notes_url: str = "https://physionet.org/files/mimiciii/1.4/NOTEEVENTS.csv.gz"
    medsecid_annotations_url: str = "https://zenodo.org/record/7150451/files/section-id-annotations.zip"
    mimic_subfolder: str = "MIMIC-IV"
    chunk_size: int = 200_000
    extract_mimic_zip: bool = False
    extract_mimic_gz: bool = False
    bootstrap_n: int = 5_000

    @computed_field
    @cached_property
    def main_initial_judge(self) -> RemoteWrapper:
        return ModelInventory.prometheus_v2_7b

    @computed_field
    @cached_property
    def qa_root_evaluator(self) -> RemoteWrapper:
        qa_oss_20b = ModelInventory.gpt_oss_20b
        return qa_oss_20b

    @computed_field
    @cached_property
    def gliner_model(self) -> LocalWrapper:
        return ModelInventory.gliner_model

    @computed_field
    @cached_property
    def glirel_model(self) -> LocalWrapper:
        return ModelInventory.glirel_model

    @computed_field
    @cached_property
    def gliner_medsecid_model(self) -> LocalWrapper:
        return ModelInventory.gliner_medsecid_model

    @computed_field
    @cached_property
    def embedding_model(self) -> LocalWrapper:
        return ModelInventory.embedder

    @computed_field
    @cached_property
    def qa_evaluator_models(self) -> list[RemoteWrapper]:
        llama_3_3_70b = ModelInventory.llama_3_3_70b
        gpt_oss_20b = ModelInventory.gpt_oss_20b
        return [
            gpt_oss_20b,
            llama_3_3_70b,
        ]

    @computed_field
    @cached_property
    def document_summarization_model(self) -> RemoteWrapper:
        return ModelInventory.llama_3_3_70b

    @computed_field
    @cached_property
    def llm_judge_panel(self) -> list[RemoteWrapper]:
        return [
            ModelInventory.mistral_small_3_2_24b_instruct_2506,
            ModelInventory.gpt_oss_20b,
            ModelInventory.compass_judger_2_7b,
            ModelInventory.skywork_critic_llama_3_1_8b,
            ModelInventory.prometheus_v2_7b,
        ]

    @computed_field
    @cached_property
    def evaluated_models(self) -> list[RemoteWrapper]:

        return [
            ModelInventory.microsoft_phi_4_14b,
            ModelInventory.mediphi_3_8b,
            ModelInventory.llama_3_3_70b,
            ModelInventory.qwen_3_next_80b,
        ]

    @computed_field
    @cached_property
    def evaluator_models(self) -> list[RemoteWrapper]:
        gpt_oss = ModelInventory.gpt_oss_20b
        prometheus = ModelInventory.prometheus_v2_7b
        return [gpt_oss, prometheus]

    neo4j: Neo4jSettings = Neo4jSettings()


Config = Configuration()

# This will work
# If tqdm is installed, configure loguru with tqdm.write
# https://github.com/Delgan/loguru/issues/135
try:
    from tqdm import tqdm

    logger.remove(0)
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
except ModuleNotFoundError:
    pass
