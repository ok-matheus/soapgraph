from functools import cached_property
import os
import re
from typing import Optional

from dotenv import dotenv_values, load_dotenv
from pydantic import BaseModel, computed_field

from soapgraph.config.paths import PathConfigs
from soapgraph.modeling.wrappers import LocalWrapper, RemoteWrapper

load_dotenv(override=True)
env = dotenv_values()
RANDOM_SEED = int(env.get("SEED", 42))
MODEL_TEMPERATURE = 0.0
MODEL_DISPLAY_NAMES = {
    "meta/llama-3.3-70b-instruct-maas": "Llama 3.3 70B",
    "meta-llama/Llama-3.3-70B-Instruct": "Llama 3.3 70B",
    "microsoft/mediphi": "MediPhi 3.8B",
    "microsoft/phi-4": "Phi-4 14B",
    "qwen/qwen3-next-80b-a3b-instruct-maas": "Qwen 3 Next 80B",
    "prometheus-eval/prometheus-7b-v2.0": "Prometheus v2 7B",
    "openai/gpt-oss-20b": "GPT OSS 20B",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "Mistral Small 3.2 24B",
    "opencompass/CompassJudger-2-7B-Instruct": "CompassJudger 2 7B",
    "Skywork/Skywork-Critic-Llama-3.1-8B": "Skywork Critic Llama 3.1 8B",
}


def server_port(model: str, default: int) -> int:
    model_key = "LLM_PORT_" + re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").upper()
    return int(os.environ.get(model_key) or os.environ.get("LLM_ROUTER_PORT") or default)


def display_model_name(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


class CloudSettings(BaseModel):
    aws_region_name: Optional[str] = env.get("AWS_REGION_NAME")
    aws_account_id: Optional[str] = env.get("AWS_ACCOUNT_ID")
    vertex_ai_project_id: Optional[str] = env.get("VERTEX_AI_PROJECT_ID")
    openai_base_url: Optional[str] = env.get("OPENAI_BASE_URL")
    openai_api_key: Optional[str] = env.get("OPENAI_API_KEY")
    hf_base_url: Optional[str] = env.get("HF_BASE_URL")
    hf_token: Optional[str] = env.get("HF_TOKEN")


cloud_settings = CloudSettings()


class ModelInventories(BaseModel):

    gliner_model: LocalWrapper = LocalWrapper(model_type="gliner", model_path=PathConfigs.gliner_model_path)
    glirel_model: LocalWrapper = LocalWrapper(model_type="glirel", model_path=PathConfigs.glirel_model_path)
    gliner_medsecid_model: LocalWrapper = LocalWrapper(
        model_type="gliner",
        model_path=PathConfigs.gliner_model_path,
        adapter_path=f"{PathConfigs.gliner_medsecid_model_path}/adapter",
        head_path=f"{PathConfigs.gliner_medsecid_model_path}/head.pt",
    )
    embedder: LocalWrapper = LocalWrapper(
        model_type="embedding",
        model_path=PathConfigs.embedding_model_path,
        device=env.get("EMBEDDING_MODEL_DEVICE", "cpu"),
        normalize_embeddings=True,
    )

    @computed_field
    @cached_property
    def prometheus_v2_7b(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("prometheus-eval/prometheus-7b-v2.0"),
            provider="openai",
            **{
                "model": "prometheus-eval/prometheus-7b-v2.0",
                "llm_host": cloud_settings.openai_base_url,
                "server_port": server_port("prometheus-eval/prometheus-7b-v2.0", 11600),
                "api_key": cloud_settings.openai_api_key,
                "model_parameters": {
                    "temperature": MODEL_TEMPERATURE,
                    "seed": RANDOM_SEED,
                },
            },
        )

    @computed_field
    @cached_property
    def gpt_oss_20b(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("openai/gpt-oss-20b"),
            provider="openai",
            **{
                "model": "openai/gpt-oss-20b",
                "llm_host": cloud_settings.openai_base_url,
                "server_port": server_port("openai/gpt-oss-20b", 11443),
                "api_key": cloud_settings.openai_api_key,
                "model_parameters": {
                    "temperature": MODEL_TEMPERATURE,
                    "seed": RANDOM_SEED,
                },
                "extra_body": {"cache_prompt": False},
            },
        )

    @computed_field
    @cached_property
    def llama_3_3_70b(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("meta-llama/Llama-3.3-70B-Instruct"),
            provider="huggingface",
            **{
                "model": "meta-llama/Llama-3.3-70B-Instruct",
                "llm_host": cloud_settings.hf_base_url,
                "api_key": cloud_settings.hf_token,
                "model_parameters": {
                    "temperature": MODEL_TEMPERATURE,
                    "seed": RANDOM_SEED,
                    "timeout": 100,
                    "max_tokens": 512,
                    "max_retries": 3,
                },
            },
        )

    @computed_field
    @cached_property
    def mistral_small_3_2_24b_instruct_2506(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("mistralai/Mistral-Small-3.2-24B-Instruct-2506"),
            provider="openai",
            **{
                "model": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
                "llm_host": cloud_settings.openai_base_url,
                "server_port": server_port("mistralai/Mistral-Small-3.2-24B-Instruct-2506", 11442),
                "api_key": cloud_settings.openai_api_key,
                "model_parameters": {
                    "temperature": MODEL_TEMPERATURE,
                    "seed": RANDOM_SEED,
                },
            },
        )

    @computed_field
    @cached_property
    def compass_judger_2_7b(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("opencompass/CompassJudger-2-7B-Instruct"),
            provider="openai",
            **{
                "model": "opencompass/CompassJudger-2-7B-Instruct",
                "filename": "opencompass_CompassJudger-2-7B.gguf",
                "llm_host": cloud_settings.openai_base_url,
                "server_port": server_port("opencompass/CompassJudger-2-7B-Instruct", 11437),
                "api_key": cloud_settings.openai_api_key,
                "model_parameters": {
                    "temperature": MODEL_TEMPERATURE,
                    "seed": RANDOM_SEED,
                },
            },
        )

    @computed_field
    @cached_property
    def skywork_critic_llama_3_1_8b(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("Skywork/Skywork-Critic-Llama-3.1-8B"),
            provider="openai",
            **{
                "model": "Skywork/Skywork-Critic-Llama-3.1-8B",
                "llm_host": cloud_settings.openai_base_url,
                "server_port": server_port("Skywork/Skywork-Critic-Llama-3.1-8B", 11438),
                "api_key": cloud_settings.openai_api_key,
                "model_parameters": {
                    "temperature": MODEL_TEMPERATURE,
                    "seed": RANDOM_SEED,
                },
            },
        )

    @computed_field
    @cached_property
    def mediphi_3_8b(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("microsoft/mediphi"),
            provider="openai",
            **{
                "model": "microsoft/mediphi",
                "llm_host": cloud_settings.openai_base_url,
                "server_port": server_port("microsoft/mediphi", 11430),
                "api_key": cloud_settings.openai_api_key,
                "model_parameters": {
                    "temperature": MODEL_TEMPERATURE,
                    "seed": RANDOM_SEED,
                },
                "extra_body": {"cache_prompt": False},
            },
        )

    @computed_field
    @cached_property
    def microsoft_phi_4_14b(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("microsoft/phi-4"),
            provider="openai",
            **{
                "model": "microsoft/phi-4",
                "llm_host": cloud_settings.openai_base_url,
                "server_port": server_port("microsoft/phi-4", 11435),
                "api_key": cloud_settings.openai_api_key,
                "model_parameters": {
                    "temperature": MODEL_TEMPERATURE,
                    "seed": RANDOM_SEED,
                },
                "extra_body": {"cache_prompt": False},
            },
        )

    @computed_field
    @cached_property
    def qwen_3_next_80b(self) -> RemoteWrapper:
        return RemoteWrapper(
            model_title=MODEL_DISPLAY_NAMES.get("qwen/qwen3-next-80b-a3b-instruct-maas"),
            provider="google",
            **{
                "model_project": cloud_settings.vertex_ai_project_id,
                "endpoint_id": "EDIT_ME",
                "model_location": None,
                "server_type": "custom_endpoint",
                "model": "qwen/qwen3-next-80b-a3b-instruct-maas",
                "model_parameters": {
                    "seed": RANDOM_SEED,
                    "temperature": MODEL_TEMPERATURE,
                },
            },
        )


ModelInventory = ModelInventories()
