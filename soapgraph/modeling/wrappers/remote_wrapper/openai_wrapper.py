import os
from urllib.parse import urlparse, urlunparse

from langchain_openai import ChatOpenAI
from loguru import logger


class OpenAIWrapper:  # disable pylint: disable=too-few-public-methods
    """Wrapper for OpenAI wrapped model operations."""

    def __init__(
        self,
        llm_host: str,
        api_key: str,
        server_port: int | str | None = None,
        server_type: str = "openai",
        **model_kwargs,
    ):
        self.server_port = server_port
        self.server_type = server_type
        self._api_key = api_key
        self.llm_host_address = llm_host
        self.model_kwargs = model_kwargs
        self.model_name = model_kwargs.get("model")
        self.model_parameters = model_kwargs.get("model_parameters", {})
        if not self.model_name:
            raise ValueError("model_name must be provided in kwargs for OpenAIWrapper.")

    @property
    def llm_host(self) -> str:
        has_scheme = "://" in self.llm_host_address
        url_to_parse = self.llm_host_address if has_scheme else f"http://{self.llm_host_address}"
        parsed = urlparse(url_to_parse)
        new_netloc = f"{parsed.hostname}:{self.server_port}"
        reconstructed = urlunparse(parsed._replace(netloc=new_netloc))
        return reconstructed if has_scheme else reconstructed.replace("http://", "", 1)

    def get_langchain_llm(
        self,
    ) -> ChatOpenAI:
        """
        Get ChatOpenAI LLM for LangChain integration.
        """
        try:
            model_name = self.model_name + os.environ.get("LLM_MODEL_SUFFIX", "")
            model_parameters = dict(self.model_parameters)
            max_tokens = model_parameters.pop("max_tokens", None)

            logger.info(f"Using external API: {self.llm_host}")
            llm = ChatOpenAI(
                model=model_name,
                temperature=model_parameters.pop("temperature", 0),
                openai_api_base=self.llm_host,
                openai_api_key=self._api_key,
                seed=model_parameters.pop("seed", 42),
                max_tokens=max_tokens,
                request_timeout=model_parameters.pop("request_timeout", None),
                max_retries=model_parameters.pop("max_retries", 3),
                extra_body=model_parameters.pop("extra_body", None),
                model_kwargs=model_parameters,
            )
            logger.success("OpenAI API Compatible model loaded successfully")
            return llm

        except Exception as e:
            logger.error(f"Failed to create OpenAI API Compatible LLM: {e}")
            raise e
