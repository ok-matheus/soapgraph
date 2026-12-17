# pylint: disable=too-few-public-methods
from langchain_openai import ChatOpenAI


class HuggingFaceWrapper:
    """Wrapper for HuggingFace model operations."""

    def __init__(
        self,
        llm_host: str,
        server_type: str,
        api_key: str = None,
        model: str = None,
        **model_kwargs,  # ignore
    ):
        self.server_type = server_type
        self.llm_host = llm_host
        self.model = model
        self.api_key = api_key
        self.model_parameters = model_kwargs.get("model_parameters", {})

    def get_langchain_llm(
        self,
    ) -> ChatOpenAI:
        """
        Get HuggingFaceEndpoint LLM for LangChain integration.
        """
        try:
            if not self.api_key:
                raise ValueError("API key must be provided for HuggingFace Endpoint.")
            llm = ChatOpenAI(
                model=self.model,
                base_url=self.llm_host,
                api_key=self.api_key,
                timeout=self.model_parameters.pop("timeout", 30),
                temperature=self.model_parameters.pop("temperature", 0.0),
                seed=self.model_parameters.pop("seed", 42),
                **self.model_parameters,
            )
            return llm

        except Exception as e:
            raise e
