from functools import cached_property
from importlib import import_module
from typing import Any

from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema

_PROVIDER_MODULES = {
    "aws": ("soapgraph.modeling.wrappers.remote_wrapper.aws_wrapper", "AWSWrapper"),
    "google": ("soapgraph.modeling.wrappers.remote_wrapper.google_wrapper", "GoogleWrapper"),
    "openai": ("soapgraph.modeling.wrappers.remote_wrapper.openai_wrapper", "OpenAIWrapper"),
    "ollama": ("soapgraph.modeling.wrappers.remote_wrapper.ollama_wrapper", "OllamaWrapper"),
    "huggingface": ("soapgraph.modeling.wrappers.remote_wrapper.huggingface_wrapper", "HuggingFaceWrapper"),
}


class RemoteWrapper:
    def __init__(self, model_title, provider, server_type=None, **model_kwargs):
        self.model_title = model_title
        self.model_name = model_kwargs.get("model", model_title)
        self.server_type = server_type
        self.provider = provider
        self.model_kwargs = model_kwargs | {
            "server_type": server_type,
        }
        self.wrapper = self.get_wrapper()
        if not hasattr(self.wrapper, "get_langchain_llm"):
            raise ValueError(f"The wrapper for provider {provider} does not have a 'get_langchain_llm' attribute.")

    @cached_property
    def llm(self):
        return self.wrapper.get_langchain_llm()

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("llm", "wrapper")}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.wrapper = self.get_wrapper()

    def __repr__(self):
        return f"RemoteWrapper<{self.model_title!r} {self.provider!r}>"

    def get_wrapper(self):
        key = self.provider.lower()
        if key not in _PROVIDER_MODULES:
            raise ValueError(f"Provider {self.provider} is not supported.")
        module_path, class_name = _PROVIDER_MODULES[key]
        wrapper_class = getattr(import_module(module_path), class_name)
        return wrapper_class(**self.model_kwargs)

    def with_port(self, server_port: int, model_title: str | None = None) -> "RemoteWrapper":
        kwargs = {k: v for k, v in self.model_kwargs.items() if k != "server_type"}
        kwargs["server_port"] = server_port
        return RemoteWrapper(
            model_title=model_title or self.model_title,
            provider=self.provider,
            server_type=self.server_type,
            **kwargs,
        )

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler  # pylint: disable=unused-argument
    ) -> core_schema.CoreSchema:
        return core_schema.is_instance_schema(cls)
