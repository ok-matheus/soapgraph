from importlib import import_module
from typing import Any

from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema

MODEL_MAPPINGS = {
    "gliner": ("soapgraph.modeling.wrappers.local_wrapper.gliner_wrapper", "GlinerWrapper"),
    "glirel": ("soapgraph.modeling.wrappers.local_wrapper.glirel_wrapper", "GlirelWrapper"),
    "embedding": ("soapgraph.modeling.wrappers.local_wrapper.embedding_wrapper", "EmbeddingWrapper"),
}


class LocalWrapper:
    def __init__(self, model_type, model_path, **model_kwargs):
        self.model_type = model_type
        self.model_path = str(model_path)
        self.model_kwargs = model_kwargs
        self.wrapper = self.get_wrapper()

    def get_wrapper(self):
        key = self.model_type.lower()
        if key not in MODEL_MAPPINGS:
            raise ValueError(f"Model type {self.model_type} is not supported.")
        module_path, class_name = MODEL_MAPPINGS[key]
        wrapper_class = getattr(import_module(module_path), class_name)
        return wrapper_class(self.model_path, **self.model_kwargs)

    def __getattr__(self, name):
        return getattr(self.wrapper, name, None)

    def __repr__(self):
        return f"LocalWrapper<{self.model_type!r} {self.model_path!r}>"

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler  # pylint: disable=unused-argument
    ) -> core_schema.CoreSchema:
        return core_schema.is_instance_schema(cls)
