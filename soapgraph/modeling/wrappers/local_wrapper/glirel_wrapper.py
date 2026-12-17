from functools import cached_property


class GlirelWrapper:  # pylint: disable=too-few-public-methods
    def __init__(self, model_path, **model_kwargs):
        self.model_path = model_path
        self.model_kwargs = model_kwargs

    @cached_property
    def model(self):
        from glirel import (  # pylint: disable=import-outside-toplevel,no-name-in-module
            GLiREL,
        )

        return GLiREL.from_pretrained(self.model_path, **self.model_kwargs)
