from functools import cached_property


class GlinerWrapper:  # pylint: disable=too-few-public-methods
    def __init__(self, model_path, adapter_path=None, head_path=None, **model_kwargs):
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.head_path = head_path
        self.model_kwargs = model_kwargs

    @cached_property
    def model(self):
        from gliner2 import (  # pylint: disable=import-outside-toplevel,no-name-in-module
            GLiNER2,
        )

        model = GLiNER2.from_pretrained(self.model_path, **self.model_kwargs)
        if self.adapter_path:
            from peft import PeftModel  # pylint: disable=import-outside-toplevel
            import torch  # pylint: disable=import-outside-toplevel

            PeftModel.from_pretrained(model, self.adapter_path)
            if self.head_path:
                unexpected = model.load_state_dict(
                    torch.load(self.head_path, map_location="cpu"), strict=False
                ).unexpected_keys
                if unexpected:
                    raise ValueError(f"Classifier head keys not found in the model: {unexpected[:5]}")
            model.eval()
        return model
