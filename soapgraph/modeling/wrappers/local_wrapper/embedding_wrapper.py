from functools import cached_property


class EmbeddingWrapper:
    def __init__(self, model_path, device: str = "cpu", normalize_embeddings: bool = True, **model_kwargs):
        self.model_path = model_path
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.model_kwargs = model_kwargs

    @cached_property
    def model(self):
        from sentence_transformers import (  # pylint: disable=import-outside-toplevel,no-name-in-module
            SentenceTransformer,
        )

        return SentenceTransformer(self.model_path, device=self.device, **self.model_kwargs)

    def _encode(self, inputs):
        return self.model.encode(
            inputs, normalize_embeddings=self.normalize_embeddings, convert_to_tensor=True
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)
