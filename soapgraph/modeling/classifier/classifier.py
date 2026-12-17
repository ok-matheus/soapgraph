from typing import Literal

from pydantic import BaseModel, Field, field_validator

from soapgraph.config import Config
from soapgraph.modeling.classifier.prompting import CLASSIFIER_TEMPLATE


class ClassificationList(BaseModel):
    classifications: list[Literal["subjective", "objective", "assessment", "plan", None]] = Field(
        ...,
        description="List of classifications assigned to the input text as `subjective`, `objective`, `assessment`, `plan` or `None`.",
    )

    @field_validator("classifications", mode="before")
    @classmethod
    def none_labels(cls, values):
        return [
            None if isinstance(value, str) and value.strip().lower() in {"none", "null"} else value for value in values
        ]


class Classifier:
    def __init__(self, llm=None):
        self.models_dir = Config.models_dir
        self.llm = llm or Config.evaluated_models[0].llm
        self.prompt = CLASSIFIER_TEMPLATE

    def get_chain(self):
        return self.llm.with_structured_output(ClassificationList)

    def classify(self, input_text: str) -> list[str]:
        response = self.llm.invoke({"path": input_text})
        return response
