from pydantic import BaseModel, Field


class TraceableOutput(BaseModel):
    reasoning: list[str] = Field(description="Facts provided in context leading to the final answer.")
    answer: str = Field(description="The SOAP Note Section.")
