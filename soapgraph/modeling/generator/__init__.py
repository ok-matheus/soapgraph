# Generator module
from pydantic import BaseModel, Field


class SOAPNote(BaseModel):
    subjective: str = Field(
        ...,
        description="Subjective Section, Information reported by the patient, such as symptoms, health history, and personal experiences related to their condition and chief complaints, past diagnosis, etc",
    )
    objective: str = Field(
        ...,
        description="Objective Section, Measurable, observable data collected by healthcare professionals, including physical examination findings, vital signs, results from diagnostic tests, etc.",
    )
    assessment: str = Field(
        ...,
        description="Assessment Section, Healthcare professional's analysis and interpretation of the subjective and objective information, leading to a diagnosis or identification of the patient's condition.",
    )
    plan: str = Field(
        ...,
        description="Plan Section, Proposed treatment strategy, including medications, therapies, follow-up tests, patient education and general instructions.",
    )
