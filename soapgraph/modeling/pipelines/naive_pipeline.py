from pathlib import Path
import time

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.prompts import (
    ChatPromptTemplate,
)
import pandas as pd

from soapgraph.config import Config
from soapgraph.modeling.generator import SOAPNote
from soapgraph.modeling.generator.prompting import PRE_PROMPT, SECTION_SYSTEM_PROMPTS
from soapgraph.modeling.pipelines.pipelines import Pipeline


class NaivePipeline(Pipeline):
    label = "naive"

    def __init__(self, model, interim_path: Path = Config.interim_data_dir):
        self.llm = model.llm
        self.notes = pd.read_csv(
            interim_path / "note/discharge.csv", dtype={"hadm_id": str, "subject_id": str, "text": str}
        )

    def generate_chain(self):
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    f"""{PRE_PROMPT.format(section="all")}
                                {"".join([f"{section}: {prompt}\n" for section, prompt in SECTION_SYSTEM_PROMPTS.items()])}""",
                ),
                (
                    "human",
                    """"Given the following patient discharge note, generate a complete SOAP note: \n
                    {text}""",
                ),
            ]
        )
        return prompt | self.llm.with_structured_output(SOAPNote)

    def run(self, hadm_id: int) -> dict:
        note = self.notes[self.notes["hadm_id"] == str(hadm_id)].iloc[0]
        start = time.time()
        chain = self.generate_chain()
        with get_usage_metadata_callback() as usage:
            result = chain.invoke({"text": note["text"]})
        generation_input_tokens, generation_output_tokens = self.usage_totals(usage)
        end = time.time()
        generation_time = end - start
        result_row = {
            "hadm_id": hadm_id,
            "subject_id": note["subject_id"],
            "subjective": result.subjective,
            "objective": result.objective,
            "assessment": result.assessment,
            "plan": result.plan,
            "generation_time_seconds": generation_time,
            "num_tokens": self.estimate_tokens(note["text"]),
            "classification_input_tokens": 0,
            "classification_output_tokens": 0,
            "generation_input_tokens": generation_input_tokens,
            "generation_output_tokens": generation_output_tokens,
        }
        return result_row
