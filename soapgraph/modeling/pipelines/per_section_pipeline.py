from pathlib import Path
import time

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import pandas as pd

from soapgraph.config import Config
from soapgraph.modeling.generator.generator import Generator
from soapgraph.modeling.pipelines.pipelines import Pipeline


class PerSectionPipeline(Pipeline):
    """Full discharge note to every section call: per-section generation without retrieval."""

    label = "per_section"

    def __init__(self, model, interim_path: Path = Config.interim_data_dir):
        self.generator = Generator(model.llm)
        self.notes = pd.read_csv(
            interim_path / "note/discharge.csv", dtype={"hadm_id": str, "subject_id": str, "text": str}
        )

    def run(self, hadm_id: str) -> dict | None:
        note = self.notes[self.notes["hadm_id"] == str(hadm_id)].iloc[0]
        section_generators = {
            section: prompt_template.partial(context=note["text"]) | self.generator.chain | StrOutputParser()
            for section, prompt_template in self.generator.prompting_templates.items()
        }
        start_time = time.time()
        with get_usage_metadata_callback() as usage:
            response = RunnableParallel(section_generators).invoke({})
        generation_input_tokens, generation_output_tokens = self.usage_totals(usage)
        return response | {
            "hadm_id": hadm_id,
            "subject_id": note["subject_id"],
            "generation_time_seconds": time.time() - start_time,
            "num_tokens": self.estimate_tokens(note["text"]),
            "classification_input_tokens": 0,
            "classification_output_tokens": 0,
            "generation_input_tokens": generation_input_tokens,
            "generation_output_tokens": generation_output_tokens,
        }
