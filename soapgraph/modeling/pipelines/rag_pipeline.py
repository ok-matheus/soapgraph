from collections import defaultdict
from pathlib import Path
import time

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import pandas as pd

from soapgraph.config import Config
from soapgraph.modeling.generator.generator import Generator
from soapgraph.modeling.pipelines.pipelines import Pipeline
from soapgraph.modeling.retriever.rag_retriever import RagRetriever


class RAGPipeline(Pipeline):
    label = "rag_pipeline"

    def __init__(
        self,
        model,
        neo4j_urls=None,
        results_data_dir: Path = Config.results_data_dir,
    ):
        neo4j_urls = neo4j_urls or Config.neo4j.discharge_connection_string
        self.generator = Generator(model.llm)
        self.retriever = RagRetriever(neo4j_urls)
        self.result = {}
        self.max_retries = 5
        notes = pd.read_parquet(results_data_dir / f"notes/soapgraph/{model.model_name.replace('/', '_')}.parquet")
        self.token_budgets = defaultdict(int)
        for _, note in notes.iterrows():
            self.token_budgets[note["hadm_id"]] = note["sectioned_soap_context_tokens"]

    def build_section_context(self, section, hadm_id) -> str:
        section_context = self.retriever.build_context(hadm_id, section)
        if not section_context:
            return ""
        prompt_template = self.generator.prompting_templates.get(section)
        if not prompt_template:
            return ""
        token_budget = 0
        res_context = []
        for sc in section_context:
            if token_budget + self.estimate_tokens(sc) > (
                self.token_budgets.get(hadm_id, {}).get(section) or float("Inf")
            ):
                continue
            token_budget += self.estimate_tokens(sc)
            res_context.append(sc)
        return "\n".join(res_context)

    def run(self, hadm_id: str) -> dict | None:
        # Parallelizing all sections to be generated in parallel.
        self.result = {}
        start_time = time.time()
        section_contexts = defaultdict(str)
        response = {}
        budgets = self.token_budgets.get(hadm_id) or {}
        if (isinstance(budgets, dict) and not any(budgets.values())) or not budgets:
            return None
        response["subject_id"] = self.retriever.get_subject_id_from_admission(hadm_id)
        if not response["subject_id"]:
            return None
        response["hadm_id"] = hadm_id
        response["sectioned_soap_context"] = defaultdict(str)
        response["sectioned_soap_context_tokens"] = defaultdict(int)
        for section, prompt_template in self.generator.prompting_templates.items():
            sections = [section]
            if sections == ["assessment"]:
                sections += ["subjective", "objective"]
            section_context = []
            for sec in sections:
                context = self.build_section_context(sec, hadm_id)
                response["sectioned_soap_context_tokens"][section] += self.estimate_tokens(context)
                if context:
                    section_context.append(context)
            if section_context:
                section_contexts[section] = response["sectioned_soap_context"][section] = "\n".join(section_context)
                chain = (
                    prompt_template.partial(**{"context": section_contexts[section]})
                    | self.generator.chain
                    | StrOutputParser()
                )
                section_contexts[section] = chain
            else:
                response[section] = "No relevant information found."
        for i in range(self.max_retries):
            try:
                with get_usage_metadata_callback() as usage:
                    response = response | RunnableParallel(section_contexts).invoke({})
                    (
                        self.result["generation_input_tokens"],
                        self.result["generation_output_tokens"],
                    ) = self.usage_totals(usage)
                    break
            except Exception as e:
                if i == self.max_retries - 1:
                    raise e
                time.sleep(2 ** (i + 2))
        end_time = time.time()
        self.result["generation_time_seconds"] = end_time - start_time
        self.result["classification_input_tokens"] = self.result["classification_output_tokens"] = 0
        self.result["num_tokens"] = sum(v or 0 for v in response["sectioned_soap_context_tokens"].values())
        self.result.update(response)
        return self.result
