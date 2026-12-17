from collections import defaultdict
from copy import deepcopy
import time

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

from soapgraph.config import Config
from soapgraph.modeling.classifier.classifier import Classifier
from soapgraph.modeling.generator.generator import Generator
from soapgraph.modeling.pipelines.pipelines import Pipeline
from soapgraph.modeling.retriever.graph_retriever import GraphRetriever

neo4j_map = {
    "raw": Config.neo4j.discharge_connection_string_raw,
    "summary": Config.neo4j.discharge_connection_string,
    "medsecid": Config.neo4j.medsecid_connection_string,
}


class SOAPGraphPipeline(Pipeline):
    label = "soapgraph"
    raw_mode = False

    def __init__(
        self,
        model,
        neo4j_urls=None,
    ):
        neo4j_urls = neo4j_urls or (
            Config.neo4j.discharge_connection_string_raw if self.raw_mode else Config.neo4j.discharge_connection_string
        )
        self.generator = Generator(model.llm)
        self.classifier = Classifier(model.llm)
        self.retriever = GraphRetriever(neo4j_url=neo4j_urls)
        self.result = {}
        self.max_retries = 1

    @staticmethod
    def passage(label, text) -> str:
        return f"{label}:\n{text}\n"

    def parallel_classify_and_retrieve(self, path) -> dict:
        pipeline = {
            "classification": self.classifier.prompt.partial(path=path) | self.classifier.get_chain(),
        }
        return RunnableParallel(pipeline)

    def build_sectioned_responses(self, initial_context, source) -> RunnableParallel:
        classification_responses = {}
        path_classifier = {}
        path_contents = {}
        path_records = {}
        self.result["subject_id"] = initial_context.get("Patient Information", {}).get("subject_id")
        initial_context.pop("Patient Information", None)
        self.result["path_lengths"] = []
        for path, records in initial_context.items():
            self.result["path_lengths"].append(len(records))
            path_classifier[path] = self.parallel_classify_and_retrieve(path)
            if source == "discharge_notes":
                path_records[path] = [
                    (record.get("label", ""), record.get("description", ""))
                    for record in records
                    if record.get("label")
                ]
                path_contents[path] = "\n".join(f"{label}:\n{description}" for label, description in path_records[path])
        for i in range(self.max_retries):
            try:
                with get_usage_metadata_callback() as usage:
                    classification_responses = RunnableParallel(path_classifier).invoke({})
                    (
                        self.result["classification_input_tokens"],
                        self.result["classification_output_tokens"],
                    ) = self.usage_totals(usage)
                    for path, content in path_contents.items():
                        classification_responses[path]["acquired_data"] = content
                        classification_responses[path]["records"] = path_records[path]
                    return classification_responses
            except Exception as e:
                if i == self.max_retries - 1:
                    raise e
                time.sleep(2 ** (i + 2))
        return {}

    def run(self, hadm_id) -> dict | None:  # pylint: disable=too-many-branches,too-many-statements
        # Parallelizing all sections to be generated in parallel.
        start_time = time.time()
        section_contexts = defaultdict(str)
        initial_context = self.retriever.build_pre_context(hadm_id=hadm_id, source_type="discharge_notes")
        if not initial_context:
            # Not found in the database
            return None
        classified_information = self.build_sectioned_responses(initial_context, source="discharge_notes")
        parallel_section_generators = {}
        assessment_joint_context = []
        assessment_joint_context = []
        self.result["sectioned_soap_context_tokens"] = defaultdict(int)
        seen_chunks = defaultdict(set)
        for _, information in classified_information.items():
            classifications = information["classification"]
            if not classifications.classifications:
                continue
            classifications = [c for c in classifications.classifications if c is not None and c != "None"]
            for classification in classifications:
                section = classification.strip().lower()
                prompt_template = self.generator.prompting_templates.get(section)
                if self.raw_mode:
                    records = information.get("records", [])
                    if prompt_template and section != "assessment":
                        fresh = [(label, text) for label, text in records if text not in seen_chunks[section]]
                        seen_chunks[section].update(text for _, text in fresh)
                        section_contexts[section] += "".join(self.passage(label, text) for label, text in fresh)
                    if section in ["subjective", "objective", "assessment"]:
                        fresh = [(label, text) for label, text in records if text not in seen_chunks["assessment"]]
                        seen_chunks["assessment"].update(text for _, text in fresh)
                        assessment_joint_context.append("".join(self.passage(label, text) for label, text in fresh))
                    continue
                content = information.get("acquired_data", "") + "\n"
                if prompt_template and section != "assessment":
                    section_contexts[section] += content
                if section in ["subjective", "objective", "assessment"]:
                    assessment_joint_context.append(content)
        section_contexts["assessment"] += "".join(dict.fromkeys(assessment_joint_context))
        for section, context in section_contexts.items():
            self.result["sectioned_soap_context_tokens"][section] += self.estimate_tokens(context)
        context_tokens = self.result.get("sectioned_soap_context_tokens") or {}
        if not any(context_tokens.values()):
            return None
        self.result["sectioned_soap_context"] = deepcopy(section_contexts)
        response = {}
        for section, prompt_template in self.generator.prompting_templates.items():
            if section_contexts.get(section):
                parallel_section_generators[section] = (
                    prompt_template.partial(**{"context": section_contexts[section]})
                    | self.generator.chain
                    | StrOutputParser()
                )
            else:
                response[section] = "No relevant information found."
        for i in range(self.max_retries):
            try:
                with get_usage_metadata_callback() as usage:
                    response = response | RunnableParallel(parallel_section_generators).invoke({})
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
        self.result["num_tokens"] = sum(v or 0 for v in self.result["sectioned_soap_context_tokens"].values())
        self.result["hadm_id"] = hadm_id
        self.result.update(response)
        return self.result


class SOAPGraphPipelineRaw(SOAPGraphPipeline):
    label = "soapgraph_raw"
    raw_mode = True
