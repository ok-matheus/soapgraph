from collections import defaultdict
from pathlib import Path
import time

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import pandas as pd

from soapgraph.config import Config
from soapgraph.data.data_process import split_neo4j_connection_string
from soapgraph.modeling.classifier.classifier import ClassificationList
from soapgraph.modeling.classifier.prompting import CLASSIFIER_SUMMARY_TEMPLATE
from soapgraph.modeling.generator.generator import Generator
from soapgraph.modeling.pipelines.pipelines import Pipeline
from soapgraph.modeling.retriever.rag_retriever import CleanNeo4jGraph

SUMMARIES_CYPHER = """
MATCH (adm:Admissions {hadm_id: $hadm_id})<-[:ADMITTED]-(patient:Patients)
MATCH path = (patient)-[*]->(node)
WHERE node.embeddings IS NOT NULL
AND ALL(step IN nodes(path) WHERE NOT step:Admissions OR step = adm)
WITH DISTINCT patient, node
RETURN patient.subject_id AS subject_id, node.label AS label, node.description AS description
ORDER BY id(node)
"""


class SummaryRoutingPipeline(Pipeline):
    """No-graph ablation: the evaluated LLM routes chunk summaries, not graph paths, to SOAP
    sections; each section's context is capped at SOAPGraph's token budget for it."""

    label = "summary_routing"
    classifier_template = CLASSIFIER_SUMMARY_TEMPLATE
    classifier_input = "summary"

    def __init__(self, model, neo4j_urls=None, results_data_dir: Path = Config.results_data_dir):
        user, password, uri = split_neo4j_connection_string(neo4j_urls or Config.neo4j.discharge_connection_string)
        self.graph = CleanNeo4jGraph(url=uri, username=user, password=password)
        self.generator = Generator(model.llm)
        self.classifier_chain = self.classifier_template | model.llm.with_structured_output(ClassificationList)
        notes = pd.read_parquet(results_data_dir / f"notes/soapgraph/{model.model_name.replace('/', '_')}.parquet")
        self.token_budgets = {note["hadm_id"]: note["sectioned_soap_context_tokens"] for _, note in notes.iterrows()}

    def cap_to_budget(self, contents: list[str], budget: int | None) -> list[str]:
        kept, used = [], 0
        for content in contents:
            tokens = self.estimate_tokens(content)
            if used + tokens > (budget or float("Inf")):
                continue
            kept.append(content)
            used += tokens
        return kept

    def run(self, hadm_id) -> dict | None:
        budgets = self.token_budgets.get(hadm_id) or {}
        if not any(budgets.values()):
            return None
        start_time = time.time()
        summaries = self.graph.query(SUMMARIES_CYPHER, params={"hadm_id": hadm_id})
        if not summaries:
            return None
        result = {"hadm_id": hadm_id, "subject_id": summaries[0]["subject_id"]}

        contents = [f"{s['label']}:\n{s['description']}" for s in summaries]
        classifier_inputs = contents if self.classifier_input == "summary" else [s["label"] for s in summaries]
        with get_usage_metadata_callback() as usage:
            responses = self.classifier_chain.batch([{self.classifier_input: x} for x in classifier_inputs])
        result["classification_input_tokens"], result["classification_output_tokens"] = self.usage_totals(usage)

        routed = defaultdict(list)
        assessment_joint = []
        for content, response in zip(contents, responses):
            sections = [c.strip().lower() for c in (response.classifications or []) if c not in (None, "None")]
            for section in dict.fromkeys(sections):
                if section != "assessment" and section in self.generator.prompting_templates:
                    routed[section].append(content)
                if section in ("subjective", "objective", "assessment"):
                    assessment_joint.append(content)
        routed["assessment"] = list(dict.fromkeys(assessment_joint))

        result["uncapped_context_tokens"] = {
            section: self.estimate_tokens("\n".join(items)) for section, items in routed.items()
        }
        result["sectioned_soap_context"] = {}
        result["sectioned_soap_context_tokens"] = {}
        section_generators = {}
        for section, prompt_template in self.generator.prompting_templates.items():
            kept = self.cap_to_budget(routed.get(section, []), budgets.get(section))
            if not kept:
                result[section] = "No relevant information found."
                continue
            context = "\n".join(kept)
            result["sectioned_soap_context"][section] = context
            result["sectioned_soap_context_tokens"][section] = self.estimate_tokens(context)
            section_generators[section] = (
                prompt_template.partial(context=context) | self.generator.chain | StrOutputParser()
            )

        with get_usage_metadata_callback() as usage:
            result |= RunnableParallel(section_generators).invoke({})
        result["generation_input_tokens"], result["generation_output_tokens"] = self.usage_totals(usage)
        result["generation_time_seconds"] = time.time() - start_time
        result["num_tokens"] = sum(result["sectioned_soap_context_tokens"].values())
        return result
