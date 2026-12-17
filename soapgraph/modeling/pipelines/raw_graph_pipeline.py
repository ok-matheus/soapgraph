from collections import defaultdict

from soapgraph.config import Config
from soapgraph.modeling.classifier.classifier import ClassificationList
from soapgraph.modeling.pipelines.graph_pipeline import SOAPGraphPipeline

NODE_TYPE_SECTIONS = {
    "PERSONAL_INFORMATION": ("subjective",),
    "ALLERGIES": ("subjective",),
    "MEDICAL_HISTORY": ("subjective",),
    "FAMILY_HISTORY": ("subjective",),
    "SOCIAL_HISTORY": ("subjective",),
    "HISTORY_OF_PRESENT_ILLNESS": ("subjective",),
    "CHIEF_COMPLAINT": ("subjective",),
    "SYMPTOMS": ("subjective", "assessment"),
    "MEDICATIONS_ON_ADMISSION": ("subjective", "plan"),
    "VITAL_SIGNS": ("objective",),
    "PHYSICAL_EXAM_FINDINGS": ("objective",),
    "LAB_RESULTS": ("objective",),
    "IMAGING_FINDINGS": ("objective",),
    "PROCEDURES": ("objective",),
    "PSYCHOLOGICAL_EVALUATION": ("objective",),
    "HOSPITAL_COURSE": ("objective", "assessment", "plan"),
    "DIAGNOSES": ("assessment", "plan"),
    "DISCHARGE_MEDICATIONS": ("plan",),
    "DISCHARGE_INSTRUCTIONS": ("plan",),
    "DISCHARGE_PLAN": ("plan",),
    "DISCHARGE_DISPOSITION": ("plan",),
    "DISCHARGE_CONDITION": ("objective", "plan"),
}

NOTE_ORDER_CYPHER = """
MATCH (head {passage_hadm_id: $hadm_id}) WHERE NOT ()-[:NEXT]->(head)
MATCH chain = (head)-[:NEXT*0..]->(passage)
RETURN passage.id AS id, length(chain) AS position
"""

NODE_TYPE_CYPHER = """
MATCH (node) WHERE node.id IN $ids
RETURN node.id AS id, labels(node)[0] AS type
"""


class RawGraphPipeline(SOAPGraphPipeline):
    """Raw-text graph: passages go to their sections by node type and are read along the note's NEXT chain."""

    label = "soapgraph_raw_typed_dep_ord"
    raw_mode = True

    def __init__(self, model, neo4j_urls=None):
        super().__init__(model, neo4j_urls)
        self.positions = {}

    @staticmethod
    def passage(label, text) -> str:
        return f"{text}\n"

    def run(self, hadm_id) -> dict:
        self.positions = {
            row["id"]: row["position"]
            for row in self.retriever.get_retriever().query(NOTE_ORDER_CYPHER, params={"hadm_id": str(hadm_id)})
        }
        return super().run(hadm_id)

    def build_sectioned_responses(self, initial_context, source) -> dict:
        self.result["subject_id"] = initial_context.get("Patient Information", {}).get("subject_id")
        initial_context.pop("Patient Information", None)
        self.result["path_lengths"] = [len(records) for records in initial_context.values()]
        self.result["classification_input_tokens"] = self.result["classification_output_tokens"] = 0
        routed = defaultdict(dict)
        for records in initial_context.values():
            for record in records:
                if not record.get("label"):
                    continue
                sections = NODE_TYPE_SECTIONS.get(record.get("template_type"), ())
                if set(sections) & {"subjective", "objective", "assessment"}:
                    sections += ("assessment",)
                for section in sections:
                    routed[section].setdefault(record.get("description", ""), record)
        return {
            section: {
                "classification": ClassificationList(classifications=[section]),
                "records": [
                    (record["label"], text)
                    for text, record in sorted(
                        records.items(), key=lambda item: self.positions.get(item[1].get("id"), float("inf"))
                    )
                ],
            }
            for section, records in sorted(routed.items(), key=lambda item: item[0] != "assessment")
        }


class RawTypedDepPipeline(RawGraphPipeline):
    """Raw-text graph routed by node type, titles kept, no note order."""

    label = "soapgraph_raw_typed_dep"
    passage = staticmethod(SOAPGraphPipeline.passage)

    def run(self, hadm_id) -> dict:
        return SOAPGraphPipeline.run(self, hadm_id)


class SummaryTypedPipeline(RawTypedDepPipeline):
    """Summary graph routed by node type, titles kept, no note order."""

    label = "soapgraph_typed_dep"

    def __init__(self, model, neo4j_urls=None):
        super().__init__(model, neo4j_urls or Config.neo4j.discharge_connection_string)

    def build_sectioned_responses(self, initial_context, source) -> dict:
        records = [
            record
            for path, path_records in initial_context.items()
            if path != "Patient Information"
            for record in path_records
        ]
        types = {
            row["id"]: row["type"]
            for row in self.retriever.get_retriever().query(
                NODE_TYPE_CYPHER, params={"ids": [record.get("id") for record in records]}
            )
        }
        for record in records:
            record["template_type"] = types.get(record.get("id"))
        return super().build_sectioned_responses(initial_context, source)
