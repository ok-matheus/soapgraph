from soapgraph.modeling.pipelines.graph_pipeline import (
    SOAPGraphPipeline,
    SOAPGraphPipelineRaw,
)
from soapgraph.modeling.pipelines.naive_pipeline import NaivePipeline
from soapgraph.modeling.pipelines.per_section_pipeline import PerSectionPipeline
from soapgraph.modeling.pipelines.rag_pipeline import RAGPipeline
from soapgraph.modeling.pipelines.raw_graph_pipeline import (
    RawGraphPipeline,
    RawTypedDepPipeline,
    SummaryTypedPipeline,
)
from soapgraph.modeling.pipelines.soapgraph_medsecid import MedSecIdGraphPipeline
from soapgraph.modeling.pipelines.summary_routing_pipeline import SummaryRoutingPipeline

# The conditions under the names the dissertation gives them, which is what the commands take. Each class keeps its
# older `label`, because the result folders, the stored judge verdicts and the question ids are built from it.
# Order matters: rag and summary-routing take their token budgets from the notes of soapgraph-summary.
CONDITIONS = {
    "baseline": NaivePipeline,
    "per-section": PerSectionPipeline,
    "soapgraph-summary": SOAPGraphPipeline,
    "rag": RAGPipeline,
    "summary-routing": SummaryRoutingPipeline,
    "soapgraph-llmtyped": RawGraphPipeline,
    "soapgraph": MedSecIdGraphPipeline,
}
ABLATIONS = {
    "raw-llm-routed": SOAPGraphPipelineRaw,
    "raw-typed": RawTypedDepPipeline,
    "summary-typed": SummaryTypedPipeline,
}
PIPELINES = CONDITIONS | ABLATIONS


def get_pipeline(name: str):
    if name not in PIPELINES:
        raise ValueError(f"Unknown condition {name!r}, use one of: {', '.join(PIPELINES)}")
    return PIPELINES[name]


__all__ = [
    "SOAPGraphPipeline",
    "SOAPGraphPipelineRaw",
    "RawGraphPipeline",
    "RawTypedDepPipeline",
    "SummaryTypedPipeline",
    "MedSecIdGraphPipeline",
    "RAGPipeline",
    "NaivePipeline",
    "PerSectionPipeline",
    "SummaryRoutingPipeline",
    "CONDITIONS",
    "ABLATIONS",
    "PIPELINES",
    "get_pipeline",
]
