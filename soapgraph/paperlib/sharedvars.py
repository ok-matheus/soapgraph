from soapgraph.config import Config
from soapgraph.config.models import MODEL_DISPLAY_NAMES
from soapgraph.config.paths import slugify_model_name
from soapgraph.modeling.pipelines import (
    MedSecIdGraphPipeline,
    NaivePipeline,
    PerSectionPipeline,
    RAGPipeline,
    RawGraphPipeline,
    RawTypedDepPipeline,
    SOAPGraphPipeline,
    SOAPGraphPipelineRaw,
    SummaryRoutingPipeline,
    SummaryTypedPipeline,
)

RESULTS_DIR = Config.results_data_dir
INTERIM_QA_DIR = Config.interim_data_dir / "qa"
DEV_ADMISSIONS_PATH = Config.interim_data_dir / "test_admissions_100.csv"
VALIDATION_DIR = Config.validation_data_dir
GOLDEN_QUESTION_PATH = Config.interim_data_dir / "qa" / "golden_question_discharge.csv"
DISCHARGE_NOTES_PATH = Config.interim_data_dir / "note" / "discharge.csv"
PANEL_SAMPLE_PATH = VALIDATION_DIR / "interim" / "panel-evaluation" / "panel_sample_100.csv"


PIPELINES = [
    NaivePipeline.label,
    SOAPGraphPipeline.label,
    RAGPipeline.label,
    PerSectionPipeline.label,
    SummaryRoutingPipeline.label,
    RawGraphPipeline.label,
    MedSecIdGraphPipeline.label,
]
ABLATIONS = [
    SOAPGraphPipelineRaw.label,
    RawTypedDepPipeline.label,
    SummaryTypedPipeline.label,
]

# Printable labels. Keyed off MODEL_DISPLAY_NAMES rather than Config.evaluated_models so a
# table still renders every backbone when the evaluated set is temporarily narrowed.
PIPELINE_LABELS = {
    NaivePipeline.label: "Baseline",
    RAGPipeline.label: "RAG",
    SOAPGraphPipeline.label: "SOAPGraph-Summary",
    PerSectionPipeline.label: "Per-Section",
    SummaryRoutingPipeline.label: "Summary-Routing",
    RawGraphPipeline.label: "SOAPGraph-LLMTyped",
    SOAPGraphPipelineRaw.label: "Raw, LLM-routed",
    RawTypedDepPipeline.label: "Raw, typed",
    SummaryTypedPipeline.label: "Summary, typed",
    MedSecIdGraphPipeline.label: "SOAPGraph",
}
MODEL_LABELS = {slugify_model_name(model_id): title for model_id, title in MODEL_DISPLAY_NAMES.items()}
BACKBONE_LABELS = MODEL_LABELS  # judges and backbones come from the same display map
PAIRWISE_HUMAN_EVALUATION_TABLES = ["ratings", "interactions", "interaction-pairs", "coverage"]
PAIRWISE_EVALUATION_JUDGES = [slugify_model_name(model.model_name) for model in Config.llm_judge_panel]

SOAP_SECTIONS = ["subjective", "objective", "assessment", "plan"]

SECTION_LABELS = {section: section.capitalize() for section in SOAP_SECTIONS}

CRITERIONS = ["comprehensiveness", "directness", "empowerment", "relevance"]

QA_ANSWERS = ["YES", "NO", "IDK"]

PAIRWISE_WINNERS = set(PIPELINES) | {"tie"}
