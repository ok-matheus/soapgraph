from soapgraph.modeling.pipelines.graph_pipeline import neo4j_map
from soapgraph.modeling.pipelines.raw_graph_pipeline import RawGraphPipeline


class MedSecIdGraphPipeline(RawGraphPipeline):
    """Raw-text graph typed by the MedSecId section classifier, routed and read like the raw graph."""

    label = "soapgraph_medsecid"

    def __init__(self, model, neo4j_urls=None):
        super().__init__(model, neo4j_urls or neo4j_map["medsecid"])
