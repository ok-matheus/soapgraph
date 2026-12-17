from collections import defaultdict
from typing import Any, Dict, List

from langchain_neo4j import Neo4jGraph

from soapgraph.config import Config
from soapgraph.data.data_process import split_neo4j_connection_string
from soapgraph.modeling.retriever.graph_context import (
    PATH_DISCOVERY_CYPHER,
    PATIENT_HISTORY_CYPHER,
)


class CleanNeo4jGraph(Neo4jGraph):
    """Graph wrapper that cleans escaped sequences in Cypher before execution."""

    def query(self, query: str, params: dict = None, session_params: dict = None) -> List[Dict[str, Any]]:
        if params is None:
            params = {}
        if session_params is None:
            session_params = {}
        # sanitize escaped characters
        clean_query = query.encode("utf-8").decode("unicode_escape")
        return super().query(clean_query, params, session_params)


class GraphRetriever:
    def __init__(self, neo4j_url: str | list[str] = None):
        self.neo4j_url = neo4j_url or Config.neo4j.connection_string
        self.models_dir = Config.models_dir

    def get_retriever(self) -> CleanNeo4jGraph:
        user, password, uri = split_neo4j_connection_string(self.neo4j_url)

        return CleanNeo4jGraph(url=uri, username=user, password=password)

    def process_current_visit_context(
        self, context_records: List[Dict[str, Any]], initial_context
    ) -> List[Dict[str, Any]]:
        initial_context = initial_context or defaultdict(list)
        for record in context_records:
            initial_context[record["path_without_ids"]].append(record["destination_entity"])
        return initial_context

    def build_pre_context(self, hadm_id: str, source_type: str) -> list[str]:
        graph = self.get_retriever()
        initial_context = defaultdict(list)
        initial_context = self.process_current_visit_context(
            graph.query(PATH_DISCOVERY_CYPHER, params={"hadm_id": hadm_id}), initial_context
        )
        initial_context = self.process_current_visit_context(
            graph.query(PATIENT_HISTORY_CYPHER[source_type], params={"hadm_id": hadm_id}), initial_context
        )
        initial_context["Patient Information"] = graph.query(
            """MATCH (admission:Admissions{hadm_id:$hadm_id})-[:ADMITTED]-(patient:Patients)
                    RETURN  patient""",
            params={"hadm_id": hadm_id},
        )
        initial_context["Patient Information"] = (
            initial_context["Patient Information"][0]["patient"] if initial_context["Patient Information"] else {}
        )
        return initial_context
