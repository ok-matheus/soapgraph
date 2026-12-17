from typing import Any, Dict, List

from langchain_neo4j import Neo4jGraph

from soapgraph.config import Config
from soapgraph.data.data_process import split_neo4j_connection_string
from soapgraph.modeling.generator.prompting import SECTION_SYSTEM_PROMPTS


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


class RagRetriever:
    def __init__(self, neo4j_url: str | list[str] = None):
        self.models_dir = Config.models_dir
        self.embedder = Config.embedding_model
        self.retriever = self.get_retriever(neo4j_url or Config.neo4j.discharge_connection_string)

    def get_retriever(self, neo4j_url) -> CleanNeo4jGraph:
        user, password, uri = split_neo4j_connection_string(neo4j_url)

        return CleanNeo4jGraph(url=uri, username=user, password=password)

    def get_subject_id_from_admission(self, hadm_id: str) -> str | None:
        query = """
        MATCH (a:Admissions {hadm_id: $hadm_id})<-[:ADMITTED]-(p:Patients)
        RETURN p.subject_id AS subject_id
        """
        result = self.retriever.query(query, params={"hadm_id": hadm_id})
        if result:
            return result[0].get("subject_id")
        return None

    def build_context(self, hadm_id, section) -> list[str]:
        section_prompt = SECTION_SYSTEM_PROMPTS[section]
        section_embedding = self.embedder.embed_query(section_prompt)
        # Now we query using a similarity threshold
        relevant_notes = self.retriever.query(
            """
                MATCH (adm:Admissions {hadm_id: $hadm_id})<-[:ADMITTED]-(patient:Patients)
                MATCH path = (patient)-[*]->(node_destination)
                WHERE node_destination.embeddings IS NOT NULL
                AND ALL(step IN nodes(path) WHERE NOT step:Admissions OR step = adm)
                WITH DISTINCT node_destination,
                    gds.similarity.cosine(node_destination.embeddings, $section_embedding) AS similarity
                RETURN node_destination.label AS label, node_destination.description AS description, similarity
                ORDER BY similarity DESC
            """,
            params={
                "section_embedding": section_embedding,
                "hadm_id": hadm_id,
            },
        )
        return [note["description"] for note in sorted(relevant_notes, key=lambda x: x["similarity"], reverse=True)]
