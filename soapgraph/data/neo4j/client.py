# pylint: disable=R0914
from neo4j import GraphDatabase
from neomodel import UniqueIdProperty, config

from soapgraph.config import Config
from soapgraph.data.neo4j.models import CLASS_MAPPING, PANDAS_DTYPE_TO_NEOMODEL

config.DATABASE_URL = Config.neo4j.connection_string


class ModelNotFoundError(Exception):
    """Custom exception for model not found errors."""


class Neo4jClient:
    CLASS_MAPPING = CLASS_MAPPING
    pandas_dtype_to_neomodel = PANDAS_DTYPE_TO_NEOMODEL

    def __init__(self, uri, user, password, database=None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        if self.driver:
            self.validate_neo4jclient()
            self.session = self.driver.session(database=database or "neo4j")
        else:
            raise ValueError("Failed to create Neo4j driver. Check your credentials and URI.")

    def validate_neo4jclient(self):
        self.driver.verify_authentication()
        self.driver.verify_connectivity()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.session.close()
        self.driver.close()

    def close(self):
        self.session.close()
        self.driver.close()

    def get_model(self, dataset):
        """
        Get the model class for a given dataset.
        """
        if dataset in CLASS_MAPPING:
            return CLASS_MAPPING[dataset]
        raise ModelNotFoundError(f"Model not found for dataset: {dataset}")

    def run_query(self, query, parameters=None):
        """
        Run a Cypher query against the Neo4j database.
        """
        with self.driver.session() as session:
            result = session.run(query, parameters=parameters)
            return list(result.data())

    def create_relationships_from_rows(self, rows, current_node, relationship_properties, chunk_size=Config.chunk_size):
        """
        Create relationships between nodes based on rows of data.

        @params:
            node1_label: Label of the first node.
            node1_property: Property of the first node to match.
            node2_label: Label of the second node.
            node2_property: Property of the second node to match.
            rows: List of dictionaries containing data for relationships.
            relationship_type: Type of the relationship to create.
        """
        source_node_property, relationship_class = relationship_properties
        other_node = relationship_class.definition["node_class"].__name__
        relationship_type = relationship_class.definition["relation_type"]
        relationship_direction = relationship_class.definition["direction"]
        current_node_name = current_node.__name__
        unique_identification = None
        for node_property in vars(current_node).get("__all_properties__", []):
            if isinstance(node_property[1], UniqueIdProperty):
                unique_identification = node_property[0]
                break
        if not unique_identification:
            return  # Nothing to do as we can't identify the node
        if relationship_direction == 0:
            # Relationship is bidirectional
            pre_arrow, post_arrow = "-", "-"
        else:
            # Relationship is unidirectional
            pre_arrow, post_arrow = ("-", "->") if relationship_direction == 1 else ("<-", "-")

        query = f"""
        UNWIND $rows AS row
        MATCH (n1:{current_node_name} {{{unique_identification}: row.{unique_identification}}})
        SET n1.{source_node_property} = row.{source_node_property}
        WITH row, n1
        MATCH (n2:{other_node} {{{source_node_property}: row.{source_node_property}}})
        WHERE NOT (n1){pre_arrow}[:{relationship_type}]{post_arrow}(n2)
        MERGE (n1){pre_arrow}[r:{relationship_type}]{post_arrow}(n2)
        REMOVE n1.{source_node_property}
        RETURN n1, n2, r
        """
        with self.driver.session() as session:
            for i in range(0, len(rows), chunk_size):
                batch = rows[i : i + chunk_size]
                session.run(query, parameters={"rows": batch})
