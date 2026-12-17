import hashlib
import json
from pathlib import Path
import time

from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pandas as pd
from tqdm import tqdm

from soapgraph.config import Config
from soapgraph.config.paths import PathConfigs
from soapgraph.data.data_process import split_neo4j_connection_string
from soapgraph.data.mimic.node_properties import MEDSECID_TEMPLATE_TYPES
from soapgraph.modeling.section_classifier.hmm import SectionHmm


class MedSecIdNotesTransformer:  # pylint: disable=too-many-instance-attributes
    def __init__(self, logger, gliner_model=None, model_dir=PathConfigs.gliner_medsecid_model_path):
        self.logger = logger
        self.extractor = gliner_model
        self.hmm = SectionHmm.load(Path(model_dir) / "next_hmm.json")
        self.sections = self.hmm.ids
        self.section_names = self.hmm.names
        self.chunk_size = 550
        self.chunk_overlap = 100
        self.batch_size = 4
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". "],
            keep_separator=True,
        )
        missing = set(self.sections) - set(MEDSECID_TEMPLATE_TYPES)
        if missing:
            raise ValueError(f"MedSecId sections without a template type: {sorted(missing)}")

    @property
    def extractor_model(self):
        return self.extractor or Config.gliner_medsecid_model

    def classify(self, chunks: list[str]) -> list[dict]:
        task = {
            "label": {
                "labels": [self.section_names[section] for section in self.sections],
                "multi_label": True,
                "cls_threshold": 0.0,
            }
        }
        confidences = []
        for i in range(0, len(chunks), 100):
            results = self.extractor_model.model.batch_classify_text(
                chunks[i : i + 100], task, batch_size=self.batch_size, include_confidence=True
            )
            confidences += [{d["label"]: d["confidence"] for d in result["label"]} for result in results]
        return confidences

    def label_sections(self, confidences: list[dict]) -> list[tuple[str, set[str]]]:
        return self.hmm.label_sets(confidences)

    def build_knowledge_graph(  # pylint: disable=too-many-locals
        self, visit_note: dict, confidences: list[dict] | None = None
    ) -> list[GraphDocument]:
        start_time = time.time()
        subject_id, hadm_id = visit_note["subject_id"], visit_note["hadm_id"]
        text_chunks = self.text_splitter.split_text(visit_note["text"])
        if not text_chunks:
            return []
        confidences = confidences if confidences is not None else self.classify(text_chunks)
        if len(confidences) != len(text_chunks):
            raise ValueError(f"{len(confidences)} confidences for {len(text_chunks)} chunks of hadm_id {hadm_id}")
        positions = {chunk: i for i, chunk in reversed(list(enumerate(text_chunks)))}
        metadata = {
            "subject_id": subject_id,
            "hadm_id": hadm_id,
            "node_generation_speed": f"{time.time() - start_time:.2f}",
            "n_chunks": len(text_chunks),
        }
        patient_node = Node(id=f"{subject_id}_{hadm_id}", type="Patients", properties={"subject_id": subject_id})
        hospital_admission_node = Node(id=f"{hadm_id}", type="Admissions", properties=metadata)
        relationships = [Relationship(source=patient_node, target=hospital_admission_node, type="ADMITTED")]
        passage_nodes = {}
        for chunk, (primary, sections) in zip(text_chunks, self.label_sections(confidences)):
            for node_type in sorted({t for s in sections for t in MEDSECID_TEMPLATE_TYPES[s]}):
                source = (
                    primary
                    if node_type in MEDSECID_TEMPLATE_TYPES[primary]
                    else next(s for s in sorted(sections) if node_type in MEDSECID_TEMPLATE_TYPES[s])
                )
                node_label = self.section_names[source]
                h = hashlib.new("sha1")
                h.update(f"{node_type}_{node_label}_{subject_id}_{chunk}_{hadm_id}".encode("UTF-8"))
                hx = h.hexdigest()
                if hx in passage_nodes:
                    continue
                passage_nodes[hx] = Node(
                    id=hx,
                    type=node_type,
                    properties={
                        "description": chunk,
                        "label": node_label,
                        "template_type": node_type,
                        "passage_index": positions[chunk],
                        "passage_hadm_id": str(hadm_id),
                        "medsecid_section": primary,
                        "medsecid_sections": sorted(sections),
                    },
                )
                relationships.append(
                    Relationship(source=hospital_admission_node, target=passage_nodes[hx], type=f"HAS_{node_type}")
                )
        chain = sorted(passage_nodes.values(), key=lambda node: node.properties["passage_index"])
        relationships += [Relationship(source=a, target=b, type="NEXT") for a, b in zip(chain, chain[1:])]
        return [
            GraphDocument(
                source=Document(page_content=visit_note["text"], metadata=metadata),
                nodes=[patient_node, hospital_admission_node] + chain,
                relationships=relationships,
            )
        ]


def load_confidences(confidences_path: Path) -> dict[str, list[tuple]]:
    confidences = {}
    for hadm_id, index, chunk, conf in json.loads(Path(confidences_path).read_text(encoding="utf-8")):
        confidences.setdefault(str(hadm_id), []).append((int(index), chunk, conf))
    return {hadm_id: sorted(rows) for hadm_id, rows in confidences.items()}


def push_to_database(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    logger,
    notes_path: Path = Config.interim_data_dir / "note" / "discharge.csv",
    database_credentials: str = Config.neo4j.medsecid_connection_string,
    confidences_path: Path | None = None,
    hadm_ids: list[str] | None = None,
    transformer: MedSecIdNotesTransformer | None = None,
) -> set[str]:
    if not database_credentials:
        raise ValueError("Neo4j connection details are not fully provided in the configuration.")
    username, password, uri = split_neo4j_connection_string(database_credentials)
    graph = Neo4jGraph(url=uri, username=username, password=password)
    transformer = transformer or MedSecIdNotesTransformer(logger=logger)
    current_visits = {str(row["hadm_id"]) for row in graph.query("MATCH (n:Admissions) RETURN n.hadm_id AS hadm_id")}
    logger.info(f"Found {len(current_visits)} existing admissions in the database.")
    df_notes = pd.read_csv(notes_path, dtype=str, low_memory=False).dropna(subset=["hadm_id", "subject_id", "text"])
    if hadm_ids:
        df_notes = df_notes[df_notes["hadm_id"].isin(set(hadm_ids))]
    precomputed = load_confidences(confidences_path) if confidences_path else {}
    for _, row in tqdm(df_notes.iterrows(), total=len(df_notes), desc="Processing MedSecId notes", unit="notes"):
        if row["hadm_id"] in current_visits:
            continue
        confidences = None
        if row["hadm_id"] in precomputed:
            if [chunk for _, chunk, _ in precomputed[row["hadm_id"]]] != transformer.text_splitter.split_text(
                row["text"]
            ):
                raise ValueError(f"Precomputed chunks do not match the splitter for hadm_id {row['hadm_id']}")
            confidences = [conf for _, _, conf in precomputed[row["hadm_id"]]]
        result = transformer.build_knowledge_graph(visit_note=row, confidences=confidences)
        if not result:
            logger.warning(f"No result for row {row['hadm_id']}")
            continue
        graph.add_graph_documents(result, include_source=False)
        current_visits.add(row["hadm_id"])
    logger.success("Data insertion into the MedSecId Neo4j database completed.")
    return current_visits
