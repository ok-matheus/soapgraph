from collections import defaultdict
from functools import cached_property
import hashlib
import re
import time
from typing import Literal

from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_core.documents import Document
from langchain_core.prompts import (
    ChatPromptTemplate,
)
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from soapgraph.data.mimic.node_properties import (
    DISCHARGE_NOTES_NODES,
    DISCHARGE_NOTES_RELATIONSHIPS,
    DISCHARGE_TEMPLATE_NODES,
)
from soapgraph.modeling.retrying import DEFAULT_CONCURRENCY, resilient_call

CONTENT_FILTER_MESSAGE = "Could not parse response content as the request was rejected by the content filter"


class ChunkStructure(BaseModel):
    section_title: str = Field(..., description="Title of the section extracted from the discharge note")
    content: str = Field(..., description="Clinically Relevant summarization of the section for SOAP note generation")


class ChunkStructureRaw(BaseModel):
    section_title: str = Field(..., description="Title of the section extracted from the discharge note")


class RawContentReport(BaseModel):
    sections: list[ChunkStructureRaw]


class SummaryReport(BaseModel):
    sections: list[ChunkStructure]


class Question(BaseModel):
    question: str = Field(..., description="Question extracted from the discharge note")
    answer: Literal[True] = Field(..., description="The answer to the question MUST BE YES")


class Questions(BaseModel):
    questions: list[Question] = Field(..., description="List of questions extracted from the discharge note")


class MimicNotesTransformer:  # pylint: disable=too-many-instance-attributes,too-many-arguments,too-many-positional-arguments
    def __init__(self, llm, logger, gliner_model, glirel_model, embedder=None):
        self.chunk_parser = SummaryReport
        self.llm = llm
        self.logger = logger
        self.chunk_size = 550
        self.chunk_overlap = 100
        self.max_retries = 3
        self.batch_parallel_size = 8
        self.embedder = embedder
        self.relationship_extractor = glirel_model
        self.extractor = gliner_model
        self.discharge_notes_nodes = DISCHARGE_NOTES_NODES
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". "],
            keep_separator=True,
        )
        self.chunking_extraction_prompt = """
        You are an expert clinical documentation specialist. Your task is to extract and summarize clinically relevant information from a patient's discharge note for the purpose of generating a structured SOAP note.

        **OBJECTIVE:**
        Identify distinct sections in the raw text and summarize their content, ensuring that all data necessary for Subjective, Objective, Assessment, and Plan sections is preserved.

        **EXTRACTION RULES:**
        1. **Identify Section Titles:** Look for headers like "History of Present Illness", "Physical Exam", "Hospital Course", "Discharge Medications", etc.
        2. **Filter Relevance:**
           - **INCLUDE:** Symptoms, diagnoses, vital signs, lab values (with units), imaging findings, procedures performed, medications (name, dose, frequency), specific discharge instructions, doctor's observations and opinions, etc.
           - **EXCLUDE:** Administrative data (billing codes, room numbers), repetitive headers, and empty sections.
        3. **Summarize:** Condense the text while retaining *all* specific clinical entities (e.g., "WBC 15.0" instead of "elevated white count").
        4. **Standardize Titles:** Map the raw text headers to standard clinical section names. Identify the section title from the raw text.

        **CRITICAL:**
        - Do not hallucinate information. Use ONLY the provided text.
        - The summaries must be concise yet comprehensive, capturing all clinically relevant details.
        - Use professional medical language and standard abbreviations.
        - If a section contains multiple distinct types of information (e.g., a "History" section containing both PMH and Social History), split them if possible or summarize them clearly.
        """
        self.chunking_extraction_prompt_raw = """
        You are an expert clinical documentation specialist. You will receive an excerpt of a patient's discharge note. Your task is to identify the distinct clinical sections in the excerpt and give each one a title. The titles will be used to organize the original text for generating a structured SOAP note; you do not rewrite or summarize the text.

        **EXTRACTION RULES:**
        1. **Identify Section Titles:** Look for headers like "History of Present Illness", "Physical Exam", "Hospital Course", "Discharge Medications", etc. If the excerpt has no header, title it by its clinical content.
        2. **Filter Relevance:** Return titles only for clinically relevant content (symptoms, diagnoses, vital signs, lab values, imaging findings, procedures, medications, discharge instructions, doctor's observations and opinions, etc.). Do not return titles for administrative data (billing codes, room numbers), repetitive headers, or empty sections.
        3. **Standardize Titles:** Map the raw text headers to standard clinical section names. Identify the section title from the raw text.
        4. **Split Mixed Content:** If the excerpt contains multiple distinct types of information (e.g., a "History" section containing both PMH and Social History), return one title for each.

        **CRITICAL:**
        - Return titles only; do not summarize, paraphrase or copy the text.
        - Do not hallucinate sections. Use ONLY the provided text.
        - Use professional medical language and standard abbreviations.
        """
        self.chunking_extraction_user = """
        Extract important, clinically relevant information from the following discharge note: \n
        {text}
        """
        self.chunking_extraction_user_raw = """
        Identify the clinical sections in the following discharge note excerpt and give each one a title: \n
        {text}
        """
        self.question_extraction_prompt = """
        You are a clinical assistant. Generate exactly {num_questions} critical, concise, closed-ended
        questions in YES/NO form that directly probe the key clinical facts in this discharge note.
        Every question MUST always result in `YES` based on given text.
        Keep questions focused on clinical details (diagnoses, symptoms, treatments, tests, course, plans, chief complaints, etc), information important to  be present in medical SOAP notes.

        Do NOT ask about clarity, justification, definitions, or anything subjective or interpretive or information that are not in the document. Don't ask about administrative details or demographic information. 

        **CRITICAL**
        - Each question must be answerable with a definitive `YES` based on the provided document.
        - Do NOT generate questions that could be answered with `NO` or `IDK`.
        - Do NOT hallucinate information. Use ONLY the provided text.
        - Ensure questions are clear, concise, and directly related to the clinical content of the note
        - Answers must be `YES` to every single generated question.
        """
        self.question_extraction_user = """Document:
        {document}"""

    @cached_property
    def embedder_model(self):
        return self.embedder

    @cached_property
    def extractor_model(self):
        return self.extractor

    @cached_property
    def relationship_extractor_model(self):
        return self.relationship_extractor

    def warm_local_models(self):
        """Load local models once from the calling thread; cached_property is not thread-safe."""
        _ = self.extractor_model.model, self.relationship_extractor_model.model
        if self.embedder_model is not None:
            _ = self.embedder_model.model

    def build_chunking_extraction_prompt(self, raw_mode: bool = False):
        if raw_mode:
            return ChatPromptTemplate.from_messages(
                [("system", self.chunking_extraction_prompt_raw), ("human", self.chunking_extraction_user_raw)]
            )
        return ChatPromptTemplate.from_messages(
            [("system", self.chunking_extraction_prompt), ("human", self.chunking_extraction_user)]
        )

    def build_question_prompt(self):
        return ChatPromptTemplate.from_messages(
            [("system", self.question_extraction_prompt), ("human", self.question_extraction_user)]
        )

    def process_questions(self, text, num_questions):
        for i in range(self.max_retries):
            try:
                prompt = self.build_question_prompt().partial(num_questions=num_questions, document=text)
                chain = prompt | self.llm.with_structured_output(Questions)
                response = chain.invoke({})
                break
            except Exception as e:
                self.logger.error(f"Error during question extraction: {e}")
                if i == self.max_retries - 1:
                    raise
                time.sleep(2**i)
        return response.questions

    def generate_embeddings(self, text):
        if self.embedder_model:
            try:
                return self.embedder_model.embed_query(text)
            except Exception as e:
                self.logger.error(f"Error during embedding generation: {e}")
        return None

    def produce_ner(self, node_type, section_title):
        ner = [
            [0, 0, "Patients", "Patient"],
            [1, 1, node_type, node_type + " " + section_title],
            [2, 2, "Admissions", "Hospital Admission"],
        ]
        return ner

    def relationship_extractor_lambda(self, section_content, node_type, section_title):
        ner = self.produce_ner(node_type, section_title)
        response = {
            "results": self.relationship_extractor_model.model.predict_relations(
                ["Patients", section_content, "Admissions"],
                ner=ner,
                labels=DISCHARGE_NOTES_RELATIONSHIPS,
                top_k=1,
                threshold=0.0,
            )
        }
        res = {}
        for r in response["results"]:
            # Label match the allowed nodes?
            if r.get("head_text")[0] in DISCHARGE_NOTES_RELATIONSHIPS[r.get("label")]["allowed_head"] and (
                section_content in r.get("tail_text")[0] or section_content in r.get("head_text")[0]
            ):
                res = r
                break
        return res

    def classification_lambda(self, section_title, section_text, labels=None):
        response = self.extractor_model.model.classify_text(
            section_title + ": \n" + section_text,
            {"label": labels or self.discharge_notes_nodes},
        )
        return response["label"]

    def build_chunking_chain(self, raw_mode: bool = False):
        chunk_prompt = self.build_chunking_extraction_prompt(raw_mode=raw_mode).partial(
            discharge_notes_nodes=", ".join(self.discharge_notes_nodes),
        )
        parser = RawContentReport if raw_mode else self.chunk_parser
        return (
            {
                "text": RunnablePassthrough(),
                "result": resilient_call(chunk_prompt | self.llm.with_structured_output(parser)),
            }
            | RunnableParallel(
                response=lambda x: x["result"],
                original_text=lambda x: x["text"]["text"],
            )
            | RunnableLambda(
                lambda x: [
                    {
                        "section_title": sec.section_title,
                        "content": sec.content if not raw_mode else x["original_text"],
                        "original_text": x["original_text"],
                        "node_type": self.classification_lambda(
                            sec.section_title, sec.content if not raw_mode else x["original_text"]
                        ),
                    }
                    | (
                        {
                            "template_type": self.classification_lambda(
                                sec.section_title, x["original_text"], DISCHARGE_TEMPLATE_NODES
                            )
                        }
                        if raw_mode
                        else {}
                    )
                    for sec in x["response"].sections
                    if sec.section_title
                ]
            )
            | RunnableLambda(
                lambda x: [
                    {
                        **sec,
                        "relationship": self.relationship_extractor_lambda(
                            sec["content"], sec["node_type"], sec["section_title"]
                        ),
                        "embeddings": self.generate_embeddings(sec["content"]),
                    }
                    for sec in x
                    if sec["content"]
                ]
            )
        )

    def encode_node_title(self, title: str) -> str:
        # Replace any special characters or underscores or everything with underscores
        title = re.sub(r"[^a-zA-Z0-9]", "_", title)
        title = re.sub(r"_+", "_", title)
        title = re.sub(r"^_|_$", "", title)
        return title

    def build_nodes_from_results(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        documents_knowledge_graphs: dict,
        subject_id: str,
        hadm_id: str,
        node_generation_speed: float,
        n_chunks: int,
        positions: dict | None = None,
    ) -> list[Document]:
        docs = []
        metadata = {
            "subject_id": subject_id,
            "hadm_id": hadm_id,
            "node_generation_speed": node_generation_speed,
            "n_chunks": n_chunks,
        }
        patient_node = Node(id=f"{subject_id}_{hadm_id}", type="Patients", properties={"subject_id": subject_id})
        hospital_admission_node = Node(id=f"{hadm_id}", type="Admissions", properties=metadata)
        relationships = []
        passage_nodes = []
        relationships.append(
            Relationship(
                source=patient_node,
                target=hospital_admission_node,
                type="ADMITTED",
            )
        )
        for doc_content, knowledge_graphs in documents_knowledge_graphs.items():
            doc = Document(page_content=doc_content, metadata=metadata)
            for knowledge_graph in knowledge_graphs:
                nodes = []
                node_type = self.encode_node_title(knowledge_graph["node_type"].upper())
                node_label = knowledge_graph["section_title"]
                node_description = knowledge_graph["content"]
                node_relationship = knowledge_graph["relationship"]
                if not node_label and not node_description:
                    continue
                h = hashlib.new("sha1")
                h.update(f"{node_type}_{node_label}_{subject_id}_{node_description}_{hadm_id}".encode("UTF-8"))
                hx = h.hexdigest()

                properties = {
                    "description": node_description,
                    "label": node_label,
                    "embeddings": knowledge_graph.get("embeddings"),
                }
                if positions is not None:
                    properties |= {
                        "template_type": self.encode_node_title(knowledge_graph["template_type"].upper()),
                        "passage_index": positions[doc_content],
                        "passage_hadm_id": str(hadm_id),
                    }
                graph_node = Node(id=hx, type=node_type, properties=properties)
                if positions is not None:
                    passage_nodes.append(graph_node)
                relationship_type = f"HAS_{node_type.upper()}"
                is_related_to_hospital_stay = True
                if node_relationship:
                    relationship_type = node_relationship["label"]
                    is_related_to_hospital_stay = any(
                        ["Admission" in head_text for head_text in node_relationship["head_text"]]
                        + ["Admissions" in head_text for head_text in node_relationship["tail_text"]]
                    )
                relationship_type = self.encode_node_title(relationship_type)
                if relationship_type:
                    if is_related_to_hospital_stay:
                        relationship = Relationship(
                            source=hospital_admission_node,
                            target=graph_node,
                            type=relationship_type,
                        )
                    else:
                        relationship = Relationship(
                            source=patient_node,
                            target=graph_node,
                            type=relationship_type,
                        )
                    relationships.append(relationship)
                nodes.append(graph_node)
                doc.metadata["n_nodes"] = len(nodes)
                docs.append(
                    GraphDocument(
                        source=doc,
                        nodes=[patient_node, hospital_admission_node] + nodes,
                        relationships=relationships,
                    )
                )
        chain = sorted(
            {node.id: node for node in passage_nodes}.values(), key=lambda node: node.properties["passage_index"]
        )
        if docs:
            docs[-1].relationships += [Relationship(source=a, target=b, type="NEXT") for a, b in zip(chain, chain[1:])]
        return docs

    def build_knowledge_graph(self, visit_note: dict, raw_mode: bool = False) -> list[GraphDocument]:
        self.warm_local_models()
        chain = self.build_chunking_chain(raw_mode=raw_mode)
        text = visit_note["text"]
        subject_id = visit_note["subject_id"]
        hadm_id = visit_note["hadm_id"]
        text_chunks = self.text_splitter.split_text(text)
        n_chunks = len(text_chunks)
        batches = [text_chunks[i : i + self.batch_parallel_size] for i in range(0, n_chunks, self.batch_parallel_size)]
        chain_response = []
        failures = []
        start_time = time.time()
        for i, chunks in enumerate(batches):
            self.logger.info(f"Processing batch {i + 1}/{len(batches)} ({len(chunks)} chunks)")
            batch_inputs = [{"text": chunk} for chunk in chunks]
            responses = chain.batch(
                batch_inputs,
                config={"max_concurrency": DEFAULT_CONCURRENCY},
                return_exceptions=True,
            )
            for response in responses:
                if isinstance(response, Exception):
                    self.logger.opt(exception=response).error(f"chunk failed after retries: {response}")
                    failures.append(response)
                    continue
                chain_response.append(response)
        end_time = time.time()
        node_generation_speed = f"{end_time - start_time:.2f}"
        if failures:
            if any(CONTENT_FILTER_MESSAGE in str(failure) for failure in failures):
                self.logger.error("Content filter rejection detected, aborting.")
                raise failures[0]
            raise RuntimeError(
                f"{len(failures)}/{n_chunks} chunks failed for hadm_id {hadm_id}, refusing partial graph"
            )
        documents_knowledge_graphs = defaultdict(list)
        for chunk in chain_response:
            for section in chunk:
                documents_knowledge_graphs[section.pop("original_text")].append(section)
        result_documents = self.build_nodes_from_results(
            documents_knowledge_graphs,
            subject_id,
            hadm_id,
            node_generation_speed,
            n_chunks,
            {chunk: i for i, chunk in reversed(list(enumerate(text_chunks)))} if raw_mode else None,
        )
        return result_documents
