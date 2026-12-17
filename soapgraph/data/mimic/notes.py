# pylint: disable=R0913,R0917
from concurrent.futures import ThreadPoolExecutor
import glob
import gzip
import hashlib
import os
from pathlib import Path
import urllib
import zipfile

from langchain_neo4j import Neo4jGraph
from loguru import _Logger as Logger
from neo4j import GraphDatabase
import pandas as pd
from requests.auth import HTTPBasicAuth
from tqdm import tqdm

from soapgraph.config import Config
from soapgraph.data.data_process import split_neo4j_connection_string
from soapgraph.data.download import download_file, ping_url
from soapgraph.data.mimic.notes_pipeline import MimicNotesTransformer


def generate_stable_id(source_document_type, hadm_id, question):
    combined_string = "".join([str(source_document_type), str(hadm_id), str(question)])
    return hashlib.md5(combined_string.encode("utf-8")).hexdigest()


class GetMimicNotes:
    """
    GetMimicNotes is a class that provides methods to fetch and process data from the MIMIC-IV notes database.
    """

    mimic_dataset_properties = Config.physionet_mimic_notes_dataset_properties
    mimic_sources = ["note/discharge"]
    request_headers = {
        "User-Agent": "Wget/1.21.1 (linux-gnu)",  # Mimic wget's User-Agent
        "Accept": "*/*",
        "Accept-Encoding": "identity",
        "Connection": "keep-alive",
    }
    delete_gz_after_extraction = True

    def __init__(
        self,
        auth: HTTPBasicAuth,
        logger: Logger,
        sub_folder: str = Config.mimic_subfolder,
    ):
        self._auth = auth
        self._logger = logger
        self.sub_folder = sub_folder

    def validate_datasets(self, datasets: list | str):
        """
        Validate the datasets against the query_map keys.
        Raise a ValueError if any dataset is not found in the query_map.
        @params:
            datasets: A list of dataset names to be used for fetching data according to query_map.
        """
        failed_datasets = []
        with ThreadPoolExecutor(max_workers=5, thread_name_prefix="gather-mimic-dataset") as executor:
            futures = {executor.submit(ping_url, dataset, self._auth): dataset for dataset in datasets}
            for future in tqdm(futures.keys(), desc="Validating datasets", unit="dataset"):
                dataset = futures[future]
                try:
                    is_valid, _ = future.result()
                    if not is_valid:
                        failed_datasets.append(dataset)
                except Exception as e:
                    self._logger.error(f"Error validating {dataset}: {e}")
                    failed_datasets.append(dataset)
        if failed_datasets:
            self._logger.error(f"Datasets not found: {', '.join(failed_datasets)}")
            raise ValueError(f"Dataset ping failed for: {', '.join(failed_datasets)}. Please check the dataset names.")
        return [dataset for dataset in datasets if dataset not in failed_datasets]

    def check_and_download(self, url, auth, output_path, headers):
        """
        Check if the file exists and download it if it doesn't.
        """
        url_exists, headers = ping_url(
            url=url,
            auth=auth,
            headers=headers,
        )
        file_name = headers.get("Content-disposition", "").split("=", -1)[-1]
        file_size = headers.get("Content-Length", 0)
        if url_exists and not os.path.exists(os.path.join(output_path, file_name)):
            download_file(
                url=url,
                auth=auth,
                output_path=os.path.join(output_path, file_name),
                headers=self.request_headers,
            )
        elif os.path.exists(os.path.join(output_path, file_name)) and url_exists:
            local_file_size = os.stat(os.path.join(output_path, file_name)).st_size
            if url_exists and int(file_size) != local_file_size:
                download_file(
                    url=url,
                    auth=auth,
                    output_path=os.path.join(output_path, file_name),
                    headers=self.request_headers,
                )
        else:
            raise ValueError("Couldn't find the URL: {url}")
        return file_name

    def extract_gz_files(self, folder: str):
        """
        Extract all `.gz` files in the specified folder.
        """
        for dataset in self.mimic_dataset_properties:
            for gz_file in glob.glob(os.path.join(folder, f"{dataset}/*.gz"), recursive=True):
                output_file = gz_file[:-3]  # Remove `.gz` extension
                self._logger.info(f"Extracting: {gz_file} -> {output_file}")
                with gzip.open(gz_file, "rb") as f_in, open(output_file, "wb") as f_out:
                    while chunk := f_in.read(Config.chunk_size):
                        f_out.write(chunk)
                if self.delete_gz_after_extraction:
                    os.remove(gz_file)
                    self._logger.info(f"Deleted: {gz_file}")
            self._logger.info("All .gz files extracted successfully.")

    def get_data_http_request(
        self, raw_input_location: str, url: str, output_path: str, extract_gz: bool = True, extract_zip: bool = True
    ):
        filename = self.check_and_download(
            url=url,
            auth=self._auth,
            output_path=output_path,
            headers=self.request_headers,
        )
        if filename.endswith(".zip") and extract_zip:
            with zipfile.ZipFile(os.path.join(output_path, filename), "r") as zip_ref:
                for zip_info in zip_ref.infolist():
                    # Get the current filename
                    current_filename = zip_info.filename

                    # Check if any key is at the beginning or anywhere in the filename
                    key_found = next((key for key in self.mimic_sources if key in current_filename), None)
                    if key_found:
                        # Adjust the path to drop parent folders until the key is the parent folder
                        parts = Path(current_filename).parts
                        if key_found in parts:
                            key_index = parts.index(key_found)
                            zip_info.filename = str(Path(*parts[key_index:]))

                    # Extract the file to the adjusted or original path
                    zip_ref.extract(zip_info, os.path.join(raw_input_location, self.sub_folder))
        # Check against all .gz files and extract each and every one of them to the same folder
        file_path = output_path
        if filename.endswith(".csv.gz"):
            file_path = os.path.join(raw_input_location, self.sub_folder, filename)
        self._logger.success(f"Data downloaded successfully to {raw_input_location}")
        if extract_gz:
            self._logger.info(f"Extracting {file_path} to {raw_input_location}")
            self.extract_gz_files(file_path)

    def get_all_nodes_from_files(self, raw_input_location: str):
        """
        Get all nodes from CSV files.
        @params:
            raw_input_location: The location where the raw data is stored.
        """
        nodes = {}
        for dataset in self.mimic_sources:
            for data_file in glob.glob(os.path.join(raw_input_location, dataset + ".csv"), recursive=True) + glob.glob(
                os.path.join(raw_input_location, dataset + ".csv.gz"), recursive=True
            ):
                if f"{dataset}" not in nodes:
                    nodes[f"{dataset}"] = data_file
        return nodes

    def get_data(
        self,
        datasets=None,
        raw_input_location=Config.raw_data_dir,
        extract_gz: bool = True,
        extract_zip: bool = True,
    ):
        """
        Fetch data from the MIMIC-IV database using the specified dataset name.
        The dataset name should correspond to a key in the query_map dictionary.
        """
        os.makedirs(os.path.join(raw_input_location, self.sub_folder), exist_ok=True)
        if isinstance(self._auth, HTTPBasicAuth):
            if not datasets:
                # If no datasets are provided, download all datasets
                zip_file_downloads_url = {
                    dataset["dataset_zip_url"]
                    for dataset in self.mimic_dataset_properties.values()
                    if "dataset_zip_url" in dataset
                }
                for zip_file_url in zip_file_downloads_url:
                    self.get_data_http_request(
                        raw_input_location=raw_input_location,
                        url=zip_file_url,
                        output_path=os.path.join(raw_input_location, self.sub_folder),
                        extract_gz=extract_gz,
                        extract_zip=extract_zip,
                    )
            else:
                for dataset, filename in datasets:
                    d_ = urllib.parse.urljoin(
                        self.mimic_dataset_properties[dataset]["base_url"], dataset + "/" + filename
                    )
                    os.makedirs(os.path.join(raw_input_location, self.sub_folder, dataset), exist_ok=True)
                    self.get_data_http_request(
                        raw_input_location=raw_input_location,
                        url=d_,
                        output_path=os.path.join(raw_input_location, self.sub_folder, dataset),
                        extract_gz=extract_gz,
                        extract_zip=extract_zip,
                    )

        else:
            raise ValueError("You need to provide a HTTPBasicAuth to physio.net")

    def generate_nodes(self, transformer, graph, df_notes, current_visits, dataset, raw_mode=False):
        for _, row in tqdm(df_notes.iterrows(), total=len(df_notes), desc=f"Processing {dataset}", unit="notes"):
            if row["hadm_id"] in current_visits:
                self._logger.info(f"Skipping existing visit {row['hadm_id']}")
                continue
            try:
                result = transformer.build_knowledge_graph(visit_note=row, raw_mode=raw_mode)
                if not result:
                    self._logger.warning(f"No result for row {row['hadm_id']}")
                    continue
                graph.add_graph_documents(result, include_source=False)
                current_visits.add(row["hadm_id"])
            except Exception as e:
                self._logger.error(f"Error processing row {row['hadm_id']}: {e}")

        return current_visits

    def generate_questions(self, transformer, df_questions, questions_df, dataset, label="original_document"):
        for _, row in tqdm(
            df_questions.iterrows(),
            total=len(df_questions),
            desc=f"Generating questions for {dataset}",
            unit="questions",
        ):
            try:
                result = transformer.process_questions(text=row["text"], num_questions=Config.num_questions)
                if not result:
                    self._logger.warning(f"No result for question row {row['hadm_id']}")
                    continue
                for question in result:
                    if question.answer is not True:
                        raise ValueError("Expected `True` for question answer, it failed")
                    questions_df = pd.concat(
                        [
                            questions_df,
                            pd.DataFrame(
                                [
                                    {
                                        "hadm_id": row["hadm_id"],
                                        "question": question.question,
                                        "answer": "YES",
                                        "id": generate_stable_id(label, row["hadm_id"], question.question),
                                        "source_document_type": label,
                                    }
                                ]
                            ),
                        ],
                        ignore_index=True,
                    )
            except Exception as e:
                self._logger.error(f"Error processing question row {row['hadm_id']}: {e}")
            else:
                questions_df.to_csv(
                    Config.interim_data_dir / "qa/golden_question_discharge.csv",
                    index=False,
                )
        return questions_df

    def generate_embeddings(self, missing_embeddings, transformer, session):
        """
        Placeholder for generating and persisting note embeddings.
        @params:
            transformer: MimicNotesTransformer instance used to embed notes.
            df_notes: DataFrame of notes to embed.
            dataset: Name of the dataset currently being processed (for logging/progress).
        """
        for row in tqdm(
            missing_embeddings,
            total=len(missing_embeddings),
            desc="Generating embeddings for missing nodes",
            unit="nodes",
        ):
            try:
                node_id = row["id"]
                node_type = row["node_type"][0] if row["node_type"] else None
                if not node_type:
                    self._logger.warning(f"No node type for node ID {node_id}")
                    continue
                embeddings = transformer.generate_embeddings(text=row["description"])
                if not embeddings:
                    self._logger.warning(f"No embedding generated for node ID {node_id}")
                    continue
                session.run(
                    query="MATCH (n) WHERE elementId(n) = $node_id SET n.embeddings = $embeddings",
                    parameters={"node_id": node_id, "embeddings": embeddings},
                )
            except Exception as e:
                self._logger.error(f"Error generating embedding for node ID {row['id']}: {e}")
        return "done"

    def push_to_database(
        self,
        raw_input_location=Config.interim_data_dir,
        database_credentials: str = Config.neo4j.discharge_connection_string,
        interim_data_location=Config.interim_data_dir,
        raw_mode=False,
    ):
        """
        Insert data into the database.
        @params:
            datasets: A list of dataset names to be used for
            inserting data into the database in the format {dataset}/{table_name}.
            raw_input_location: The location where the raw data is stored.
            database_uri: The URI of the Neo4j database.
            push_datasets: A list of dataset names to be used for
            inserting data into the database in the format {dataset}/{table_name}.
        """
        if not database_credentials:
            raise ValueError("Neo4j connection details are not fully provided in the configuration.")
        username, password, uri = split_neo4j_connection_string(database_credentials)
        graph = Neo4jGraph(url=uri, username=username, password=password)
        client = GraphDatabase.driver(uri=uri, auth=(username, password))
        nodes = self.get_all_nodes_from_files(raw_input_location=raw_input_location)
        with client.session() as session:
            current_visits = session.run(
                query="MATCH (n:Admissions) RETURN DISTINCT n.hadm_id AS hadm_id, n.subject_id AS subject_id"
            )
            missing_embeddings = [
                record.data()
                for record in session.run(
                    query="""MATCH (m)
                             WHERE m.description IS NOT NULL AND m.description <> '' AND m.embeddings IS NULL
                             RETURN elementId(m) AS id, labels(m) AS node_type,
                                    m.label AS label, m.description AS description"""
                )
            ]
            try:
                questions_df = pd.read_csv(
                    interim_data_location / "qa/golden_question_discharge.csv",
                    dtype=str,
                    low_memory=False,
                )
            except FileNotFoundError:
                questions_df = pd.DataFrame(columns=["hadm_id", "question"])
            current_visits = set(str(record["hadm_id"]) for record in current_visits)
            current_questions = set(str(record.hadm_id) for record in questions_df.itertuples())
            self._logger.info(f"Found {len(current_visits)} existing admissions in the database.")
            self._logger.info(f"Found {len(current_questions)} existing questions in the database.")
            for dataset, data_path in nodes.items():
                if dataset not in self.mimic_sources:
                    continue
                transformer = MimicNotesTransformer(
                    llm=Config.document_summarization_model.llm,
                    gliner_model=Config.gliner_model,
                    glirel_model=Config.glirel_model,
                    logger=self._logger,
                    embedder=Config.embedding_model,
                )
                df = pd.read_csv(
                    data_path,
                    dtype=str,
                    low_memory=False,
                    compression="gzip" if data_path.endswith(".gz") else "infer",
                )
                df = df.dropna(subset=["hadm_id", "subject_id", "text"])
                df_questions = df[~df["hadm_id"].isin(current_questions)]
                df_notes = df[~df["hadm_id"].isin(current_visits)]
                current_visits = self.generate_nodes(
                    transformer, graph, df_notes, current_visits, dataset, raw_mode=raw_mode
                )
                questions_df = self.generate_questions(transformer, df_questions, questions_df, dataset)
                self.generate_embeddings(missing_embeddings, transformer, session)
        self._logger.success("Data insertion into Neo4j database completed and questions generated.")
