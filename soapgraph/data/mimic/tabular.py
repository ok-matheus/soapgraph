# pylint: disable=R0913,R0917
from concurrent.futures import ThreadPoolExecutor
import glob
import gzip
import os
from pathlib import Path
import urllib
import zipfile

from loguru import _Logger as Logger
from loguru import logger as _logger
from neomodel import StructuredNode
import pandas as pd
from requests.auth import HTTPBasicAuth
from tqdm import tqdm

from soapgraph.config import Config
from soapgraph.data.data_process import (
    convert_neo4j_temporal,
    split_neo4j_connection_string,
)
from soapgraph.data.download import download_file, ping_url
from soapgraph.data.neo4j.client import ModelNotFoundError, Neo4jClient


class GetMimic:
    """
    GetMimic is a class that provides methods to fetch and process data from the MIMIC-IV database.
    @params
        project_id: The Google Cloud project ID where the MIMIC-IV dataset is hosted.
    """

    mimic_dataset_properties = Config.physionet_mimic_iv_dataset_properties
    request_headers = {
        "User-Agent": "Wget/1.21.1 (linux-gnu)",  # Mimic wget's User-Agent
        "Accept": "*/*",
        "Accept-Encoding": "identity",
        "Connection": "keep-alive",
    }
    chunk_size = 4096
    delete_gz_after_extraction = True

    def __init__(
        self,
        auth: HTTPBasicAuth,
        logger: Logger = _logger,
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
                    while chunk := f_in.read(self.chunk_size):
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
        if (
            filename.endswith(".zip")
            and extract_zip
            or not self.get_all_nodes_from_files(raw_input_location=os.path.join(raw_input_location, self.sub_folder))
        ):
            with zipfile.ZipFile(os.path.join(output_path, filename), "r") as zip_ref:
                for zip_info in zip_ref.infolist():
                    # Get the current filename
                    current_filename = zip_info.filename

                    # Check if any key is at the beginning or anywhere in the filename
                    key_found = next((key for key in self.mimic_dataset_properties if key in current_filename), None)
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

    @staticmethod
    def translate_model_fields(model_fields: list, parse_dict: dict) -> dict:
        """
        Translate the model fields to pandas dtypes.
        @params:
            model_fields: A dictionary of model fields to be translated.
            parse_dict: A dictionary of pandas dtypes to be used for parsing.
        """
        # Map the model fields to pandas dtypes
        pandas_dtypes = {}
        datetime_types = []
        for field, field_type in model_fields:
            field_type_name = field_type.__class__.__name__
            if field_type_name in parse_dict:
                field_type = parse_dict[field_type_name]
                if "datetime64" in field_type:
                    datetime_types.append((field, field_type))
                else:
                    pandas_dtypes[field] = field_type
            else:
                continue
        return pandas_dtypes, datetime_types

    def pre_process(self, chunk: pd.DataFrame, **kwargs):
        """
        Pre-process the data before inserting it into the database.
        @params:
            chunk: A pandas DataFrame to be pre-processed.
            raw_input_location: The location where the raw data is stored.
        """
        # Add any pre-processing logic here
        datetime_types = kwargs.get("datetime_types", [])
        if datetime_types:
            for col, field_type in datetime_types:
                if col in chunk.columns:
                    try:
                        chunk[col] = chunk[col].apply(convert_neo4j_temporal, args=(field_type,))
                    except Exception as e:
                        _logger.warning(
                            f"Standard conversion failed for column {col} with error: {e}. Trying alternative method."
                        )
                        raise
        chunk = [
            {k: v for k, v in tup._asdict().items() if v is not pd.isna(v) and v is not None and not pd.isnull(v)}
            for tup in chunk.itertuples(index=False)
        ]
        return chunk

    def get_all_nodes_from_files(self, raw_input_location: str):
        """
        Get all nodes from CSV files.
        @params:
            raw_input_location: The location where the raw data is stored.
        """
        nodes = {}
        for dataset in list(self.mimic_dataset_properties.keys()):
            for data_file in glob.glob(os.path.join(raw_input_location, dataset, "*.csv"), recursive=True) + glob.glob(
                os.path.join(raw_input_location, dataset, "*.gz"), recursive=True
            ):
                # Push the correct formatting into the node list
                # Recursively get basename and remove the extension
                # from the file name
                table_name = os.path.basename(data_file)
                table_name = table_name.split(os.extsep)[0]
                if f"{dataset}/{table_name}" not in nodes:
                    nodes[f"{dataset}/{table_name}"] = data_file
        return nodes

    def generate_relationships(self, client: Neo4jClient, model: StructuredNode, rows: list):
        """
        Generate model relationships.
        @params:
            client: A Neo4jClient instance.
            model_relationships: A list of model relationships to be generated.
        """
        model_relationships = vars(model).get("__all_relationships__", [])
        current_node = model
        for relationship in model_relationships:
            client.create_relationships_from_rows(
                rows=rows,
                current_node=current_node,
                relationship_properties=relationship,
                chunk_size=Config.chunk_size,
            )

    def push_to_database(
        self,
        nodes: list[tuple] | None = None,
        raw_input_location=Config.interim_data_dir,
        database_credentials: str = Config.neo4j.connection_string,
        push_datasets: list[str] | None = None,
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
        username, password, uri = split_neo4j_connection_string(database_credentials)
        if not uri or not username or not password:
            raise ValueError("Neo4j connection details are not fully provided in the configuration.")
        with Neo4jClient(uri=uri, user=username, password=password) as client:
            push_datasets = (
                {dataset: client.CLASS_MAPPING[dataset] for dataset in push_datasets if dataset in client.CLASS_MAPPING}
                if push_datasets
                else client.CLASS_MAPPING
            )
            if not nodes:
                # Insert all datasets
                nodes = self.get_all_nodes_from_files(raw_input_location=raw_input_location)

            for dataset, model in push_datasets.items():
                # Insert data into the database
                if dataset not in nodes:
                    continue
                try:
                    # Model was found because it didn't throw an exception
                    # Load data in chunks and insert into the database
                    self._logger.info(f"Building Parser for {dataset} model.")
                    model_fields = vars(model).get("__all_properties__", []) + vars(model).get(
                        "__all_relationships__", []
                    )
                    pandas_dtypes, datetime_types = self.translate_model_fields(
                        model_fields, client.pandas_dtype_to_neomodel
                    )
                    # Insert data into the database
                    self._logger.info(f"Inserting data into {dataset} model")
                    model_cols = [model_field[0] for model_field in model_fields]
                    with pd.read_csv(
                        nodes[dataset],
                        chunksize=Config.chunk_size,
                        dtype=pandas_dtypes,
                        usecols=lambda x, model_cols=model_cols: x in model_cols,  # Bind model_cols to the lambda
                        compression="gzip" if nodes[dataset].endswith(".gz") else "infer",
                    ) as csv_reader:
                        for chunk in csv_reader:
                            chunk = getattr(model, "pre_process_data", self.pre_process)(
                                chunk=chunk,
                                original_file_path=raw_input_location,
                                datetime_types=datetime_types,
                                model_fields=model_fields,
                                valid_columns=model_cols,
                            )
                            if not chunk:
                                continue
                            if hasattr(model, "insert_data"):
                                model.insert_data(chunk=chunk)
                            else:
                                model.create_or_update(*chunk)
                            self.generate_relationships(client=client, rows=chunk, model=model)
                    self._logger.info(f"Data inserted successfully into {dataset} model.")

                except ModelNotFoundError as e:
                    self._logger.info(
                        f"Model not found for {dataset}: {e}. Skipping this dataset. \
                        It's either not important or not available in the database."
                    )
                    continue
