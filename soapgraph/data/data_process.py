from datetime import datetime
import glob
from urllib.parse import urlparse

from loguru import logger as _logger
from neo4j.time import DateTime as Neo4jDateTime
import numpy as np
import pandas as pd


def split_neo4j_connection_string(connection_string):
    """
    Split a Neo4j connection string into its components: username, password, and URI.
    Args:
        connection_string (str): The Neo4j connection string in the format
                                 'username:password@bolt://host:port'.
    Returns:
        tuple: A tuple containing (username, password, uri).
    """
    try:
        parsed = urlparse(connection_string)

        if not parsed.scheme or parsed.scheme not in ["bolt", "neo4j", "bolt+s", "neo4j+s", "bolt+ssc", "neo4j+ssc"]:
            raise ValueError(f"Invalid scheme: {parsed.scheme}. Expected 'bolt' or 'neo4j' variants.")

        if not parsed.username or not parsed.password:
            raise ValueError("Username and password are required in the connection string.")

        username = parsed.username
        password = parsed.password

        uri = f"{parsed.scheme}://{parsed.hostname}"
        if parsed.port:
            uri += f":{parsed.port}"
        if parsed.path:
            uri += parsed.path

        return username, password, uri

    except Exception as exc:
        raise ValueError(
            "Invalid connection string format. Expected format: "
            "'bolt://username:password@host:port' or 'neo4j://username:password@host:port'"
        ) from exc


def load_and_merge(file_paths, current_dataset, merging_keys, merge_strategy):
    """
    Load and merge data from the specified file paths into the current dataset.
    Args:
        file_paths (list): List of file paths to load data from.
        current_dataset (pd.DataFrame): The current dataset to merge data into.
        merging_keys (list): List of keys to merge on.
        merge_strategy (str): Merge strategy (e.g., 'left', 'right', 'inner', 'outer').
    Returns:
        pd.DataFrame: The merged dataset.
    """
    file_location = []
    for file_path in file_paths:
        if not isinstance(file_path, str):
            raise ValueError("File path must be a string.")
        if not file_path.endswith((".csv", ".gz")):
            raise ValueError("File path must end with .csv or .csv.gz.")
        file_location.extend(glob.glob(file_path, recursive=True))
    if not isinstance(current_dataset, pd.DataFrame):
        raise ValueError("Current dataset must be a pandas DataFrame.")

    if len(file_location) == 0:
        raise FileNotFoundError("File {file_paths} not found in the specified directory.")

    file_path = file_location[0]

    other_dataset = pd.read_csv(
        file_path,
        dtype={merging_key: current_dataset[merging_key].dtype for merging_key in merging_keys},
        compression="gzip" if file_path.endswith(".gz") else "infer",
        encoding="utf-8",
        low_memory=False,
    )
    chunk = pd.merge(current_dataset, other_dataset, on=merging_keys, how=merge_strategy, suffixes=(None, "_y"))

    return chunk


def generate_id_from_columns(chunk, columns, id_column_name):
    """
    Generate a unique ID for each row in the DataFrame based on the specified columns.
    Args:
        chunk (pd.DataFrame): The DataFrame to process.
        columns (list): List of columns to use for generating the ID.
        id_column_name (str): Name of the new ID column.
    Returns:
        pd.DataFrame: The DataFrame with the new ID column.
    """

    def convert_to_string(value):
        """Convert values to strings, handling time-based types."""
        if pd.isnull(value):
            return ""
        if isinstance(value, (pd.Timestamp, datetime)):
            return str(value.timestamp())
        return str(value)

    chunk[id_column_name] = chunk[columns].map(convert_to_string).agg("-".join, axis=1)

    return chunk


def strip_invalid_columns(chunk, valid_columns):
    """
    Strip invalid columns from the DataFrame.
    Args:
        chunk (pd.DataFrame): The DataFrame to process.
        valid_columns (list): List of valid columns to keep.
    Returns:
        pd.DataFrame: The DataFrame with only valid columns.
    """
    if not isinstance(valid_columns, list):
        raise ValueError("Valid columns must be a list.")

    chunk = chunk[valid_columns]
    chunk = [
        {k: v for k, v in tup._asdict().items() if v is not pd.isna(v) and v is not None and not pd.isnull(v)}
        for tup in chunk.itertuples(index=False)
    ]
    return chunk


def convert_neo4j_temporal(value, field_type=None):
    if isinstance(value, Neo4jDateTime):
        value = value.to_native()
    elif isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    elif isinstance(value, (str, float, int)):
        try:
            if "datetime64" in field_type and value not in [None, "", float("nan"), np.nan]:
                # Try to figure out what resolution
                resolution = field_type.split("datetime64[")[-1].rstrip("]")
                try:
                    value = np.datetime64(value, resolution)
                    value = datetime.fromisoformat(str(value))
                except Exception:
                    value = pd.to_datetime(value).dt.to_pydatetime()
        except Exception as err:
            _logger.error(f"Error converting value {value}: {err}, skipping bad values")
            value = pd.to_datetime(value, errors="coerce").dt.to_pydatetime()
    elif pd.isna(value) or pd.isnull(value):
        value = None
    return value


def basic_chunk_process(chunk, valid_columns, **kwargs):
    """
    Process a DataFrame chunk by performing the following steps:
    1. Generate unique IDs based on specified columns.
    2. Merge the chunk with external data from specified file paths.
    3. Strip invalid columns, keeping only the specified valid columns.

    @params:
        chunk (pd.DataFrame): The DataFrame to process.
        valid_columns (list): List of valid columns to keep in the final DataFrame.
        **kwargs: Additional keyword arguments for customization, including:
            - id_columns (list): List of columns to use for generating the unique ID.
            - id_column_name (str): Name of the new ID column.
            - file_paths (list): List of file paths to load data from for merging.
            - merging_keys (list): List of keys to merge on.
            - merge_strategy (str): Merge strategy (e.g., 'left', 'right', 'inner', 'outer').

    Returns:
        pd.DataFrame: The processed DataFrame.
    """
    # Generate unique IDs if id_columns and id_column_name are provided
    id_columns = kwargs.get("id_columns")
    id_column_name = kwargs.get("id_column_name")
    if id_columns and id_column_name:
        chunk = generate_id_from_columns(
            chunk=chunk,
            columns=id_columns,
            id_column_name=id_column_name,
        )

    # Load and merge external data if file_paths, merging_keys, and merge_strategy are provided
    file_paths = kwargs.get("file_paths")
    merging_keys = kwargs.get("merging_keys")
    merge_strategy = kwargs.get("merge_strategy")
    if file_paths and merging_keys and merge_strategy:
        chunk = load_and_merge(
            file_paths=file_paths,
            current_dataset=chunk,
            merging_keys=merging_keys,
            merge_strategy=merge_strategy,
        )
    datetime_types = kwargs.get("datetime_types")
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

    # Strip invalid columns
    if not isinstance(valid_columns, list):
        raise ValueError("valid_columns must be a list.")
    chunk = strip_invalid_columns(
        chunk=chunk,
        valid_columns=valid_columns,
    )
    return chunk
