# pylint: disable=R0801

from pathlib import Path

import requests
from requests.auth import HTTPBasicAuth
from tqdm import tqdm

DEFAULT_HEADERS = {
    "User-Agent": "Wget/1.21.1 (linux-gnu)",
    "Accept": "*/*",
    "Accept-Encoding": "identity",
    "Connection": "keep-alive",
}


def download_file(url: str, output_path: Path, auth: HTTPBasicAuth, headers=None) -> None:
    """
    Download a file from a URL and save it to the specified output path.
    If the URL requires authentication, provide the username and password.
    Args:
        url (str): The URL of the file to download.
        output_path (Path): The path where the file will be saved.
        auth (HTTPBasicAuth): The authentication credentials (username and password).
        headers (dict, optional): Additional headers to include in the request. Defaults to default headers.
    """
    headers = headers or DEFAULT_HEADERS
    if auth:
        with requests.Session() as session:
            session.auth = auth
            response = session.get(url, stream=True, timeout=6, headers=headers)

    else:
        response = requests.get(url, stream=True, timeout=6)

    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024
    with tqdm(total=total_size, unit="B", unit_scale=True) as progress_bar:
        with open(output_path, "wb") as file:
            for data in response.iter_content(block_size):
                progress_bar.update(len(data))
                file.write(data)

    if total_size not in [0, total_size]:
        raise RuntimeError("Could not download file")


def ping_url(url: str, auth: HTTPBasicAuth, headers=None) -> tuple[bool, dict]:
    """
    Check if the URL is reachable from the url.
    """
    headers = headers or DEFAULT_HEADERS
    try:
        if auth:
            with requests.Session() as session:
                session.auth = auth
                response = session.head(url, timeout=6, headers=headers)
        else:
            response = requests.head(url, timeout=6)
        return response.status_code == 200, response.headers
    except requests.RequestException:
        return False, {}
