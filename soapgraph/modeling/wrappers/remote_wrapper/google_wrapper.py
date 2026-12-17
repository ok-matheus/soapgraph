import threading

from google.auth import default, transport
from google.cloud import aiplatform
import httpx
from langchain_google_vertexai import (
    HarmBlockThreshold,
    HarmCategory,
)
from langchain_google_vertexai.model_garden_maas.mistral import VertexModelGardenMistral
from langchain_openai import ChatOpenAI
from loguru import logger


class RefreshingGoogleAuth(httpx.Auth):
    """Bearer auth that refreshes the Google access token whenever it has expired.

    A token fetched once at start-up expires after about an hour, and every later request in a
    long-running process failed with 401; this checks the credential before each request instead.
    """

    def __init__(self, project: str):
        self.credentials, _ = default(quota_project_id=project)
        self.request = transport.requests.Request()
        self.lock = threading.Lock()

    def token(self) -> str:
        with self.lock:
            if not self.credentials.valid:
                self.credentials.refresh(self.request)
            return self.credentials.token

    def auth_flow(self, request):
        request.headers["Authorization"] = f"Bearer {self.token()}"
        yield request


class GoogleWrapper:  # pylint: disable=too-many-arguments,too-many-instance-attributes
    """Wrapper for Models in VertexAI operations."""

    default_safety_settings = {
        HarmCategory.HARM_CATEGORY_UNSPECIFIED: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    }
    managed_api_safety_settings = {
        "enabled": False,
        "llama_guard_settings": {},
    }

    def __init__(  # pylint: disable=unused-argument,too-many-arguments,too-many-positional-arguments
        self,
        model_location: str,
        server_type: str,
        model_project: str,
        base_url: str = None,
        api_key: str = None,
        endpoint_id: str = None,
        model: str = None,
        **model_kwargs,
    ):
        self.server_type = server_type
        self.model = model
        self.model_project = model_project
        self.model_location = model_location
        self.endpoint_id = endpoint_id
        # Without an explicit API key, requests carry a Google token that refreshes itself.
        self._auth = None if api_key else RefreshingGoogleAuth(model_project)
        self._api_key = api_key or self._auth.token()
        self.inject_api_safety_settings = model_kwargs.get("inject_api_safety_settings", False)
        if server_type not in ["managed_api", "custom_endpoint", "publisher_model"]:
            raise NotImplementedError(f"Server type {server_type} not supported for Google Wrapper.")
        if server_type == "managed_api" and not self._api_key:
            raise ValueError("API key must be provided for managed_api server type.")
        self.base_url = (
            self.get_base_url(model_project=model_project, location=self.model_location)
            if base_url is None
            else base_url
        )
        self.model_parameters = dict(model_kwargs.get("model_parameters", {}))

    def get_base_url(self, model_project: str, location: str) -> str:
        """Construct the base URL for the Vertex AI model endpoint."""
        if self.server_type == "managed_api":
            endpoint = f"{location}-aiplatform.googleapis.com"
            if location == "global":
                endpoint = "aiplatform.googleapis.com"

            return f"https://{endpoint}/v1/projects/{model_project}/locations/{location}/endpoints/openapi/chat/completions?"
        if self.server_type == "publisher_model":
            publisher, model = self.model.split("/", 1)
            return f"https://{location}-aiplatform.googleapis.com/v1/projects/{model_project}/locations/{location}/publishers/{publisher}/models/{model}"
        if self.server_type == "custom_endpoint":
            endpoint_resource_name = (
                f"projects/{self.model_project}/locations/{self.model_location}/endpoints/{self.endpoint_id}"
            )
            aiplatform.init(project=self.model_project, location=self.model_location)
            endpoint = aiplatform.Endpoint(endpoint_resource_name)
            if endpoint.gca_resource.dedicated_endpoint_dns:
                return f"https://{endpoint.gca_resource.dedicated_endpoint_dns}/v1beta1/{endpoint.resource_name}"
            return f"https://{self.model_location}-aiplatform.googleapis.com/v1/projects/{self.model_project}/locations/{self.model_location}/endpoints/{self.endpoint_id}"
        return None

    def refresh_token(self) -> str:
        """Refresh and return a new access token."""
        credentials, _ = default(quota_project_id=self.model_project)
        auth_request = transport.requests.Request()
        credentials.refresh(auth_request)
        self._api_key = credentials.token
        return self.get_langchain_llm()

    def authorize(self) -> str:
        credentials, _ = default(quota_project_id=self.model_project)
        auth_request = transport.requests.Request()
        credentials.refresh(auth_request)
        return credentials.token

    def get_langchain_llm(self) -> ChatOpenAI:
        """
        Get LLM for LangChain integration.
        """
        try:
            # Check if model exists, download if not
            extra_body = (
                {}
                if not self.inject_api_safety_settings
                else {"google": {"model_safety_settings": self.managed_api_safety_settings}}
            )
            logger.info(f"Using API: {self.base_url}")
            params = dict(self.model_parameters)
            if self.server_type == "publisher_model" and "mistral" in self.model.lower():
                llm = VertexModelGardenMistral(
                    model=self.model.split("/", 1)[1],
                    project=self.model_project,
                    location=self.model_location,
                    streaming=False,
                    safe_mode=False,
                    random_seed=params.pop("seed", 42),
                    temperature=params.pop("temperature", 0.0),
                    model_kwargs=params,
                )
                llm.temperature = 0.0
                logger.success("Google Mistral model loaded successfully")
                return llm
            llm = ChatOpenAI(
                model=self.model,
                temperature=params.pop("temperature", 0),
                openai_api_base=self.base_url,
                openai_api_key=self._api_key,
                request_timeout=params.pop("request_timeout", 15),
                max_retries=params.pop("max_retries", 3),
                seed=params.pop("seed", 42),
                extra_body=extra_body,
                **(
                    {
                        "http_client": httpx.Client(auth=self._auth),
                        "http_async_client": httpx.AsyncClient(auth=self._auth),
                    }
                    if self._auth
                    else {}
                ),
                **params,
            )
            logger.success("Google model loaded successfully")
            return llm

        except Exception as e:
            logger.error(f"Failed to create Google LLM: {e}")
            raise e
