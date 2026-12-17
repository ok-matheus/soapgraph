import json
from typing import Dict

import boto3
from langchain_aws.llms import SagemakerEndpoint
from langchain_aws.llms.sagemaker_endpoint import LLMContentHandler
from loguru import logger


class ContentHandler(LLMContentHandler):
    content_type = "application/json"
    accepts = "application/json"

    def transform_input(self, prompt: str, model_kwargs: Dict) -> bytes:
        input_str = json.dumps({"inputs": prompt, "parameters": model_kwargs})
        return input_str.encode("utf-8")

    def transform_output(self, output: bytes) -> str:
        response_json = json.loads(output.read().decode("utf-8"))
        return response_json[0]["generated_text"]


class AWSWrapper:
    """Wrapper for Sagemaker model operations."""

    def __init__(
        self,
        model_location: str,
        region_name: str,
        server_type: str,
        account_id: str,
        **model_kwargs,  # ignore
    ):
        self.server_type = server_type
        self.account_id = account_id
        if server_type != "sagemaker":
            raise NotImplementedError(f"Server type {server_type} not supported for AWS Wrapper.")
        self.model_location = model_location
        self.region_name = region_name
        self.model_kwargs = model_kwargs
        self.client = self.generate_client()

    def generate_client(self):
        """Generate a boto3 client for AWS services."""
        try:
            client = boto3.client("sagemaker-runtime", region_name=self.region_name)
            logger.success("AWS client created successfully")
            return client
        except Exception as e:
            logger.error(f"Failed to create AWS client: {e}")
            raise e

    def get_langchain_llm(
        self,
    ) -> SagemakerEndpoint:
        """
        Get SagemakerEndpoint LLM for LangChain integration.
        """
        try:
            # Check if model exists, download if not
            if not self.client:
                raise ValueError("AWS client is not initialized.")
            logger.info(f"Using Sagemaker Endpoint: {self.model_location}")
            content_handler = ContentHandler()
            llm = SagemakerEndpoint(
                endpoint_name=self.model_location,
                client=self.client,
                temperature=self.model_kwargs.pop("temperature", 0.0),
                model_kwargs=self.model_kwargs,
                content_handler=content_handler,
            )
            logger.success("Sagemaker model loaded successfully")
            return llm

        except Exception as e:
            logger.error(f"Failed to create Sagemaker LLM: {e}")
            raise e
