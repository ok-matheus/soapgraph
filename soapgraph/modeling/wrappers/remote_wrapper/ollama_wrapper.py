from langchain_ollama.llms import OllamaLLM
from loguru import logger
import ollama


class OllamaWrapper:
    """Wrapper for Ollama model operations."""

    def __init__(self, llm_host: str, server_type: str = "ollama", **model_kwargs):  # pylint: disable=unused-argument
        self.client = ollama.Client(host=llm_host)
        self.host = llm_host
        self.server_type = server_type
        self.model_name = model_kwargs.pop("model_name")
        if not self.model_name:
            raise ValueError("model_name must be provided in kwargs for OllamaWrapper.")
        self.model_kwargs = model_kwargs

    def check_status(self):
        """Check if Ollama service is running."""
        try:
            self.client.list()
            return True
        except Exception as e:
            logger.error(f"Ollama service is not running or unreachable: {e}")
            return False

    def list_models(self):
        """List available models in Ollama."""
        try:
            models = self.client.list()
            if hasattr(models, "models"):
                items = models.models or []
            else:
                items = list(models) if models is not None else []

            result = []
            for m in items:
                name = getattr(m, "model", None)
                if name is None:
                    name = getattr(m, "name", None)
                if name is None:
                    name = str(m)
                result.append(name)
            return result
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []

    def pull_model(self, model_name: str, filename: str = None) -> bool:
        """
        Pull a model from Ollama registry using Python package.

        Args:
            model_name: Name of the Ollama model (e.g., "mistral", "llama2")
            filename: Optional filename to save the model

        Returns:
            bool: True if successful
        """
        logger.info(f"Pulling model {model_name} via Ollama package..., {filename} ignored")
        try:
            logger.info(f"Pulling model {model_name} from Ollama...")
            client = self.client

            # Pull with progress tracking
            current_digest = None
            for progress in client.pull(model_name, stream=True):
                status = progress.get("status", "")

                # Show progress if available
                if "total" in progress and "completed" in progress:
                    total = progress["total"]
                    completed = progress["completed"]
                    percent = (completed / total * 100) if total > 0 else 0

                    # Only log if digest changed (avoid spam)
                    digest = progress.get("digest", "")
                    if digest != current_digest:
                        logger.info(f"  {status}: {percent:.1f}%")
                        current_digest = digest
                elif status and status != "pulling manifest":
                    logger.info(f"  {status}")

            logger.success(f"Model {model_name} pulled successfully.")
            return True

        except Exception as e:
            logger.error(f"Error pulling model {model_name}: {e}")
            return False

    def model_exists(self, model_name: str) -> bool:
        """Check if model already exists package."""
        try:
            models = self.list_models()
            if models:
                # Check if model name matches (handle tags like "mistral:latest")
                for model in models:
                    # Handle both "mistral" and "mistral:latest" formats
                    if model.startswith(model_name):
                        return True
            return False
        except Exception:
            return False

    def remove_model(self, model_name: str) -> bool:
        """Remove a model via Python package."""
        try:
            self.client.delete(model_name)
            return True
        except Exception as e:
            logger.error(f"Failed to remove model: {e}")
            return False

    def get_langchain_llm(self) -> OllamaLLM:
        """Get Ollama LLM for LangChain integration."""

        try:
            if not self.model_exists(self.model_name):
                logger.warning(f"Model {self.model_name} does not exist locally. Attempting to pull...")
                if not self.pull_model(self.model_name):
                    logger.error(f"Failed to pull model {self.model_name}. Cannot create LangChain Ollama LLM.")
                    raise ValueError(f"Model {self.model_name} could not be pulled.")
            llm = OllamaLLM(
                model=self.model_name,
                host=self.host,
                timeout=180,
                temperature=self.model_kwargs.pop("temperature", 0),
                seed=self.model_kwargs.pop("seed", 42),
                **self.model_kwargs,
            )
            return llm
        except Exception as e:
            logger.error(f"Failed to create LangChain Ollama LLM: {e}")
            raise e
