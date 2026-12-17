from langchain_core.exceptions import OutputParserException
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from pydantic import ValidationError

DEFAULT_ATTEMPTS = 6
DEFAULT_CONCURRENCY = 32
RETRYABLE = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
    ValidationError,
    OutputParserException,
)


def resilient_call(runnable, attempts: int = DEFAULT_ATTEMPTS):
    """Runnable patcher for using a central place for retrying, this makes the current for try catch loops redundant."""
    return runnable.with_retry(
        retry_if_exception_type=RETRYABLE,
        wait_exponential_jitter=True,
        stop_after_attempt=attempts,
    )
