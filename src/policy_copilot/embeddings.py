import logging
import time

from google import genai
from google.genai import errors, types
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from policy_copilot.config import get_settings

logger = logging.getLogger(__name__)

DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"
RETRYABLE_CODES = (429, 500, 503)


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, errors.APIError) and exc.code in RETRYABLE_CODES


@retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    stop=stop_after_attempt(8),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _embed_batch(
    client: genai.Client, model: str, texts: list[str], task_type: str
) -> list[list[float]]:
    response = client.models.embed_content(
        model=model,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    vectors = [list(item.values) for item in response.embeddings]
    if len(vectors) != len(texts):
        raise RuntimeError(
            f"{model} returned {len(vectors)} vectors for {len(texts)} texts; "
            "this model may aggregate inputs instead of embedding each one."
        )
    return vectors


def embed_texts(
    texts: list[str],
    task_type: str = DOCUMENT_TASK,
    pause_seconds: float = 1.0,
) -> list[list[float]]:
    """Embed texts in small batches, retrying on rate limits and server errors."""
    settings = get_settings()
    client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
    size = settings.embedding_batch_size

    vectors: list[list[float]] = []
    for start in range(0, len(texts), size):
        batch = texts[start:start + size]
        vectors.extend(_embed_batch(
            client, settings.embedding_model, batch, task_type))
        logger.info("Embedded %d/%d texts",
                    min(start + size, len(texts)), len(texts))
        if start + size < len(texts):
            time.sleep(pause_seconds)
    return vectors


def embed_query(text: str) -> list[float]:
    return embed_texts([text], task_type=QUERY_TASK)[0]
