import hashlib
import json
import logging
import time
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from policy_copilot.config import get_settings
from policy_copilot.embeddings import embed_texts

logger = logging.getLogger(__name__)

COLLECTION = "policy_chunks"
EMBED_TEXTS_PER_MINUTE = 80


def embedding_text(chunk: dict) -> str:
    """The label (policy, version, section) is embedded together with the text."""
    return f"{chunk['label']}\n{chunk['text']}"


def cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict[str, list[float]]:
    cache: dict[str, list[float]] = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                cache[record["key"]] = record["vector"]
    return cache


def append_cache(path: Path, entries: dict[str, list[float]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for key, vector in entries.items():
            handle.write(json.dumps({"key": key, "vector": vector}) + "\n")


def load_chunks(chunks_dir: Path) -> list[dict]:
    chunks: list[dict] = []
    for path in sorted(chunks_dir.glob("*.json")):
        chunks.extend(json.loads(path.read_text(encoding="utf-8")))
    return chunks


def build_index() -> None:
    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    if not chunks:
        raise SystemExit(
            "No chunks found. Run python -m policy_copilot.chunking first.")

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    cache_path = settings.index_dir / "embeddings_cache.jsonl"
    cache = load_cache(cache_path)

    texts = [embedding_text(chunk) for chunk in chunks]
    keys = [cache_key(settings.embedding_model, text) for text in texts]

    missing: dict[str, str] = {}
    for key, text in zip(keys, texts):
        if key not in cache and key not in missing:
            missing[key] = text
    logger.info("%d chunks; %d texts to embed", len(chunks), len(missing))

    items = list(missing.items())
    size = settings.embedding_batch_size
    for start in range(0, len(items), size):
        batch = items[start:start + size]
        vectors = embed_texts([text for _, text in batch], pause_seconds=0)
        entries = {key: vector for (key, _), vector in zip(batch, vectors)}
        append_cache(cache_path, entries)
        cache.update(entries)
        logger.info("Embedded and cached %d/%d",
                    min(start + size, len(items)), len(items))
        if start + size < len(items):
            time.sleep(len(batch) * 60 / EMBED_TEXTS_PER_MINUTE)

    dimension = len(cache[keys[0]])
    client = QdrantClient(path=str(settings.index_dir / "qdrant"))
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(
            size=dimension, distance=models.Distance.COSINE),
    )

    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])),
            vector=cache[key],
            payload={**chunk, "embedding_model": settings.embedding_model},
        )
        for chunk, key in zip(chunks, keys)
    ]
    client.upsert(COLLECTION, points=points)

    count = client.count(COLLECTION, exact=True).count
    logger.info("Indexed %d points (dimension %d)", count, dimension)
    client.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_index()
