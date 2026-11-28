import logging

from qdrant_client import QdrantClient

from policy_copilot import chunking, extract
from policy_copilot.config import get_settings
from policy_copilot.index import COLLECTION, build_index

logger = logging.getLogger(__name__)


def index_point_count() -> int:
    """Number of chunks in the local index, or 0 if there is no index yet."""
    path = get_settings().index_dir / "qdrant"
    if not path.exists():
        return 0
    client = QdrantClient(path=str(path))
    try:
        if not client.collection_exists(COLLECTION):
            return 0
        return client.count(COLLECTION, exact=True).count
    finally:
        client.close()


def ensure_index() -> int:
    """Build the index from the PDFs if it is missing. Cached embeddings are reused,
    so a fresh server normally needs no embedding calls."""
    count = index_point_count()
    if count:
        logger.info("Index already built with %d points", count)
        return count
    logger.info("No index found; building from the PDFs in data/raw")
    extract.run()
    chunking.run()
    build_index()
    return index_point_count()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(f"Index ready: {ensure_index()} points")
