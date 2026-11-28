import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import date

from qdrant_client import QdrantClient, models

from policy_copilot.chunking import Manifest
from policy_copilot.config import get_settings
from policy_copilot.embeddings import embed_query
from policy_copilot.index import COLLECTION

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActivePart:
    source_file: str
    doc_type: str
    topic: str
    version: str
    effective_date: date


@dataclass(frozen=True)
class Hit:
    score: float
    payload: dict


def active_parts(manifest: Manifest, today: date) -> list[ActivePart]:
    """For each topic and document type, the newest version already in force on 'today'."""
    best: dict[tuple[str, str], ActivePart] = {}
    for doc in manifest.documents:
        for doc_type, part in doc.parts.items():
            if part.effective_date > today:
                continue
            key = (doc.topic, doc_type)
            current = best.get(key)
            if current is None or part.effective_date > current.effective_date:
                best[key] = ActivePart(
                    doc.file, doc_type, doc.topic, part.version, part.effective_date
                )
    return list(best.values())


def build_filter(parts: list[ActivePart]) -> models.Filter:
    return models.Filter(
        should=[
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_file", match=models.MatchValue(value=part.source_file)
                    ),
                    models.FieldCondition(
                        key="doc_type", match=models.MatchValue(value=part.doc_type)
                    ),
                ]
            )
            for part in parts
        ]
    )


class Retriever:
    def __init__(self, today: date | None = None, client: QdrantClient | None = None) -> None:
        settings = get_settings()
        manifest = Manifest.model_validate_json(
            (settings.data_dir / "sources.json").read_text(encoding="utf-8")
        )
        self.today = today or date.today()
        self.active = active_parts(manifest, self.today)
        self._owns_client = client is None
        if client is None:
            client = QdrantClient(path=str(settings.index_dir / "qdrant"))
        self.client = client

    def __enter__(self) -> "Retriever":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def retrieve(
        self, question: str, top_k: int = 5, include_superseded: bool = False
    ) -> list[Hit]:
        if not include_superseded and not self.active:
            logger.warning("No document version is in force on %s", self.today)
            return []

        query_filter = None if include_superseded else build_filter(
            self.active)
        result = self.client.query_points(
            collection_name=COLLECTION,
            query=embed_query(question),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return [Hit(score=point.score, payload=point.payload) for point in result.points]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Search the policy index.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--today",
        type=date.fromisoformat,
        default=None,
        help="Pretend today is this date (YYYY-MM-DD) to test version freshness.",
    )
    parser.add_argument("--include-superseded", action="store_true")
    args = parser.parse_args()

    with Retriever(today=args.today) as retriever:
        print(f"Date used: {retriever.today}")
        for part in retriever.active:
            print(
                f"Active: {part.topic} {part.doc_type} "
                f"v{part.version} (effective {part.effective_date})"
            )
        hits = retriever.retrieve(
            args.question, top_k=args.top_k, include_superseded=args.include_superseded
        )

    for rank, hit in enumerate(hits, start=1):
        payload = hit.payload
        print(
            f"{rank}. score={hit.score:.3f} [{payload['kind']}] {payload['label']}")
        print("   " + payload["text"][:150].replace("\n", " "))


if __name__ == "__main__":
    main()
