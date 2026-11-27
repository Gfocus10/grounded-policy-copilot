import logging
from pathlib import Path

from pypdf import PdfReader

from policy_copilot.config import get_settings

logger = logging.getLogger(__name__)


def extract_pdf(pdf_path: Path, out_path: Path) -> int:
    """Extract text page by page into one text file. Returns the page count."""
    reader = PdfReader(pdf_path)
    parts: list[str] = []
    empty_pages: list[int] = []

    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            empty_pages.append(number)
        parts.append(f"=== PAGE {number} ===\n{text}\n")

    out_path.write_text("\n".join(parts), encoding="utf-8")

    if empty_pages:
        logger.warning("%s: no text on pages %s", pdf_path.name, empty_pages)
    return len(reader.pages)


def run() -> None:
    settings = get_settings()
    settings.extracted_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(settings.raw_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDF files found in {settings.raw_dir}")

    for pdf in pdfs:
        out_path = settings.extracted_dir / f"{pdf.stem}.txt"
        pages = extract_pdf(pdf, out_path)
        size_kb = out_path.stat().st_size / 1024
        logger.info("%s: %d pages, %.1f KB of text", pdf.name, pages, size_kb)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()