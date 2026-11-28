import json
import logging
import re
import textwrap
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from policy_copilot.config import get_settings

logger = logging.getLogger(__name__)

MAX_CHARS = 1200
MIN_TAIL_CHARS = 150
MIN_WRAPPED_HEADING_CHARS = 40
HEADER_WINDOW = 8
MIN_BOILERPLATE_PAGES = 3
MIN_BOILERPLATE_SHARE = 0.4
BULLETS = ("•", "●", "▪")

PAGE_RE = re.compile(r"^=== PAGE (\d+) ===$", re.MULTILINE)
DOC_TYPE_RE = re.compile(
    r"^student\s+\w+\s+in\s+public\s+schools\s+(policy|procedures)\s*$",
    re.IGNORECASE,
)
HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+(\S.*?)\s*$")
TOC_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+(\S.*?)\s*\.{2,}\s*\d+\s*$")
LEADER_RE = re.compile(r"\.{4,}")
SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+")
GUIDANCE_RE = re.compile(r"guidance:?", re.IGNORECASE)
MONTHS = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}


class Part(BaseModel):
    title: str
    version: str
    effective_date: date


class SourceDocument(BaseModel):
    file: str
    topic: str
    publisher: str
    source_url: str
    parts: dict[str, Part]


class Manifest(BaseModel):
    documents: list[SourceDocument]


class Chunk(BaseModel):
    chunk_id: str
    source_file: str
    topic: str
    doc_type: str
    doc_title: str
    version: str
    effective_date: date
    section_number: str
    section_title: str
    kind: str
    page_start: int
    page_end: int
    label: str
    text: str


@dataclass
class Section:
    number: str
    title: str
    page_start: int
    page_end: int
    lines: list[str] = field(default_factory=list)
    body_started: bool = False
    full_title: str = ""
    remainder: str = ""
    heading_chars: int = 0


def split_pages(text: str) -> list[tuple[int, list[str]]]:
    matches = list(PAGE_RE.finditer(text))
    pages = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages.append((int(match.group(1)), text[match.end():end].splitlines()))
    return pages


def top_lines(lines: list[str]) -> list[int]:
    """Indexes of the first non-empty lines of a page, where headers live."""
    return [i for i, line in enumerate(lines) if line.strip()][:HEADER_WINDOW]


def normalise(line: str) -> str:
    return re.sub(r"\d+", "#", " ".join(line.split()))


def detect_doc_types(pages: list[tuple[int, list[str]]]) -> list[str]:
    """Policy or procedures for each page, from the title in the page header."""
    types = []
    current = "policy"
    for _, lines in pages:
        for i in top_lines(lines):
            match = DOC_TYPE_RE.match(lines[i].strip())
            if match:
                current = match.group(1).lower()
                break
        types.append(current)
    return types


def find_boilerplate(
    pages: list[tuple[int, list[str]]], types: list[str]
) -> dict[str, set[str]]:
    """Header lines that repeat across the pages of one document part."""
    result = {}
    for doc_type in set(types):
        group = [lines for (_, lines), t in zip(pages, types) if t == doc_type]
        counts: Counter[str] = Counter()
        for lines in group:
            counts.update({normalise(lines[i]) for i in top_lines(lines)})
        threshold = max(MIN_BOILERPLATE_PAGES,
                        MIN_BOILERPLATE_SHARE * len(group))
        result[doc_type] = {line for line,
                            n in counts.items() if n >= threshold}
    return result


def clean_streams(
    pages: list[tuple[int, list[str]]],
    types: list[str],
    boilerplate: dict[str, set[str]],
) -> dict[str, list[tuple[int, str]]]:
    streams: dict[str, list[tuple[int, str]]] = {}
    for (page_no, lines), doc_type in zip(pages, types):
        header_idx = set(top_lines(lines))
        stream = streams.setdefault(doc_type, [])
        for i, line in enumerate(lines):
            if i in header_idx and normalise(line) in boilerplate[doc_type]:
                continue
            stream.append((page_no, line.rstrip()))
    return streams


def parse_contents(stream: list[tuple[int, str]]) -> dict[str, str]:
    """Full section titles from the contents page (lines ending in dotted leaders)."""
    toc: dict[str, str] = {}
    for _, line in stream:
        match = TOC_RE.match(line.strip())
        if not match:
            continue
        title = " ".join(match.group(2).split())
        if re.search(r"[A-Za-z]", title):
            toc[match.group(1)] = title
    return toc


def expand_title(title: str, full: str) -> tuple[str, str, str]:
    """Return (short title, full title, words of the title that wrapped onto the next line)."""
    short = " ".join(title.split())
    full = " ".join(full.split())
    if len(full) > len(short) and full.lower().startswith(short.lower()):
        return short, full, full[len(short):].strip()
    return short, short, ""


def parse_heading(line: str) -> tuple[tuple[int, ...], str] | None:
    match = HEADING_RE.match(line.strip())
    if not match:
        return None
    title = match.group(2)
    if LEADER_RE.search(title) or not title[0].isupper() or len(title) > 150:
        return None
    if title.split()[0].lower() in MONTHS:
        return None
    number = tuple(int(part) for part in match.group(1).split("."))
    return number, title


def is_next(prev: tuple[int, ...] | None, cand: tuple[int, ...]) -> bool:
    """True if cand is a logical next heading number after prev."""
    if prev is None:
        return cand == (1,)
    if cand == prev + (1,):
        return True
    for k in range(len(prev), 0, -1):
        if cand == prev[: k - 1] + (prev[k - 1] + 1,):
            return True
    return False


def split_sections(
    stream: list[tuple[int, str]], toc: dict[str, str]
) -> list[Section]:
    sections: list[Section] = []
    current: Section | None = None
    prev: tuple[int, ...] | None = None

    for page_no, line in stream:
        heading = parse_heading(line)
        if heading and is_next(prev, heading[0]):
            if current is not None:
                sections.append(current)
                current = None
            number, title = heading
            prev = number
            if title.lower().startswith("history of changes"):
                break
            number_str = ".".join(map(str, number))
            short, full, remainder = expand_title(
                title, toc.get(number_str, ""))
            current = Section(
                number_str,
                short,
                page_no,
                page_no,
                full_title=full,
                remainder=remainder,
                heading_chars=len(line.strip()),
            )
            continue

        if current is None:
            continue
        stripped = line.strip()

        if current.remainder and stripped and not current.body_started:
            collapsed = " ".join(stripped.split())
            if collapsed.lower().startswith(current.remainder.lower()):
                current.title = current.full_title
                rest = collapsed[len(current.remainder):].strip()
                current.remainder = ""
                if not rest:
                    continue
                line, stripped = rest, rest
            else:
                current.remainder = ""

        if (
            stripped
            and not current.body_started
            and current.heading_chars >= MIN_WRAPPED_HEADING_CHARS
            and current.title.isupper()
            and stripped.isupper()
            and len(stripped) < 120
        ):
            current.title += " " + stripped
            continue
        if stripped:
            current.body_started = True
            current.page_end = page_no
        current.lines.append(line)

    if current is not None:
        sections.append(current)
    return sections


def split_kinds(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Split a section at the 'Guidance' marker: before it are rules, after it guidance."""
    rules: list[str] = []
    guidance: list[str] = []
    in_guidance = False
    for line in lines:
        if GUIDANCE_RE.fullmatch(line.strip()):
            in_guidance = True
            continue
        (guidance if in_guidance else rules).append(line)
    return [("rules", rules), ("guidance", guidance)]


def to_units(lines: list[str]) -> list[str]:
    """Group lines into paragraphs and bullet items."""
    units: list[str] = []
    current: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            if current:
                units.append(" ".join(current))
                current = []
            continue
        if line.startswith(BULLETS) and current:
            units.append(" ".join(current))
            current = []
        current.append(line)
    if current:
        units.append(" ".join(current))
    return units


def merge_labels(units: list[str]) -> list[str]:
    """Keep short lead-in lines such as 'Statewide Services:' with what follows."""
    merged: list[str] = []
    carry = ""
    for unit in units:
        text = f"{carry}\n{unit}" if carry else unit
        carry = ""
        if unit.endswith(":") and len(unit) < 80:
            carry = text
        else:
            merged.append(text)
    if carry:
        merged.append(carry)
    return merged


def split_oversized(unit: str) -> list[str]:
    """Split a unit longer than MAX_CHARS at sentence boundaries where possible."""
    pieces: list[str] = []
    current = ""
    for sentence in SENTENCE_RE.split(unit):
        if len(sentence) > MAX_CHARS:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(
                textwrap.wrap(
                    sentence,
                    width=MAX_CHARS,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
        elif current and len(current) + 1 + len(sentence) > MAX_CHARS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def pack(units: list[str]) -> list[str]:
    chunks: list[str] = []
    current = ""
    for unit in units:
        pieces = split_oversized(unit) if len(unit) > MAX_CHARS else [unit]
        for piece in pieces:
            if current and len(current) + 1 + len(piece) > MAX_CHARS:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(current)

    # Avoid a tiny orphan chunk at the end of a section: fold it into the previous one.
    if (
        len(chunks) >= 2
        and len(chunks[-1]) < MIN_TAIL_CHARS
        and len(chunks[-2]) + 1 + len(chunks[-1]) <= MAX_CHARS + MIN_TAIL_CHARS
    ):
        tail = chunks.pop()
        chunks[-1] = f"{chunks[-1]}\n{tail}"
    return chunks


def display_title(title: str) -> str:
    return title.capitalize() if title.isupper() else title


def chunk_document(stem: str, text: str, doc: SourceDocument) -> list[Chunk]:
    pages = split_pages(text)
    types = detect_doc_types(pages)
    boilerplate = find_boilerplate(pages, types)
    streams = clean_streams(pages, types, boilerplate)

    chunks: list[Chunk] = []
    for doc_type, stream in streams.items():
        part = doc.parts.get(doc_type)
        if part is None:
            logger.warning("%s: no manifest entry for %s", stem, doc_type)
            continue

        sections = split_sections(stream, parse_contents(stream))
        logger.info(
            "%s %s sections: %s",
            stem, doc_type, ", ".join(s.number for s in sections) or "NONE",
        )

        for section in sections:
            title = display_title(section.title)
            for kind, lines in split_kinds(section.lines):
                pieces = pack(merge_labels(to_units(lines)))
                label = f"{part.title} v{part.version} > {section.number} {title}"
                if kind == "guidance":
                    label += " > Guidance"
                for n, piece in enumerate(pieces, start=1):
                    chunks.append(
                        Chunk(
                            chunk_id=f"{stem}:{doc_type}:{section.number}:{kind[0]}{n}",
                            source_file=doc.file,
                            topic=doc.topic,
                            doc_type=doc_type,
                            doc_title=part.title,
                            version=part.version,
                            effective_date=part.effective_date,
                            section_number=section.number,
                            section_title=title,
                            kind=kind,
                            page_start=section.page_start,
                            page_end=section.page_end,
                            label=label,
                            text=piece,
                        )
                    )
    return chunks


def run() -> None:
    settings = get_settings()
    manifest = Manifest.model_validate_json(
        (settings.data_dir / "sources.json").read_text(encoding="utf-8")
    )
    settings.chunks_dir.mkdir(parents=True, exist_ok=True)

    for doc in manifest.documents:
        stem = Path(doc.file).stem
        text_path = settings.extracted_dir / f"{stem}.txt"
        if not text_path.exists():
            logger.error("Missing extracted text: %s", text_path)
            continue

        chunks = chunk_document(
            stem, text_path.read_text(encoding="utf-8"), doc)
        out_path = settings.chunks_dir / f"{stem}.json"
        out_path.write_text(
            json.dumps(
                [c.model_dump(mode="json") for c in chunks],
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        lengths = [len(c.text) for c in chunks] or [0]
        guidance = sum(1 for c in chunks if c.kind == "guidance")
        logger.info(
            "%s: %d chunks (%d guidance), text length min %d, max %d",
            stem, len(chunks), guidance, min(lengths), max(lengths),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()
