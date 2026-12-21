"""Markdown document ingestion: frontmatter parsing and section splitting."""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent / "sample_docs"
EXCLUDED_FILES = frozenset({".DS_Store", "test_questions_all.md"})

REQUIRED_FIELDS = ("title", "doc_id", "team", "date", "version")
OPTIONAL_FIELDS = ("status", "confidentiality")

HEADING_RE = re.compile(r"^(#{1,3})[ \t]+(.+?)\s*$")
VERSION_RE = re.compile(r"^\d+(\.\d+)*$")
FENCE_PREFIXES = ("```", "~~~")


class IngestionError(ValueError):
    """Raised when a document cannot be ingested."""


@dataclass(frozen=True)
class DocumentMetadata:
    title: str
    doc_id: str
    team: str
    date: str
    version: str
    source: str
    status: str | None = None
    confidentiality: str | None = None


@dataclass(frozen=True)
class Section:
    section_id: str
    heading: str
    heading_path: tuple[str, ...]
    content: str
    metadata: DocumentMetadata


@dataclass(frozen=True)
class Document:
    metadata: DocumentMetadata
    sections: tuple[Section, ...]


def ingest_documents(docs_dir: Path = DEFAULT_DOCS_DIR) -> list[Document]:
    """Ingest every Markdown file in docs_dir (excluding EXCLUDED_FILES)."""
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise IngestionError(f"Documents directory not found: {docs_dir}")

    paths = sorted(p for p in docs_dir.glob("*.md") if p.name not in EXCLUDED_FILES)
    if not paths:
        raise IngestionError(f"No Markdown documents found in {docs_dir}")

    documents = [ingest_document(path) for path in paths]

    seen: dict[tuple[str, str], str] = {}
    for doc in documents:
        key = (doc.metadata.doc_id, doc.metadata.version)
        if key in seen:
            raise IngestionError(
                f"Duplicate doc_id '{key[0]}' version '{key[1]}' in "
                f"{seen[key]} and {doc.metadata.source}"
            )
        seen[key] = doc.metadata.source
    return documents


def ingest_document(path: Path) -> Document:
    """Parse one Markdown file into metadata and sections."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IngestionError(f"{path.name}: cannot read file: {exc}") from exc

    raw_metadata, body = _split_frontmatter(text, path.name)
    metadata = _build_metadata(raw_metadata, path.name)
    sections = _split_sections(body, metadata)
    if not sections:
        raise IngestionError(f"{path.name}: document has no content sections")
    return Document(metadata=metadata, sections=tuple(sections))


def _split_frontmatter(text: str, source: str) -> tuple[dict, str]:
    lines = text.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != "---":
        raise IngestionError(f"{source}: missing YAML frontmatter")

    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise IngestionError(f"{source}: unterminated YAML frontmatter") from None

    try:
        # BaseLoader keeps every value a plain string (e.g. version "1.0" stays
        # "1.0") and never constructs arbitrary Python objects.
        raw = yaml.load("\n".join(lines[1:end]), Loader=yaml.BaseLoader)
    except yaml.YAMLError as exc:
        raise IngestionError(f"{source}: invalid YAML frontmatter: {exc}") from exc

    if not isinstance(raw, dict):
        raise IngestionError(f"{source}: frontmatter must be a YAML mapping")
    return raw, "\n".join(lines[end + 1 :])


def _build_metadata(raw: dict, source: str) -> DocumentMetadata:
    missing = [f for f in REQUIRED_FIELDS if not str(raw.get(f) or "").strip()]
    if missing:
        raise IngestionError(
            f"{source}: missing required metadata: {', '.join(missing)}"
        )

    values = {f: str(raw[f]).strip() for f in REQUIRED_FIELDS}
    try:
        date.fromisoformat(values["date"])
    except ValueError:
        raise IngestionError(
            f"{source}: invalid date '{values['date']}' (expected YYYY-MM-DD)"
        ) from None
    if not VERSION_RE.match(values["version"]):
        raise IngestionError(
            f"{source}: invalid version '{values['version']}' (expected e.g. 2.0)"
        )

    optional = {f: str(raw[f]).strip() or None for f in OPTIONAL_FIELDS if f in raw}
    return DocumentMetadata(source=source, **values, **optional)


def _split_sections(body: str, metadata: DocumentMetadata) -> list[Section]:
    """Split on `##` and nested `###` headings, tracking the heading path."""
    sections: list[Section] = []
    used_ids: dict[str, int] = {}

    heading = metadata.title
    path: tuple[str, ...] = ()
    h2: str | None = None
    lines: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(lines).strip()
        if content:
            sections.append(
                Section(
                    section_id=_section_id(metadata, path, used_ids),
                    heading=heading,
                    heading_path=path,
                    content=content,
                    metadata=metadata,
                )
            )
        lines.clear()

    for line in body.splitlines():
        if line.lstrip().startswith(FENCE_PREFIXES):
            in_fence = not in_fence
        match = None if in_fence else HEADING_RE.match(line)
        if not match:
            lines.append(line)
            continue

        flush()
        level, text = len(match.group(1)), match.group(2)
        if level == 1:
            heading, path, h2 = text, (), None
        elif level == 2:
            heading, path, h2 = text, (text,), text
        else:
            heading, path = text, (h2, text) if h2 else (text,)
    flush()
    return sections


def _section_id(
    metadata: DocumentMetadata, path: tuple[str, ...], used_ids: dict[str, int]
) -> str:
    slug = "/".join(_slugify(part) for part in path) or "intro"
    base = f"{metadata.doc_id}@{metadata.version}#{slug}"
    used_ids[base] = used_ids.get(base, 0) + 1
    return base if used_ids[base] == 1 else f"{base}-{used_ids[base]}"


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"
