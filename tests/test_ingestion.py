from pathlib import Path

import pytest

from app.ingestion import DEFAULT_DOCS_DIR, IngestionError, ingest_documents

VALID_DOC = """---
title: Sample Policy
doc_id: sample-policy
team: hr
date: 2026-01-15
version: 1.10
---

# Sample Policy

## First
Alpha text.

### Nested
Beta text.

## Second
Gamma text.
"""


@pytest.fixture(scope="module")
def documents():
    return ingest_documents(DEFAULT_DOCS_DIR)


def by_source(documents, source):
    return next(d for d in documents if d.metadata.source == source)


def write_doc(tmp_path: Path, text: str, name: str = "doc.md") -> Path:
    (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_document_count(documents):
    expected = [
        p
        for p in DEFAULT_DOCS_DIR.glob("*.md")
        if p.name != "test_questions_all.md"
    ]
    assert len(documents) == len(expected) == 12


def test_excluded_files_are_ignored(tmp_path):
    write_doc(tmp_path, VALID_DOC)
    write_doc(tmp_path, "not a valid document", "test_questions_all.md")
    write_doc(tmp_path, "binary junk", ".DS_Store")

    documents = ingest_documents(tmp_path)

    assert [d.metadata.source for d in documents] == ["doc.md"]


def test_metadata_extraction(documents):
    metadata = by_source(documents, "finance_audit_checklist.md").metadata

    assert metadata.title == "Internal Audit Checklist"
    assert metadata.doc_id == "finance-audit-checklist"
    assert metadata.team == "finance"
    assert metadata.date == "2026-04-05"
    assert metadata.version == "1.0"
    assert metadata.status == "current"
    assert metadata.confidentiality == "Finance only"


def test_version_is_kept_as_text(tmp_path):
    write_doc(tmp_path, VALID_DOC)

    assert ingest_documents(tmp_path)[0].metadata.version == "1.10"


def test_section_splitting_preserves_hierarchy(documents):
    handbook = by_source(documents, "employee_handbook.md")
    section = next(s for s in handbook.sections if s.heading.startswith("1.1 "))

    assert section.heading == "1.1 A Message to New Colleagues"
    assert section.heading_path == (
        "1. Welcome and Company Overview",
        "1.1 A Message to New Colleagues",
    )
    assert section.content
    assert section.metadata == handbook.metadata


def test_section_splitting_on_simple_document(tmp_path):
    write_doc(tmp_path, VALID_DOC)

    sections = ingest_documents(tmp_path)[0].sections

    assert [(s.heading_path, s.content) for s in sections] == [
        (("First",), "Alpha text."),
        (("First", "Nested"), "Beta text."),
        (("Second",), "Gamma text."),
    ]
    assert [s.section_id for s in sections] == [
        "sample-policy@1.10#first",
        "sample-policy@1.10#first/nested",
        "sample-policy@1.10#second",
    ]


def test_headings_inside_code_fences_do_not_split(tmp_path):
    text = VALID_DOC.replace("Alpha text.", "```\n## Not a heading\n```")
    write_doc(tmp_path, text)

    sections = ingest_documents(tmp_path)[0].sections

    assert [s.heading for s in sections] == ["First", "Nested", "Second"]
    assert "## Not a heading" in sections[0].content


def test_every_section_has_unique_id_and_metadata(documents):
    sections = [s for d in documents for s in d.sections]
    ids = [s.section_id for s in sections]

    assert len(ids) == len(set(ids))
    assert all(s.heading and s.content and s.metadata.doc_id for s in sections)


def test_leave_policy_versions_are_kept_distinct(documents):
    v1 = by_source(documents, "hr_leave_policy_v1.md")
    v2 = by_source(documents, "hr_leave_policy_v2.md")

    assert v1.metadata.doc_id == v2.metadata.doc_id == "hr-leave-policy"
    assert (v1.metadata.version, v2.metadata.version) == ("1.0", "2.0")
    assert v1.metadata.status == "superseded by version 2.0"
    assert v2.metadata.status == "current"

    v1_ids = {s.section_id for s in v1.sections}
    v2_ids = {s.section_id for s in v2.sections}
    assert v1_ids.isdisjoint(v2_ids)
    assert "hr-leave-policy@1.0#annual-leave" in v1_ids
    assert "hr-leave-policy@2.0#annual-leave" in v2_ids


def test_duplicate_doc_id_and_version_is_rejected(tmp_path):
    write_doc(tmp_path, VALID_DOC, "a.md")
    write_doc(tmp_path, VALID_DOC, "b.md")

    with pytest.raises(IngestionError, match="Duplicate doc_id 'sample-policy'"):
        ingest_documents(tmp_path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# No frontmatter\n\n## A\nText.", "missing YAML frontmatter"),
        ("---\ntitle: X\n\n## A\nText.", "unterminated YAML frontmatter"),
        ("---\ntitle: [unclosed\n---\n## A\nText.", "invalid YAML frontmatter"),
        ("---\n- a\n- b\n---\n## A\nText.", "must be a YAML mapping"),
        (VALID_DOC.replace("team: hr\n", ""), "missing required metadata: team"),
        (VALID_DOC.replace("title: Sample Policy", "title: "), "title"),
        (VALID_DOC.replace("2026-01-15", "15/01/2026"), "invalid date"),
        (VALID_DOC.replace("2026-01-15", "2026-02-30"), "invalid date"),
        (VALID_DOC.replace("version: 1.10", "version: draft"), "invalid version"),
        (VALID_DOC.split("# Sample Policy")[0], "no content sections"),
    ],
)
def test_invalid_documents_raise_clear_errors(tmp_path, text, message):
    write_doc(tmp_path, text)

    with pytest.raises(IngestionError, match=message) as exc_info:
        ingest_documents(tmp_path)

    assert "doc.md" in str(exc_info.value)


def test_missing_or_empty_directory_raises(tmp_path):
    with pytest.raises(IngestionError, match="not found"):
        ingest_documents(tmp_path / "missing")
    with pytest.raises(IngestionError, match="No Markdown documents"):
        ingest_documents(tmp_path)
