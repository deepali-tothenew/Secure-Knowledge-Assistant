import pytest
from helpers import FakeOpenAI, write_doc

from app import retrieval
from app.ingestion import DEFAULT_DOCS_DIR, ingest_documents
from app.retrieval import Retriever, reciprocal_rank_fusion


@pytest.fixture
def storage(tmp_path):
    return tmp_path / "storage"


@pytest.fixture
def docs_dir(tmp_path):
    return tmp_path / "docs"


def build(storage, docs_dir, fake=None):
    fake = fake or FakeOpenAI()
    retriever = Retriever(storage_dir=storage, openai_client=fake)
    stats = retriever.index(ingest_documents(docs_dir))
    return retriever, fake, stats


# --- team isolation -------------------------------------------------------


@pytest.fixture
def team_docs(docs_dir):
    write_doc(docs_dir, "hr.md", "hr-doc", "hr", {"Pay": "Policy on hrsecret salary data."})
    write_doc(docs_dir, "fin.md", "fin-doc", "finance", {"Budget": "Policy on finsecret budgets."})
    write_doc(docs_dir, "all.md", "all-doc", "all", {"Hours": "Policy on office hours."})
    return docs_dir


@pytest.mark.parametrize(
    ("user_team", "expected"),
    [
        ("hr", {"hr", "all"}),
        ("finance", {"finance", "all"}),
        ("general", {"all"}),
    ],
)
def test_team_isolation(storage, team_docs, user_team, expected):
    retriever, _, _ = build(storage, team_docs)

    results = retriever.search("policy", user_team, top_k=50)

    assert {r.team for r in results} == expected


def test_unauthorized_content_is_never_returned(storage, team_docs):
    retriever, _, _ = build(storage, team_docs)

    general = retriever.search("hrsecret", "general", top_k=50)
    finance = retriever.search("hrsecret", "finance", top_k=50)
    hr = retriever.search("hrsecret", "hr", top_k=50)

    assert all("hrsecret" not in r.content for r in general + finance)
    assert hr[0].doc_id == "hr-doc"


def test_unknown_team_fails_closed(storage, team_docs):
    retriever, _, _ = build(storage, team_docs)

    with pytest.raises(ValueError, match="Unknown team"):
        retriever.search("policy", "admin")


def test_empty_query_is_rejected(storage, team_docs):
    retriever, _, _ = build(storage, team_docs)

    with pytest.raises(ValueError, match="empty"):
        retriever.search("   ", "hr")


# --- version filtering ----------------------------------------------------


def test_superseded_versions_are_excluded_but_missing_status_is_searchable(storage, docs_dir):
    write_doc(
        docs_dir, "v1.md", "leave", "hr", {"Annual Leave": "Old leave rules."},
        version="1.0", status="superseded by version 2.0",
    )
    write_doc(docs_dir, "v2.md", "leave", "hr", {"Annual Leave": "New leave rules."}, version="2.0")
    write_doc(
        docs_dir, "plain.md", "plain", "hr", {"Notes": "Leave notes without status."}, status=None
    )
    retriever, _, _ = build(storage, docs_dir)

    results = retriever.search("leave rules", "hr", top_k=50)

    assert {(r.doc_id, r.version) for r in results} == {("leave", "2.0"), ("plain", "1.0")}
    assert next(r for r in results if r.doc_id == "plain").status is None


def test_real_leave_policy_returns_only_current_version(storage):
    retriever = Retriever(storage_dir=storage, openai_client=FakeOpenAI())
    retriever.index(ingest_documents(DEFAULT_DOCS_DIR))

    results = retriever.search("annual leave", "hr", top_k=50)

    leave = [r for r in results if r.doc_id == "hr-leave-policy"]
    assert leave
    assert {r.version for r in leave} == {"2.0"}


# --- hybrid ranking -------------------------------------------------------


@pytest.fixture
def hybrid_docs(docs_dir):
    write_doc(
        docs_dir, "h.md", "hybrid", "hr",
        {
            "Leave Accrual": "Employees accrue annual leave days monthly.",
            "Time Away": "Time away from work needs manager approval.",
            "Parking": "Parking permits are issued yearly.",
            "Encashment": "Form LV77 covers encashment.",
        },
    )
    return docs_dir


@pytest.fixture
def hybrid_fake():
    return FakeOpenAI(
        exact={"annual leave": [1, 0, 0], "lv77": [0, 1, 0]},
        markers={
            "leave accrual": [1, 0, 0],
            "time away": [0.9, 0.1, 0],
            "parking": [0, 1, 0],
            "encashment": [0, 0, 1],
        },
    )


def test_hybrid_combines_semantic_and_keyword_matches(storage, hybrid_docs, hybrid_fake):
    retriever, _, _ = build(storage, hybrid_docs, hybrid_fake)

    results = retriever.search("annual leave", "hr", top_k=3)

    assert [r.heading for r in results[:2]] == ["Leave Accrual", "Time Away"]
    top, second = results[:2]
    assert (top.semantic_rank, top.keyword_rank) == (1, 1)
    # "Time Away" shares no keyword with the query: found by semantic search only.
    assert (second.semantic_rank, second.keyword_rank) == (2, None)
    assert top.score > second.score


def test_keyword_match_outranks_semantic_only_match(storage, hybrid_docs, hybrid_fake):
    retriever, _, _ = build(storage, hybrid_docs, hybrid_fake)

    results = retriever.search("LV77", "hr", top_k=2)

    # Semantic search prefers "Parking"; BM25 finds the exact token in "Encashment".
    assert results[0].heading == "Encashment"
    assert results[0].keyword_rank == 1
    assert results[0].semantic_rank > 1


def test_reciprocal_rank_fusion_scores():
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)

    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)
    assert max(scores, key=scores.get) == "b"


# --- citations ------------------------------------------------------------


def test_results_carry_citation_metadata(storage):
    retriever = Retriever(storage_dir=storage, openai_client=FakeOpenAI())
    retriever.index(ingest_documents(DEFAULT_DOCS_DIR))

    result = next(
        r for r in retriever.search("Welcome message", "general", top_k=50)
        if r.section_id.endswith("1-1-a-message-to-new-colleagues")
    )

    assert result.section_id == (
        "all-employee-handbook@4.0#1-welcome-and-company-overview/1-1-a-message-to-new-colleagues"
    )
    assert result.title == "Employee Handbook 2026"
    assert result.heading == "1.1 A Message to New Colleagues"
    assert result.heading_path == (
        "1. Welcome and Company Overview",
        "1.1 A Message to New Colleagues",
    )
    assert (result.doc_id, result.version, result.team) == ("all-employee-handbook", "4.0", "all")
    assert (result.date, result.status, result.source) == (
        "2026-01-10", "current", "employee_handbook.md"
    )
    assert result.confidentiality is None
    assert result.content


def test_confidentiality_is_returned_when_present(storage):
    retriever = Retriever(storage_dir=storage, openai_client=FakeOpenAI())
    retriever.index(ingest_documents(DEFAULT_DOCS_DIR))

    results = retriever.search("salary bands", "hr", top_k=50)

    assert any(r.confidentiality == "HR only" for r in results)


# --- indexing behaviour ---------------------------------------------------


@pytest.fixture
def two_docs(docs_dir):
    write_doc(docs_dir, "a.md", "doc-a", "hr", {"One": "First text.", "Two": "Second text."})
    write_doc(docs_dir, "b.md", "doc-b", "all", {"Three": "Third text."})
    return docs_dir


def test_first_index_embeds_everything(storage, two_docs):
    _, fake, stats = build(storage, two_docs)

    assert (stats.embedded, stats.unchanged, stats.removed) == (3, 0, 0)
    assert len(fake.embedded_texts) == 3


def test_reindexing_unchanged_documents_does_not_re_embed(storage, two_docs):
    retriever, fake, _ = build(storage, two_docs)
    fake.calls.clear()

    stats = retriever.index(ingest_documents(two_docs))

    assert (stats.embedded, stats.metadata_updated, stats.removed, stats.unchanged) == (0, 0, 0, 3)
    assert fake.calls == []


def test_index_persists_across_instances(storage, two_docs):
    build(storage, two_docs)
    new_fake = FakeOpenAI()
    reopened = Retriever(storage_dir=storage, openai_client=new_fake)

    stats = reopened.index(ingest_documents(two_docs))

    assert stats.embedded == 0
    assert new_fake.calls == []
    assert reopened.search("text", "hr", top_k=10)  # query embedding is the only call
    assert len(new_fake.embedded_texts) == 1


def test_changed_section_is_the_only_one_re_embedded(storage, two_docs):
    retriever, fake, _ = build(storage, two_docs)
    fake.calls.clear()
    write_doc(two_docs, "a.md", "doc-a", "hr", {"One": "First text.", "Two": "Edited text."})

    stats = retriever.index(ingest_documents(two_docs))

    assert (stats.embedded, stats.unchanged) == (1, 2)
    assert len(fake.embedded_texts) == 1 and "Edited text." in fake.embedded_texts[0]


def test_metadata_only_change_updates_without_embedding(storage, two_docs):
    retriever, fake, _ = build(storage, two_docs)
    fake.calls.clear()
    write_doc(
        two_docs, "a.md", "doc-a", "hr", {"One": "First text.", "Two": "Second text."},
        status="superseded by version 2.0",
    )

    stats = retriever.index(ingest_documents(two_docs))

    assert (stats.embedded, stats.metadata_updated) == (0, 2)
    assert fake.calls == []
    assert {r.doc_id for r in retriever.search("text", "hr", top_k=10)} == {"doc-b"}


def test_removed_documents_are_dropped_from_the_index(storage, two_docs):
    retriever, _, _ = build(storage, two_docs)
    (two_docs / "b.md").unlink()

    stats = retriever.index(ingest_documents(two_docs))

    assert (stats.removed, stats.unchanged) == (1, 2)
    assert {r.doc_id for r in retriever.search("text", "hr", top_k=10)} == {"doc-a"}


# --- section lookup and source listing -------------------------------------


def test_get_section_hides_restricted_and_missing_sections_alike(storage, team_docs):
    retriever, _, _ = build(storage, team_docs)

    assert retriever.get_section("hr-doc@1.0#pay", "hr").content.startswith("Policy on hrsecret")
    assert retriever.get_section("hr-doc@1.0#pay", "general") is None
    assert retriever.get_section("hr-doc@1.0#pay", "finance") is None
    assert retriever.get_section("nope@1.0#nope", "hr") is None
    with pytest.raises(ValueError, match="Unknown team"):
        retriever.get_section("hr-doc@1.0#pay", "admin")


def test_list_sources_applies_team_and_version_rules(storage, docs_dir):
    write_doc(docs_dir, "a.md", "doc-a", "hr", {"One": "x.", "Two": "y."})
    write_doc(docs_dir, "b.md", "doc-b", "finance", {"Three": "z."})
    write_doc(
        docs_dir, "c.md", "doc-c", "hr", {"Old": "o."}, version="1.0", status="superseded by 2.0"
    )
    retriever, _, _ = build(storage, docs_dir)

    hr = retriever.list_sources("hr")

    assert [(s.doc_id, s.version, s.section_count) for s in hr] == [("doc-a", "1.0", 2)]
    assert retriever.list_sources("general") == []
    with pytest.raises(ValueError, match="Unknown team"):
        retriever.list_sources("admin")


# --- OpenAI configuration -------------------------------------------------


def test_missing_api_key_raises_clear_error(storage, two_docs, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    retriever = Retriever(storage_dir=storage)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        retriever.index(ingest_documents(two_docs))


def test_api_key_is_read_from_environment(storage, two_docs, monkeypatch):
    created = {}

    class StubOpenAI(FakeOpenAI):
        def __init__(self, api_key):
            super().__init__()
            created["api_key"] = api_key

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-value")
    monkeypatch.setattr(retrieval, "OpenAI", StubOpenAI)

    Retriever(storage_dir=storage).index(ingest_documents(two_docs))

    assert created["api_key"] == "test-key-value"
