import asyncio
import io
import json
import logging
import sys
from pathlib import Path

import pytest
from helpers import FakeOpenAI, write_doc
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver.exceptions import ToolError

from app import audit as audit_module
from app import mcp_server
from app.auth import ApiKeyStore
from app.ingestion import ingest_documents
from app.mcp_server import (
    API_KEY_ENV,
    AUDITED_ARGUMENT,
    MAX_QUERY_CHARS,
    MAX_SECTION_ID_CHARS,
    build_server,
    create_server,
)
from app.retrieval import Retriever

REPO_ROOT = Path(__file__).resolve().parent.parent
KEYS = {
    "hr": "mcp-hr-key-0123456789abcd",
    "finance": "mcp-fin-key-0123456789abc",
    "general": "mcp-gen-key-0123456789abc",
}
REVOKED_KEY = "mcp-old-key-0123456789abcd"
INVALID_KEY = "mcp-never-issued-0123456789"
ALL_SECRETS = [*KEYS.values(), REVOKED_KEY, INVALID_KEY]
ACCESS_DENIED = "Access denied."

TOOLS = {"search_knowledge", "get_document_section", "list_sources"}
CITATION_FIELDS = {
    "section_id", "title", "heading", "heading_path", "doc_id", "version",
    "team", "date", "source", "status", "confidentiality", "content",
}  # fmt: skip
RANKING_FIELDS = {"score", "semantic_rank", "keyword_rank"}

HR_SECTION = "hr-doc@1.0#pay"
ALL_SECTION = "all-doc@1.0#hours"
OLD_LEAVE_SECTION = "leave-doc@1.0#leave"

VISIBLE_DOCS = {
    "hr": {"hr-doc", "all-doc", "leave-doc"},
    "finance": {"fin-doc", "all-doc"},
    "general": {"all-doc"},
}


def call(server, tool, arguments=None):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments or {})

    return asyncio.run(run())


def list_tools(server):
    async def run():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    return asyncio.run(run())


def error_text(result):
    assert result.is_error
    return result.content[0].text


@pytest.fixture
def api_keys():
    keys = [*((team, key) for team, key in KEYS.items()), ("hr", REVOKED_KEY)]
    return ApiKeyStore(keys, revoked=[REVOKED_KEY])


@pytest.fixture
def audit_log(caplog):
    caplog.set_level(logging.INFO, logger="audit")
    return lambda: [json.loads(r.getMessage()) for r in caplog.records if r.name == "audit"]


@pytest.fixture
def restore_audit_logging():
    logger = audit_module.audit_logger
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate  # caplog (a root handler) must keep seeing audit records


@pytest.fixture
def retriever(tmp_path):
    docs = tmp_path / "docs"
    write_doc(docs, "hr.md", "hr-doc", "hr", {"Pay": "Policy on hrsecret salary."})
    write_doc(docs, "fin.md", "fin-doc", "finance", {"Budget": "Policy on finsecret budgets."})
    write_doc(docs, "all.md", "all-doc", "all", {"Hours": "Policy on office hours."})
    write_doc(
        docs, "leave1.md", "leave-doc", "hr", {"Leave": "Policy on old leave."},
        version="1.0", status="superseded by version 2.0",
    )  # fmt: skip
    write_doc(
        docs, "leave2.md", "leave-doc", "hr", {"Leave": "Policy on new leave."}, version="2.0"
    )
    retriever = Retriever(storage_dir=tmp_path / "storage", openai_client=FakeOpenAI())
    retriever.index(ingest_documents(docs))
    return retriever


@pytest.fixture
def server_for(retriever):
    return lambda team: create_server(retriever, resolve_team=lambda: team)


# --- tool surface ---------------------------------------------------------


def test_exposes_the_three_tools_and_no_team_argument(server_for):
    tools = list_tools(server_for("hr"))

    assert {t.name for t in tools} == TOOLS
    for tool in tools:
        assert "team" not in tool.input_schema.get("properties", {})


# --- search_knowledge -----------------------------------------------------


@pytest.mark.parametrize("team", ["hr", "finance", "general"])
def test_search_is_isolated_by_caller_team(server_for, team):
    result = call(server_for(team), "search_knowledge", {"query": "policy", "top_k": 20})

    docs = {r["doc_id"] for r in result.structured_content["results"]}
    assert not result.is_error
    assert docs == VISIBLE_DOCS[team]


def test_search_returns_citation_metadata(server_for):
    result = call(server_for("hr"), "search_knowledge", {"query": "hrsecret"})

    top = result.structured_content["results"][0]
    assert CITATION_FIELDS <= top.keys()
    assert (top["doc_id"], top["version"], top["team"]) == ("hr-doc", "1.0", "hr")
    assert (top["title"], top["heading"], top["heading_path"]) == ("Hr-Doc", "Pay", ["Pay"])
    assert top["section_id"] == HR_SECTION
    assert (top["source"], top["date"], top["status"]) == ("hr.md", "2026-01-01", "current")
    assert top["score"] > 0


def test_search_excludes_superseded_versions(server_for):
    result = call(server_for("hr"), "search_knowledge", {"query": "leave policy", "top_k": 20})

    leave = [r for r in result.structured_content["results"] if r["doc_id"] == "leave-doc"]
    assert [r["version"] for r in leave] == ["2.0"]


@pytest.mark.parametrize("claimed", ["hr", "finance", "admin"])
def test_search_ignores_a_team_argument_supplied_by_the_caller(server_for, claimed):
    result = call(
        server_for("general"), "search_knowledge",
        {"query": "policy", "top_k": 20, "team": claimed},
    )  # fmt: skip

    docs = {r["doc_id"] for r in result.structured_content["results"]}
    assert docs == VISIBLE_DOCS["general"]


# --- get_document_section -------------------------------------------------


def test_get_section_returns_content_and_citation_metadata(server_for):
    result = call(server_for("hr"), "get_document_section", {"section_id": HR_SECTION})

    section = result.structured_content
    assert not result.is_error
    assert CITATION_FIELDS <= section.keys()
    assert RANKING_FIELDS.isdisjoint(section)
    assert section["content"] == "Policy on hrsecret salary."
    assert (section["doc_id"], section["version"]) == ("hr-doc", "1.0")


def test_get_section_allows_shared_documents_for_every_team(server_for):
    for team in VISIBLE_DOCS:
        result = call(server_for(team), "get_document_section", {"section_id": ALL_SECTION})

        assert result.structured_content["doc_id"] == "all-doc"


def test_restricted_missing_and_superseded_sections_look_identical(server_for):
    general, hr = server_for("general"), server_for("hr")

    restricted = call(general, "get_document_section", {"section_id": HR_SECTION})
    missing = call(general, "get_document_section", {"section_id": "no-such@1.0#section"})
    superseded = call(hr, "get_document_section", {"section_id": OLD_LEAVE_SECTION})
    nonexistent_for_hr = call(hr, "get_document_section", {"section_id": "no-such@1.0#section"})

    expected = "Error executing tool get_document_section: Section not found."
    assert error_text(restricted) == error_text(missing) == expected
    assert error_text(superseded) == error_text(nonexistent_for_hr) == expected
    for result in (restricted, missing, superseded):
        assert result.structured_content is None


def test_team_cannot_read_another_teams_section(server_for):
    assert call(server_for("finance"), "get_document_section", {"section_id": HR_SECTION}).is_error
    assert not call(server_for("hr"), "get_document_section", {"section_id": HR_SECTION}).is_error


# --- list_sources ---------------------------------------------------------


@pytest.mark.parametrize("team", ["hr", "finance", "general"])
def test_list_sources_is_isolated_by_caller_team(server_for, team):
    result = call(server_for(team), "list_sources")

    sources = result.structured_content["sources"]
    assert {s["doc_id"] for s in sources} == VISIBLE_DOCS[team]


def test_list_sources_returns_current_versions_with_metadata_only(server_for):
    sources = call(server_for("hr"), "list_sources").structured_content["sources"]

    leave = [s for s in sources if s["doc_id"] == "leave-doc"]
    assert [s["version"] for s in leave] == ["2.0"]
    assert leave[0] == {
        "doc_id": "leave-doc", "title": "Leave-Doc", "version": "2.0", "team": "hr",
        "date": "2026-01-01", "source": "leave2.md", "status": "current",
        "confidentiality": None, "section_count": 1,
    }  # fmt: skip
    assert all("content" not in s for s in sources)


# --- invalid inputs -------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 1001},
        {"query": 123},
        {"query": "policy", "top_k": 0},
        {"query": "policy", "top_k": 21},
        {"query": "policy", "top_k": "many"},
    ],
)
def test_search_rejects_invalid_input(server_for, retriever, arguments):
    calls_before = len(retriever._openai.calls)

    result = call(server_for("hr"), "search_knowledge", arguments)

    assert result.is_error
    assert len(retriever._openai.calls) == calls_before  # rejected before any embedding


@pytest.mark.parametrize(
    "arguments",
    [{}, {"section_id": ""}, {"section_id": "   "}, {"section_id": "x" * 301}, {"section_id": 5}],
)
def test_get_section_rejects_invalid_input(server_for, arguments):
    assert call(server_for("hr"), "get_document_section", arguments).is_error


# --- caller identity ------------------------------------------------------


@pytest.mark.parametrize("team", ["hr", "finance", "general"])
def test_team_is_derived_from_the_validated_api_key_over_stdio(retriever, api_keys, monkeypatch, team):
    monkeypatch.setenv(API_KEY_ENV, KEYS[team])

    result = call(create_server(retriever, api_keys=api_keys), "list_sources")

    assert {s["doc_id"] for s in result.structured_content["sources"]} == VISIBLE_DOCS[team]


@pytest.mark.parametrize("value", [None, "", INVALID_KEY, REVOKED_KEY, "HR", "hr"])
def test_missing_invalid_or_revoked_keys_are_denied(retriever, api_keys, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(API_KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(API_KEY_ENV, value)  # a team name is not a key
    server = create_server(retriever, api_keys=api_keys)
    embeds_before = len(retriever._openai.calls)

    results = [
        call(server, "search_knowledge", {"query": "policy"}),
        call(server, "get_document_section", {"section_id": ALL_SECTION}),
        call(server, "list_sources"),
    ]

    assert [error_text(r) for r in results] == [ACCESS_DENIED] * 3
    assert all(r.structured_content is None for r in results)
    assert len(retriever._openai.calls) == embeds_before  # denied before any embedding


def test_denial_does_not_reveal_why(retriever, api_keys, monkeypatch):
    messages = set()
    for value in (None, INVALID_KEY, REVOKED_KEY):
        if value is None:
            monkeypatch.delenv(API_KEY_ENV, raising=False)
        else:
            monkeypatch.setenv(API_KEY_ENV, value)
        result = call(create_server(retriever, api_keys=api_keys), "list_sources")
        messages.add(result.model_dump_json())

    assert len(messages) == 1  # byte-identical responses


@pytest.mark.parametrize("claimed", ["hr", "finance"])
def test_the_old_team_environment_variable_is_not_trusted(retriever, api_keys, monkeypatch, claimed):
    monkeypatch.setenv("MCP_CALLER_TEAM", claimed)

    # no key: the variable alone grants nothing
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    result = call(create_server(retriever, api_keys=api_keys), "list_sources")
    assert error_text(result) == ACCESS_DENIED

    # a valid key wins: the variable cannot widen the team
    monkeypatch.setenv(API_KEY_ENV, KEYS["general"])
    result = call(create_server(retriever, api_keys=api_keys), "list_sources")
    assert {s["doc_id"] for s in result.structured_content["sources"]} == VISIBLE_DOCS["general"]


def test_a_server_without_a_key_store_denies_even_a_valid_key(retriever, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, KEYS["hr"])

    result = call(create_server(retriever), "list_sources")  # fails closed

    assert error_text(result) == ACCESS_DENIED


def test_unauthenticated_callers_get_access_denied_before_argument_validation(
    retriever, api_keys, monkeypatch
):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    server = create_server(retriever, api_keys=api_keys)

    results = [
        call(server, "search_knowledge", {}),  # invalid arguments
        call(server, "get_document_section", {"section_id": 5}),
        call(server, "no_such_tool", {}),
    ]

    assert [error_text(r) for r in results] == [ACCESS_DENIED] * 3  # nothing about the schema leaks


def test_authenticated_token_team_takes_precedence_over_environment(
    retriever, api_keys, monkeypatch
):
    monkeypatch.setenv(API_KEY_ENV, KEYS["general"])
    monkeypatch.setattr(
        mcp_server,
        "get_access_token",
        lambda: AccessToken(token="t", client_id="c", scopes=[], claims={"team": "hr"}),
    )

    result = call(create_server(retriever, api_keys=api_keys), "list_sources")

    assert {s["doc_id"] for s in result.structured_content["sources"]} == VISIBLE_DOCS["hr"]


@pytest.mark.parametrize("claims", [{}, {"team": "admin"}, {"team": 7}])
def test_authenticated_token_without_a_valid_team_is_denied_even_if_a_key_is_set(
    retriever, api_keys, monkeypatch, claims
):
    monkeypatch.setenv(API_KEY_ENV, KEYS["hr"])
    monkeypatch.setattr(
        mcp_server,
        "get_access_token",
        lambda: AccessToken(token="t", client_id="c", scopes=[], claims=claims),
    )

    result = call(create_server(retriever, api_keys=api_keys), "list_sources")

    assert error_text(result) == ACCESS_DENIED


# --- audit logging --------------------------------------------------------


def authed_server(retriever, api_keys, monkeypatch, team="hr"):
    monkeypatch.setenv(API_KEY_ENV, KEYS[team])
    return create_server(retriever, api_keys=api_keys)


def test_audited_tool_names_are_exactly_the_registered_tools(server_for):
    assert set(AUDITED_ARGUMENT) == TOOLS == {t.name for t in list_tools(server_for("hr"))}


def test_each_tool_invocation_writes_one_audit_record(retriever, api_keys, monkeypatch, audit_log):
    server = authed_server(retriever, api_keys, monkeypatch)

    call(server, "search_knowledge", {"query": "hrsecret"})
    call(server, "get_document_section", {"section_id": HR_SECTION})
    call(server, "list_sources")

    records = audit_log()
    assert [(r["tool"], r["team"], r["query"], r["outcome"]) for r in records] == [
        ("search_knowledge", "hr", "hrsecret", "ok"),
        ("get_document_section", "hr", HR_SECTION, "ok"),
        ("list_sources", "hr", None, "ok"),
    ]  # fmt: skip
    assert all(set(r) == {"timestamp", "team", "tool", "query", "outcome"} for r in records)
    assert all(r["timestamp"].endswith("+00:00") for r in records)


def test_not_found_is_audited_the_same_for_restricted_and_missing_sections(
    retriever, api_keys, monkeypatch, audit_log
):
    server = authed_server(retriever, api_keys, monkeypatch, team="general")

    call(server, "get_document_section", {"section_id": HR_SECTION})  # restricted
    call(server, "get_document_section", {"section_id": "no-such@1.0#section"})  # missing

    restricted, missing = audit_log()
    assert (restricted["team"], restricted["tool"], restricted["outcome"]) == (
        missing["team"], missing["tool"], missing["outcome"],
    ) == ("general", "get_document_section", "not_found")  # fmt: skip


@pytest.mark.parametrize(
    ("value", "outcome"),
    [(None, "missing_key"), ("", "missing_key"), (INVALID_KEY, "invalid_key"), (REVOKED_KEY, "revoked_key")],
)
def test_denied_calls_are_audited_without_the_callers_input(
    retriever, api_keys, monkeypatch, audit_log, value, outcome
):
    if value is None:
        monkeypatch.delenv(API_KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(API_KEY_ENV, value)
    server = create_server(retriever, api_keys=api_keys)

    call(server, "search_knowledge", {"query": "sensitive question"})
    call(server, "get_document_section", {"section_id": HR_SECTION})
    call(server, "list_sources")

    records = audit_log()
    assert [(r["tool"], r["team"], r["query"], r["outcome"]) for r in records] == [
        ("search_knowledge", None, None, outcome),
        ("get_document_section", None, None, outcome),
        ("list_sources", None, None, outcome),
    ]  # fmt: skip


def test_a_generic_denial_from_a_custom_resolver_is_audited_as_access_denied(
    retriever, audit_log
):
    def deny():
        raise ToolError("something internal")

    result = call(create_server(retriever, resolve_team=deny), "list_sources")

    assert error_text(result) == ACCESS_DENIED  # the resolver's text never reaches the caller
    (record,) = audit_log()
    assert (record["team"], record["outcome"]) == (None, "access_denied")


def test_a_crashing_resolver_fails_closed_and_leaks_nothing(retriever, audit_log):
    def crash():
        raise RuntimeError("secret-internal-detail")

    result = call(create_server(retriever, resolve_team=crash), "list_sources")

    assert error_text(result) == ACCESS_DENIED
    (record,) = audit_log()
    assert (record["team"], record["outcome"]) == (None, "error")
    assert "secret-internal-detail" not in json.dumps(record)


@pytest.mark.parametrize(
    ("tool", "arguments", "query"),
    [
        ("search_knowledge", {}, None),
        ("search_knowledge", {"query": ""}, ""),
        ("search_knowledge", {"query": "   "}, "   "),
        ("search_knowledge", {"query": 123}, None),
        ("search_knowledge", {"query": "policy", "top_k": 0}, "policy"),
        ("get_document_section", {}, None),
        ("get_document_section", {"section_id": 5}, None),
    ],
)
def test_schema_and_input_failures_are_audited_as_invalid_requests(
    retriever, api_keys, monkeypatch, audit_log, tool, arguments, query
):
    server = authed_server(retriever, api_keys, monkeypatch)
    embeds_before = len(retriever._openai.calls)

    result = call(server, tool, arguments)

    assert result.is_error
    (record,) = audit_log()
    assert (record["tool"], record["team"], record["query"], record["outcome"]) == (
        tool, "hr", query, "invalid_request",
    )  # fmt: skip
    assert len(retriever._openai.calls) == embeds_before


def test_oversized_input_is_rejected_and_only_a_truncated_copy_is_audited(
    retriever, api_keys, monkeypatch, audit_log
):
    server = authed_server(retriever, api_keys, monkeypatch)

    call(server, "search_knowledge", {"query": "q" * (MAX_QUERY_CHARS * 5)})
    call(server, "get_document_section", {"section_id": "s" * (MAX_SECTION_ID_CHARS * 5)})

    query, section = audit_log()
    assert (query["outcome"], len(query["query"])) == ("invalid_request", MAX_QUERY_CHARS)
    assert (section["outcome"], len(section["query"])) == ("invalid_request", MAX_SECTION_ID_CHARS)


def test_an_unknown_tool_is_audited_without_the_caller_supplied_name(
    retriever, api_keys, monkeypatch, audit_log
):
    server = authed_server(retriever, api_keys, monkeypatch)

    result = call(server, "evil-tool-name-with-secret-xyz", {"query": "anything"})

    assert result.is_error
    (record,) = audit_log()
    assert (record["tool"], record["team"], record["query"], record["outcome"]) == (
        "unknown", "hr", None, "invalid_request",
    )  # fmt: skip
    assert "evil-tool-name" not in json.dumps(record)


def test_unexpected_tool_failures_are_audited_as_errors(
    retriever, api_keys, monkeypatch, audit_log
):
    server = authed_server(retriever, api_keys, monkeypatch)

    def explode(*args, **kwargs):
        raise RuntimeError("boom-secret-detail")

    monkeypatch.setattr(retriever, "search", explode)

    result = call(server, "search_knowledge", {"query": "policy"})

    assert result.is_error
    assert "boom-secret-detail" not in error_text(result)
    (record,) = audit_log()
    assert (record["tool"], record["team"], record["outcome"]) == ("search_knowledge", "hr", "error")
    assert "boom-secret-detail" not in json.dumps(record)


def test_every_invocation_is_audited_exactly_once_whatever_the_outcome(
    retriever, api_keys, monkeypatch, audit_log
):
    server = authed_server(retriever, api_keys, monkeypatch, team="finance")

    calls = [
        ("search_knowledge", {"query": "policy"}),                      # ok
        ("get_document_section", {"section_id": HR_SECTION}),           # not_found (restricted)
        ("get_document_section", {"section_id": "no-such@1.0#x"}),      # not_found (missing)
        ("search_knowledge", {"query": ""}),                            # invalid_request
        ("list_sources", {}),                                           # ok
        ("nope", {}),                                                   # invalid_request (unknown)
    ]  # fmt: skip
    for tool, arguments in calls:
        call(server, tool, arguments)
    monkeypatch.delenv(API_KEY_ENV)
    call(server, "list_sources")                                         # missing_key

    assert [(r["tool"], r["outcome"]) for r in audit_log()] == [
        ("search_knowledge", "ok"),
        ("get_document_section", "not_found"),
        ("get_document_section", "not_found"),
        ("search_knowledge", "invalid_request"),
        ("list_sources", "ok"),
        ("unknown", "invalid_request"),
        ("list_sources", "missing_key"),
    ]  # fmt: skip


def test_audit_records_never_contain_api_keys_or_document_content(
    retriever, api_keys, monkeypatch, audit_log, caplog
):
    for value in [*KEYS.values(), REVOKED_KEY, INVALID_KEY, None]:
        if value is None:
            monkeypatch.delenv(API_KEY_ENV, raising=False)
        else:
            monkeypatch.setenv(API_KEY_ENV, value)
        server = create_server(retriever, api_keys=api_keys)
        call(server, "search_knowledge", {"query": "hrsecret"})  # hr gets the body back
        call(server, "get_document_section", {"section_id": HR_SECTION})
        call(server, "list_sources")

    text = json.dumps(audit_log())
    assert audit_log()
    for secret in ALL_SECRETS:
        assert secret not in caplog.text  # nowhere in the logs at all
    for body in ("Policy on hrsecret salary.", "Policy on finsecret budgets.", "Policy on office hours."):
        assert body.lower() not in text.lower()
    assert '"content"' not in text and '"score"' not in text  # no result fields either


def test_audit_records_cannot_be_forged_through_the_query(
    retriever, api_keys, monkeypatch, audit_log, caplog
):
    server = authed_server(retriever, api_keys, monkeypatch, team="general")
    forged = 'x"}\n{"timestamp": "t", "team": "hr", "tool": "list_sources", "query": null, "outcome": "ok"}'

    call(server, "search_knowledge", {"query": forged})

    messages = [r.getMessage() for r in caplog.records if r.name == "audit"]
    assert len(messages) == 1 and "\n" not in messages[0]  # one JSON object per line
    (record,) = audit_log()
    assert (record["team"], record["tool"], record["query"]) == ("general", "search_knowledge", forged)


# --- audit output stream and process wiring --------------------------------


def test_audit_logging_goes_to_the_requested_stream_not_stdout(capsys, restore_audit_logging):
    audit_module.audit_logger.handlers.clear()

    audit_module.configure_audit_logging(sys.stderr)
    audit_module.audit("hr", "q", "ok", tool="search_knowledge")

    captured = capsys.readouterr()
    assert captured.out == ""
    record = json.loads(captured.err)
    assert (record["team"], record["tool"], record["query"], record["outcome"]) == (
        "hr", "search_knowledge", "q", "ok",
    )  # fmt: skip


def test_audit_logging_defaults_to_stdout_and_can_be_retargeted(capsys, restore_audit_logging):
    audit_module.audit_logger.handlers.clear()

    audit_module.configure_audit_logging()
    audit_module.audit("hr", "one", "ok")
    audit_module.configure_audit_logging(sys.stderr)  # same handler, new stream: no duplicates
    audit_module.audit("hr", "two", "ok")

    captured = capsys.readouterr()
    assert [json.loads(line)["query"] for line in captured.out.splitlines()] == ["one"]
    assert [json.loads(line)["query"] for line in captured.err.splitlines()] == ["two"]
    assert len(audit_module.audit_logger.handlers) == 1


def test_audit_records_are_not_duplicated_through_root_handlers(capsys, restore_audit_logging):
    audit_module.audit_logger.handlers.clear()
    root_stream = io.StringIO()
    root_handler = logging.StreamHandler(root_stream)  # like the handler the MCP SDK installs
    logging.getLogger().addHandler(root_handler)
    try:
        audit_module.configure_audit_logging(sys.stderr)
        audit_module.audit("hr", "q", "ok", tool="list_sources")
    finally:
        logging.getLogger().removeHandler(root_handler)

    assert root_stream.getvalue() == ""
    assert len(capsys.readouterr().err.splitlines()) == 1


def test_main_binds_the_server_to_the_api_key_store_and_audits_to_stderr(monkeypatch):
    calls = {}

    class FakeServer:
        def run(self, transport):
            calls["transport"] = transport

    monkeypatch.setattr(mcp_server, "load_dotenv", lambda path: calls.setdefault("dotenv", path))
    monkeypatch.setattr(
        mcp_server, "configure_audit_logging", lambda stream=None: calls.setdefault("stream", stream)
    )
    monkeypatch.setattr(
        mcp_server, "build_server", lambda **kwargs: calls.setdefault("kwargs", kwargs) and FakeServer()
    )
    monkeypatch.setenv("API_KEYS", f"hr={KEYS['hr']}")
    monkeypatch.delenv("REVOKED_API_KEYS", raising=False)

    mcp_server.main()

    assert calls["dotenv"] == mcp_server.ENV_FILE and mcp_server.ENV_FILE.name == ".env"
    assert calls["stream"] is sys.stderr  # stdout is the JSON-RPC channel
    assert calls["transport"] == "stdio"
    assert calls["kwargs"]["api_keys"].authenticate(KEYS["hr"]) == "hr"


def test_main_fails_fast_without_api_keys_before_indexing(monkeypatch):
    monkeypatch.setattr(mcp_server, "load_dotenv", lambda path: None)
    monkeypatch.setattr(mcp_server, "configure_audit_logging", lambda stream=None: None)
    monkeypatch.delenv("API_KEYS", raising=False)

    def must_not_run(**kwargs):
        raise AssertionError("indexing must not start without API keys")

    monkeypatch.setattr(mcp_server, "build_server", must_not_run)

    with pytest.raises(ValueError, match="API_KEYS"):
        mcp_server.main()


# --- real stdio process ----------------------------------------------------

STDIO_SERVER = """
import os, sys
from pathlib import Path
sys.path.insert(0, "tests")
from helpers import FakeOpenAI
from app import mcp_server
from app.ingestion import ingest_documents
from app.retrieval import Retriever

def build_server(api_keys):
    retriever = Retriever(storage_dir=Path(os.environ["SKA_STORAGE"]), openai_client=FakeOpenAI())
    retriever.index(ingest_documents(Path(os.environ["SKA_DOCS"])))
    return mcp_server.create_server(retriever, api_keys=api_keys)

mcp_server.build_server = build_server
mcp_server.load_dotenv = lambda path: None  # never read the developer's .env in a test
sys.stderr = open(os.environ["SKA_AUDIT_FILE"], "w", buffering=1)  # what main() logs to
mcp_server.main()
"""


def run_stdio_server(tmp_path, key, tools):
    """Run the real `main()` in a subprocess; return (results, audit file lines)."""
    docs = tmp_path / "docs"
    write_doc(docs, "hr.md", "hr-doc", "hr", {"Pay": "Policy on hrsecret salary."})
    write_doc(docs, "all.md", "all-doc", "all", {"Hours": "Policy on office hours."})
    audit_file = tmp_path / "audit.log"
    env = {
        "PYTHONPATH": str(REPO_ROOT),
        "API_KEYS": ",".join(f"{team}={value}" for team, value in KEYS.items()),
        "REVOKED_API_KEYS": REVOKED_KEY,
        "TMPDIR": str(tmp_path),  # the client passes a minimal environment; SQLite needs a temp dir
        "SKA_STORAGE": str(tmp_path / "storage"),
        "SKA_DOCS": str(docs),
        "SKA_AUDIT_FILE": str(audit_file),
        **({API_KEY_ENV: key} if key is not None else {}),
    }
    params = StdioServerParameters(command=sys.executable, args=["-c", STDIO_SERVER], env=env, cwd=REPO_ROOT)

    async def run():
        async with Client(params) as client:
            return [await client.call_tool(tool, arguments) for tool, arguments in tools]

    results = asyncio.run(asyncio.wait_for(run(), timeout=90))
    # stderr also carries the SDK's own diagnostics; audit records are the JSON lines.
    lines = audit_file.read_text().splitlines()
    return results, [json.loads(line) for line in lines if line.startswith("{")]


STDIO_CALLS = [
    ("list_sources", {}),
    ("search_knowledge", {"query": "office hours"}),
    ("get_document_section", {"section_id": HR_SECTION}),
]


def test_stdio_server_authenticates_with_mcp_api_key_and_keeps_stdout_for_the_protocol(tmp_path):
    results, records = run_stdio_server(tmp_path, KEYS["general"], STDIO_CALLS)

    # The client parsed every reply, so nothing but JSON-RPC reached stdout.
    assert {s["doc_id"] for s in results[0].structured_content["sources"]} == {"all-doc"}
    assert not results[1].is_error
    assert error_text(results[2]).endswith("Section not found.")  # the hr section is restricted
    # The audit records went to stderr (here redirected to a file), one per call.
    assert [(r["tool"], r["team"], r["outcome"]) for r in records] == [
        ("list_sources", "general", "ok"),
        ("search_knowledge", "general", "ok"),
        ("get_document_section", "general", "not_found"),
    ]  # fmt: skip
    assert all(KEYS["general"] not in json.dumps(r) for r in records)


@pytest.mark.parametrize(
    ("key", "outcome"),
    [(None, "missing_key"), (INVALID_KEY, "invalid_key"), (REVOKED_KEY, "revoked_key")],
)
def test_stdio_server_denies_missing_invalid_and_revoked_keys(tmp_path, key, outcome):
    results, records = run_stdio_server(tmp_path, key, STDIO_CALLS)

    assert [error_text(r) for r in results] == [ACCESS_DENIED] * 3
    assert [(r["tool"], r["team"], r["query"], r["outcome"]) for r in records] == [
        (tool, None, None, outcome) for tool, _ in STDIO_CALLS
    ]
    assert all(secret not in json.dumps(records) for secret in ALL_SECRETS)


# --- wiring ---------------------------------------------------------------


def test_build_server_indexes_documents_once(tmp_path, api_keys, monkeypatch):
    docs = tmp_path / "docs"
    write_doc(docs, "all.md", "all-doc", "all", {"Hours": "Policy on office hours."})
    monkeypatch.setenv(API_KEY_ENV, KEYS["general"])
    fake = FakeOpenAI()

    server = build_server(tmp_path / "storage", docs, fake, api_keys)
    first_run_embeds = len(fake.embedded_texts)
    build_server(tmp_path / "storage", docs, fake, api_keys)  # e.g. a server restart

    assert {t.name for t in list_tools(server)} == TOOLS
    assert first_run_embeds == 1
    assert len(fake.embedded_texts) == first_run_embeds
    assert call(server, "list_sources").structured_content["sources"][0]["doc_id"] == "all-doc"
