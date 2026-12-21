import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from helpers import (
    FakeChat,
    FakeOpenAI,
    answer_from,
    grade_by,
    rewrite_to,
    route_search,
    write_doc,
)

from app import main
from app.agent import NO_ANSWER
from app.auth import ApiKeyStore
from app.ingestion import ingest_documents
from app.main import Dependencies, create_app
from app.mcp_server import API_KEY_ENV, create_server
from app.retrieval import Retriever

KEYS = {
    "hr": "hr-key-0123456789abcdef",
    "finance": "fin-key-0123456789abcdef",
    "general": "gen-key-0123456789abcdef",
}
REVOKED_KEY = "old-hr-key-0123456789abc"
INVALID_KEY = "never-issued-key-0123456789"
ENV = {
    "API_KEYS": ",".join(f"{team}={key}" for team, key in KEYS.items()) + f",hr={REVOKED_KEY}",
    "REVOKED_API_KEYS": REVOKED_KEY,
}
ALL_SECRETS = [*KEYS.values(), REVOKED_KEY, INVALID_KEY]

LEAVE_TEXT = "Employees receive 25 days of annual leave per year."
HR_PAY_TEXT = "Salary data hrsecret: bands are confidential."
MEAL_TEXT = "The meal allowance is 30 per day."

ANNUAL_LEAVE_Q = "How many days of annual leave do I get?"
HR_PAY_Q = "What is in the hrsecret salary data?"
MEAL_Q = "What is the meal allowance?"
HOURS_Q = "What are the core office hours?"


# --- fixtures and helpers ---------------------------------------------------


@pytest.fixture(autouse=True)
def audit_capture(caplog, monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)  # the API must not rely on it
    caplog.set_level(logging.INFO, logger="audit")


@pytest.fixture
def mcp_server(tmp_path):
    docs = tmp_path / "docs"
    write_doc(docs, "leave.md", "leave-doc", "hr", {"Annual Leave": LEAVE_TEXT}, version="2.0")
    write_doc(docs, "hr.md", "hr-doc", "hr", {"Pay": HR_PAY_TEXT})
    write_doc(docs, "fin.md", "fin-doc", "finance", {"Meal Allowance": MEAL_TEXT})
    write_doc(docs, "all.md", "all-doc", "all", {"Office Hours": "Core office hours are 10:00 to 16:00."})
    retriever = Retriever(storage_dir=tmp_path / "storage", openai_client=FakeOpenAI())
    retriever.index(ingest_documents(docs))
    return create_server(retriever)  # default resolver: the authenticated context


@pytest.fixture
def make_app(mcp_server):
    def make(chat):
        deps = Dependencies(mcp_server, ApiKeyStore.from_env(ENV), chat)
        return create_app(deps)

    return make


@pytest.fixture
def make_client(make_app):
    return lambda chat: TestClient(make_app(chat))


def chat_for(keyword, answer="Here is the answer."):
    return FakeChat(
        ROUTE=route_search,
        GRADE=grade_by(keyword),
        REWRITE=rewrite_to("policy"),
        GENERATE=answer_from(answer, keyword),
    )


def post(client, key, question=ANNUAL_LEAVE_Q, **kwargs):
    headers = {"X-API-Key": key} if key is not None else {}
    return client.post("/ask", json={"question": question}, headers=headers, **kwargs)


MCP_TOOLS = {"search_knowledge", "get_document_section", "list_sources"}


def audit_records(caplog):
    """Every audit record: REST requests (tool "ask") and MCP tool invocations."""
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == "audit"]


def ask_records(caplog):
    """Only the REST records, one per POST /ask."""
    return [r for r in audit_records(caplog) if r["tool"] == "ask"]


def mcp_records(caplog):
    return [r for r in audit_records(caplog) if r["tool"] != "ask"]


# --- authentication ---------------------------------------------------------


@pytest.mark.parametrize("key", [None, "", INVALID_KEY, REVOKED_KEY])
def test_missing_invalid_or_revoked_keys_get_401(make_client, key):
    chat = chat_for("annual leave")

    response = post(make_client(chat), key)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "ApiKey"
    assert chat.calls == []  # rejected before the agent or any model runs


def test_401_responses_do_not_reveal_why(make_client):
    client = make_client(chat_for("annual leave"))

    bodies = [post(client, key).json() for key in (None, INVALID_KEY, REVOKED_KEY)]

    assert bodies[0] == bodies[1] == bodies[2] == {"detail": "Invalid or missing API key"}


def test_key_is_only_accepted_in_the_x_api_key_header(make_client):
    client = make_client(chat_for("annual leave"))
    key = KEYS["hr"]
    body = {"question": ANNUAL_LEAVE_Q}

    assert client.post("/ask", json=body, headers={"Authorization": f"Bearer {key}"}).status_code == 401
    assert client.post("/ask", json=body, params={"api_key": key}).status_code == 401
    assert client.post("/ask", json={**body, "api_key": key}).status_code == 401


@pytest.mark.parametrize("key", [None, INVALID_KEY])
def test_unauthenticated_callers_get_401_even_for_a_malformed_body(make_client, key):
    headers = {"content-type": "application/json"}
    if key:
        headers["X-API-Key"] = key

    response = make_client(chat_for("x")).post("/ask", content="{not json", headers=headers)

    assert response.status_code == 401


def test_health_needs_no_key_and_is_not_audited(make_client, caplog):
    response = make_client(chat_for("x")).get("/health")

    assert (response.status_code, response.json()) == (200, {"status": "ok"})
    assert audit_records(caplog) == []


# --- the team comes only from the key ---------------------------------------


@pytest.mark.parametrize("field", ["team", "role", "api_key"])
def test_identity_fields_in_the_body_are_rejected(make_client, field):
    chat = chat_for("annual leave")

    response = make_client(chat).post(
        "/ask",
        json={"question": ANNUAL_LEAVE_Q, field: "hr"},
        headers={"X-API-Key": KEYS["general"]},
    )

    assert response.status_code == 422
    assert chat.calls == []


def test_team_hints_in_headers_or_query_are_ignored(make_client):
    chat = chat_for("hrsecret")

    response = make_client(chat).post(
        "/ask?team=hr",
        json={"question": HR_PAY_Q},
        headers={"X-API-Key": KEYS["general"], "X-Team": "hr", "X-Caller-Team": "hr"},
    )

    assert response.status_code == 200
    assert response.json() == {"answer": NO_ANSWER, "citations": []}
    assert all(HR_PAY_TEXT.lower() not in call.user.lower() for call in chat.calls)


@pytest.mark.parametrize(
    ("team", "question", "keyword", "expected_title"),
    [
        ("hr", ANNUAL_LEAVE_Q, "annual leave", "Leave-Doc"),
        ("hr", HR_PAY_Q, "hrsecret", "Hr-Doc"),
        ("finance", MEAL_Q, "meal allowance", "Fin-Doc"),
        ("general", HOURS_Q, "office hours", "All-Doc"),
        ("general", ANNUAL_LEAVE_Q, "annual leave", None),
        ("general", HR_PAY_Q, "hrsecret", None),
        ("general", MEAL_Q, "meal allowance", None),
        ("finance", ANNUAL_LEAVE_Q, "annual leave", None),
        ("finance", HR_PAY_Q, "hrsecret", None),
        ("hr", MEAL_Q, "meal allowance", None),
    ],
)
def test_each_key_only_reaches_its_teams_documents(
    make_client, team, question, keyword, expected_title
):
    chat = chat_for(keyword)

    response = post(make_client(chat), KEYS[team], question)

    body = response.json()
    assert response.status_code == 200
    if expected_title is None:
        assert body == {"answer": NO_ANSWER, "citations": []}
    else:
        assert [c["title"] for c in body["citations"]] == [expected_title]

    other_teams_text = {
        "hr": [MEAL_TEXT],
        "finance": [HR_PAY_TEXT, LEAVE_TEXT],
        "general": [HR_PAY_TEXT, LEAVE_TEXT, MEAL_TEXT],
    }[team]
    everything_seen = response.text.lower() + " ".join(c.user.lower() for c in chat.calls)
    assert not any(text.lower() in everything_seen for text in other_teams_text)


def test_concurrent_requests_from_different_teams_do_not_mix(make_app):
    app = make_app(chat_for("annual leave"))

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            teams = ["hr", "general", "finance"] * 5
            responses = await asyncio.gather(
                *[
                    client.post(
                        "/ask",
                        json={"question": ANNUAL_LEAVE_Q},
                        headers={"X-API-Key": KEYS[team]},
                    )
                    for team in teams
                ]
            )
            return list(zip(teams, responses))

    for team, response in asyncio.run(run()):
        titles = [c["title"] for c in response.json()["citations"]]
        assert titles == (["Leave-Doc"] if team == "hr" else [])


# --- answers, refusals and citations ----------------------------------------


def test_answer_with_structured_citations(make_client):
    chat = chat_for("annual leave", answer="Employees get 25 days of annual leave.")

    response = post(make_client(chat), KEYS["hr"])

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Employees get 25 days of annual leave.",
        "citations": [
            {
                "title": "Leave-Doc",
                "version": "2.0",
                "heading": "Annual Leave",
                "heading_path": ["Annual Leave"],
                "doc_id": "leave-doc",
                "section_id": "leave-doc@2.0#annual-leave",
            }
        ],
    }


def test_refusal_is_the_exact_message_with_no_citations(make_client):
    chat = FakeChat(ROUTE=route_search, GRADE=lambda _: {"relevant": []}, REWRITE=rewrite_to("x"))

    response = post(make_client(chat), KEYS["hr"], "Something the documents never mention?")

    assert response.status_code == 200
    assert response.json() == {
        "answer": "I don't know based on the available documents.",
        "citations": [],
    }


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_invalid_questions_get_422_without_calling_the_model(make_client, question):
    chat = chat_for("annual leave")

    response = post(make_client(chat), KEYS["hr"], question)

    assert response.status_code == 422
    assert chat.calls == []


def test_malformed_json_with_a_valid_key_gets_422(make_client):
    response = make_client(chat_for("x")).post(
        "/ask",
        content="{not json",
        headers={"X-API-Key": KEYS["hr"], "content-type": "application/json"},
    )

    assert response.status_code == 422


def test_internal_failures_return_a_generic_500(make_client, caplog):
    def explode(_):
        raise RuntimeError("boom-secret-detail")

    response = post(make_client(FakeChat(ROUTE=explode)), KEYS["hr"])

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "boom-secret-detail" not in response.text + caplog.text


# --- audit logging ----------------------------------------------------------


def test_audit_record_for_an_answered_request(make_client, caplog):
    before = datetime.now(UTC)

    post(make_client(chat_for("annual leave")), KEYS["hr"])

    (record,) = ask_records(caplog)
    assert set(record) == {"timestamp", "team", "tool", "query", "outcome"}
    assert (record["team"], record["tool"], record["query"], record["outcome"]) == (
        "hr", "ask", ANNUAL_LEAVE_Q, "answered",
    )  # fmt: skip
    stamp = datetime.fromisoformat(record["timestamp"])
    assert stamp.tzinfo is not None
    assert before - timedelta(seconds=1) <= stamp <= datetime.now(UTC) + timedelta(seconds=1)


def test_audit_record_for_a_refusal(make_client, caplog):
    post(make_client(chat_for("annual leave")), KEYS["general"])

    (record,) = ask_records(caplog)
    assert (record["team"], record["query"], record["outcome"]) == (
        "general", ANNUAL_LEAVE_Q, "refused",
    )  # fmt: skip


@pytest.mark.parametrize(
    ("key", "outcome"),
    [(None, "missing_key"), (INVALID_KEY, "invalid_key"), (REVOKED_KEY, "revoked_key")],
)
def test_audit_record_for_rejected_credentials(make_client, caplog, key, outcome):
    post(make_client(chat_for("x")), key)

    (record,) = audit_records(caplog)  # rejected before the agent: no MCP calls either
    assert (record["team"], record["tool"], record["query"], record["outcome"]) == (
        None, "ask", None, outcome,
    )  # fmt: skip


def test_audit_record_for_invalid_requests_and_errors(make_client, caplog):
    client = make_client(chat_for("annual leave"))
    post(client, KEYS["finance"], "")

    def explode(_):
        raise RuntimeError("boom")

    post(make_client(FakeChat(ROUTE=explode)), KEYS["hr"])

    invalid, error = ask_records(caplog)
    assert (invalid["team"], invalid["outcome"]) == ("finance", "invalid_request")
    assert (error["team"], error["query"], error["outcome"]) == ("hr", ANNUAL_LEAVE_Q, "error")


def test_every_ask_request_is_audited_exactly_once(make_client, caplog):
    client = make_client(chat_for("annual leave"))
    requests = [
        post(client, KEYS["hr"]),
        post(client, KEYS["general"]),
        post(client, None),
        post(client, INVALID_KEY),
        post(client, REVOKED_KEY),
        post(client, KEYS["hr"], ""),
    ]

    assert [r.status_code for r in requests] == [200, 200, 401, 401, 401, 422]
    assert [r["outcome"] for r in ask_records(caplog)] == [
        "answered", "refused", "missing_key", "invalid_key", "revoked_key", "invalid_request",
    ]  # fmt: skip


def test_logs_never_contain_api_keys_or_restricted_content(make_client, caplog):
    client = make_client(chat_for("hrsecret"))
    for key in [*ALL_SECRETS, None]:
        post(client, key, HR_PAY_Q)  # general/finance keys are refused; hr gets the answer

    assert audit_records(caplog)
    for secret in ALL_SECRETS:
        assert secret not in caplog.text
    # Document bodies never reach the audit log, for any team.
    for text in (HR_PAY_TEXT, LEAVE_TEXT, MEAL_TEXT):
        assert text.lower() not in caplog.text.lower()


def test_audit_records_cannot_be_forged_through_the_question(make_client, caplog):
    forged = 'ok"}\n{"timestamp": "x", "team": "hr", "tool": "ask", "query": "x", "outcome": "answered"}'

    post(make_client(chat_for("annual leave")), KEYS["general"], forged)

    messages = [r.getMessage() for r in caplog.records if r.name == "audit"]
    assert all("\n" not in message for message in messages)  # one JSON object per line
    assert all(json.loads(message)["tool"] in {"ask", *MCP_TOOLS} for message in messages)
    (record,) = ask_records(caplog)
    assert (record["team"], record["outcome"], record["query"]) == ("general", "refused", forged)


def test_ask_has_one_ask_record_plus_audited_mcp_calls_for_the_same_team(make_client, caplog):
    post(make_client(chat_for("annual leave")), KEYS["hr"])

    (ask_record,) = ask_records(caplog)
    mcp = mcp_records(caplog)
    assert ask_record["outcome"] == "answered"
    assert mcp  # the agent's retrieval went through the audited MCP tools
    assert {r["tool"] for r in mcp} <= MCP_TOOLS
    assert "search_knowledge" in {r["tool"] for r in mcp}
    assert {(r["team"], r["outcome"]) for r in mcp} == {("hr", "ok")}  # team came from the key
    assert len(audit_records(caplog)) == 1 + len(mcp)


def test_mcp_records_for_other_teams_carry_that_teams_identity(make_client, caplog):
    post(make_client(chat_for("annual leave")), KEYS["general"])

    assert {r["team"] for r in mcp_records(caplog)} == {"general"}


def test_requests_that_never_reach_ask_are_not_audited(make_client, caplog):
    client = make_client(chat_for("x"))

    assert client.get("/health").status_code == 200
    assert client.get("/no-such-route").status_code == 404
    assert client.get("/ask").status_code == 405  # POST only

    assert audit_records(caplog) == []


# --- startup wiring ---------------------------------------------------------


def test_startup_loads_dotenv_and_builds_dependencies(mcp_server, monkeypatch):
    chat = chat_for("annual leave")
    calls = {}
    monkeypatch.setattr(main, "load_dotenv", lambda path: calls.setdefault("dotenv", path))
    monkeypatch.setattr(main, "configure_audit_logging", lambda: calls.setdefault("audit", True))
    monkeypatch.setattr(main, "create_openai_client", lambda: chat)

    def fake_build_server(openai_client):
        calls["embed_client"] = openai_client
        return mcp_server

    monkeypatch.setattr(main, "build_server", fake_build_server)
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)

    with TestClient(create_app()) as client:
        response = post(client, KEYS["hr"])

    assert calls["dotenv"] == main.ENV_FILE and main.ENV_FILE.name == ".env"
    assert calls["audit"] is True
    assert calls["embed_client"] is chat
    assert response.status_code == 200
    assert [c["title"] for c in response.json()["citations"]] == ["Leave-Doc"]


def test_startup_fails_fast_without_api_keys(monkeypatch):
    monkeypatch.setattr(main, "load_dotenv", lambda path: None)
    monkeypatch.delenv("API_KEYS", raising=False)

    with pytest.raises(ValueError, match="API_KEYS"):
        with TestClient(create_app()):
            pass
