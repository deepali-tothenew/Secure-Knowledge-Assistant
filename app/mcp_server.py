"""MCP server exposing the knowledge Retriever as tools.

The caller's team is never a tool argument. It is derived server-side from an
authenticated identity, and all access rules are enforced by `Retriever`.
Every tool invocation produces exactly one audit record.
"""

import os
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import CallToolResult, InputRequiredResult
from openai import OpenAI
from pydantic import Field

from app.audit import audit, configure_audit_logging
from app.auth import ApiKeyStore, AuthError
from app.ingestion import DEFAULT_DOCS_DIR, ingest_documents
from app.retrieval import DEFAULT_STORAGE_DIR, TEAM_ACCESS, Retriever

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
API_KEY_ENV = "MCP_API_KEY"
MAX_QUERY_CHARS = 1000
MAX_SECTION_ID_CHARS = 300
MAX_TOP_K = 20

# Identical for restricted and nonexistent sections, so callers cannot probe.
NOT_FOUND = "Section not found."
# Identical for missing, invalid and revoked keys, so callers cannot tell them apart.
ACCESS_DENIED = "Access denied."

RANKING_FIELDS = ("score", "semantic_rank", "keyword_rank")

# The caller-supplied argument recorded as the audit `query`, and its length cap.
# Only the tools' own inputs are logged, never anything read from a document.
AUDITED_ARGUMENT = {
    "search_knowledge": ("query", MAX_QUERY_CHARS),
    "get_document_section": ("section_id", MAX_SECTION_ID_CHARS),
    "list_sources": None,
}
UNKNOWN_TOOL = "unknown"  # audit `tool` for names that are not ours (caller-controlled text)


class AuditedToolError(ToolError):
    """A tool failure with a fixed client message and an audit outcome."""

    def __init__(self, message: str, outcome: str) -> None:
        super().__init__(message)
        self.outcome = outcome


def caller_team(api_keys: ApiKeyStore | None = None) -> str:
    """Resolve the authenticated caller's team.

    - In-process (REST): the API layer has already verified the API key and put
      the team in the access token's `team` claim.
    - Over stdio there is no per-request auth, so the process is bound to one
      identity: the API key in `MCP_API_KEY`, validated through the `ApiKeyStore`.
      A team is never taken from the environment.

    Fails closed: no identity, or an unknown, invalid or revoked one, is denied.
    The audit outcome says why; the caller only ever sees `ACCESS_DENIED`.
    """
    token = get_access_token()
    if token is not None:
        team = (token.claims or {}).get("team")
        if isinstance(team, str) and team in TEAM_ACCESS:
            return team
        raise AuditedToolError(ACCESS_DENIED, "access_denied")
    if api_keys is None:
        raise AuditedToolError(ACCESS_DENIED, "access_denied")
    try:
        return api_keys.authenticate(os.environ.get(API_KEY_ENV))
    except AuthError as exc:
        raise AuditedToolError(ACCESS_DENIED, exc.reason) from None


def _audit_query(tool: str, arguments: Any) -> str | None:
    field = AUDITED_ARGUMENT.get(tool)
    if field is None or not isinstance(arguments, dict):
        return None
    name, limit = field
    value = arguments.get(name)
    return value[:limit] if isinstance(value, str) else None


def _outcome(exc: ToolError) -> str:
    for candidate in (exc, exc.__cause__):
        if isinstance(candidate, AuditedToolError):
            return candidate.outcome
    if isinstance(exc, UnexpectedToolError):
        return "error"
    return "invalid_request"  # arguments failing the input schema, or an unknown tool


class AuditedMCPServer(MCPServer):
    """MCPServer that authenticates and audits every tool call in one place.

    Overriding `call_tool` covers every invocation that reaches the call handler,
    including unknown tools and arguments rejected by the input schema, which never
    reach the tool bodies. The caller is authenticated first, so an unauthenticated
    caller learns nothing, not even whether its arguments were valid.
    """

    def __init__(self, name: str, resolve_team: Callable[[], str]) -> None:
        super().__init__(name)
        self._resolve_team = resolve_team

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Any = None
    ) -> CallToolResult | InputRequiredResult:
        team: str | None = None
        outcome = "error"
        try:
            try:
                team = self._resolve_team()
            except ToolError as exc:
                outcome = exc.outcome if isinstance(exc, AuditedToolError) else "access_denied"
                raise AuditedToolError(ACCESS_DENIED, outcome) from None
            except Exception:
                raise AuditedToolError(ACCESS_DENIED, "error") from None  # fail closed
            try:
                result = await super().call_tool(name, arguments, context)
            except ToolError as exc:
                outcome = _outcome(exc)
                raise
            outcome = "ok"
            return result
        finally:
            # Input of unauthenticated callers is never logged.
            query = _audit_query(name, arguments) if team is not None else None
            audit(team, query, outcome, tool=name if name in AUDITED_ARGUMENT else UNKNOWN_TOOL)


def create_server(
    retriever: Retriever,
    resolve_team: Callable[[], str] | None = None,
    api_keys: ApiKeyStore | None = None,
) -> MCPServer:
    """Build the server. By default the caller is identified by `caller_team`."""
    resolve = resolve_team or (lambda: caller_team(api_keys))
    server = AuditedMCPServer("secure-knowledge-assistant", resolve)

    @server.tool()
    def search_knowledge(
        query: Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS)],
        top_k: Annotated[int, Field(ge=1, le=MAX_TOP_K)] = 5,
    ) -> dict[str, Any]:
        """Search the knowledge base. Returns ranked sections with citation metadata."""
        team = resolve()
        if not query.strip():
            raise AuditedToolError("Query must not be empty.", "invalid_request")
        results = retriever.search(query, team, top_k)
        return {"results": [asdict(r) for r in results]}

    @server.tool()
    def get_document_section(
        section_id: Annotated[str, Field(min_length=1, max_length=MAX_SECTION_ID_CHARS)],
    ) -> dict[str, Any]:
        """Fetch one section by its section_id (as returned by search_knowledge)."""
        team = resolve()
        section = retriever.get_section(section_id.strip(), team)
        if section is None:
            raise AuditedToolError(NOT_FOUND, "not_found")
        return {
            key: value for key, value in asdict(section).items() if key not in RANKING_FIELDS
        }

    @server.tool()
    def list_sources() -> dict[str, Any]:
        """List the documents the caller is allowed to search."""
        return {"sources": [asdict(s) for s in retriever.list_sources(resolve())]}

    return server


def build_server(
    storage_dir: Path = DEFAULT_STORAGE_DIR,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    openai_client: OpenAI | None = None,
    api_keys: ApiKeyStore | None = None,
) -> MCPServer:
    """Index the documents (a no-op when up to date) and build the server."""
    retriever = Retriever(storage_dir=storage_dir, openai_client=openai_client)
    retriever.index(ingest_documents(docs_dir))
    return create_server(retriever, api_keys=api_keys)


def main() -> None:
    """Run the stdio server. It is bound to the identity in `MCP_API_KEY`."""
    load_dotenv(ENV_FILE)  # does not override variables the launcher already set
    configure_audit_logging(sys.stderr)  # stdout carries the JSON-RPC protocol
    api_keys = ApiKeyStore.from_env()  # fail fast, before any indexing
    build_server(api_keys=api_keys).run("stdio")


if __name__ == "__main__":
    main()
