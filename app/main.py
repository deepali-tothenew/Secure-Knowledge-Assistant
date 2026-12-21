"""Secure Knowledge Assistant API."""

import json
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver import MCPServer
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from app.agent import NO_ANSWER, Citation, open_agent
from app.audit import AUDIT_TOOL, audit, audit_logger, configure_audit_logging  # noqa: F401 (re-exported)
from app.auth import ApiKeyStore, AuthError
from app.mcp_server import ENV_FILE, MAX_QUERY_CHARS, build_server
from app.retrieval import create_openai_client

logger = logging.getLogger(__name__)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class Dependencies:
    server: MCPServer
    api_keys: ApiKeyStore
    openai_client: OpenAI


class AskRequest(BaseModel):
    # Unknown fields (e.g. a "team") are rejected: identity comes only from the API key.
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUERY_CHARS)]


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


def build_dependencies() -> Dependencies:
    """Production wiring: .env, API keys, OpenAI client, indexed MCP server."""
    load_dotenv(ENV_FILE)  # does not override variables already set in the environment
    api_keys = ApiKeyStore.from_env()
    openai_client = create_openai_client()
    return Dependencies(build_server(openai_client=openai_client), api_keys, openai_client)


async def authenticate(
    request: Request, api_key: Annotated[str | None, Security(api_key_header)]
) -> str:
    """Resolve the caller's team from the API key; 401 for missing/invalid/revoked keys."""
    try:
        team = request.app.state.deps.api_keys.authenticate(api_key)
    except AuthError as exc:
        audit(None, None, exc.reason)
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        ) from None
    request.state.team = team
    return team


@contextmanager
def authenticated_as(team: str) -> Iterator[None]:
    """Make `team` the caller identity seen by the MCP server's existing auth context."""
    user = AuthenticatedUser(
        AccessToken(token="redacted", client_id="rest-api", scopes=[], claims={"team": team})
    )
    token = auth_context_var.set(user)
    try:
        yield
    finally:
        auth_context_var.reset(token)


def create_app(deps: Dependencies | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not hasattr(app.state, "deps"):
            configure_audit_logging()
            app.state.deps = build_dependencies()
        yield

    app = FastAPI(title="Secure Knowledge Assistant", lifespan=lifespan)
    if deps is not None:
        app.state.deps = deps

    @app.get("/health")
    def health_check() -> dict[str, str]:
        """Report that the API process is running."""
        return {"status": "ok"}

    @app.post(
        "/ask",
        response_model=AskResponse,
        # The body is validated by hand below, after authentication, so callers
        # without a valid key always get 401 (FastAPI would parse the body first).
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": AskRequest.model_json_schema()}},
            }
        },
    )
    async def ask(request: Request, team: Annotated[str, Depends(authenticate)]) -> AskResponse:
        """Answer a question from the documents the API key's team may see."""
        try:
            body = AskRequest.model_validate_json(await request.body())
        except ValidationError as exc:
            audit(team, None, "invalid_request")
            errors = json.loads(exc.json(include_url=False, include_context=False, include_input=False))
            raise HTTPException(status_code=422, detail=errors) from None

        deps: Dependencies = request.app.state.deps
        try:
            with authenticated_as(team):
                async with open_agent(deps.server, deps.openai_client) as agent:
                    result = await agent.ask(body.question)
        except Exception as exc:
            logger.error("ask failed: %s", type(exc).__name__)  # class only: no content leaks
            audit(team, body.question, "error")
            raise HTTPException(status_code=500, detail="Internal server error") from None

        audit(team, body.question, "refused" if result.answer == NO_ANSWER else "answered")
        return AskResponse(answer=result.answer, citations=list(result.citations))

    return app


app = create_app()
