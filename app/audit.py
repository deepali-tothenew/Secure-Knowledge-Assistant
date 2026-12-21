"""Audit logging shared by the REST API and the MCP server.

One JSON object per line on the "audit" logger. This module imports nothing from
the rest of the app, so both `app.main` and `app.mcp_server` can use it without
creating an import cycle.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import TextIO

AUDIT_TOOL = "ask"  # the `tool` value of REST `POST /ask` records

audit_logger = logging.getLogger("audit")


def configure_audit_logging(stream: TextIO | None = None) -> None:
    """Emit audit records (one JSON object per line) on `stream` (default: stdout).

    A stdio MCP server must pass `sys.stderr`: its stdout carries the JSON-RPC protocol.
    """
    audit_logger.setLevel(logging.INFO)
    # Only the audit handler writes records. Otherwise root handlers (the MCP SDK installs
    # one on stderr) would print a second, differently formatted copy of every record.
    audit_logger.propagate = False
    stream = stream if stream is not None else sys.stdout
    for handler in audit_logger.handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setStream(stream)
            return
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    audit_logger.addHandler(handler)


def audit(team: str | None, query: str | None, outcome: str, tool: str = AUDIT_TOOL) -> None:
    """Record one request or tool call. Never pass API keys or document content here."""
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "team": team,
        "tool": tool,
        "query": query,
        "outcome": outcome,
    }
    audit_logger.info(json.dumps(record))  # JSON escaping keeps each record on one line
