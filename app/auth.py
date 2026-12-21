"""API key authentication: keys are mapped to teams on the server, never by callers."""

import hashlib
import os
from collections.abc import Iterable, Mapping

from app.retrieval import TEAM_ACCESS

API_KEYS_ENV = "API_KEYS"  # "team=key,team=key"; several keys per team are allowed
REVOKED_API_KEYS_ENV = "REVOKED_API_KEYS"  # "key,key"
MIN_KEY_LENGTH = 16


class AuthError(Exception):
    """Authentication failed; `reason` is one of "missing_key", "invalid_key", "revoked_key"."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ApiKeyStore:
    """Maps API keys to teams. Only SHA-256 digests are kept in memory.

    Error messages never contain key material.
    """

    def __init__(self, keys: Iterable[tuple[str, str]], revoked: Iterable[str] = ()) -> None:
        self._teams: dict[bytes, str] = {}
        for index, (team, key) in enumerate(keys, start=1):
            if team not in TEAM_ACCESS:
                raise ValueError(f"API key #{index}: unknown team '{team}'")
            if len(key) < MIN_KEY_LENGTH:
                raise ValueError(f"API key #{index}: must be at least {MIN_KEY_LENGTH} characters")
            digest = _digest(key)
            if digest in self._teams:
                raise ValueError(f"API key #{index}: duplicate key")
            self._teams[digest] = team
        if not self._teams:
            raise ValueError("No API keys configured")
        self._revoked = {_digest(key) for key in revoked}

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> "ApiKeyStore":
        raw = environ.get(API_KEYS_ENV, "")
        keys = []
        for index, entry in enumerate(filter(None, (e.strip() for e in raw.split(","))), start=1):
            team, separator, key = entry.partition("=")
            if not separator:
                raise ValueError(f"{API_KEYS_ENV} entry #{index}: expected team=key")
            keys.append((team.strip(), key.strip()))
        if not keys:
            raise ValueError(f"{API_KEYS_ENV} environment variable is not set")
        revoked = [k.strip() for k in environ.get(REVOKED_API_KEYS_ENV, "").split(",") if k.strip()]
        return cls(keys, revoked)

    def authenticate(self, key: str | None) -> str:
        """Return the team for a valid key, or raise AuthError."""
        if not key:
            raise AuthError("missing_key")
        digest = _digest(key)
        if digest in self._revoked:
            raise AuthError("revoked_key")
        team = self._teams.get(digest)
        if team is None:
            raise AuthError("invalid_key")
        return team


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()
