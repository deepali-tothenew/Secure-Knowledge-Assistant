import pytest

from app.auth import ApiKeyStore, AuthError

HR_KEY = "hr-key-0123456789abcdef"
HR_KEY_2 = "hr-key-second-0123456789"
FIN_KEY = "fin-key-0123456789abcdef"
GEN_KEY = "gen-key-0123456789abcdef"
REVOKED_KEY = "old-key-0123456789abcdef"


def env(api_keys, revoked=None):
    values = {"API_KEYS": api_keys}
    if revoked is not None:
        values["REVOKED_API_KEYS"] = revoked
    return values


@pytest.fixture
def store():
    keys = f"hr={HR_KEY}, finance={FIN_KEY} ,general={GEN_KEY},hr={HR_KEY_2},hr={REVOKED_KEY}"
    return ApiKeyStore.from_env(env(keys, revoked=f" {REVOKED_KEY} ,"))


@pytest.mark.parametrize(
    ("key", "team"),
    [(HR_KEY, "hr"), (HR_KEY_2, "hr"), (FIN_KEY, "finance"), (GEN_KEY, "general")],
)
def test_valid_keys_map_to_their_team(store, key, team):
    assert store.authenticate(key) == team


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        (None, "missing_key"),
        ("", "missing_key"),
        ("not-a-configured-key-0123", "invalid_key"),
        (HR_KEY.upper(), "invalid_key"),
        (HR_KEY + " ", "invalid_key"),
        (REVOKED_KEY, "revoked_key"),  # still listed in API_KEYS, but revoked wins
    ],
)
def test_bad_keys_are_rejected_with_a_reason(store, key, reason):
    with pytest.raises(AuthError) as exc_info:
        store.authenticate(key)

    assert exc_info.value.reason == reason


def test_keys_are_not_kept_in_plaintext(store):
    memory = repr(vars(store)).lower()

    assert not any(key.lower() in memory for key in (HR_KEY, FIN_KEY, GEN_KEY, REVOKED_KEY))


@pytest.mark.parametrize(
    ("environ", "message"),
    [
        ({}, "API_KEYS environment variable is not set"),
        (env(" , "), "API_KEYS environment variable is not set"),
        (env(f"hr{HR_KEY}"), "entry #1: expected team=key"),
        (env(f"admin={HR_KEY}"), "unknown team 'admin'"),
        (env(f"HR={HR_KEY}"), "unknown team 'HR'"),
        (env("hr=short"), "at least 16 characters"),
        (env(f"hr={HR_KEY},finance={HR_KEY}"), "duplicate key"),
    ],
)
def test_invalid_configuration_fails_with_a_clear_error_and_never_echoes_keys(environ, message):
    with pytest.raises(ValueError, match=message) as exc_info:
        ApiKeyStore.from_env(environ)

    assert HR_KEY not in str(exc_info.value)
    assert "short" not in str(exc_info.value)
