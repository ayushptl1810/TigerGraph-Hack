"""Groq judge tests — fake clients, no network, no BERTScore model download."""
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("groq")
sys.path.insert(0, str(Path(__file__).parents[1]))
sys.modules["evaluate"] = types.SimpleNamespace(load=lambda *a, **k: None)

from services.metrics_service import GroqRateLimitError, MetricsService  # noqa: E402


class _Client:
    def __init__(self, reply=None, exc=None):
        self.calls = 0
        outer = self

        class _Completions:
            def create(self, **kw):
                outer.calls += 1
                if exc:
                    raise exc
                msg = types.SimpleNamespace(content=reply)
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        self.chat = types.SimpleNamespace(completions=_Completions())


def _svc(*clients):
    svc = MetricsService.__new__(MetricsService)  # skip __init__ (BERTScore, env keys)
    svc._judge_clients = list(clients)
    return svc


def _limited():
    return _Client(exc=GroqRateLimitError.__new__(GroqRateLimitError))


def test_pass_and_fail_verdicts():
    assert _svc(_Client("PASS"))._judge("p") is True
    assert _svc(_Client("FAIL"))._judge("p") is False


def test_verdict_is_case_insensitive():
    assert _svc(_Client("pass"))._judge("p") is True


def test_rotates_to_next_key_on_rate_limit():
    limited, ok = _limited(), _Client("PASS")
    assert _svc(limited, ok)._judge("p") is True
    assert (limited.calls, ok.calls) == (1, 1)


def test_all_keys_rate_limited_raises():
    with pytest.raises(RuntimeError, match="judge unavailable"):
        _svc(_limited(), _limited())._judge("p")


def test_empty_verdict_raises_instead_of_silently_failing():
    with pytest.raises(RuntimeError, match="no verdict"):
        _svc(_Client(""))._judge("p")
    with pytest.raises(RuntimeError, match="no verdict"):
        _svc(_Client(None))._judge("p")


def test_no_keys_raises():
    with pytest.raises(RuntimeError, match="judge unavailable"):
        _svc()._judge("p")
