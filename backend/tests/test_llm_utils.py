import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from services.llm_utils import GROQ_GEN_KWARGS, require_text  # noqa: E402
from services.metrics_service import MetricsService  # noqa: E402


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_require_text_raises_on_empty(empty):
    with pytest.raises(RuntimeError, match="generation"):
        require_text(empty, "generation")


def test_require_text_returns_stripped():
    assert require_text("  hi \n", "x") == "hi"


def test_gen_kwargs_leave_reasoning_headroom():
    assert GROQ_GEN_KWARGS == {"reasoning_effort": "low", "max_tokens": 4096}


def _cost(model):
    svc = MetricsService.__new__(MetricsService)
    return svc.calculate_cost(1_000_000, 0, model_override=model)


def test_cost_tier_120b_is_large():
    assert _cost("openai/gpt-oss-120b") == 0.59


def test_cost_tier_20b_is_small():
    assert _cost("openai/gpt-oss-20b") == 0.05


def test_cost_tier_gemini_flash_lite():
    assert _cost("gemini-3.5-flash-lite") == 0.075
