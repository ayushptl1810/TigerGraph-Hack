"""Shared helpers for Groq reasoning models (gpt-oss)."""

# Reasoning tokens count against max_tokens; too small a budget returns empty content.
GROQ_GEN_KWARGS = {"reasoning_effort": "low", "max_tokens": 4096}


def require_text(text: str | None, what: str) -> str:
    """Return stripped text, or raise if the model produced none."""
    text = (text or "").strip()
    if not text:
        raise RuntimeError(f"{what} returned no text (token limit?)")
    return text
