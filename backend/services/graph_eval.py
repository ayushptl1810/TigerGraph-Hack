"""Helpers for building the graph-shaped eval set."""
import re

# Acronyms common enough that a question can say them without naming a specific paper.
_GENERIC_ACRONYMS = {"NLP", "LLM", "GPU", "CPU", "API", "DNA", "RNA"}
_TITLE_RUN = 5  # consecutive title words that count as naming the paper


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _is_distinctive_name(token: str) -> bool:
    """ALLCAPS (CGCNN) or CamelCase (PyTorch, ADMETlab), 3+ chars, not a generic acronym."""
    if len(token) < 3 or token in _GENERIC_ACRONYMS:
        return False
    all_caps = token.isalpha() and token.isupper()
    camel = bool(re.search(r"[a-z][A-Z]", token)) or (
        token[0].isupper() and bool(re.search(r"[A-Z]", token[1:]))
    )
    return all_caps or camel


def leaks_title(question: str, titles: list[str]) -> bool:
    """True if the question names one of the papers: a long run of its title, or a distinctive name in it.

    The run is 5 words, not 3: descriptive titles ("Orbital-free density functional theory")
    share short phrases with any question about their topic, which is not a leak.
    """
    padded_question = " " + " ".join(_words(question)) + " "
    question_tokens = set(re.findall(r"[A-Za-z0-9]+", question))
    for title in titles:
        words = _words(title)
        for i in range(len(words) - _TITLE_RUN + 1):
            if " " + " ".join(words[i : i + _TITLE_RUN]) + " " in padded_question:
                return True
        for token in re.findall(r"[A-Za-z0-9]+", title):
            if _is_distinctive_name(token) and token in question_tokens:
                return True
    return False
