import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from services.graph_eval import leaks_title  # noqa: E402

TITLES = ["CGCNN: Crystal Graph Convolutional Neural Networks for Predicting Material Properties"]


def test_leaks_title_long_run():
    q = "What does the crystal graph convolutional neural networks approach predict?"
    assert leaks_title(q, TITLES)


def test_short_topic_phrase_is_not_a_leak():
    q = "How is a crystal graph convolutional encoding used?"  # 4 of the title's words in a row
    assert not leaks_title(q, TITLES)


def test_descriptive_short_title_phrase_is_not_a_leak():
    assert not leaks_title("What is density functional theory used for?",
                           ["Density functional theory: a review"])


def test_leaks_title_acronym():
    assert leaks_title("How does CGCNN encode atoms?", TITLES)


def test_leaks_title_camel_case_name():
    assert leaks_title("Why was PyTorch chosen?", ["PyTorch: An Imperative Style Library"])


def test_generic_acronym_is_not_a_leak():
    assert not leaks_title("How are NLP models trained?", ["A survey of NLP pretraining methods"])


def test_no_leak_for_generic_question():
    q = "Which neural approach predicts material properties from atomic structure?"
    assert not leaks_title(q, TITLES)
