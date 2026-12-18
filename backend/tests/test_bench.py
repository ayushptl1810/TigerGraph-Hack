import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from run_benchmarks import _resolve, discordant, source_recall  # noqa: E402
from services.metrics_service import MetricsService  # noqa: E402


def test_discordant_counts():
    assert discordant([True, True, False, False], [True, False, True, False]) == (1, 1)


def test_discordant_identical_runs():
    assert discordant([True, False], [True, False]) == (0, 0)


def test_source_recall_fraction_found():
    assert source_recall(["W1", "W9"], ["W1", "W2"]) == 0.5
    assert source_recall(["https://openalex.org/W1", "W2"], ["W1", "W2"]) == 1.0
    assert source_recall([], ["W1"]) == 0.0


def test_summary_handles_retrieval_only_entries(tmp_path):
    from run_benchmarks import _save_one, _summarize
    out = str(tmp_path / "r.json")
    _save_one(out, "filtered", {"question_number": 1, "source_recall": 0.5})
    _save_one(out, "filtered", {"question_number": 2, "source_recall": 1.0})
    assert _summarize(out)["filtered"]["source_recall"] == 0.75


def test_resolve_puts_bare_names_in_folder():
    assert _resolve("evaluation_set.json", "evaluation").endswith("/backend/evaluation/evaluation_set.json")
    assert _resolve("some/dir/x.json", "results") == "some/dir/x.json"


def test_process_metrics_skips_bert_when_env_set(monkeypatch):
    monkeypatch.setenv("SKIP_BERTSCORE", "1")
    svc = MetricsService.__new__(MetricsService)  # no judge clients, no BERTScore model
    monkeypatch.setattr(svc, "_judge", lambda prompt: True)
    out = svc.process_metrics(
        client=None, query="q", answer="a", context="c", usage_metadata=None,
        start_time=time.time(), ground_truth="gt", model_name="openai/gpt-oss-120b",
    )
    assert out["accuracy"]["llm_judge"] == "PASS"
    assert out["accuracy"]["bert_score"] is None
