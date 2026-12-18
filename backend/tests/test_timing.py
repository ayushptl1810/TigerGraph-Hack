import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from services.timing import StageTimer  # noqa: E402


def test_stage_timer_records_each_stage():
    t = StageTimer()
    with t.stage("a"):
        time.sleep(0.01)
    with t.stage("b"):
        time.sleep(0.01)
    assert set(t.seconds) == {"a", "b"}
    assert all(v >= 0.01 for v in t.seconds.values())


def test_mark_records_time_since_previous_mark():
    t = StageTimer()
    time.sleep(0.01)
    t.mark("first")
    time.sleep(0.02)
    t.mark("second")
    assert 0.01 <= t.seconds["first"] < 0.02
    assert t.seconds["second"] >= 0.02


def test_stage_timer_records_on_exception():
    t = StageTimer()
    with pytest.raises(ValueError):
        with t.stage("boom"):
            raise ValueError
    assert "boom" in t.seconds
