"""Step timings: each step records its own time, so steps + app add up to the request total."""
import time

from coastal import tracing


def test_nested_steps_record_their_own_time_only():
    with tracing.request_timer() as timer:
        with tracing.step("tool.search_ipcc"):
            time.sleep(0.02)
            with tracing.step("qdrant"):
                time.sleep(0.05)
        with tracing.step("llm"):
            time.sleep(0.03)
        time.sleep(0.01)                                    # our own code, outside every step
    t = timer.breakdown_ms()
    assert 45 <= t["qdrant"] < 90 and 15 <= t["tool.search_ipcc"] < 45 and 25 <= t["llm"] < 60
    assert 5 <= t["app"] < 40
    assert abs(sum(v for k, v in t.items() if k != "total") - t["total"]) <= len(t)
    assert list(t)[0] == "qdrant"                           # biggest step first
    assert timer.server_timing().startswith("qdrant;dur=")


def test_repeated_steps_add_up():
    with tracing.request_timer() as timer:
        for _ in range(3):
            with tracing.step("llm"):
                time.sleep(0.01)
    assert 25 <= timer.breakdown_ms()["llm"] < 60


def test_step_outside_a_request_is_a_no_op():
    with tracing.step("llm"):
        pass
