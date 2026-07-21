from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gui_agent.osworld.terminal_osworld import action_to_osworld_pyautogui
from gui_agent.utils.history_policy import (
    apply_wait_streak_guard,
    get_history_limits,
    trim_text_history,
)

def test_split_history_limits() -> None:
    cfg = SimpleNamespace(
        history_n=9,
        action_history_n=3,
        screenshot_history_n=1,
        response_history_n=1,
    )
    limits = get_history_limits(cfg)
    assert limits.action == 3
    assert limits.screenshot == 1
    assert limits.response == 1
    assert trim_text_history(["r1", "r2", "r3"], 1) == ["r3"]

def test_wait_guard_triggers_on_third_clean_wait() -> None:
    action = {"action": "wait", "seconds": 1}

    action1, streak1, triggered1 = apply_wait_streak_guard(
        action, current_streak=0, limit=3
    )
    assert action1["action"] == "wait"
    assert streak1 == 1
    assert triggered1 is False

    action2, streak2, triggered2 = apply_wait_streak_guard(
        action, current_streak=streak1, limit=3
    )
    assert action2["action"] == "wait"
    assert streak2 == 2
    assert triggered2 is False

    action3, streak3, triggered3 = apply_wait_streak_guard(
        action, current_streak=streak2, limit=3
    )
    assert action3["action"] == "done_task"
    assert streak3 == 3
    assert triggered3 is True

def test_fallback_wait_does_not_trigger_completion() -> None:
    fallback = {
        "action": "wait",
        "seconds": 1,
        "note": "act_only_parse_or_generation_fallback",
    }
    converted, streak, triggered = apply_wait_streak_guard(
        fallback,
        current_streak=2,
        limit=3,
        ignore_fallbacks=True,
    )
    assert converted["action"] == "wait"
    assert streak == 0
    assert triggered is False

def test_non_wait_resets_streak() -> None:
    converted, streak, triggered = apply_wait_streak_guard(
        {"action": "click", "x": 10, "y": 20},
        current_streak=2,
        limit=3,
    )
    assert converted["action"] == "click"
    assert streak == 0
    assert triggered is False

def test_osworld_terminal_sentinels() -> None:
    assert action_to_osworld_pyautogui({"action": "done_task"}) == "DONE"
    assert action_to_osworld_pyautogui({"action": "fail_task"}) == "FAIL"
    assert action_to_osworld_pyautogui(
        {"action": "wait", "seconds": 1}
    ) == "pyautogui.sleep(1.0)"

if __name__ == "__main__":
    tests = [
        test_split_history_limits,
        test_wait_guard_triggers_on_third_clean_wait,
        test_fallback_wait_does_not_trigger_completion,
        test_non_wait_resets_streak,
        test_osworld_terminal_sentinels,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} focused tests passed.")
