from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gui_agent.osworld.terminal_osworld import action_to_osworld_pyautogui
from gui_agent.utils.history_policy import get_history_limits, trim_text_history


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


def test_zero_history_limits() -> None:
    cfg = SimpleNamespace(
        history_n=9,
        action_history_n=0,
        screenshot_history_n=0,
        response_history_n=0,
    )
    limits = get_history_limits(cfg)
    assert limits.action == 0
    assert limits.screenshot == 0
    assert limits.response == 0
    assert trim_text_history(["r1", "r2"], 0) == []


def test_internal_termination_is_not_applied() -> None:
    for action_name in ("done_task", "done", "fail_task", "fail"):
        assert (
            action_to_osworld_pyautogui({"action": action_name})
            == "pyautogui.sleep(1)"
        )

    assert (
        action_to_osworld_pyautogui({"action": "wait", "seconds": 1})
        == "pyautogui.sleep(1.0)"
    )


if __name__ == "__main__":
    tests = [
        test_split_history_limits,
        test_zero_history_limits,
        test_internal_termination_is_not_applied,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} focused tests passed.")
