from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class HistoryLimits:
    action: int
    screenshot: int
    response: int


def _int_attr(cfg: Any, name: str, default: int) -> int:
    try:
        value = getattr(cfg, name, default)
        return int(default if value is None else value)
    except Exception:
        return int(default)


def get_history_limits(
    cfg: Any,
    *,
    default_action: int = 3,
    default_screenshot: int = 1,
    default_response: int = 1,
) -> HistoryLimits:
    """Resolve independent history limits while preserving HISTORY_N support."""
    legacy = max(0, _int_attr(cfg, "history_n", default_action))
    action = max(0, _int_attr(cfg, "action_history_n", legacy))
    screenshot = max(
        0, _int_attr(cfg, "screenshot_history_n", default_screenshot)
    )
    response = max(0, _int_attr(cfg, "response_history_n", default_response))
    return HistoryLimits(action=action, screenshot=screenshot, response=response)


def trim_text_history(value: Any, limit: int) -> List[str]:
    if limit <= 0 or not isinstance(value, list):
        return []
    cleaned = [str(item) for item in value if item]
    return cleaned[-limit:]


def trim_existing_screenshot_history(value: Any, limit: int) -> List[str]:
    if limit <= 0 or not isinstance(value, list):
        return []
    cleaned = [
        str(item)
        for item in value
        if item and os.path.exists(str(item))
    ]
    return cleaned[-limit:]


def is_wait_action(action: Any) -> bool:
    return isinstance(action, dict) and str(action.get("action", "")).lower() in {
        "wait",
        "sleep",
    }


def is_fallback_wait(action: Any) -> bool:
    if not is_wait_action(action):
        return False
    note = str(action.get("note", "") or "").lower()
    fallback_tokens = (
        "fallback",
        "parse",
        "generation",
        "inference",
        "exception",
        "error",
    )
    return any(token in note for token in fallback_tokens)


def apply_wait_streak_guard(
    action: Dict[str, Any],
    *,
    current_streak: int,
    limit: int,
    ignore_fallbacks: bool = True,
) -> Tuple[Dict[str, Any], int, bool]:
    """
    Convert the Nth consecutive clean wait into done_task.

    The Nth sleep itself is not executed; it is replaced by the OSWorld DONE
    sentinel downstream. Non-wait actions reset the streak. Fallback waits can
    be excluded to avoid treating temporary VLM/parser failures as completion.
    """
    if not is_wait_action(action):
        return action, 0, False

    if ignore_fallbacks and is_fallback_wait(action):
        return action, 0, False

    new_streak = max(0, int(current_streak)) + 1
    if limit > 0 and new_streak >= int(limit):
        done_action = {
            "action": "done_task",
            "note": f"auto_stop_after_{new_streak}_consecutive_waits",
        }
        return done_action, new_streak, True

    return action, new_streak, False
