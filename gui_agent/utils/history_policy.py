from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, List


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
