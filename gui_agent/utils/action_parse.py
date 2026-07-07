from __future__ import annotations

import re
from typing import Any, Dict

from .json_extract import extract_json

_ALLOWED = {
    "press",
    "hotkey",
    "type",
    "click",
    "double_click",
    "scroll",
    "drag",
    "wait",
    "done_step",
    "done_task",
}


def parse_action_with_repair(raw: str) -> Dict[str, Any]:
    """Parse VLM action JSON and repair a few common malformed coordinate forms."""
    try:
        data = extract_json(raw)
    except Exception:
        repaired = str(raw or "").strip()
        # Common malformed form: {"action":"click","x":700,148}
        repaired = re.sub(
            r'("x"\s*:\s*-?\d+)\s*,\s*(-?\d+)\s*([}\]])',
            r'\1, "y": \2\3',
            repaired,
        )
        repaired = re.sub(
            r'("x"\s*:\s*-?\d+)\s*,\s*(-?\d+)\s*(,|\})',
            r'\1, "y": \2\3',
            repaired,
        )
        data = extract_json(repaired)

    if isinstance(data, list) and data:
        data = data[0]

    if isinstance(data, dict) and "actions" in data:
        actions = data.get("actions")
        if isinstance(actions, list) and actions:
            data = actions[0]

    if not isinstance(data, dict):
        raise ValueError(f"Parsed action is not dict: {type(data)}")

    if "action" not in data and "action_type" in data:
        data["action"] = data["action_type"]

    if "action" not in data:
        raise ValueError(f"Parsed action has no action key: {data}")

    return normalize_action(data)


def _to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    try:
        return int(round(float(value)))
    except Exception:
        return default


def normalize_action(action: Dict[str, Any]) -> Dict[str, Any]:
    a = dict(action)
    act = str(a.get("action", "")).strip()
    if act not in _ALLOWED:
        raise ValueError(f"Unsupported action: {act!r}")

    a["action"] = act

    if act in {"click", "double_click"}:
        if "x" not in a or "y" not in a:
            # point/position fallbacks
            for key in ("point", "position", "coordinate", "coordinates"):
                value = a.get(key)
                if isinstance(value, (list, tuple)) and len(value) >= 2:
                    a["x"], a["y"] = value[0], value[1]
                    break
        if "x" not in a or "y" not in a:
            raise ValueError(f"{act} action requires x and y: {a}")
        a["x"] = _to_int(a.get("x"))
        a["y"] = _to_int(a.get("y"))
        if act == "click":
            a["button"] = str(a.get("button", "left"))
            a["clicks"] = int(a.get("clicks", 1))

    elif act == "type":
        a["text"] = str(a.get("text", ""))
        a["enter"] = bool(a.get("enter", False))
        if a["text"] == "" and a["enter"]:
            return {"action": "press", "key": "enter"}

    elif act == "press":
        a["key"] = str(a.get("key", "enter"))

    elif act == "hotkey":
        keys = a.get("keys", [])
        if not isinstance(keys, list):
            keys = [keys]
        a["keys"] = [str(k) for k in keys if str(k).strip()]
        if not a["keys"]:
            return {"action": "wait", "seconds": 1.0}

    elif act == "scroll":
        a["clicks"] = int(a.get("clicks", -300))

    elif act == "drag":
        for k in ["x1", "y1", "x2", "y2"]:
            if k not in a:
                raise ValueError(f"drag action requires {k}: {a}")
            a[k] = _to_int(a[k])
        a["duration"] = float(a.get("duration", 0.25))

    elif act == "wait":
        a["seconds"] = float(a.get("seconds", 1.0))

    return a
