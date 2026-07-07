"""Parse Qwen3 computer-use tool calls into internal gui_agent actions."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Tuple

from gui_agent.utils.json_extract import extract_json

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except Exception:
        return default


def _as_pair(value: Any) -> Tuple[float, float] | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return _to_float(value[0]), _to_float(value[1])
    return None


def _clip(value: int, upper: int) -> int:
    return max(0, min(max(0, upper - 1), int(value)))


def adjust_coordinates(
    x: Any,
    y: Any,
    *,
    img_w: int,
    img_h: int,
    coordinate_type: str = "relative",
) -> Tuple[int, int]:
    """Map Qwen coordinates to screenshot pixel coordinates.

    coordinate_type="relative" follows the Qwen3 OSWorld prompt convention:
    the model sees a virtual 1000x1000 screen and coordinates are scaled back
    to the original OSWorld screenshot size.
    """
    fx = _to_float(x)
    fy = _to_float(y)

    if coordinate_type == "relative":
        px = int(round(fx * max(1, img_w) / 999.0))
        py = int(round(fy * max(1, img_h) / 999.0))
    else:
        px = int(round(fx))
        py = int(round(fy))

    return _clip(px, img_w), _clip(py, img_h)


def _extract_action_line(response: str) -> str:
    for line in (response or "").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("action:"):
            return stripped.split(":", 1)[1].strip()
    return ""


def _json_loads_maybe(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _candidate_json_objects(response: str) -> Iterable[Any]:
    for match in _TOOL_CALL_RE.finditer(response or ""):
        body = match.group(1).strip()
        if body:
            try:
                yield json.loads(body)
            except json.JSONDecodeError:
                yield extract_json(body)

    # Fallback for models that omit XML tags and output a raw JSON object.
    try:
        yield extract_json(response or "")
    except Exception:
        return


def _clean_keys(keys: Any) -> List[str]:
    if isinstance(keys, str):
        # tolerate "ctrl+l" or "ctrl, l" forms
        if "+" in keys:
            raw = keys.split("+")
        elif "," in keys:
            raw = keys.split(",")
        else:
            raw = [keys]
    elif isinstance(keys, list):
        raw = keys
    else:
        raw = []

    cleaned: List[str] = []
    for key in raw:
        text = str(key).strip().strip("[]'\"")
        if text.startswith("keys="):
            text = text[len("keys="):].strip().strip("[]'\"")
        if text:
            cleaned.append(text.lower())
    return cleaned


def _normalize_internal_action(action: Any, *, img_w: int, img_h: int, coordinate_type: str) -> Dict[str, Any]:
    """Accept existing gui_agent JSON action style as a fallback."""
    if isinstance(action, list) and action:
        action = action[0]

    if isinstance(action, dict) and "actions" in action:
        actions = action.get("actions")
        if isinstance(actions, list) and actions:
            action = actions[0]

    if not isinstance(action, dict):
        raise ValueError(f"Parsed action is not a dict: {type(action)}")

    if "name" in action and "arguments" in action:
        args = _json_loads_maybe(action.get("arguments"))
        if action.get("name") == "computer_use":
            return _tool_args_to_internal(args, img_w=img_w, img_h=img_h, coordinate_type=coordinate_type)

    if "action_type" in action and "action" not in action:
        action["action"] = action["action_type"]

    act = str(action.get("action", "")).strip()

    # Also tolerate Qwen tool action names without the wrapper object.
    if act in {
        "key",
        "left_click",
        "right_click",
        "middle_click",
        "double_click",
        "mouse_move",
        "left_click_drag",
        "scroll",
        "wait",
        "terminate",
        "type",
    }:
        return _tool_args_to_internal(action, img_w=img_w, img_h=img_h, coordinate_type=coordinate_type)

    out = dict(action)

    # Internal click-like JSON may still follow the 1000x1000 Qwen coordinate rule.
    if act in {"click", "double_click", "move"} and "x" in out and "y" in out:
        out["x"], out["y"] = adjust_coordinates(
            out["x"],
            out["y"],
            img_w=img_w,
            img_h=img_h,
            coordinate_type=coordinate_type,
        )

    if act == "type":
        out["text"] = str(out.get("text", ""))
        out["enter"] = bool(out.get("enter", False))

    if act == "wait":
        out["seconds"] = max(0.0, min(10.0, _to_float(out.get("seconds", 1.0), 1.0)))

    if not act:
        raise ValueError(f"Parsed action has no action key: {action}")

    return out


def _tool_args_to_internal(args: Any, *, img_w: int, img_h: int, coordinate_type: str) -> Dict[str, Any]:
    args = _json_loads_maybe(args)
    if not isinstance(args, dict):
        raise ValueError(f"Tool arguments must be a dict, got {type(args)}")

    action = str(args.get("action", "")).strip()
    coord = _as_pair(args.get("coordinate"))
    if coord is None and "x" in args and "y" in args:
        coord = (_to_float(args.get("x")), _to_float(args.get("y")))

    if action == "left_click":
        if coord is None:
            return {"action": "click", "button": "left", "clicks": 1}
        x, y = adjust_coordinates(coord[0], coord[1], img_w=img_w, img_h=img_h, coordinate_type=coordinate_type)
        return {"action": "click", "x": x, "y": y, "button": "left", "clicks": 1}

    if action == "right_click":
        if coord is None:
            return {"action": "click", "button": "right", "clicks": 1}
        x, y = adjust_coordinates(coord[0], coord[1], img_w=img_w, img_h=img_h, coordinate_type=coordinate_type)
        return {"action": "click", "x": x, "y": y, "button": "right", "clicks": 1}

    if action == "middle_click":
        if coord is None:
            return {"action": "click", "button": "middle", "clicks": 1}
        x, y = adjust_coordinates(coord[0], coord[1], img_w=img_w, img_h=img_h, coordinate_type=coordinate_type)
        return {"action": "click", "x": x, "y": y, "button": "middle", "clicks": 1}

    if action == "double_click":
        if coord is None:
            return {"action": "double_click"}
        x, y = adjust_coordinates(coord[0], coord[1], img_w=img_w, img_h=img_h, coordinate_type=coordinate_type)
        return {"action": "double_click", "x": x, "y": y}

    if action == "mouse_move":
        if coord is None:
            return {"action": "move", "x": 0, "y": 0}
        x, y = adjust_coordinates(coord[0], coord[1], img_w=img_w, img_h=img_h, coordinate_type=coordinate_type)
        return {"action": "move", "x": x, "y": y}

    if action == "left_click_drag":
        if coord is None:
            return {"action": "wait", "seconds": 1.0}
        x, y = adjust_coordinates(coord[0], coord[1], img_w=img_w, img_h=img_h, coordinate_type=coordinate_type)
        return {
            "action": "drag_to",
            "x": x,
            "y": y,
            "duration": max(0.0, min(10.0, _to_float(args.get("duration", 0.5), 0.5))),
        }

    if action == "type":
        return {"action": "type", "text": str(args.get("text", "")), "enter": False}

    if action == "key":
        keys = _clean_keys(args.get("keys", []))
        if not keys:
            return {"action": "wait", "seconds": 1.0}
        if len(keys) == 1:
            return {"action": "press", "key": keys[0]}
        return {"action": "hotkey", "keys": keys}

    if action == "scroll":
        return {"action": "scroll", "clicks": _to_int(args.get("pixels", args.get("clicks", 0)), 0)}

    if action == "wait":
        seconds = max(0.0, min(10.0, _to_float(args.get("time", args.get("seconds", 1.0)), 1.0)))
        return {"action": "wait", "seconds": seconds}

    if action == "terminate":
        status = str(args.get("status", "success")).strip().lower()
        if status == "success":
            return {"action": "done_task", "note": "model_terminated_success"}
        return {"action": "wait", "seconds": 1.0, "note": "model_terminated_failure"}

    raise ValueError(f"Unsupported Qwen tool action: {action}")


def parse_qwen3_tool_response(
    response: str,
    *,
    img_w: int,
    img_h: int,
    coordinate_type: str = "relative",
) -> Tuple[str, Dict[str, Any]]:
    """Return (low_level_instruction, internal_action)."""
    last_error: Exception | None = None

    for candidate in _candidate_json_objects(response or ""):
        try:
            action = _normalize_internal_action(
                candidate,
                img_w=img_w,
                img_h=img_h,
                coordinate_type=coordinate_type,
            )
            low_level_instruction = _extract_action_line(response) or str(action.get("action", ""))
            return low_level_instruction, action
        except Exception as exc:
            last_error = exc
            continue

    if last_error is not None:
        raise last_error
    raise ValueError(f"No parseable Qwen3 tool call found. Output head:\n{(response or '')[:300]}")
