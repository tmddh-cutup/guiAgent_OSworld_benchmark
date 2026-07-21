from __future__ import annotations

import json
from typing import Any, Dict


def _py_repr(value: Any) -> str:
    return repr(value)


def action_to_osworld_pyautogui(action: Dict[str, Any]) -> str:
    """
    Convert internal JSON action to an OSWorld pyautogui action string.

    This is terminal conversion only. It must not update plan_step_idx.
    OSWorld will count every returned executable string as a trajectory step.
    """
    if not isinstance(action, dict):
        return "pyautogui.sleep(1)"

    act = str(action.get("action", "wait"))

    if act == "click":
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        button = str(action.get("button", "left"))
        clicks = int(action.get("clicks", 1))
        return (
            f"pyautogui.click({x}, {y}, "
            f"button={_py_repr(button)}, clicks={clicks})"
        )

    if act == "double_click":
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        return f"pyautogui.click({x}, {y}, button='left', clicks=2)"

    if act == "move":
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        return f"pyautogui.moveTo({x}, {y})"

    if act == "drag_to":
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        duration = float(action.get("duration", 0.5))
        duration = max(0.0, min(duration, 10.0))
        return f"pyautogui.dragTo({x}, {y}, duration={duration}, button='left')"

    if act == "type":
        text = str(action.get("text", ""))
        enter = bool(action.get("enter", False))
        code = f"pyautogui.write({_py_repr(text)})"
        if enter:
            code += "\npyautogui.press('enter')"
        return code

    if act == "press":
        key = str(action.get("key", "enter"))
        return f"pyautogui.press({_py_repr(key)})"

    if act == "hotkey":
        keys = action.get("keys", [])
        if not isinstance(keys, list):
            keys = []
        args = ", ".join(_py_repr(str(k)) for k in keys)
        return f"pyautogui.hotkey({args})" if args else "pyautogui.sleep(1)"

    if act == "scroll":
        clicks = int(action.get("clicks", -200))
        return f"pyautogui.scroll({clicks})"

    if act in {"wait", "sleep"}:
        seconds = float(action.get("seconds", 1))
        seconds = max(0.0, min(seconds, 10.0))
        return f"pyautogui.sleep({seconds})"

    if act in {"done_task", "done"}:
        return "DONE"

    if act in {"fail_task", "fail"}:
        return "FAIL"

    # Safe fallback for unknown model output.
    return "pyautogui.sleep(1)"


def action_debug_string(action: Dict[str, Any]) -> str:
    try:
        return json.dumps(action, ensure_ascii=False)
    except Exception:
        return str(action)
