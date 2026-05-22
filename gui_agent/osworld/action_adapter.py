"""내부 action dict를 OSWorld PyAutoGUI action string으로 바꾸는 파일을 만든다."""
from __future__ import annotations

from typing import Any, Dict


def to_osworld_pyautogui_action(action: Dict[str, Any]) -> str:
    """
    Convert internal gui_agent action dict into an OSWorld-compatible
    pyautogui action string.

    Internal examples:
      {"action": "click", "x": 100, "y": 200}
      {"action": "type", "text": "hello", "enter": True}

    OSWorld examples:
      "pyautogui.click(100, 200)"
      "pyautogui.write('hello'); pyautogui.press('enter')"
    """
    if not isinstance(action, dict):
        return "time.sleep(1)"

    act = str(action.get("action", "")).strip()

    if act == "click":
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        button = repr(str(action.get("button", "left")))
        clicks = int(action.get("clicks", 1))
        return f"pyautogui.click({x}, {y}, button={button}, clicks={clicks})"

    if act == "double_click":
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        return f"pyautogui.doubleClick({x}, {y})"

    if act == "type":
        text = repr(str(action.get("text", "")))
        enter = bool(action.get("enter", False))
        if enter:
            return f"pyautogui.write({text}); pyautogui.press('enter')"
        return f"pyautogui.write({text})"

    if act == "press":
        key = repr(str(action.get("key", "enter")))
        return f"pyautogui.press({key})"

    if act == "hotkey":
        keys = action.get("keys", [])
        if not isinstance(keys, list):
            keys = []
        args = ", ".join(repr(str(k)) for k in keys)
        if not args:
            return "time.sleep(1)"
        return f"pyautogui.hotkey({args})"

    if act == "scroll":
        clicks = int(action.get("clicks", -300))
        return f"pyautogui.scroll({clicks})"

    if act == "drag":
        x1 = int(action.get("x1", 0))
        y1 = int(action.get("y1", 0))
        x2 = int(action.get("x2", x1))
        y2 = int(action.get("y2", y1))
        duration = float(action.get("duration", 0.25))
        return (
            f"pyautogui.moveTo({x1}, {y1}); "
            f"pyautogui.dragTo({x2}, {y2}, duration={duration}, button='left')"
        )

    if act == "wait":
        seconds = float(action.get("seconds", 1.0))
        return f"time.sleep({seconds})"

    # Important:
    # In OSWorld, internal done_task does not mean official success.
    # The evaluator decides success through env reward.
    if act in {"done_step", "done_task"}:
        return "time.sleep(1)"

    return "time.sleep(1)"