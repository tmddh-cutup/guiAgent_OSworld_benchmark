"""Convert internal gui_agent actions into OSWorld pyautogui actions."""
from __future__ import annotations

from typing import Any, Dict


def to_osworld_pyautogui_action(action: Dict[str, Any]) -> str:
    """
    Convert internal gui_agent action dict into an OSWorld-compatible
    pyautogui action string.

    Internal examples:
      {"action": "click", "x": 100, "y": 200}
      {"action": "type", "text": "hello", "enter": True}

    OSWorld action example:
      {"action_type": "pyautogui", "script": "pyautogui.click(100, 200)"}
    or in wrapper mode:
      "pyautogui.click(100, 200)"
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

    # In OSWorld, internal done_task does not prove evaluator success.
    # The evaluator decides success through env reward/done.
    if act in {"done_step", "done_task"}:
        return "time.sleep(1)"

    return "time.sleep(1)"

def _is_pair(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 2


def _to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, (list, tuple)):
        if not value:
            return default
        value = value[0]

    try:
        return int(round(float(value)))
    except Exception:
        return default


def _normalize_action_dict(action: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize malformed model actions before passing them to OSWorldEnvAdapter.

    Handles cases like:
      {"action": "click", "x": [1473, 89], "y": 89}
    into:
      {"action": "click", "x": 1473, "y": 89}
    """
    a = dict(action)
    act = str(a.get("action") or a.get("action_type") or "").strip()

    if "action_type" not in a:
        a["action_type"] = act if act else "wait"

    # Common malformed coordinate forms
    # x=[x,y], y=y
    if _is_pair(a.get("x")):
        pair = a["x"]
        a["x"] = _to_int(pair[0])
        if "y" not in a or isinstance(a.get("y"), (list, tuple)):
            a["y"] = _to_int(pair[1])

    # y=[x,y] fallback
    if _is_pair(a.get("y")):
        pair = a["y"]
        if "x" not in a or isinstance(a.get("x"), (list, tuple)):
            a["x"] = _to_int(pair[0])
        a["y"] = _to_int(pair[1])

    # Alternative key names sometimes produced by VLMs
    for key in ["point", "position", "coordinate", "coordinates"]:
        if key in a and _is_pair(a[key]):
            pair = a[key]
            a.setdefault("x", _to_int(pair[0]))
            a.setdefault("y", _to_int(pair[1]))

    # Normalize click-like actions
    if a.get("action_type") in {"click", "double_click", "right_click"}:
        a["x"] = _to_int(a.get("x", 0))
        a["y"] = _to_int(a.get("y", 0))

    # Normalize drag actions
    if a.get("action_type") == "drag":
        for key in ["x1", "y1", "x2", "y2"]:
            if key in a:
                a[key] = _to_int(a[key])

    return a


class OSWorldActionAdapter:
    """
    Adapter used by graph_osworld/execute_osworld.

    It converts an internal gui_agent action dict into the action format
    accepted by OSWorldEnvAdapter.step().
    """

    def __init__(self, action_space: str = "pyautogui", verbose: bool = False, **kwargs) -> None:
        self.action_space = action_space
        self.verbose= verbose

    def to_env_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(action, dict):
            env_action = {"action": "wait", "action_type": "wait", "seconds": 1.0}
        else:
            env_action = _normalize_action_dict(action)

            if "action_type" not in env_action:
                if "action" in env_action:
                    env_action["action_type"] = env_action["action"]
                else:
                    env_action["action_type"] = "wait"
                    env_action["seconds"] = 1.0

        if self.verbose:
            print("[ACTION_ADAPTER] internal action:", action)
            print("[ACTION_ADAPTER] env action:", env_action)

        return env_action

    def to_action_string(self, action: Dict[str, Any]) -> str:
        return to_osworld_pyautogui_action(action)
