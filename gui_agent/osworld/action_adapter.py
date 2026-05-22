# gui_agent/osworld/action_adapter.py
from __future__ import annotations

from typing import Any, Dict


def _sanitize_agent_action(agent_action: Dict[str, Any]) -> Dict[str, Any]:
    act = str(
        agent_action.get("action_type", agent_action.get("action", ""))
    ).strip()

    if act != "type":
        return agent_action

    text = str(agent_action.get("text", ""))
    if text == "" and bool(agent_action.get("enter", False)):
        return {"action_type": "press", "key": "enter"}

    return agent_action


class OSWorldActionAdapter:
    """
    gui_agent의 actor action -> OSWorld action schema 변환
    실제 OSWorld 레포의 action spec에 맞춰 여기만 수정하면 된다.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def to_env_action(self, agent_action: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(agent_action, dict):
            raise TypeError(f"agent_action must be dict, got {type(agent_action)}")

        agent_action = _sanitize_agent_action(agent_action)

        if self.verbose:
            print("[ACTION_ADAPTER] incoming action:", agent_action)
            print("[ACTION_ADAPTER] incoming keys:", list(agent_action.keys()))

        # action / action_type 둘 다 허용
        act = str(
            agent_action.get("action_type", agent_action.get("action", ""))
        ).strip()

        if not act:
            raise KeyError(f"Missing action/action_type in agent_action: {agent_action}")

        if act == "press":
            return {
                "action_type": "press",
                "key": str(agent_action.get("key", "enter"))
            }

        if act == "hotkey":
            return {
                "action_type": "hotkey",
                "keys": list(agent_action.get("keys", []))
            }

        if act == "type":
            return {
                "action_type": "type",
                "text": str(agent_action.get("text", "")),
                "enter": bool(agent_action.get("enter", False)),
            }

        if act == "click":
            return {
                "action_type": "click",
                "x": int(agent_action["x"]),
                "y": int(agent_action["y"]),
                "button": str(agent_action.get("button", "left")),
                "clicks": int(agent_action.get("clicks", 1)),
            }

        if act == "right_click":
            return {
                "action_type": "click",
                "x": int(agent_action["x"]),
                "y": int(agent_action["y"]),
                "button": "right",
                "clicks": 1,
            }

        if act == "double_click":
            return {
                "action_type": "click",
                "x": int(agent_action["x"]),
                "y": int(agent_action["y"]),
                "button": "left",
                "clicks": 2,
            }

        if act == "scroll":
            return {
                "action_type": "scroll",
                "clicks": int(agent_action.get("clicks", -300)),
            }

        if act == "drag":
            return {
                "action_type": "drag",
                "x1": int(agent_action["x1"]),
                "y1": int(agent_action["y1"]),
                "x2": int(agent_action["x2"]),
                "y2": int(agent_action["y2"]),
                "duration": float(agent_action.get("duration", 0.25)),
            }

        if act == "wait":
            return {
                "action_type": "wait",
                "seconds": float(agent_action.get("seconds", 0.6)),
            }

        if act == "done_step":
            return {"action_type": "done_step"}

        if act == "done_task":
            return {"action_type": "done_task"}

        raise ValueError(f"Unsupported agent action: {agent_action}")
