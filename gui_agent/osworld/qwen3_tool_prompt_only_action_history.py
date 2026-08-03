"""Qwen3 prompt builder for the action-history-only ablation.

The VLM receives exactly:
- the current task instruction,
- the current screenshot,
- the most recent normalized executable actions.

Previous screenshots, previous raw model responses, low-level model instructions,
review results, and observations are deliberately excluded.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Sequence

from ..utils.action_history import compact_action
from .qwen3_tool_prompt import build_system_prompt


def _image_part(image_path: str) -> Dict[str, str]:
    return {"type": "image", "image": os.path.abspath(image_path)}


def _action_only_record(item: Any) -> Dict[str, Any] | None:
    """Extract only step identity and the executable action from one record."""
    if not isinstance(item, dict):
        return None

    # Support both structured history records and raw action dictionaries.
    raw_action = item.get("action")
    if isinstance(raw_action, dict):
        action = compact_action(raw_action)
        step = item.get("env_step", item.get("step"))
    else:
        action = compact_action(item)
        step = item.get("env_step", item.get("step"))

    if not action:
        return None

    record: Dict[str, Any] = {"action": action}
    if step is not None:
        record["env_step"] = step
    return record


def format_action_history_only(history: Any, limit: int) -> str:
    """Return a deterministic JSON block containing only recent actions."""
    if limit <= 0 or not isinstance(history, list):
        return "[]"

    records = [record for item in history if (record := _action_only_record(item))]
    recent = records[-limit:]
    return json.dumps(recent, ensure_ascii=False, indent=2) if recent else "[]"


def build_act_only_instruction_prompt_action_history(
    task: str,
    action_history: str,
) -> str:
    """Keep the original Qwen3 wording while injecting action history only."""
    return (
        "Please generate the next move according to the current UI screenshot, "
        "instruction, and previous actions.\n\n"
        f"Instruction: {task}\n\n"
        "Previous actions (executed actions only; no screenshots or model responses):\n"
        f"{action_history or '[]'}"
    )


def build_qwen3_act_only_messages_action_history(
    *,
    task: str,
    current_screenshot_path: str,
    img_w: int,
    img_h: int,
    action_history: str,
    coordinate_type: str = "relative",
) -> List[Dict[str, Any]]:
    """Build a two-message prompt with one current image and action text only."""
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": build_system_prompt(img_w, img_h, coordinate_type),
                }
            ],
        },
        {
            "role": "user",
            "content": [
                _image_part(current_screenshot_path),
                {
                    "type": "text",
                    "text": build_act_only_instruction_prompt_action_history(
                        task,
                        action_history,
                    ),
                },
            ],
        },
    ]


def render_act_only_single_image_prompt_action_history(
    *,
    task: str,
    img_w: int,
    img_h: int,
    action_history: str,
    coordinate_type: str = "relative",
) -> str:
    """Fallback prompt for VLM backends that support only generate()."""
    return (
        build_system_prompt(img_w, img_h, coordinate_type)
        + "\n\n"
        + build_act_only_instruction_prompt_action_history(task, action_history)
    )
