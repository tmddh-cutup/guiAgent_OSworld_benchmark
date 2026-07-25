"""Qwen3 computer-use prompt builders for the strict no-history ablation.

Only the current screenshot and current instruction/plan context are sent to the
VLM.  The existing Qwen3 tool schema is reused unchanged so that tool-call
format, coordinate rules, and action parsing remain identical to the history
baseline.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

from .qwen3_tool_prompt import build_system_prompt


def _image_part(image_path: str) -> Dict[str, str]:
    return {"type": "image", "image": os.path.abspath(image_path)}


def build_act_only_instruction_prompt_no_history(task: str) -> str:
    return (
        "Please generate the next move according to the current UI screenshot "
        "and instruction.\n\n"
        f"Instruction: {task}"
    )


def build_qwen3_act_only_messages_no_history(
    *,
    task: str,
    current_screenshot_path: str,
    img_w: int,
    img_h: int,
    coordinate_type: str = "relative",
) -> List[Dict[str, Any]]:
    """Build a single-turn Qwen3 message with no prior screenshots/responses."""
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
                    "text": build_act_only_instruction_prompt_no_history(task),
                },
            ],
        },
    ]


def render_act_only_single_image_prompt_no_history(
    *,
    task: str,
    img_w: int,
    img_h: int,
    coordinate_type: str = "relative",
) -> str:
    """Fallback prompt for VLM backends that only support generate()."""
    return (
        build_system_prompt(img_w, img_h, coordinate_type)
        + "\n\n"
        + build_act_only_instruction_prompt_no_history(task)
    )


def build_plan_act_instruction_prompt_no_history(
    *,
    task: str,
    plan_step_num: int,
    plan_step_total: int,
    goal: str,
    expected_result: str,
    recovery_hint: str,
) -> str:
    """Keep PLAN-ACT constraints and reviewer recovery, but omit history data."""
    return (
        "Please generate the next move according to the current UI screenshot, "
        "main task, current plan step, and expected result.\n\n"
        f"Instruction: {task}\n\n"
        f"PLAN-ACT mode: current plan step {plan_step_num}/{plan_step_total}\n"
        f"Current plan step goal: {goal}\n"
        f"Expected result required before this plan step can advance: {expected_result}\n\n"
        "Important PLAN-ACT rules:\n"
        "- Produce exactly one executable computer_use tool call for the current plan step.\n"
        "- Do not advance the plan step yourself; the reviewer will do that after OSWorld executes the action.\n"
        "- If the current plan step is already visibly complete, choose the next action that helps the overall task, "
        "or terminate with success only when the main task is visibly complete.\n"
        "- If the previous action did not change the UI, do not blindly repeat the same coordinate; choose a different UI target, "
        "keyboard shortcut, wait, or recovery action.\n"
        "- Prefer ctrl+l for browser URL/search bar focus when a web target must be entered.\n"
        f"Recovery hint from previous review: {recovery_hint or 'None'}"
    )


def build_qwen3_plan_act_actor_messages_no_history(
    *,
    task: str,
    current_screenshot_path: str,
    img_w: int,
    img_h: int,
    plan_step_num: int,
    plan_step_total: int,
    goal: str,
    expected_result: str,
    recovery_hint: str,
    coordinate_type: str = "relative",
) -> List[Dict[str, Any]]:
    """Build a current-screenshot-only PLAN-ACT actor message."""
    instruction_prompt = build_plan_act_instruction_prompt_no_history(
        task=task,
        plan_step_num=plan_step_num,
        plan_step_total=plan_step_total,
        goal=goal,
        expected_result=expected_result,
        recovery_hint=recovery_hint,
    )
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
                {"type": "text", "text": instruction_prompt},
            ],
        },
    ]


def render_plan_act_single_image_prompt_no_history(
    *,
    task: str,
    img_w: int,
    img_h: int,
    plan_step_num: int,
    plan_step_total: int,
    goal: str,
    expected_result: str,
    recovery_hint: str,
    coordinate_type: str = "relative",
) -> str:
    """Fallback prompt for VLM backends that only support generate()."""
    return (
        build_system_prompt(img_w, img_h, coordinate_type)
        + "\n\n"
        + build_plan_act_instruction_prompt_no_history(
            task=task,
            plan_step_num=plan_step_num,
            plan_step_total=plan_step_total,
            goal=goal,
            expected_result=expected_result,
            recovery_hint=recovery_hint,
        )
    )
