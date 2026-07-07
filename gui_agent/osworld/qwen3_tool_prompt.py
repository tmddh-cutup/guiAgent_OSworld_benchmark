"""Qwen3-style computer-use prompt builder for OSWorld act-only agents.

This module intentionally keeps prompt construction outside the graph node so the
act-only node stays small and the same prompt can be reused by future wrappers.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Sequence


_ACTION_DESCRIPTION_PROMPT = """
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) coordinate on the screen.
* `scroll`: Performs a vertical mouse-wheel scroll.
* `wait`: Wait specified seconds for the UI change to happen.
* `terminate`: Terminate the current task and report completion status.
""".strip()


def _description_prompt(img_w: int, img_h: int, coordinate_type: str) -> str:
    resolution_line = (
        f"* The screen's resolution is {img_w}x{img_h}."
        if coordinate_type == "absolute"
        else "* The screen's resolution is 1000x1000."
    )

    lines = [
        "Use a mouse and keyboard to interact with a computer, and take screenshots.",
        "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons or visible UI elements to start applications.",
        "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the result of your action.",
        resolution_line,
        "* Whenever you intend to click an element, inspect the screenshot and choose the coordinate where the cursor tip should land.",
        "* If a click on a program, button, or link failed even after waiting, choose a different target point instead of blindly repeating the same coordinate.",
        "* Click buttons, links, icons, and menu items near the visual center of the target unless the task requires a specific edge or resize handle.",
    ]
    return "\n".join(lines)


def build_tools_definition(img_w: int, img_h: int, coordinate_type: str) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name_for_human": "computer_use",
            "name": "computer_use",
            "description": _description_prompt(img_w, img_h, coordinate_type),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": _ACTION_DESCRIPTION_PROMPT,
                        "enum": [
                            "key",
                            "type",
                            "mouse_move",
                            "left_click",
                            "left_click_drag",
                            "right_click",
                            "middle_click",
                            "double_click",
                            "scroll",
                            "wait",
                            "terminate",
                        ],
                    },
                    "keys": {"type": "array", "description": "Required only by action=key."},
                    "text": {"type": "string", "description": "Required only by action=type."},
                    "coordinate": {"type": "array", "description": "The x,y coordinates for mouse actions."},
                    "pixels": {"type": "number", "description": "The amount of scrolling."},
                    "time": {"type": "number", "description": "The seconds to wait."},
                    "duration": {"type": "number", "description": "Drag duration in seconds."},
                    "status": {
                        "type": "string",
                        "description": "The status of the task when action=terminate.",
                        "enum": ["success", "failure"],
                    },
                },
                "required": ["action"],
            },
            "args_format": "Format the arguments as a JSON object.",
        },
    }


def build_system_prompt(img_w: int, img_h: int, coordinate_type: str) -> str:
    tools_def = build_tools_definition(img_w, img_h, coordinate_type)
    return (
        "# Tools\n\n"
        "You may call one function to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        f"{json.dumps(tools_def, ensure_ascii=False)}\n"
        "</tools>\n\n"
        "For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>\n\n"
        "# Response format\n\n"
        "Response format for every step:\n"
        "1) Action: a short imperative describing what to do in the UI.\n"
        "2) A single <tool_call>...</tool_call> block containing only the JSON: "
        '{"name": <function-name>, "arguments": <args-json-object>}.\n\n'
        "Rules:\n"
        "- Output exactly in the order: Action, <tool_call>.\n"
        "- Be brief: one sentence for Action.\n"
        "- Do not output anything else outside those two parts.\n"
        "- If finishing, use action=terminate and status=success only when the task is visibly complete.\n"
    )


def build_instruction_prompt(task: str, action_history: str) -> str:
    return (
        "Please generate the next move according to the UI screenshot, instruction, and previous actions.\n\n"
        f"Instruction: {task}\n\n"
        "Previous actions:\n"
        f"{action_history or 'None'}"
    )


def _image_part(image_path: str) -> Dict[str, str]:
    return {"type": "image", "image": os.path.abspath(image_path)}


def build_qwen3_act_only_messages(
    *,
    task: str,
    current_screenshot_path: str,
    img_w: int,
    img_h: int,
    action_history: str,
    previous_screenshots: Sequence[str] | None = None,
    previous_responses: Sequence[str] | None = None,
    history_n: int = 4,
    coordinate_type: str = "relative",
) -> List[Dict[str, Any]]:
    """Build multi-turn Qwen-style messages with previous screenshots/responses.

    The shape is intentionally close to OSWorld's Qwen3 agent: system tool
    schema, then alternating user screenshot / assistant response pairs, then
    the current screenshot.
    """
    previous_screenshots = list(previous_screenshots or [])
    previous_responses = list(previous_responses or [])
    history_len = min(max(0, int(history_n)), len(previous_screenshots), len(previous_responses))

    instruction_prompt = build_instruction_prompt(task, action_history)
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": build_system_prompt(img_w, img_h, coordinate_type)}],
        }
    ]

    if history_len > 0:
        hist_screens = previous_screenshots[-history_len:]
        hist_responses = previous_responses[-history_len:]
        for idx, (screen_path, response) in enumerate(zip(hist_screens, hist_responses)):
            content: List[Dict[str, Any]] = [_image_part(screen_path)]
            if idx == 0:
                content.append({"type": "text", "text": instruction_prompt})
            messages.append({"role": "user", "content": content})
            messages.append({"role": "assistant", "content": [{"type": "text", "text": str(response)}]})

        messages.append({"role": "user", "content": [_image_part(current_screenshot_path)]})
    else:
        messages.append(
            {
                "role": "user",
                "content": [
                    _image_part(current_screenshot_path),
                    {"type": "text", "text": instruction_prompt},
                ],
            }
        )

    return messages


def render_single_image_prompt(*, task: str, img_w: int, img_h: int, action_history: str, coordinate_type: str = "relative") -> str:
    """Fallback prompt for VLM backends that only support generate(image, prompt)."""
    return (
        build_system_prompt(img_w, img_h, coordinate_type)
        + "\n\n"
        + build_instruction_prompt(task, action_history)
    )

def build_plan_act_instruction_prompt(
    *,
    task: str,
    plan_step_num: int,
    plan_step_total: int,
    goal: str,
    expected_result: str,
    recovery_hint: str,
    action_history: str,
) -> str:
    """Instruction block for the Qwen3-style PLAN-ACT actor.

    The actor still emits one computer_use tool call, but the decision is
    constrained by the active task-level plan step and its expected result.
    """
    return (
        "Please generate the next move according to the UI screenshot, "
        "main task, current plan step, expected result, and previous actions.\n\n"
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
        f"Recovery hint from previous review: {recovery_hint or 'None'}\n\n"
        "Previous actions and review results:\n"
        f"{action_history or 'None'}"
    )


def build_qwen3_plan_act_actor_messages(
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
    action_history: str,
    previous_screenshots: Sequence[str] | None = None,
    previous_responses: Sequence[str] | None = None,
    history_n: int = 4,
    coordinate_type: str = "relative",
) -> List[Dict[str, Any]]:
    """Build Qwen3 computer_use messages for the PLAN-ACT actor.

    This mirrors build_qwen3_act_only_messages, but injects the current plan
    step and expected result into the instruction text so history and planning
    are both visible to the model.
    """
    previous_screenshots = list(previous_screenshots or [])
    previous_responses = list(previous_responses or [])
    history_len = min(max(0, int(history_n)), len(previous_screenshots), len(previous_responses))

    instruction_prompt = build_plan_act_instruction_prompt(
        task=task,
        plan_step_num=plan_step_num,
        plan_step_total=plan_step_total,
        goal=goal,
        expected_result=expected_result,
        recovery_hint=recovery_hint,
        action_history=action_history,
    )
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": build_system_prompt(img_w, img_h, coordinate_type)}],
        }
    ]

    if history_len > 0:
        hist_screens = previous_screenshots[-history_len:]
        hist_responses = previous_responses[-history_len:]
        for idx, (screen_path, response) in enumerate(zip(hist_screens, hist_responses)):
            content: List[Dict[str, Any]] = [_image_part(screen_path)]
            if idx == 0:
                content.append({"type": "text", "text": instruction_prompt})
            messages.append({"role": "user", "content": content})
            messages.append({"role": "assistant", "content": [{"type": "text", "text": str(response)}]})

        messages.append({"role": "user", "content": [_image_part(current_screenshot_path)]})
    else:
        messages.append(
            {
                "role": "user",
                "content": [
                    _image_part(current_screenshot_path),
                    {"type": "text", "text": instruction_prompt},
                ],
            }
        )

    return messages


def render_plan_act_single_image_prompt(
    *,
    task: str,
    img_w: int,
    img_h: int,
    plan_step_num: int,
    plan_step_total: int,
    goal: str,
    expected_result: str,
    recovery_hint: str,
    action_history: str,
    coordinate_type: str = "relative",
) -> str:
    """Fallback prompt for VLM backends that only support generate(image, prompt)."""
    return (
        build_system_prompt(img_w, img_h, coordinate_type)
        + "\n\n"
        + build_plan_act_instruction_prompt(
            task=task,
            plan_step_num=plan_step_num,
            plan_step_total=plan_step_total,
            goal=goal,
            expected_result=expected_result,
            recovery_hint=recovery_hint,
            action_history=action_history,
        )
    )