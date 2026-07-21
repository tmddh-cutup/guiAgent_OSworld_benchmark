from __future__ import annotations

import os
import traceback
from typing import Any, Dict, List

from ..config import AgentConfig
from ..state import AgentState
from ..utils.action_history import append_action_history, format_history_for_prompt
from ..utils.history_policy import (
    get_history_limits,
    trim_existing_screenshot_history,
    trim_text_history,
)

from ..vlm.base import BaseVLM
from ..osworld.qwen3_action_parser import parse_qwen3_tool_response
from ..osworld.qwen3_tool_prompt import (
    build_qwen3_plan_act_actor_messages,
    render_plan_act_single_image_prompt,
)


def _trim_text_list(value: Any, limit: int) -> List[str]:
    if not isinstance(value, list):
        return []
    cleaned = [str(item) for item in value if item]
    if limit <= 0:
        return cleaned
    return cleaned[-limit:]


def _trim_existing_paths(value: Any, limit: int) -> List[str]:
    if not isinstance(value, list):
        return []
    cleaned = [str(item) for item in value if item and os.path.exists(str(item))]
    if limit <= 0:
        return cleaned
    return cleaned[-limit:]


def _call_vlm_with_messages(
    vlm: BaseVLM,
    *,
    screenshot_path: str,
    messages: List[Dict[str, Any]],
    fallback_prompt: str,
    max_new_tokens: int,
) -> str:
    """Prefer Qwen3-style multi-turn message generation, fallback to single image."""
    try:
        return vlm.generate_messages(messages, max_new_tokens=max_new_tokens)
    except (AttributeError, NotImplementedError):
        return vlm.generate(screenshot_path, fallback_prompt, max_new_tokens=max_new_tokens)


def _safe_action_from_error(reason: str) -> Dict[str, Any]:
    return {
        "action": "wait",
        "seconds": 1.0,
        "note": f"plan_act_actor_fallback: {reason[:80]}",
    }


def plan_act_actor_osworld(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    """Generate one executable OSWorld action for the active plan step.

    This actor now follows the same Qwen3 computer_use tool-call interface used
    by act-only, but additionally injects the current plan step, expected result,
    recovery hint, and structured action/review history.
    """
    if state.get("done"):
        return {"done": True,
                "agent_done": True,
                "last_action": {"action": "done_task"},
        }

    steps = state.get("steps", [])
    idx = int(state.get("plan_step_idx", 0) or 0)
    if not isinstance(steps, list) or idx >= len(steps):
        return {"done": True,
                "agent_done": True,
                "last_action": {"action": "done_task", "note": "no_usable_plan_step"}}

    limits = get_history_limits(cfg, default_action=3)
    coordinate_type = str(getattr(cfg, "coordinate_type", "relative") or "relative")
    max_new_tokens = int(getattr(cfg, "actor_max_new_tokens", getattr(cfg, "max_tokens", 1500)) or 1500)

    current_step = steps[idx] if isinstance(steps[idx], dict) else {}
    goal = str(current_step.get("goal", ""))
    expected_result = str(current_step.get("expected_result", goal))

    # Reviewer override is allowed, but it still remains part of the same plan step.
    override_queue = state.get("override_queue", [])
    raw = ""
    low_level_instruction = ""
    error = None

    if isinstance(override_queue, list) and override_queue:
        action = override_queue[0]
        rest = override_queue[1:]
        low_level_instruction = "use reviewer override action"
        raw = f"OVERRIDE_ACTION: {action}"
    else:
        rest = []
        if limits.action > 0:
            action_history_text = format_history_for_prompt(
                state.get("action_history", []), limits.action
            )
        else:
            action_history_text = "[]"

        previous_screenshots = trim_existing_screenshot_history(
            state.get("screenshot_history", []), limits.screenshot
        )
        previous_responses = trim_text_history(
            state.get("response_history", []), limits.response
        )
        message_history_n = max(limits.screenshot, limits.response)

        messages = build_qwen3_plan_act_actor_messages(
            task=state.get("task", ""),
            current_screenshot_path=state["screenshot_path"],
            img_w=int(state.get("img_w", 0) or 0),
            img_h=int(state.get("img_h", 0) or 0),
            plan_step_num=idx + 1,
            plan_step_total=len(steps),
            goal=goal,
            expected_result=expected_result,
            recovery_hint=state.get("recovery_hint", ""),
            action_history=action_history_text,
            previous_screenshots=previous_screenshots,
            previous_responses=previous_responses,
            history_n=message_history_n,
            coordinate_type=coordinate_type,
        )
        fallback_prompt = render_plan_act_single_image_prompt(
            task=state.get("task", ""),
            img_w=int(state.get("img_w", 0) or 0),
            img_h=int(state.get("img_h", 0) or 0),
            plan_step_num=idx + 1,
            plan_step_total=len(steps),
            goal=goal,
            expected_result=expected_result,
            recovery_hint=state.get("recovery_hint", ""),
            action_history=action_history_text,
            coordinate_type=coordinate_type,
        )

        try:
            raw = _call_vlm_with_messages(
                vlm,
                screenshot_path=state["screenshot_path"],
                messages=messages,
                fallback_prompt=fallback_prompt,
                max_new_tokens=max_new_tokens,
            )
            low_level_instruction, action = parse_qwen3_tool_response(
                raw,
                img_w=int(state.get("img_w", 0) or 0),
                img_h=int(state.get("img_h", 0) or 0),
                coordinate_type=coordinate_type,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if os.environ.get("PLAN_ACT_RAISE_ON_ERROR", "0") == "1":
                raise
            action = _safe_action_from_error(error)
            low_level_instruction = "wait after plan-act actor generation/parsing failure"

    if not isinstance(action, dict) or "action" not in action:
        error = error or f"Invalid action object from plan-act actor: {action}"
        action = _safe_action_from_error(error)

    env_step = int(state.get("env_step", 0) or 0) + 1
    if limits.action > 0:
        new_history = append_action_history(
            state.get("action_history", []),
            env_step=env_step,
            mode="plan_act",
            task=state.get("task", ""),
            plan_step_idx=idx + 1,
            plan_step_total=len(steps),
            goal=goal,
            expected_result=expected_result,
            action=action,
            observation=low_level_instruction,
            limit=limits.action,
        )
    else:
        new_history = []

    previous_screenshots = trim_existing_screenshot_history(
        state.get("screenshot_history", []), limits.screenshot
    )
    previous_responses = trim_text_history(
        state.get("response_history", []), limits.response
    )
    new_screenshot_history = trim_existing_screenshot_history(
        previous_screenshots + [state["screenshot_path"]],
        limits.screenshot,
    )
    new_response_history = trim_text_history(
        previous_responses + ([raw] if raw else []),
        limits.response,
    )

    done = action.get("action") == "done_task"

    if getattr(cfg, "verbose", False) or getattr(cfg, "verbose_agent", False):
        print("\n[PLAN_ACT_ACTOR_OSWORLD]")
        print("prompt_style: qwen3_tool_call")
        print("coordinate_type:", coordinate_type)
        print(f"plan_step={idx + 1}/{len(steps)}")
        print("goal:", goal)
        print("expected:", expected_result)
        print("recovery_hint:", state.get("recovery_hint", ""))
        print("env_step(agent):", env_step)
        print("action_history_n:", len(new_history), "/", limits.action)
        print(
            "screenshot_history_n:",
            len(new_screenshot_history),
            "/",
            limits.screenshot,
            "(+ current screenshot at inference)",
        )
        print(
            "response_history_n:",
            len(new_response_history),
            "/",
            limits.response,
        )
        print("low_level_instruction:", low_level_instruction)
        print("action:", action)
        print("error:", error)
        if error:
            print(traceback.format_exc())

    return {
        "last_action": action,
        "last_response": raw,
        "action_history": new_history,
        "screenshot_history": new_screenshot_history,
        "response_history": new_response_history,
        "env_step": env_step,
        "override_queue": rest,
        "needs_review": not done,
        "done": done,
        "agent_done": done,
        "error": error,
    }
