from __future__ import annotations

import os
import traceback
from typing import Any, Dict, List

from ..config import AgentConfig
from ..state import AgentState
from ..vlm.base import BaseVLM
from ..osworld.qwen3_action_parser import parse_qwen3_tool_response
from ..osworld.qwen3_tool_prompt_no_history import (
    build_qwen3_plan_act_actor_messages_no_history,
    render_plan_act_single_image_prompt_no_history,
)


def _call_vlm_with_messages(
    vlm: BaseVLM,
    *,
    screenshot_path: str,
    messages: List[Dict[str, Any]],
    fallback_prompt: str,
    max_new_tokens: int,
) -> str:
    """Prefer Qwen3 messages; fall back to one current screenshot."""
    try:
        return vlm.generate_messages(messages, max_new_tokens=max_new_tokens)
    except (AttributeError, NotImplementedError):
        return vlm.generate(
            screenshot_path,
            fallback_prompt,
            max_new_tokens=max_new_tokens,
        )


def _safe_action_from_error(reason: str) -> Dict[str, Any]:
    return {
        "action": "wait",
        "seconds": 1.0,
        "note": f"plan_act_actor_fallback: {reason[:80]}",
    }


def plan_act_actor_osworld(
    cfg: AgentConfig,
    vlm: BaseVLM,
    state: AgentState,
) -> Dict[str, Any]:
    """Generate one PLAN-ACT action without explicit History inputs.

    Plan state, expected_result, reviewer override, recovery_hint, step failure
    handling, action parsing, and termination are intentionally preserved.
    """
    if state.get("done"):
        return {"done": True, "last_action": {"action": "done_task"}}

    steps = state.get("steps", [])
    idx = int(state.get("plan_step_idx", 0) or 0)
    if not isinstance(steps, list) or idx >= len(steps):
        return {
            "done": True,
            "last_action": {
                "action": "done_task",
                "note": "no_usable_plan_step",
            },
        }

    coordinate_type = str(
        getattr(cfg, "coordinate_type", "relative") or "relative"
    )
    max_new_tokens = int(
        getattr(
            cfg,
            "actor_max_new_tokens",
            getattr(cfg, "max_tokens", 1500),
        )
        or 1500
    )

    current_step = (
        steps[idx]
        if idx < len(steps) and isinstance(steps[idx], dict)
        else {}
    )
    goal = str(current_step.get("goal", ""))
    expected_result = str(current_step.get("expected_result", goal))

    # Keep reviewer override behavior unchanged. An override bypasses the VLM.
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
        messages = build_qwen3_plan_act_actor_messages_no_history(
            task=state.get("task", ""),
            current_screenshot_path=state["screenshot_path"],
            img_w=int(state.get("img_w", 0) or 0),
            img_h=int(state.get("img_h", 0) or 0),
            plan_step_num=idx + 1,
            plan_step_total=len(steps),
            goal=goal,
            expected_result=expected_result,
            recovery_hint=state.get("recovery_hint", ""),
            coordinate_type=coordinate_type,
        )
        fallback_prompt = render_plan_act_single_image_prompt_no_history(
            task=state.get("task", ""),
            img_w=int(state.get("img_w", 0) or 0),
            img_h=int(state.get("img_h", 0) or 0),
            plan_step_num=idx + 1,
            plan_step_total=len(steps),
            goal=goal,
            expected_result=expected_result,
            recovery_hint=state.get("recovery_hint", ""),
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
            low_level_instruction = (
                "wait after plan-act actor generation/parsing failure"
            )

    if not isinstance(action, dict) or "action" not in action:
        error = error or f"Invalid action object from plan-act actor: {action}"
        action = _safe_action_from_error(error)

    env_step = int(state.get("env_step", 0) or 0) + 1

    if getattr(cfg, "verbose", False) or getattr(
        cfg, "verbose_agent", False
    ):
        print("\n[PLAN_ACT_ACTOR_OSWORLD_NO_HISTORY]")
        print("prompt_style: qwen3_tool_call")
        print("history_enabled: False")
        print("coordinate_type:", coordinate_type)
        print(f"plan_step={idx + 1}/{len(steps)}")
        print("goal:", goal)
        print("expected:", expected_result)
        print("recovery_hint:", state.get("recovery_hint", ""))
        print("env_step(agent):", env_step)
        print("low_level_instruction:", low_level_instruction)
        print("action:", action)
        print("error:", error)
        if error:
            print(traceback.format_exc())

    return {
        "last_action": action,
        "last_response": raw,
        "env_step": env_step,
        "override_queue": rest,
        "needs_review": action.get("action") != "done_task",
        "done": action.get("action") == "done_task",
        "error": error,
    }
