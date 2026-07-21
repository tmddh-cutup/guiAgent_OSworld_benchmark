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
from ..osworld.qwen3_tool_prompt import build_qwen3_act_only_messages, render_single_image_prompt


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


def _call_vlm_with_qwen3_messages(
    vlm: BaseVLM,
    *,
    screenshot_path: str,
    messages: List[Dict[str, Any]],
    fallback_prompt: str,
    max_new_tokens: int,
) -> str:
    """Use multi-turn message generation when supported; otherwise fallback."""
    try:
        return vlm.generate_messages(messages, max_new_tokens=max_new_tokens)
    except (AttributeError, NotImplementedError):
        return vlm.generate(screenshot_path, fallback_prompt, max_new_tokens=max_new_tokens)


def act_only_osworld(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    """
    Qwen3-style true act-only node for OSWorld.

    Design constraints:
    - No planner, no reviewer, no plan_step_idx mutation.
    - One predict call produces exactly one executable GUI action.
    - Recent action history is preserved to reduce blind repetition.
    - Previous screenshots and model responses are preserved only as act-only
      context, not as plan/review state.
    """
    if state.get("done"):
        return {"done": True, "last_action": {"action": "done_task"}}

    limits = get_history_limits(cfg, default_action=3)
    coordinate_type = str(getattr(cfg, "coordinate_type", "relative") or "relative")
    max_new_tokens = int(getattr(cfg, "actor_max_new_tokens", getattr(cfg, "max_tokens", 1500)) or 1500)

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

    # Qwen's message builder pairs screenshot and response histories. The
    # effective multimodal turn count is therefore the smaller available pair,
    # capped by the larger configured limit.
    message_history_n = max(limits.screenshot, limits.response)

    messages = build_qwen3_act_only_messages(
        task=state.get("task", ""),
        current_screenshot_path=state["screenshot_path"],
        img_w=int(state.get("img_w", 0) or 0),
        img_h=int(state.get("img_h", 0) or 0),
        action_history=action_history_text,
        previous_screenshots=previous_screenshots,
        previous_responses=previous_responses,
        history_n=message_history_n,
        coordinate_type=coordinate_type,
    )
    fallback_prompt = render_single_image_prompt(
        task=state.get("task", ""),
        img_w=int(state.get("img_w", 0) or 0),
        img_h=int(state.get("img_h", 0) or 0),
        action_history=action_history_text,
        coordinate_type=coordinate_type,
    )

    raw = ""
    low_level_instruction = ""
    error = None

    try:
        raw = _call_vlm_with_qwen3_messages(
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
        if os.environ.get("ACT_ONLY_RAISE_ON_ERROR", "0") == "1":
            raise
        action = {
            "action": "wait", 
            "seconds": 1.0,
            "note": "act_only_parse_or_generation_fallback",
        }
        low_level_instruction = "wait after act-only generation/parsing failure"

    env_step = int(state.get("env_step", 0) or 0) + 1
    if limits.action > 0:
        new_history = append_action_history(
            state.get("action_history", []),
            env_step=env_step,
            mode="act_only",
            task=state.get("task", ""),
            action=action,
            observation=low_level_instruction,
            limit=limits.action,
        )
    else:
        new_history = []

    # Store screenshot/response history after the current prediction so the next
    # predict() call can reproduce the Qwen3-style multi-turn context.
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
        print("\n[ACT_ONLY_OSWORLD]")
        print("prompt_style: qwen3_tool_call")
        print("coordinate_type:", coordinate_type)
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
        "done": done,
        "agent_done": done,
        "error": error,
    }
