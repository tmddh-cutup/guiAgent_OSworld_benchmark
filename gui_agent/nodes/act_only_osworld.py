from __future__ import annotations

import os
import traceback
from typing import Any, Dict, List

from ..config import AgentConfig
from ..state import AgentState
from ..vlm.base import BaseVLM
from ..osworld.qwen3_action_parser import parse_qwen3_tool_response
from ..osworld.qwen3_tool_prompt_no_history import (
    build_qwen3_act_only_messages_no_history,
    render_act_only_single_image_prompt_no_history,
)


def _call_vlm_with_qwen3_messages(
    vlm: BaseVLM,
    *,
    screenshot_path: str,
    messages: List[Dict[str, Any]],
    fallback_prompt: str,
    max_new_tokens: int,
) -> str:
    """Use message generation when supported; otherwise use one image/prompt."""
    try:
        return vlm.generate_messages(messages, max_new_tokens=max_new_tokens)
    except (AttributeError, NotImplementedError):
        return vlm.generate(
            screenshot_path,
            fallback_prompt,
            max_new_tokens=max_new_tokens,
        )


def act_only_osworld(
    cfg: AgentConfig,
    vlm: BaseVLM,
    state: AgentState,
) -> Dict[str, Any]:
    """True ACT-ONLY node with all explicit History inputs disabled.

    Preserved behavior:
    - one predict call emits one executable GUI action;
    - Qwen3 computer_use tool schema and parser;
    - coordinate mode, deterministic generation, fallback wait, termination;
    - no planner or reviewer.

    Removed behavior:
    - action_history prompt text;
    - prior screenshot/assistant-response turns;
    - all History accumulation/writes.
    """
    if state.get("done"):
        return {"done": True, "last_action": {"action": "done_task"}}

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

    messages = build_qwen3_act_only_messages_no_history(
        task=state.get("task", ""),
        current_screenshot_path=state["screenshot_path"],
        img_w=int(state.get("img_w", 0) or 0),
        img_h=int(state.get("img_h", 0) or 0),
        coordinate_type=coordinate_type,
    )
    fallback_prompt = render_act_only_single_image_prompt_no_history(
        task=state.get("task", ""),
        img_w=int(state.get("img_w", 0) or 0),
        img_h=int(state.get("img_h", 0) or 0),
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
        low_level_instruction = (
            "wait after act-only generation/parsing failure"
        )

    env_step = int(state.get("env_step", 0) or 0) + 1

    if getattr(cfg, "verbose", False) or getattr(
        cfg, "verbose_agent", False
    ):
        print("\n[ACT_ONLY_OSWORLD_NO_HISTORY]")
        print("prompt_style: qwen3_tool_call")
        print("history_enabled: False")
        print("coordinate_type:", coordinate_type)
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
        "done": action.get("action") == "done_task",
        "error": error,
    }
