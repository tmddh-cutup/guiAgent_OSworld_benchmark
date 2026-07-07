from __future__ import annotations

from typing import Any, Dict

from ..config import AgentConfig
from ..prompts import OSWORLD_ACTION_STEP_PLANNER_PROMPT
from ..state import AgentState
from ..utils.action_history import forbidden_recent_actions, format_action_history
from ..utils.json_extract import extract_json
from ..vlm.base import BaseVLM

_DONE_STATUSES = {"done", "done_step", "complete", "completed", "success"}


def _normalize_action_plan(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"Action planner output is not dict: {type(data)}")
    status = str(data.get("status", "continue")).strip().lower()
    if status in _DONE_STATUSES:
        status = "done"
    else:
        status = "continue"
    return {
        "status": status,
        "goal": str(data.get("goal", "")).strip(),
        "expected_result": str(data.get("expected_result", "")).strip(),
        "reason": str(data.get("reason", "")).strip(),
    }


def action_plan_osworld(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    """
    Plan one action-level visual goal for the current task-level plan step.

    This is the key difference of plan_act mode: the current task-level plan step
    becomes a subtask, then this node creates a smaller action-unit plan before
    the actor emits one GUI action.
    """
    if isinstance(state.get("override_queue", []), list) and state.get("override_queue"):
        # A reviewer override already gives the next action; skip action-level planning.
        return {"current_action_plan": {}}

    steps = state.get("steps", [])
    idx = int(state.get("step_idx", 0) or 0)
    if not isinstance(steps, list) or idx >= len(steps):
        return {"agent_done": True, "need_final_check": True}

    step = steps[idx]
    history_text = format_action_history(state.get("action_history", []), limit=int(getattr(cfg, "history_n", 6)))
    forbidden = forbidden_recent_actions(state.get("action_history", []), limit=3)

    prompt = OSWORLD_ACTION_STEP_PLANNER_PROMPT.format(
        task=state["task"],
        step_num=idx + 1,
        total_steps=len(steps),
        subtask=step.get("goal", ""),
        subtask_expected_result=step.get("expected_result", ""),
        step_fails=int(state.get("step_fails", 0) or 0),
        force_strategy_change=bool(state.get("force_strategy_change", False)),
        action_history=history_text,
        forbidden_recent_actions=forbidden,
        img_w=state.get("img_w", 0),
        img_h=state.get("img_h", 0),
    )

    if cfg.verbose:
        print(f"\n[ACTION_PLAN_OSWORLD] Subtask {idx + 1}/{len(steps)}")
        print("[ACTION_PLAN_OSWORLD] subtask:", step.get("goal", ""))

    out = vlm.generate(
        state["screenshot_path"],
        prompt,
        max_new_tokens=cfg.planner_max_new_tokens,
    )
    plan = _normalize_action_plan(extract_json(out))

    if cfg.verbose:
        print("[ACTION_PLAN_OSWORLD] status:", plan["status"])
        print("[ACTION_PLAN_OSWORLD] goal:", plan["goal"])
        print("[ACTION_PLAN_OSWORLD] expected:", plan["expected_result"])

    if plan["status"] == "done":
        next_idx = idx + 1
        if next_idx >= len(steps):
            return {
                "step_idx": next_idx,
                "agent_done": True,
                "need_final_check": True,
                "current_action_plan": plan,
                "step_fails": 0,
                "force_strategy_change": False,
            }
        return {
            "step_idx": next_idx,
            "current_action_plan": {},
            "step_fails": 0,
            "force_strategy_change": False,
            "action_plan_skipped_done_step": True,
        }

    if not plan.get("goal"):
        raise ValueError(f"Action planner returned empty goal. Output head:\n{out[:300]}")

    return {
        "current_action_plan": plan,
        "current_plan": plan,
        "action_plan_skipped_done_step": False,
        "force_strategy_change": False,
    }
