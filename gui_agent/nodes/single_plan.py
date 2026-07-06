from __future__ import annotations

from typing import Any, Dict

from ..config import AgentConfig
from ..prompts import SINGLE_STEP_PLANNER_PROMPT
from ..state import AgentState
from ..utils.json_extract import extract_json
from ..vlm.base import BaseVLM

_DONE_STATUSES = {"done", "done_task", "complete", "completed", "success"}


def _normalize_single_plan(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Single-step planner returned non-dict JSON: {type(raw)}")

    status = str(raw.get("status", "continue") or "continue").strip().lower()
    goal = str(raw.get("goal", "") or "").strip()
    expected_result = str(raw.get("expected_result", raw.get("expected-result", "")) or "").strip()
    reason = str(raw.get("reason", "") or "").strip()

    done = status in _DONE_STATUSES

    if not done and not goal:
        raise ValueError(f"Single-step planner returned empty goal: {raw}")

    if done and not goal:
        goal = "The main task is already completed on the current screen."

    return {
        "status": "done" if done else "continue",
        "goal": goal,
        "expected_result": expected_result,
        "reason": reason,
    }


def _plan_to_single_step(plan: Dict[str, Any], step_id: int) -> Dict[str, Any]:
    return {
        "id": step_id,
        "goal": plan["goal"],
        "expected_result": plan.get("expected_result", ""),
    }


def single_plan(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    """
    Generate exactly one current-screen goal.

    This node intentionally replaces the old long-horizon planner.
    It still writes a one-item `steps` list so that the existing `act()` node
    can be reused without changing the actor implementation.
    """
    if cfg.verbose:
        print("\n[SINGLE_PLAN] Generating one current-screen plan")
        print("[SINGLE_PLAN] MAIN TASK:", state["task"])
        print("[SINGLE_PLAN] Screenshot size:", state["img_w"], "x", state["img_h"])

    prompt = SINGLE_STEP_PLANNER_PROMPT.format(
        task=state["task"],
        img_w=state["img_w"],
        img_h=state["img_h"],
    )

    out = vlm.generate(
        state["screenshot_path"],
        prompt,
        max_new_tokens=cfg.planner_max_new_tokens,
    )
    plan = _normalize_single_plan(extract_json(out))

    if cfg.verbose:
        print("[SINGLE_PLAN] status:", plan["status"])
        print("[SINGLE_PLAN] goal:", plan["goal"])
        if plan.get("expected_result"):
            print("[SINGLE_PLAN] expected:", plan["expected_result"])
        if plan.get("reason"):
            print("[SINGLE_PLAN] reason:", plan["reason"])

    if plan["status"] == "done":
        return {
            "current_plan": plan,
            "steps": [],
            "step_idx": 0,
            "step_fails": 0,
            "last_action": {"action": "done_task", "note": plan.get("reason", "planner says task is complete")},
            "override_queue": [],
            "last_obs": "planner_done",
            "done": True,
            "error": None,
        }

    step_id = int(state.get("iters", 0) or 0)
    return {
        "current_plan": plan,
        "steps": [_plan_to_single_step(plan, step_id=step_id)],
        "step_idx": 0,
        "step_fails": 0,
        "last_action": {},
        "override_queue": [],
        "last_obs": "",
        "done": False,
        "error": None,
    }
