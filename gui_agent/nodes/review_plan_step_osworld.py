from __future__ import annotations

import os
from typing import Any, Dict

from ..config import AgentConfig
from ..state import AgentState
from ..utils.action_history import format_history_for_prompt, update_last_history_review
from ..utils.history_policy import get_history_limits

from ..utils.json_extract import extract_json
from ..vlm.base import BaseVLM
from ..prompts import OSWORLD_PLAN_STEP_REVIEW_PROMPT

_VALID_STATUS = {"step_done", "needs_retry", "needs_recovery", "task_done"}


def _call_review_vlm(vlm: BaseVLM, state: AgentState, prompt: str, max_new_tokens: int) -> str:
    """Use before/after screenshots when available, otherwise current screenshot only."""
    before = str(state.get("prev_screenshot_path", "") or "")
    after = str(state.get("screenshot_path", "") or "")
    if before and after and os.path.exists(before) and os.path.exists(after):
        try:
            return vlm.generate_multi(before, after, prompt, max_new_tokens=max_new_tokens)
        except (AttributeError, NotImplementedError):
            pass
    return vlm.generate(after, prompt, max_new_tokens=max_new_tokens)


def review_plan_step_osworld(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    """Review the previous OSWorld-executed action before the next action.

    In OSWorld mode, execution happens outside this graph. Therefore this node
    must run at the beginning of the next predict() call, using the current
    screenshot as AFTER and the previous screenshot as BEFORE when available.
    """
    if state.get("done") or not state.get("needs_review", False):
        if getattr(cfg, "verbose", False) or getattr(cfg, "verbose_agent", False):
            print("\n[REVIEW_PLAN_STEP_OSWORLD] skipped")
            print("reason:", "done" if state.get("done") else "needs_review_false")
        return {}

    steps = state.get("steps", [])
    idx = int(state.get("plan_step_idx", 0) or 0)
    if not isinstance(steps, list) or idx >= len(steps):
        return {"done": True,
                "agent_done": True,
                "needs_review": False,
                "last_action": {
                    "action": "done_task",
                    "note": "review_no_remaining_plan_step",
                },
        }

    last_action = state.get("last_action", {})
    if not isinstance(last_action, dict) or not last_action:
        return {"needs_review": False}

    if last_action.get("action") == "done_task":
        return {"done": True, "agent_done": True, "needs_review": False}

    step = steps[idx]
    goal = str(step.get("goal", ""))
    expected_result = str(step.get("expected_result", goal))

    action_limit = get_history_limits(cfg, default_action=3).action
    action_history = (
        format_history_for_prompt(state.get("action_history", []), action_limit)
        if action_limit > 0
        else "[]"
    )
    prompt = OSWORLD_PLAN_STEP_REVIEW_PROMPT.format(
        task=state.get("task", ""),
        plan_step_num=idx + 1,
        plan_step_total=len(steps),
        goal=goal,
        expected_result=expected_result,
        last_action=last_action,
        img_w=state.get("img_w", 0),
        img_h=state.get("img_h", 0),
        action_history=action_history,
    )

    if getattr(cfg, "verbose", False) or getattr(cfg, "verbose_agent", False):
        print("\n[REVIEW_PLAN_STEP_OSWORLD] reviewing previous action")
        print(f"plan_step={idx + 1}/{len(steps)}")
        print("goal:", goal)
        print("expected:", expected_result)
        print("last_action:", last_action)
        print("has_before_after:", bool(state.get("prev_screenshot_path")) and bool(state.get("screenshot_path")))
        print("action_history_n:", action_limit)
        print("action_history:", action_history)

    out = _call_review_vlm(
        vlm,
        state,
        prompt,
        max_new_tokens=getattr(cfg, "reviewer_max_new_tokens", getattr(cfg, "max_tokens", 1500)),
    )
    verdict = extract_json(out)
    if not isinstance(verdict, dict):
        verdict = {}

    status = str(verdict.get("status", "needs_retry")).strip()
    if status not in _VALID_STATUS:
        status = "needs_retry"

    reason = str(verdict.get("reason", "")).strip()
    recovery_hint = str(verdict.get("recovery_hint", "")).strip()
    override_action = verdict.get("override_action", None)

    if getattr(cfg, "verbose", False) or getattr(cfg, "verbose_agent", False):
        print("status:", status)
        print("reason:", reason)
        print("recovery_hint:", recovery_hint)
        print("override_action:", override_action)

    if action_limit > 0:
        new_history = update_last_history_review(
            state.get("action_history", []),
            review_status=status,
            review_reason=reason,
            review_ok=status in {"step_done", "task_done"},
            limit=action_limit,
        )
    else:
        new_history = []

    if status == "task_done":
        return {
            "done": True,
            "agent_done": True,
            "needs_review": False,
            "last_action": {"action": "done_task", "note": "review_task_done"},
            "action_history": new_history,
            "step_fails": 0,
            "recovery_hint": "",
            "last_review_response": out,
            "termination_reason": "review_task_done",
        }

    if status == "step_done":
        next_idx = idx + 1
        is_task_done = next_idx >= len(steps)
        update = Dict[str, Any] = {
            "plan_step_idx": next_idx,
            "done": is_task_done,
            "agent_done": is_task_done,
            "needs_review": False,
            "action_history": new_history,
            "step_fails": 0,
            "recovery_hint": "",
            "override_queue": [],
            "last_review_response": out,
        }
        if is_task_done:
            update["last_action"] = {
                "action": "done_task",
                "note": "all_plan_steps_done",
            }
            update["termination_reason"] = "all_plan_steps_done"
        return update

    # needs_retry / needs_recovery: keep the same plan_step_idx.
    step_fails = int(state.get("step_fails", 0) or 0) + 1
    update: Dict[str, Any] = {
        "plan_step_idx": idx,
        "needs_review": False,
        "action_history": new_history,
        "step_fails": step_fails,
        "recovery_hint": recovery_hint or reason,
        "last_review_response": out,
    }

    if isinstance(override_action, dict) and "action" in override_action:
        update["override_queue"] = [override_action]

    max_step_fails = int(getattr(cfg, "max_step_fails", 3) or 3)
    if step_fails >= max_step_fails:
        update["needs_replan"] = True
        update["need_replan"] = True

    return update
