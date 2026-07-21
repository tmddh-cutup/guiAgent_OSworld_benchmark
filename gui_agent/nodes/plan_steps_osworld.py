from __future__ import annotations

from typing import Any, Dict, List

from ..config import AgentConfig
from ..state import AgentState
from ..utils.action_history import format_history_for_prompt
from ..utils.history_policy import get_history_limits
from ..utils.json_extract import extract_json
from ..vlm.base import BaseVLM
from ..prompts import OSWORLD_PLAN_STEPS_PROMPT


def _normalize_steps(raw_steps: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_steps, list):
        return []

    steps: List[Dict[str, Any]] = []
    for i, step in enumerate(raw_steps, start=1):
        if isinstance(step, str):
            goal = step.strip()
            expected = goal
            sid = i
        elif isinstance(step, dict):
            goal = str(step.get("goal", "")).strip()
            expected = str(
                step.get("expected_result")
                or step.get("expected")
                or step.get("success_condition")
                or goal
            ).strip()
            try:
                sid = int(step.get("id", i))
            except Exception:
                sid = i
        else:
            continue

        if goal:
            steps.append({"id": sid, "goal": goal, "expected_result": expected or goal})

    return steps


def plan_steps_osworld(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    """Generate or regenerate task-level plan steps for PLAN-ACT mode.

    Planning is called only when there is no usable plan or when review marks
    the current plan unusable. Recent action/review history is injected so
    replanning can avoid actions that already failed.
    """
    has_steps = bool(state.get("steps"))
    needs_replan = bool(state.get("needs_replan", False) or state.get("need_replan", False))

    if has_steps and not needs_replan:
        if getattr(cfg, "verbose", False) or getattr(cfg, "verbose_agent", False):
            steps = state.get("steps", [])
            idx = int(state.get("plan_step_idx", 0) or 0)
            print("\n[PLAN_STEPS_OSWORLD] reuse existing plan")
            print(f"plan_step={idx + 1 if steps else 0}/{len(steps) if isinstance(steps, list) else 0}")
            if isinstance(steps, list) and 0 <= idx < len(steps):
                print("current goal:", steps[idx].get("goal", ""))
        return {}

    action_limit = get_history_limits(cfg, default_action=3).action
    action_history = (
        format_history_for_prompt(state.get("action_history", []), action_limit)
        if action_limit > 0
        else "[]"
    )

    prompt = OSWORLD_PLAN_STEPS_PROMPT.format(
        task=state.get("task", ""),
        img_w=state.get("img_w", 0),
        img_h=state.get("img_h", 0),
        action_history=action_history,
    )

    if getattr(cfg, "verbose", False) or getattr(cfg, "verbose_agent", False):
        print("\n[PLAN_STEPS_OSWORLD] generating plan")
        print("reason:", "replan_requested" if needs_replan else "no_existing_plan")
        print("action_history_n:", action_limit)
        print("action_history:", action_history)

    out = vlm.generate(
        state["screenshot_path"],
        prompt,
        max_new_tokens=getattr(cfg, "planner_max_new_tokens", getattr(cfg, "max_tokens", 1500)),
    )
    data = extract_json(out)
    steps = _normalize_steps(data.get("steps", [])) if isinstance(data, dict) else []
    if not steps:
        raise ValueError(f"Planner returned invalid steps. Output head:\n{out[:300]}")

    if getattr(cfg, "verbose", False) or getattr(cfg, "verbose_agent", False):
        print(f"[PLAN_STEPS_OSWORLD] generated {len(steps)} plan steps")
        for i, s in enumerate(steps, start=1):
            print(f"  {i}. {s.get('goal')}")
            print(f"     expected: {s.get('expected_result')}")

    return {
        "steps": steps,
        "plan_step_idx": 0,
        "step_fails": 0,
        "recovery_hint": "",
        "override_queue": [],
        "needs_review": False,
        "needs_replan": False,
        "need_replan": False,
        "done": False,
        "agent_done": "False",
        "error": None,
        "last_plan_response": out,
    }
