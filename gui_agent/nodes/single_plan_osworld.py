from __future__ import annotations

import re
from typing import Any, Dict

from ..config import AgentConfig
from ..prompts import SINGLE_STEP_OSWORLD_PLANNER_PROMPT
from ..state import AgentState
from ..utils.json_extract import extract_json
from ..utils.task_config_utils import extract_osworld_task_context
from ..vlm.base import BaseVLM
from .single_plan import _normalize_single_plan, _plan_to_single_step

_DONE_STATUSES = {"done", "done_task", "complete", "completed", "success"}


def _normalize_url_for_prompt(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return raw
    if not re.match(r"^https?://", raw, re.IGNORECASE):
        raw = f"https://{raw.lstrip('/')}"
    return re.sub(r"^http://", "https://", raw, flags=re.IGNORECASE)


def _build_osworld_single_plan_context(state: AgentState) -> str:
    task_config = state.get("task_config", {}) or {}
    ctx = extract_osworld_task_context(task_config)

    lines = [state["task"]]

    if ctx.get("evaluator_summary"):
        lines.append("")
        lines.append("[OSWorld evaluator target]")
        lines.append(str(ctx["evaluator_summary"]))

    expected_urls = [
        _normalize_url_for_prompt(url)
        for url in ctx.get("expected_urls", [])
        if str(url).strip()
    ]
    if expected_urls:
        lines.append("")
        lines.append("[OSWorld URL rule]")
        lines.append("If a browser URL is needed, navigate directly to one of these exact normalized URLs:")
        for url in expected_urls:
            lines.append(f"- {url}")
        lines.append("Do not duplicate http:// or https://.")

    return "\n".join(lines).strip()


def single_plan_osworld(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    """
    OSWorld variant of single_plan().

    It generates exactly one current-screen goal and injects evaluator context
    when a full OSWorld task_config is available.
    """
    if cfg.verbose:
        print("\n[SINGLE_PLAN_OSWORLD] Generating one current-screen plan")
        print("[SINGLE_PLAN_OSWORLD] MAIN TASK:", state["task"])
        print("[SINGLE_PLAN_OSWORLD] Screenshot size:", state["img_w"], "x", state["img_h"])
        print(
            f"[SINGLE_PLAN_OSWORLD] env_done={state.get('env_done')} "
            f"env_reward={state.get('env_reward')}"
        )

    task_for_prompt = _build_osworld_single_plan_context(state)
    prompt = SINGLE_STEP_OSWORLD_PLANNER_PROMPT.format(
        task=task_for_prompt,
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
        print("[SINGLE_PLAN_OSWORLD] status:", plan["status"])
        print("[SINGLE_PLAN_OSWORLD] goal:", plan["goal"])
        if plan.get("expected_result"):
            print("[SINGLE_PLAN_OSWORLD] expected:", plan["expected_result"])
        if plan.get("reason"):
            print("[SINGLE_PLAN_OSWORLD] reason:", plan["reason"])

    if plan["status"] == "done":
        return {
            "current_plan": plan,
            "steps": [],
            "step_idx": 0,
            "step_fails": 0,
            "last_action": {"action": "done_task", "note": plan.get("reason", "planner says task is complete")},
            "override_queue": [],
            "last_obs": "planner_done",
            "done": False,
            "success": False,
            "agent_done": True,
            "need_final_check": True,
            "action_repeat_key": "",
            "action_repeat_count": 0,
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
        "success": False,
        "agent_done": False,
        "need_final_check": False,
        "action_repeat_key": "",
        "action_repeat_count": 0,
        "error": None,
    }
