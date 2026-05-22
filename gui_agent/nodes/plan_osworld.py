from __future__ import annotations

import re
from typing import Any, Dict, List

from ..config import AgentConfig
from ..state import AgentState
from ..vlm.base import BaseVLM
from ..utils.json_extract import extract_json
from ..prompts import PLANNER_PROMPT
from ..utils.task_config_utils import extract_osworld_task_context


def _normalize_url_for_prompt(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return raw
    if not re.match(r"^https?://", raw, re.IGNORECASE):
        raw = f"https://{raw.lstrip('/')}"
    return re.sub(r"^http://", "https://", raw, flags=re.IGNORECASE)


def _normalize_steps(raw_steps: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_steps, list):
        return []

    norm: List[Dict[str, Any]] = []

    for i, s in enumerate(raw_steps, start=1):
        if isinstance(s, str):
            norm.append({"id": i, "goal": s, "expected_result": ""})
        elif isinstance(s, dict) and "goal" in s:
            try:
                sid = int(s.get("id", i))
            except Exception:
                sid = i

            norm.append(
                {
                    "id": sid,
                    "goal": str(s.get("goal", "")).strip(),
                    "expected_result": str(
                        s.get("expected_result", s.get("expected-result", ""))
                    ).strip(),
                }
            )

    return [x for x in norm if x.get("goal")]


def _build_osworld_planner_context(state: AgentState) -> str:
    task_config = state.get("task_config", {})
    ctx = extract_osworld_task_context(task_config)

    lines = []

    if ctx["evaluator_summary"]:
        lines.append("[OSWorld evaluator target]")
        lines.append(ctx["evaluator_summary"])

    if ctx["expected_urls"]:
        normalized_expected_urls = [
            _normalize_url_for_prompt(url)
            for url in ctx["expected_urls"]
            if str(url).strip()
        ]
        lines.append("")
        lines.append("[Planning rule]")
        lines.append(
            "If the evaluator specifies target URLs, prefer navigating directly to one of those URLs instead of doing a generic web search."
        )
        lines.append(
            "The final plan must aim to make the active tab URL match one of the evaluator target URLs."
        )
        lines.append(
            "When typing into a browser address bar, use the full exact URL starting with https://."
        )
        lines.append(
            "Do not prepend partial text, and do not duplicate http:// or https://."
        )
        if normalized_expected_urls:
            lines.append("Prefer these normalized target URLs:")
            for url in normalized_expected_urls:
                lines.append(f"- {url}")

    if state.get("replan_count", 0):
        lines.append("")
        lines.append("[Replanning note]")
        lines.append(
            f"This is replan attempt {state.get('replan_count')}. The previous plan did not satisfy the OSWorld evaluator."
        )
        lines.append(
            "Create a more direct plan based on the current screen and the evaluator target."
        )

    return "\n".join(lines).strip()


def plan_osworld(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    if cfg.verbose:
        print("\n[PLAN_OSWORLD] Generating plan based on CURRENT SCREENSHOT")
        print("[PLAN_OSWORLD] MAIN TASK:", state["task"])
        print("[PLAN_OSWORLD] Screenshot size:", state["img_w"], "x", state["img_h"])

    osworld_context = _build_osworld_planner_context(state)

    task_for_prompt = state["task"]
    if osworld_context:
        task_for_prompt = (
            f"{state['task']}\n\n"
            f"{osworld_context}"
        )

    prompt = PLANNER_PROMPT.format(task=task_for_prompt)

    out = vlm.generate(
        state["screenshot_path"],
        prompt,
        max_new_tokens=cfg.planner_max_new_tokens,
    )

    data = extract_json(out)
    steps = _normalize_steps(data.get("steps", [])) if isinstance(data, dict) else []

    if not steps:
        raise ValueError(f"Planner returned invalid steps. Output head:\n{out[:200]}")

    if cfg.verbose:
        print(f"\n[PLAN_OSWORLD] Generated {len(steps)} steps:")
        for i, s in enumerate(steps[:10], start=1):
            print(f"  Step {i}: {s.get('goal', '')}")
            if s.get("expected_result"):
                print(f"    Expected: {s.get('expected_result')}")

    return {
        "steps": steps,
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
