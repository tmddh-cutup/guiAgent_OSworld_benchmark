from typing import Any, Dict, List
from ..config import AgentConfig
from ..state import AgentState
from ..vlm.base import BaseVLM
from ..utils.json_extract import extract_json
from ..prompts import PLANNER_PROMPT

def _normalize_steps(raw_steps: Any) -> List[Dict[str, Any]]:
    """
    v2 behavior:
    - Accept steps as list[str] or list[dict] with "goal"
    - Normalize into list[{"id": int, "goal": str}]
    """
    if not isinstance(raw_steps, list):
        return []

    norm: List[Dict[str, Any]] = []
    for i, s in enumerate(raw_steps, start=1):
        if isinstance(s, str):
            norm.append({"id": i, "goal": s})
        elif isinstance(s, dict) and "goal" in s:
            try:
                sid = int(s.get("id", i))
            except Exception:
                sid = i
            goal = str(s.get("goal", "")).strip()
            expected_result = str(s.get("expected_result", "")).strip()

            norm.append({"id": sid, "goal": goal, "expected_result": expected_result,})
    return [x for x in norm if x.get("goal")]

def plan(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    if cfg.verbose:
        print("\n[PLAN] Generating plan based on CURRENT SCREENSHOT")
        print("MAIN TASK:", state["task"])
        print("Screenshot size:", state["img_w"], "x", state["img_h"])
    
    prompt = PLANNER_PROMPT.format(task=state["task"])
    out = vlm.generate(state["screenshot_path"], prompt, max_new_tokens=cfg.planner_max_new_tokens)
    data = extract_json(out)

    steps = _normalize_steps(data.get("steps", [])) if isinstance(data, dict) else []
    if not steps:
        raise ValueError(f"Planner returned invalid steps. Output head:\n{out[:200]}")

    if cfg.verbose:
        print(f"\n[PLAN] Generated {len(steps)} steps based on current screenshot:")
        for i, s in enumerate(steps[:10], start=1):
            print(f"  Step {i}: {s.get('goal', '')}")

    return {
        "steps": steps,
        "step_idx": 0,
        "step_fails": 0,
        "last_action": {},
        "override_queue": [],
        "last_obs": "",
        "done": False,
        "error": None,
    }
