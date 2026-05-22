from typing import Any, Dict
from ..config import AgentConfig
from ..state import AgentState
from ..vlm.base import BaseVLM
from ..utils.json_extract import extract_json
from ..prompts import REVIEWER_PROMPT


def review(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    if state.get("done"):
        return {"done": True}

    steps = state.get("steps", [])
    idx = state.get("step_idx", 0)
    if idx >= len(steps):
        return {"done": True}

    if state.get("last_action", {}).get("action") == "done_step":
        new_idx = idx + 1
        if cfg.verbose:
            print(f"[REVIEW] actor said done_step -> step+1 (now step {new_idx}/{len(steps)})")
        if new_idx >= len(steps):
            if cfg.verbose:
                print("[REVIEW] All steps completed! Task finished.")
            return {"step_idx": new_idx, "step_fails": 0, "done": True}
        return {"step_idx": new_idx, "step_fails": 0}

    step = steps[idx]
    goal = step.get("goal", "")
    total_steps = len(steps)
    step_num = idx + 1
    expected_result = step.get("expected_result", "")

    if cfg.verbose:
        print(f"[REVIEW] Step {step_num}/{total_steps}: {goal}")

    prompt = REVIEWER_PROMPT.format(
        task=state["task"],
        goal=goal,
        expected_result=expected_result,
        last_action=state.get("last_action", {}),
        img_w=state["img_w"],
        img_h=state["img_h"],
    )

    before_image = state.get("prev_screenshot_path", "")
    after_image = state.get("screenshot_path", "")

    if before_image and after_image:
        out = vlm.generate_multi(
            before_image=before_image,
            after_image=after_image,
            prompt=prompt,
            max_new_tokens=cfg.reviewer_max_new_tokens,
        )
    else: # fallback을 넣는 이유: 첫 review나 예외 상황에서는 prev_screenshot_path가 비어 있을 수 있기 때문
        out = vlm.generate(
            after_image,
            prompt,
            max_new_tokens=cfg.reviewer_max_new_tokens,
        )
    verdict = extract_json(out)

    ok = bool(verdict.get("ok", False)) if isinstance(verdict, dict) else False
    reason = (verdict.get("reason", "") if isinstance(verdict, dict) else "").strip()
    next_action = verdict.get("next_action", None) if isinstance(verdict, dict) else None
    revised_goal = verdict.get("revised_goal", None) if isinstance(verdict, dict) else None

    if cfg.verbose:
        print(f"[REVIEW] ok={ok}")
        print(f"[REVIEW] reason={reason}")
        if isinstance(next_action, dict):
            print(f"[REVIEW] raw next_action={next_action}")

    if ok:
        if isinstance(next_action, dict) and next_action.get("action") == "done_task":
            if cfg.verbose:
                print("[REVIEW] Main task completed")
            return {"done": True, "step_idx": idx + 1, "step_fails": 0}

        new_idx = idx + 1
        if new_idx >= len(steps):
            if cfg.verbose:
                print("[REVIEW] All steps completed by agent review, checking OSWorld evaluator state")
            return {
                "step_idx": new_idx,
                "step_fails": 0,
                "done": bool(state.get("env_done", False)),
                "agent_done": True,
            }

        if cfg.verbose:
            print(f"[REVIEW] Step {step_num} completed -> Step {new_idx}")
        return {"step_idx": new_idx, "step_fails": 0}

    step_fails = state.get("step_fails", 0) + 1
    if step_fails >= 5:
        idx += 1

    if revised_goal and isinstance(revised_goal, str) and revised_goal.strip():
        updated_steps = steps.copy()
        updated_steps[idx] = {"id": step.get("id", idx + 1), "goal": revised_goal.strip()}
        if cfg.verbose:
            print(f"[REVIEW] Goal revised: '{revised_goal.strip()}'")
        return {"steps": updated_steps, "step_fails": step_fails}

    # reviewer next_action 검증
    if isinstance(next_action, dict) and "action" in next_action:
        act = str(next_action.get("action", "")).strip()

        # 좌표 필수 액션들
        if act in ["click", "double_click", "right_click"]:
            if "x" in next_action and "y" in next_action:
                if cfg.verbose:
                    print(f"[REVIEW] Retry with validated action: {next_action}")
                return {"step_fails": step_fails, "override_queue": [next_action]}
            else:
                if cfg.verbose:
                    print(f"[REVIEW] Ignore incomplete click-like next_action: {next_action}")

        elif act == "drag":
            required = ["x1", "y1", "x2", "y2"]
            if all(k in next_action for k in required):
                if cfg.verbose:
                    print(f"[REVIEW] Retry with validated action: {next_action}")
                return {"step_fails": step_fails, "override_queue": [next_action]}
            else:
                if cfg.verbose:
                    print(f"[REVIEW] Ignore incomplete drag next_action: {next_action}")

        # 텍스트/키 기반 액션들
        elif act == "type":
            if "text" in next_action:
                if cfg.verbose:
                    print(f"[REVIEW] Retry with validated action: {next_action}")
                return {"step_fails": step_fails, "override_queue": [next_action]}
            else:
                if cfg.verbose:
                    print(f"[REVIEW] Ignore incomplete type next_action: {next_action}")

        elif act == "press":
            if "key" in next_action:
                if cfg.verbose:
                    print(f"[REVIEW] Retry with validated action: {next_action}")
                return {"step_fails": step_fails, "override_queue": [next_action]}
            else:
                if cfg.verbose:
                    print(f"[REVIEW] Ignore incomplete press next_action: {next_action}")

        elif act == "hotkey":
            if "keys" in next_action:
                if cfg.verbose:
                    print(f"[REVIEW] Retry with validated action: {next_action}")
                return {"step_fails": step_fails, "override_queue": [next_action]}
            else:
                if cfg.verbose:
                    print(f"[REVIEW] Ignore incomplete hotkey next_action: {next_action}")

        elif act in ["scroll", "wait", "done_step", "done_task"]:
            if cfg.verbose:
                print(f"[REVIEW] Retry with validated action: {next_action}")
            return {"step_fails": step_fails, "override_queue": [next_action]}

        else:
            if cfg.verbose:
                print(f"[REVIEW] Ignore unsupported next_action: {next_action}")

    if cfg.verbose:
        print(f"[REVIEW] Step not completed, fails={step_fails}")

    return {"step_fails": step_fails}