from __future__ import annotations
from ..config import AgentConfig
from ..state import AgentState
from ..osworld.env_adapter import OSWorldEnvAdapter
from ..osworld.action_adapter import OSWorldActionAdapter

# gui_agent/nodes/execute_osworld.py


from typing import Any, Dict
import json


def _action_repeat_state(state: AgentState, action: Dict[str, Any]) -> Dict[str, Any]:
    try:
        repeat_key = json.dumps(action, sort_keys=True, ensure_ascii=True)
    except TypeError:
        repeat_key = str(action)

    prev_key = str(state.get("action_repeat_key", "") or "")
    prev_count = int(state.get("action_repeat_count", 0) or 0)
    repeat_count = prev_count + 1 if repeat_key == prev_key else 1

    return {
        "action_repeat_key": repeat_key,
        "action_repeat_count": repeat_count,
    }


def execute_osworld(
    cfg: AgentConfig,
    state: AgentState,
    env_adapter: OSWorldEnvAdapter,
    action_adapter: OSWorldActionAdapter,
) -> Dict[str, Any]:
    a = state.get("last_action", {})
    act = a.get("action", "")

    prev_screenshot_path = state.get("screenshot_path")
    repeat_state = _action_repeat_state(state, a)

    try:
        if act == "done_task":
            if cfg.verbose:
                print("[EXEC_OSWORLD] actor declared done_task")
            return {
                "prev_screenshot_path": prev_screenshot_path,
                "last_obs": "done_task",
                "done": False,
                "success": False,
                "agent_done": True,
                "need_final_check": True,
                "error": None,
                "env_done": env_adapter.is_done(),
                "env_reward": env_adapter.get_last_reward(),
                **repeat_state,
            }

        if act == "done_step":
            if cfg.verbose:
                print("[EXEC_OSWORLD] actor declared done_step")
            return {
                "prev_screenshot_path": prev_screenshot_path,
                "last_obs": "done_step",
                "done": False,
                "success": False,
                "error": None,
                "env_done": env_adapter.is_done(),
                "env_reward": env_adapter.get_last_reward(),
                **repeat_state,
            }

        env_action = action_adapter.to_env_action(a)

        if cfg.verbose:
            print("[EXEC_OSWORLD] env_action:", env_action)
        
        if cfg.verbose:
            print("[EXEC_OSWORLD] raw last_action:", a)

        # action 확인을 위한 디버그 문구 추가
        if cfg.verbose:
            print("[EXEC_OSWORLD] raw last_action:", a)
            print("[EXEC_OSWORLD] env_action:", env_action)
            print("[EXEC_OSWORLD] env_action keys:", list(env_action.keys()))

        step_out = env_adapter.step(env_action)

        if cfg.verbose:
            print("[EXEC_OSWORLD] step_out keys:", list(step_out.keys()))
            print("[EXEC_OSWORLD] reward:", step_out.get("reward"))
            print("[EXEC_OSWORLD] done:", step_out.get("done"))
            print("[EXEC_OSWORLD] info:", step_out.get("info"))

        obs_text = f"env_step(reward={step_out['reward']}, done={step_out['done']})"

        return {
            "prev_screenshot_path": prev_screenshot_path,
            "last_obs": obs_text,
            "done": False,
            "success": False,
            "error": None,
            "env_done": bool(step_out["done"]),
            "env_reward": float(step_out["reward"]),
            "env_info": step_out.get("info"),
            **repeat_state,
        }

    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
