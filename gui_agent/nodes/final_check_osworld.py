from __future__ import annotations

import time
from typing import Any, Dict

from ..config import AgentConfig
from ..state import AgentState


def _is_evaluator_success(state: AgentState) -> bool:
    return bool(state.get("env_done")) or float(state.get("env_reward", 0.0) or 0.0) > 0.0


def _parse_step_result(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict):
        return {
            "env_done": bool(result.get("env_done", result.get("done", False))),
            "env_reward": float(result.get("env_reward", result.get("reward", 0.0)) or 0.0),
            "env_info": result.get("env_info", result.get("info", {})) or {},
            "last_obs": result.get("last_obs", "final_check"),
        }

    try:
        obs, reward, done, info = result
        return {
            "env_done": bool(done),
            "env_reward": float(reward or 0.0),
            "env_info": info or {},
            "last_obs": "final_check",
        }
    except Exception:
        return {
            "env_done": False,
            "env_reward": 0.0,
            "env_info": {"raw_result": str(result)},
            "last_obs": "final_check_unknown_result",
        }


def final_check_osworld(
    cfg: AgentConfig,
    state: AgentState,
    env_adapter,
) -> Dict[str, Any]:
    """
    OSWorld 공식 evaluator 기준 최종 확인 node.

    성공:
    - env_done=True 또는 env_reward>0

    실패:
    - env_reward=0이면 현재 화면 기준으로 replan
    - replan_count가 max_replans 이상이면 실패 종료
    """

    replan_count = int(state.get("replan_count", 0) or 0)
    max_replans = int(state.get("max_replans", 3) or 3)

    if cfg.verbose:
        print("\n[FINAL_CHECK_OSWORLD]")
        print(f"[FINAL_CHECK_OSWORLD] replan_count={replan_count}/{max_replans}")
        print(f"[FINAL_CHECK_OSWORLD] before env_done={state.get('env_done')}")
        print(f"[FINAL_CHECK_OSWORLD] before env_reward={state.get('env_reward')}")

    if _is_evaluator_success(state):
        if cfg.verbose:
            print("[FINAL_CHECK_OSWORLD] evaluator already satisfied before no-op check")
        return {
            "done": True,
            "success": True,
            "agent_done": True,
            "need_final_check": False,
            "error": None,
            "env_done": bool(state.get("env_done")),
            "env_reward": float(state.get("env_reward", 0.0) or 0.0),
            "env_info": state.get("env_info", {}) or {},
            "last_obs": state.get("last_obs", "final_check"),
        }

    time.sleep(1.0)

    try:
        result = env_adapter.step({"action_type": "wait", "seconds": 1.0})
    except Exception as e:
        return {
            "done": True,
            "success": False,
            "agent_done": True,
            "need_final_check": False,
            "error": f"final_check env.step failed: {type(e).__name__}: {e}",
        }

    parsed = _parse_step_result(result)
    env_done = parsed["env_done"]
    env_reward = parsed["env_reward"]

    if cfg.verbose:
        print(f"[FINAL_CHECK_OSWORLD] after env_done={env_done}")
        print(f"[FINAL_CHECK_OSWORLD] after env_reward={env_reward}")

    if env_done or env_reward > 0.0:
        return {
            **parsed,
            "done": True,
            "success": True,
            "agent_done": True,
            "need_final_check": False,
            "error": None,
        }

    if replan_count >= max_replans:
        return {
            **parsed,
            "done": True,
            "success": False,
            "agent_done": True,
            "need_final_check": False,
            "error": "OSWorld evaluator not satisfied after max replans.",
        }

    if cfg.verbose:
        print("[FINAL_CHECK_OSWORLD] evaluator failed -> replan from current screen")

    return {
        **parsed,
        "done": False,
        "success": False,
        "agent_done": False,
        "need_final_check": False,
        "replan_count": replan_count + 1,

        # 현재 화면 기준으로 plan을 다시 만들기 위한 초기화
        "steps": [],
        "step_idx": 0,
        "step_fails": 0,
        "last_action": {},
        "override_queue": [],
        "action_repeat_key": "",
        "action_repeat_count": 0,
        "last_obs": "final_check_failed_replan",
        "error": None,
    }
