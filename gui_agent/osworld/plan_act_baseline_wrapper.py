"""OSWorld predict/reset wrapper for the single-step plan-act baseline."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from gui_agent.config import AgentConfig
from gui_agent.nodes.act import act
from gui_agent.nodes.single_plan_osworld import single_plan_osworld
from gui_agent.osworld.action_adapter import to_osworld_pyautogui_action
from gui_agent.osworld.obs_adapter import save_osworld_screenshot
from gui_agent.vlm.factory import load_vlm


class GUIAgentPlanActBaselineOSWorld:
    """
    OSWorld-compatible wrapper.

    OSWorld itself executes the returned action. Therefore this wrapper performs:
      screenshot from obs -> one-step plan -> one action -> return action string

    On the next OSWorld call, the changed screenshot is passed again and the
    wrapper plans from scratch. It does not keep action history and does not run
    a review module.
    """

    def __init__(
        self,
        model_name: str = "gui-agent-plan-act-baseline",
        observation_type: str = "screenshot",
        action_space: str = "pyautogui",
        max_steps: int = 15,
        client_password: Optional[str] = None,
        model_backend: Optional[str] = None,
        model_path: Optional[str] = None,
        task_config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.model_name = model_name
        self.observation_type = observation_type
        self.action_space = action_space
        self.max_steps = max_steps
        self.client_password = client_password
        self.task_config = task_config or kwargs.get("task_config", {}) or {}
        self.kwargs = kwargs

        self.cfg = AgentConfig.from_env()

        model_backend = model_backend or kwargs.get("model_backend")
        model_path = model_path or kwargs.get("model_path")

        if model_backend:
            self.cfg.model_backend = model_backend

        if model_path:
            self.cfg.model_path = model_path
        
        if self.cfg.verbose:
            print("[GUIAgentPlanActBaselineOSWorld] model_backend:", self.cfg.model_backend)
            print("[GUIAgentPlanActBaselineOSWorld] model_path:", self.cfg.model_path)

        self.vlm = load_vlm(self.cfg.model_backend, self.cfg.model_path)
        self.planner = self.vlm
        self.actor = self.vlm

        self.pred_step = 0
        self.last_response = ""

    def reset(self, *args: Any, _logger: Any = None, **kwargs: Any) -> None:
        self.pred_step = 0
        self.last_response = ""
        if isinstance(kwargs.get("task_config"), dict):
            self.task_config = kwargs["task_config"]

    def predict(self, instruction: str, obs: Dict[str, Any], *args: Any, **kwargs: Any) -> Tuple[str, List[str]]:
        self.pred_step += 1

        screenshot_path, img_w, img_h = save_osworld_screenshot(
            obs,
            prefix=f"plan_act_baseline_{self.pred_step}",
        )

        state: Dict[str, Any] = self._make_state(
            instruction=instruction,
            screenshot_path=screenshot_path,
            img_w=img_w,
            img_h=img_h,
        )

        try:
            plan_update = single_plan_osworld(self.cfg, self.planner, state)
            state.update(plan_update)
        except Exception as e:
            response = f"[PLAN_ERROR] {type(e).__name__}: {e}"
            return response, ["time.sleep(1)"]

        if state.get("agent_done") or state.get("need_final_check") or state.get("done"):
            response = (
                f"step={self.pred_step}, planner_status=done, "
                f"reason={state.get('current_plan', {}).get('reason', '')}"
            )
            return response, ["time.sleep(1)"]

        try:
            act_update = act(self.cfg, self.actor, state)
            state.update(act_update)
        except Exception as e:
            response = f"[ACT_ERROR] {type(e).__name__}: {e}"
            return response, ["time.sleep(1)"]

        internal_action = state.get("last_action", {}) or {}
        osworld_action = to_osworld_pyautogui_action(internal_action)

        response = (
            f"step={self.pred_step}, "
            f"goal={state.get('current_plan', {}).get('goal', '')}, "
            f"internal_action={internal_action}, "
            f"osworld_action={osworld_action}"
        )
        self.last_response = response

        if self.cfg.verbose:
            print("[GUIAgentPlanActBaselineOSWorld]", response)

        return response, [osworld_action]

    def _make_state(
        self,
        instruction: str,
        screenshot_path: str,
        img_w: int,
        img_h: int,
    ) -> Dict[str, Any]:
        return {
            "task": instruction,
            "task_config": self.task_config,
            "screenshot_path": screenshot_path,
            "prev_screenshot_path": "",
            "img_w": img_w,
            "img_h": img_h,
            "steps": [],
            "step_idx": 0,
            "last_action": {},
            "override_queue": [],
            "last_obs": "",
            "iters": self.pred_step,
            "step_fails": 0,
            "done": False,
            "success": False,
            "agent_done": False,
            "need_final_check": False,
            "error": None,
            "replan_count": 0,
            "max_replans": 0,
            "action_repeat_key": "",
            "action_repeat_count": 0,
            "env_done": False,
            "env_reward": 0.0,
            "env_info": {},
        }
