"""해당 wrapper는 기존 plan.py, act.py, review.py를 그대로 사용. 

1.plan.py - screenshot과 task를 바탕으로 steps를 생성하고, step list를 state에 넣는 구조이다.
2.act.py - 현재 step goal을 보고 내부 action JSON을 생성하는 구조라 유지 가능.
3.review.py - 이전 action 이후의 새 screenshot을 보고 step 완료 여부를 판단하는 구조라
  wrapper 안에서 재사용할 수 있다.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from gui_agent.config import AgentConfig
from gui_agent.nodes.plan import plan
from gui_agent.nodes.act import act
from gui_agent.nodes.review import review
from gui_agent.osworld.action_adapter import to_osworld_pyautogui_action
from gui_agent.osworld.obs_adapter import save_osworld_screenshot
from gui_agent.vlm.factory import load_vlm


class GUIAgentOSWorld:
    """
    OSWorld-compatible wrapper for the existing gui_agent.

    This class keeps the main gui_agent workflow:
      plan -> act -> review

    But it does NOT directly execute actions.
    Instead, predict() returns OSWorld-compatible action strings.
    """

    def __init__(
        self,
        model_name: str = "gui-agent-qwen25vl",
        observation_type: str = "screenshot",
        action_space: str = "pyautogui",
        max_steps: int = 15,
        client_password: Optional[str] = None,
        model_path: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.model_name = model_name
        self.observation_type = observation_type
        self.max_steps = max_steps
        self.action_space = action_space
        self.client_password = client_password
        self.kwargs = kwargs

        self.cfg = AgentConfig.from_env()
        if model_path:
            self.cfg.model_path = model_path

        self.vlm = load_vlm(self.cfg.model_backend, self.cfg.model_path)

        self.planner = self.vlm
        self.actor = self.vlm
        self.reviewer = self.vlm

        self.state: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.pred_step = 0

    def reset(self, *args: Any, _logger: Any = None, **kwargs: Any) -> None:
        self.state = None
        self.history = []
        self.pred_step = 0

    def predict(self, instruction: str, obs: Dict[str, Any], *args: Any, **kwargs: Any) -> Tuple[str, List[str]]:
        """
        OSWorld calls this method every step.

        Returns:
          response: string for logging
          actions: list of OSWorld action strings
        """
        self.pred_step += 1

        screenshot_path, img_w, img_h = save_osworld_screenshot(
            obs,
            prefix=f"osworld_step_{self.pred_step}",
        )

        if self.state is None:
            self.state = self._make_initial_state(
                instruction=instruction,
                screenshot_path=screenshot_path,
                img_w=img_w,
                img_h=img_h,
            )

            plan_update = plan(self.cfg, self.planner, self.state)
            self.state.update(plan_update)

        else:
            self.state["screenshot_path"] = screenshot_path
            self.state["img_w"] = img_w
            self.state["img_h"] = img_h
            self.state["iters"] = self.state.get("iters", 0) + 1

            # Review previous action based on the new observation.
            if self.state.get("last_action"):
                try:
                    review_update = review(self.cfg, self.reviewer, self.state)
                    self.state.update(review_update)
                except Exception as e:
                    self.state["error"] = f"review_error: {type(e).__name__}: {e}"

        if self.state.get("error"):
            action = "pyautogui.sleep(1)"
            response = f"[ERROR] {self.state['error']}"
            return response, [action]

        if self.state.get("done"):
            # Do not claim OSWorld success here.
            # OSWorld evaluator will decide success.
            action = "pyautogui.sleep(1)"
            response = "[DONE_INTERNAL] gui_agent believes the task is complete."
            return response, [action]

        try:
            act_update = act(self.cfg, self.actor, self.state)
            self.state.update(act_update)
        except Exception as e:
            self.state["error"] = f"act_error: {type(e).__name__}: {e}"
            return self.state["error"], ["pyautogui.sleep(1)"]

        internal_action = self.state.get("last_action", {})
        osworld_action = to_osworld_pyautogui_action(internal_action)

        print("[GUIAgentOSWorld] predict called")
        print("[GUIAgentOSWorld] instruction:", instruction)
        print("[GUIAgentOSWorld] internal_action:", internal_action)
        print("[GUIAgentOSWorld] osworld_action:", osworld_action)

        self.history.append(
            {
                "step": self.pred_step,
                "instruction": instruction,
                "internal_action": internal_action,
                "osworld_action": osworld_action,
                "step_idx": self.state.get("step_idx"),
            }
        )

        response = (
            f"step={self.pred_step}, "
            f"step_idx={self.state.get('step_idx')}, "
            f"internal_action={internal_action}, "
            f"osworld_action={osworld_action}"
        )

        return response, [osworld_action]

    def _make_initial_state(
        self,
        instruction: str,
        screenshot_path: str,
        img_w: int,
        img_h: int,
    ) -> Dict[str, Any]:
        return {
            "task": instruction,
            "screenshot_path": screenshot_path,
            "img_w": img_w,
            "img_h": img_h,
            "steps": [],
            "step_idx": 0,
            "last_action": {},
            "override_queue": [],
            "last_obs": "",
            "iters": 0,
            "step_fails": 0,
            "done": False,
            "error": None,
        }