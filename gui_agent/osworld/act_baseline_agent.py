from __future__ import annotations

import json
import os
import traceback
import re

from typing import Any, Dict, List, Optional, Tuple

from gui_agent.config import AgentConfig
from gui_agent.osworld.action_adapter import to_osworld_pyautogui_action
from gui_agent.osworld.obs_adapter import save_osworld_screenshot
from gui_agent.prompts import BASELINE_ACTOR_PROMPT
from gui_agent.utils.json_extract import extract_json
from gui_agent.vlm.factory import load_vlm



class GUIAgentOSWorldActBaseline:
    """OSWorld-compatible screenshot-only action baseline.

    OSWorld controls execution. This agent only maps the current screenshot
    and the main task into one pyautogui action string per predict() call.

    No plan, no review, no action history, and no internal execution are used.
    """

    def __init__(
        self,
        model_name: str = "gui-agent-qwen3vl-act-baseline",
        observation_type: str = "screenshot",
        action_space: str = "pyautogui",
        max_steps: int = 15,
        client_password: Optional[str] = None,
        model_backend: Optional[str] = None,
        model_path: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.model_name = model_name
        self.observation_type = observation_type
        self.action_space = action_space
        self.max_steps = max_steps
        self.client_password = client_password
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
        self.pred_step = 0

        self.debug_dir = os.environ.get(
            "ACT_BASELINE_DEBUG_DIR",
            "./results/_act_baseline_debug",
        )
        os.makedirs(self.debug_dir, exist_ok=True)
        self.debug_jsonl = os.path.join(self.debug_dir, "act_baseline_trace.jsonl")

    def reset(self, *args: Any, _logger: Any = None, **kwargs: Any) -> None:
        self.pred_step = 0
    
    def parse_action_with_repair(self, raw: str) -> Dict[str, Any]:
        """
        Parse Qwen action JSON with small repairs for common malformed outputs.
        """
        try:
            data = extract_json(raw)
        except Exception:
            repaired = raw.strip()

            # Case: {"action":"click","x":700,148}
            # Repair to: {"action":"click","x":700,"y":148}
            repaired = re.sub(
                r'("x"\s*:\s*-?\d+)\s*,\s*(-?\d+)\s*([}\]])',
                r'\1, "y": \2\3',
                repaired,
            )

            # Case: {"action":"double_click","x":700,148}
            repaired = re.sub(
                r'("x"\s*:\s*-?\d+)\s*,\s*(-?\d+)\s*(,|\})',
                r'\1, "y": \2\3',
                repaired,
            )

            data = extract_json(repaired)

        if isinstance(data, list) and data:
            data = data[0]

        if isinstance(data, dict) and "actions" in data:
            actions = data.get("actions")
            if isinstance(actions, list) and actions:
                data = actions[0]

        if not isinstance(data, dict):
            raise ValueError(f"Parsed action is not dict: {type(data)}")

        if "action_type" in data and "action" not in data:
            data["action"] = data["action_type"]

        if "action" not in data:
            raise ValueError(f"Parsed action has no action key: {data}")

        return data

    def _normalize_model_action(self, data: Any) -> Dict[str, Any]:
        """
        Make model output more tolerant.

        Accept:
          {"action": "..."}
          {"action_type": "..."}
          [{"action": "..."}]
          {"actions": [{"action": "..."}]}
        """
        if isinstance(data, list) and data:
            data = data[0]

        if isinstance(data, dict) and "actions" in data:
            actions = data.get("actions")
            if isinstance(actions, list) and actions:
                data = actions[0]

        if not isinstance(data, dict):
            raise ValueError(f"Parsed model output is not dict: {type(data)}")

        if "action" not in data and "action_type" in data:
            data["action"] = data["action_type"]

        if "action" not in data:
            raise ValueError(f"Parsed action has no 'action' key: {data}")

        act = str(data["action"]).strip()

        if act in {"click", "double_click"}:
            if "x" not in data or "y" not in data:
                raise ValueError(f"{act} action requires x and y: {data}")
            data["x"] = int(data["x"])
            data["y"] = int(data["y"])

        if act == "type":
            data["text"] = str(data.get("text", ""))

        if act == "wait":
            data["seconds"] = float(data.get("seconds", 1.0))

        return data

    def _write_debug(self, record: Dict[str, Any]) -> None:
        with open(self.debug_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def predict(
        self,
        instruction: str,
        obs: Dict[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[str, List[str]]:
        """Return exactly one OSWorld pyautogui action string.

        Inputs used by the VLM:
          - instruction/main task
          - current screenshot from obs
          - screenshot width/height

        Inputs intentionally NOT used:
          - previous screenshots
          - previous actions
          - planner steps
          - reviewer verdicts
        """
        self.pred_step += 1

        screenshot_path, img_w, img_h = save_osworld_screenshot(
            obs,
            prefix=f"act_baseline_step_{self.pred_step}",
        )

        prompt = BASELINE_ACTOR_PROMPT.format(
            task=instruction,
            img_w=img_w,
            img_h=img_h,
        )

        raw = ""
        parsed = None
        internal_action: Dict[str, Any]
        error = None

        try:
            raw = self.vlm.generate(
                screenshot_path,
                prompt,
                max_new_tokens=self.cfg.actor_max_new_tokens,
            )
            internal_action = self.parse_action_with_repair(raw)
            parsed = internal_action

        
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            internal_action = {"action": "wait", "seconds": 1.0}

            if os.environ.get("ACT_BASELINE_RAISE_ON_ERROR", "0") == "1":
                raise

        osworld_action = to_osworld_pyautogui_action(internal_action)

        record = {
            "step": self.pred_step,
            "instruction": instruction,
            "screenshot_path": screenshot_path,
            "image_size": [img_w, img_h],
            "raw_output_head": raw[:1000] if raw else "",
            "parsed": parsed,
            "internal_action": internal_action,
            "osworld_action": osworld_action,
            "error": error,
            "traceback": traceback.format_exc() if error else None,
        }
        self._write_debug(record)

        print("\n[ACT_BASELINE]")
        print("step:", self.pred_step)
        print("screenshot:", screenshot_path)
        print("raw_output_head:", raw[:500] if raw else "")
        print("parsed:", parsed)
        print("internal_action:", internal_action)
        print("osworld_action:", osworld_action)
        print("error:", error)

        response = (
            f"mode=act_baseline_screenshot_only, step={self.pred_step}, "
            f"internal_action={internal_action}, osworld_action={osworld_action}"
            f"error={error}"
        )
        return response, [osworld_action]