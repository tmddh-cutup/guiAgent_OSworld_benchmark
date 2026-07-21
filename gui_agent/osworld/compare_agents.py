from __future__ import annotations

import os
import time
import uuid
from io import BytesIO
from types import SimpleNamespace
from typing import Any, Dict, Tuple

from PIL import Image

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

from gui_agent.config import AgentConfig
from gui_agent.graph_osworld_compare import (
    build_act_only_predict_graph,
    build_plan_act_predict_graph,
)
from gui_agent.osworld.terminal_osworld import (
    action_debug_string,
    action_to_osworld_pyautogui,
)

from gui_agent.utils.history_policy import apply_wait_streak_guard
from gui_agent.vlm.factory import load_vlm


def _get_arg(args: Any, name: str, default: Any = None) -> Any:
    """
    Read an argument from Namespace / SimpleNamespace / dict-like object.
    """
    if args is None:
        return default

    if isinstance(args, dict):
        return args.get(name, default)

    return getattr(args, name, default)


def _merge_args_kwargs(args: tuple[Any, ...], kwargs: Dict[str, Any]) -> SimpleNamespace:
    """
    OSWorld may instantiate the agent in either style:

    1. GUIAgentActOnlyOSWorld(args)
    2. GUIAgentActOnlyOSWorld(model_name=..., model_backend=..., ...)

    This helper normalizes both into one SimpleNamespace.
    """
    base: Dict[str, Any] = {}

    if args:
        first = args[0]
        if isinstance(first, dict):
            base.update(first)
        else:
            try:
                base.update(vars(first))
            except Exception:
                pass

    base.update(kwargs)
    return SimpleNamespace(**base)


def _ensure_tmp_dir(args: Any) -> str:
    tmp_dir = (
        _get_arg(args, "agent_tmp_dir", None)
        or _get_arg(args, "tmp_dir", None)
        or os.path.join(".", "results", "_multi_gui_agent_tmp")
    )
    os.makedirs(tmp_dir, exist_ok=True)
    return tmp_dir


def _to_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _to_int(value: Any, default: int) -> int:
    try:
        if value is None:
            return int(default)
        return int(value)
    except Exception:
        return int(default)


def _to_float(value: Any, default: float) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _obs_to_screenshot_path(obs: Any, tmp_dir: str) -> Tuple[str, int, int]:
    """
    Accept common OSWorld screenshot observation shapes and materialize to PNG.

    Supported shapes:
    - obs is a file path string
    - obs is PIL.Image.Image
    - obs is numpy.ndarray
    - obs is dict containing one of:
      screenshot, screenshot_path, image, image_path, path
    """
    screenshot = obs

    if isinstance(obs, dict):
        for key in ("screenshot", "screenshot_path", "image", "image_path", "path"):
            if key in obs and obs.get(key) is not None:
                screenshot = obs.get(key)
                break

    if isinstance(screenshot, str) and os.path.exists(screenshot):
        with Image.open(screenshot) as im:
            w, h = im.size
        return screenshot, w, h

    if isinstance(screenshot, Image.Image):
        img = screenshot.convert("RGB")
    
    elif isinstance(screenshot, (bytes, bytearray)):
        img = Image.open(BytesIO(screenshot)).convert("RGB")

    elif np is not None and isinstance(screenshot, np.ndarray):
        arr = screenshot

        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]

        if arr.dtype != "uint8":
            arr = arr.astype("uint8")

        img = Image.fromarray(arr).convert("RGB")

    else:
        raise ValueError(
            f"Unsupported OSWorld observation type: obs={type(obs)}, "
            f"screenshot={type(screenshot)}"
        )

    path = os.path.join(
        tmp_dir,
        f"osworld_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.png",
    )
    img.save(path)
    return path, img.size[0], img.size[1]


def _build_cfg(args: Any) -> Any:
    """
    Build config object.

    Prefer AgentConfig.from_env() so existing project config remains valid.
    Then override with OSWorld CLI args.
    """
    try:
        cfg = AgentConfig.from_env() if hasattr(AgentConfig, "from_env") else AgentConfig()
    except Exception:
        cfg = SimpleNamespace()

    model_name = (
        _get_arg(args, "model_name", None)
        or _get_arg(args, "model", None)
        or "qwen3-vl"
    )

    model_backend = _get_arg(args, "model_backend", "qwen3vl")
    model_path = _get_arg(args, "model_path", "Qwen/Qwen3-VL-8B-Instruct")
    max_tokens = _to_int(_get_arg(args, "max_tokens", None), 1500)
    agent_tmp_dir = (
        _get_arg(args, "agent_tmp_dir", None)
        or os.path.join(".", "results", "_multi_gui_agent_tmp")
    )

    history_arg = _get_arg(args, "history_n", None)
    legacy_history = _to_int(history_arg, getattr(cfg, "history_n", 3))

    action_history_arg = _get_arg(args, "action_history_n", None)
    if action_history_arg is None and history_arg is not None:
        # Preserve old --history_n behavior for textual action history only.
        action_history_n = legacy_history
    else:
        action_history_n = _to_int(
            action_history_arg,
            getattr(cfg, "action_history_n", legacy_history),
        )

    screenshot_history_n = _to_int(
        _get_arg(args, "screenshot_history_n", None),
        getattr(cfg, "screenshot_history_n", 1),
    )
    response_history_n = _to_int(
        _get_arg(args, "response_history_n", None),
        getattr(cfg, "response_history_n", 1),
    )
    wait_streak_limit = _to_int(
        _get_arg(args, "wait_streak_limit", None),
        getattr(cfg, "wait_streak_limit", 3),
    )
    wait_streak_ignore_fallbacks = _to_bool(
        _get_arg(args, "wait_streak_ignore_fallbacks", None),
        bool(getattr(cfg, "wait_streak_ignore_fallbacks", True)),
    )

    verbose = _to_bool(
        _get_arg(args, "verbose_agent", os.getenv("VERBOSE_AGENT", None)),
        _to_bool(
            os.getenv("VERBOSE", None),
            bool(getattr(cfg, "verbose", True)),
        ),
    )

    overrides = {
        "model": model_name,
        "model_name": model_name,
        "model_backend": model_backend,
        "model_path": model_path,
        "action_space": _get_arg(args, "action_space", "pyautogui"),
        "observation_type": _get_arg(args, "observation_type", "screenshot"),
        "max_step_fails": _to_int(
            _get_arg(args, "max_step_fails", None),
            getattr(cfg, "max_step_fails", 3),
        ),

        "history_n": legacy_history,
        "action_history_n": max(0, action_history_n),
        "screenshot_history_n": max(0, screenshot_history_n),
        "response_history_n": max(0, response_history_n),
        "wait_streak_limit": max(0, wait_streak_limit),
        "wait_streak_ignore_fallbacks": wait_streak_ignore_fallbacks,

        "coordinate_type": _get_arg(args, "coordinate_type", "relative"),
        "api_backend": _get_arg(args, "api_backend", "dashscope"),
        "enable_thinking": _to_bool(_get_arg(args, "enable_thinking", None), False),
        "thinking_budget": _to_int(_get_arg(args, "thinking_budget", None), 8192),
        "agent_tmp_dir": agent_tmp_dir,
        "tmp_dir": agent_tmp_dir,
        "verbose_agent": verbose,
        "verbose": verbose,
        "temperature": _to_float(_get_arg(args, "temperature", None), 0.0),
        "top_p": _to_float(_get_arg(args, "top_p", None), 0.9),
        "max_tokens": max_tokens,
        "actor_max_new_tokens": max_tokens,
        "planner_max_new_tokens": max_tokens,
        "reviewer_max_new_tokens": max_tokens,
    }

    for name, value in overrides.items():
        try:
            setattr(cfg, name, value)
        except Exception:
            pass

    return cfg


def _initial_state() -> Dict[str, Any]:
    return {
        "task": "",
        "instruction": "",
        "screenshot_path": "",
        "prev_screenshot_path": "",
        "img_w": 0,
        "img_h": 0,

        # OSWorld predict call counter and internal agent action counter.
        # env_step is the number of actions proposed by this agent, not OSWorld reward steps.
        "osworld_call": 0,
        "env_step": 0,

        # Plan-act only.
        "plan_step_idx": 0,
        "steps": [],
        "override_queue": [],
        "recovery_hint": "",
        "needs_review": False,
        "needs_replan": False,
        "need_replan": False,
        "step_fails": 0,

        # Common.
        "last_action": {},
        "action_history": [],
        "screenshot_history": [],
        "response_history": [],
        "last_response": "",

        "wait_streak": 0,
        "termination_reason": "",

        "done": False,
        "agent_done": False,
        "error": None,
    }


class _BaseGUIAgentOSWorld:
    mode = "base"

    def __init__(self, *args: Any, **kwargs: Any):
        self.args = _merge_args_kwargs(args, kwargs)
        self.cfg = _build_cfg(self.args)

        # OSWorld run.py may directly access these attributes.
        self.action_space = _get_arg(self.args, "action_space", "pyautogui")
        self.observation_type = _get_arg(self.args, "observation_type", "screenshot")
        self.model_name = (
            _get_arg(self.args, "model_name", None)
            or _get_arg(self.args, "model", None)
            or getattr(self.cfg, "model", "qwen3-vl")
        )
        self.model = self.model_name
        self.model_backend = _get_arg(self.args, "model_backend", getattr(self.cfg, "model_backend", "qwen3vl"))
        self.model_path = _get_arg(
            self.args,
            "model_path",
            getattr(self.cfg, "model_path", "Qwen/Qwen3-VL-8B-Instruct"),
        )

        self.tmp_dir = _ensure_tmp_dir(self.args)

        self.vlm = load_vlm(self.model_backend, self.model_path)

        self.call_count = 0
        self.state: Dict[str, Any] = _initial_state()

        self.graph = None

    def reset(self, *args: Any, **kwargs: Any) -> None:
        self.call_count = 0
        self.state = _initial_state()

    def _is_terminal(self) -> bool:
        return bool(self.state.get("done") or self.state.get("agent_done"))

    def _update_observation(self, instruction: str, obs: Any) -> None:
        previous_screenshot_path = str(self.state.get("screenshot_path", "") or "")
        screenshot_path, img_w, img_h = _obs_to_screenshot_path(obs, self.tmp_dir)

        self.state.update(
            {
                "task": instruction,
                "instruction": instruction,
                "prev_screenshot_path": previous_screenshot_path,
                "screenshot_path": screenshot_path,
                "img_w": img_w,
                "img_h": img_h,
                "osworld_call": self.call_count,
                "env_step": self.call_count,
                "error": None,
                "done": False,
                "agent_done": False,
            }
        )

    def _finalize_predict(self, out: Dict[str, Any]) -> Tuple[str, list[str]]:
        """
        Convert internal action dict into OSWorld pyautogui action string.

        Important:
        - This function does not execute the action.
        - OSWorld executes the returned pyautogui string.
        """
        if isinstance(out, dict):
            self.state.update(out)
        else:
            self.state["error"] = f"Graph returned non-dict state: {type(out)}"

        action = self.state.get("last_action") or {"action": "wait", "seconds": 1, "note": "empty_last_action_fallback",}

        if not isinstance(action, dict):
            action = {
                "action": "wait",
                "seconds": 1,
                "note": "invalid_last_action_fallback",
            }

        # A reviewer/actor terminal decision must be translated to OSWorld's
        # DONE sentinel, regardless of any stale previous action in state.
        if self._is_terminal():
            action = {
                "action": "done_task",
                "note": self.state.get("termination_reason") or "agent_done",
            }
            self.state["wait_streak"] = 0
        else:
            action, wait_streak, triggered = apply_wait_streak_guard(
                action,
                current_streak=int(self.state.get("wait_streak", 0) or 0),
                limit=int(getattr(self.cfg, "wait_streak_limit", 3) or 0),
                ignore_fallbacks=bool(
                    getattr(self.cfg, "wait_streak_ignore_fallbacks", True)
                ),
            )
            self.state["wait_streak"] = wait_streak
            if triggered:
                self.state["done"] = True
                self.state["agent_done"] = True
                self.state["termination_reason"] = "wait_streak_limit"

        self.state["last_action"] = action

        try:
            osworld_action = action_to_osworld_pyautogui(action)
            debug = action_debug_string(action)
        except Exception as e:
            self.state["error"] = f"{type(e).__name__}: {e}"
            action = {"action": "wait", "seconds": 1, "note": "terminal_conversion_fallback",}
            
            self.state["last_action"] = action
            osworld_action = action_to_osworld_pyautogui(action)
            debug = action_debug_string(action)

        steps = self.state.get("steps", [])
        step_total = len(steps) if isinstance(steps, list) else 0
        plan_step_idx = int(self.state.get("plan_step_idx", 0) or 0)

        current_goal = ""
        if isinstance(steps, list) and 0 <= plan_step_idx < len(steps) and isinstance(steps[plan_step_idx], dict):
            current_goal = str(steps[plan_step_idx].get("goal", ""))

        print(
            f"[{self.__class__.__name__}] mode={self.mode}, "
            f"call={self.call_count}, "
            f"env_step(agent)={self.state.get('env_step')}, "
            f"plan_step={plan_step_idx + 1 if step_total else 0}/{step_total}, "
            f"needs_review={self.state.get('needs_review')}, "
            f"needs_replan={self.state.get('needs_replan') or self.state.get('need_replan')}, "
            f"action_history_n={len(self.state.get('action_history', []) or [])}, "
            f"screenshot_history_n={len(self.state.get('screenshot_history', []) or [])}, "
            f"response_history_n={len(self.state.get('response_history', []) or [])}, "
            f"wait_streak={self.state.get('wait_streak')}, "
            f"termination_reason={self.state.get('termination_reason')!r}, "
            f"current_goal={current_goal!r}, "
            f"internal_action={action}, "
            f"osworld_action={osworld_action}, "
            f"error={self.state.get('error')}"
        )

        return debug, [osworld_action]

    def predict(self, instruction: str, obs: Any) -> Tuple[str, list[str]]:
        raise NotImplementedError


class GUIAgentActOnlyOSWorld(_BaseGUIAgentOSWorld):
    mode = "act_only"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.graph = build_act_only_predict_graph(self.cfg, self.vlm)

    def predict(self, instruction: str, obs: Any) -> Tuple[str, list[str]]:
        self.call_count += 1

        # Normally OSWorld exits immediately after receiving DONE. This sticky
        # branch protects custom runners that call predict once more.
        if self._is_terminal():
            return self._finalize_predict(
                {
                    "last_action": {
                        "action": "done_task",
                        "note": self.state.get("termination_reason") or "sticky_done",
                    }
                }
            )

        self._update_observation(instruction, obs)

        # act_only must not use plan/review state.
        self.state["steps"] = []
        self.state["plan_step_idx"] = 0
        self.state["step_fails"] = 0
        self.state["needs_review"] = False
        self.state["needs_replan"] = False
        self.state["need_replan"] = False
        self.state["override_queue"] = []
        self.state["recovery_hint"] = ""

        out = self.graph.invoke(
            self.state,
            config={"recursion_limit": 50},
        )

        return self._finalize_predict(out)


class GUIAgentPlanActOSWorld(_BaseGUIAgentOSWorld):
    mode = "plan_act"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.graph = build_plan_act_predict_graph(
            self.cfg,
            planner=self.vlm,
            actor=self.vlm,
            reviewer=self.vlm,
        )

    def predict(self, instruction: str, obs: Any) -> Tuple[str, list[str]]:
        self.call_count += 1

        if self._is_terminal():
            return self._finalize_predict(
                {
                    "last_action": {
                        "action": "done_task",
                        "note": self.state.get("termination_reason") or "sticky_done",
                    }
                }
            )

        self._update_observation(instruction, obs)

        self.state.setdefault("steps", [])
        self.state.setdefault("plan_step_idx", 0)
        self.state.setdefault("step_fails", 0)
        self.state.setdefault("override_queue", [])
        self.state.setdefault("recovery_hint", "")
        self.state.setdefault("needs_review", bool(self.state.get("last_action")))
        self.state.setdefault("needs_replan", False)
        self.state.setdefault("need_replan", False)

        # OSWorld calls predict() after it has executed the previously returned action.
        # Therefore, from the second call onward, review the previous action before
        # producing the next action. This is what makes the loop Plan -> Act ->
        # OSWorld execute -> Review(previous) -> Act rather than blind Act repetition.
        previous_action = self.state.get("last_action") or {}
        self.state["needs_review"] = bool(
            previous_action and previous_action.get("action") != "done_task"
        )

        out = self.graph.invoke(
            self.state,
            config={"recursion_limit": 100},
        )

        return self._finalize_predict(out)