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
from gui_agent.vlm.factory import load_vlm


def _get_arg(args: Any, name: str, default: Any = None) -> Any:
    if args is None:
        return default
    if isinstance(args, dict):
        return args.get(name, default)
    return getattr(args, name, default)


def _merge_args_kwargs(args: tuple[Any, ...], kwargs: Dict[str, Any]) -> SimpleNamespace:
    """Normalize Namespace, dict, and keyword-style agent construction."""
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
    """Materialize common OSWorld screenshot observation shapes to PNG."""
    screenshot = obs
    if isinstance(obs, dict):
        for key in (
            "screenshot",
            "screenshot_path",
            "image",
            "image_path",
            "path",
        ):
            if key in obs and obs.get(key) is not None:
                screenshot = obs.get(key)
                break

    if isinstance(screenshot, str) and os.path.exists(screenshot):
        with Image.open(screenshot) as image:
            width, height = image.size
        return screenshot, width, height

    if isinstance(screenshot, Image.Image):
        image = screenshot.convert("RGB")
    elif isinstance(screenshot, (bytes, bytearray)):
        image = Image.open(BytesIO(screenshot)).convert("RGB")
    elif np is not None and isinstance(screenshot, np.ndarray):
        array = screenshot
        if array.ndim == 3 and array.shape[2] == 4:
            array = array[:, :, :3]
        if array.dtype != "uint8":
            array = array.astype("uint8")
        image = Image.fromarray(array).convert("RGB")
    else:
        raise ValueError(
            f"Unsupported OSWorld observation type: obs={type(obs)}, "
            f"screenshot={type(screenshot)}"
        )

    path = os.path.join(
        tmp_dir,
        f"osworld_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.png",
    )
    image.save(path)
    return path, image.size[0], image.size[1]


def _build_cfg(args: Any) -> Any:
    """Build project config and apply OSWorld arguments without losing env vars."""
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
        "coordinate_type": _get_arg(args, "coordinate_type", "relative"),
        "api_backend": _get_arg(args, "api_backend", "dashscope"),
        "enable_thinking": _to_bool(
            _get_arg(args, "enable_thinking", None), False
        ),
        "thinking_budget": _to_int(
            _get_arg(args, "thinking_budget", None), 8192
        ),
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
        "osworld_call": 0,
        # env_step is incremented only by actor nodes. Do not overwrite it
        # from call_count, otherwise the visible step index drifts by +1.
        "env_step": 0,
        "plan_step_idx": 0,
        "steps": [],
        "override_queue": [],
        "recovery_hint": "",
        "needs_review": False,
        "needs_replan": False,
        "need_replan": False,
        "step_fails": 0,
        "last_action": {},
        "action_history": [],
        "screenshot_history": [],
        "response_history": [],
        "last_response": "",
        "done": False,
        "agent_done": False,
        "error": None,
    }


class _BaseGUIAgentOSWorld:
    mode = "base"

    def __init__(self, *args: Any, **kwargs: Any):
        self.args = _merge_args_kwargs(args, kwargs)
        self.cfg = _build_cfg(self.args)

        self.action_space = _get_arg(self.args, "action_space", "pyautogui")
        self.observation_type = _get_arg(
            self.args, "observation_type", "screenshot"
        )
        self.model_name = (
            _get_arg(self.args, "model_name", None)
            or _get_arg(self.args, "model", None)
            or getattr(self.cfg, "model", "qwen3-vl")
        )
        self.model = self.model_name
        self.model_backend = _get_arg(
            self.args,
            "model_backend",
            getattr(self.cfg, "model_backend", "qwen3vl"),
        )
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

    def _update_observation(self, instruction: str, obs: Any) -> None:
        previous_screenshot_path = str(
            self.state.get("screenshot_path", "") or ""
        )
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
                "error": None,
                "done": False,
                "agent_done": False,
            }
        )

    def _finalize_predict(self, out: Dict[str, Any]) -> Tuple[str, list[str]]:
        """Convert one internal action to an OSWorld action/control sentinel."""
        if isinstance(out, dict):
            self.state.update(out)
        else:
            self.state["error"] = f"Graph returned non-dict state: {type(out)}"

        action = self.state.get("last_action") or {
            "action": "wait",
            "seconds": 1,
            "note": "empty_last_action_fallback",
        }
        if not isinstance(action, dict):
            action = {
                "action": "wait",
                "seconds": 1,
                "note": "invalid_last_action_fallback",
            }

        self.state["last_action"] = action

        try:
            osworld_action = action_to_osworld_pyautogui(action)
            debug = action_debug_string(action)
        except Exception as exc:
            self.state["error"] = f"{type(exc).__name__}: {exc}"
            action = {
                "action": "wait",
                "seconds": 1,
                "note": "terminal_conversion_fallback",
            }
            self.state["last_action"] = action
            osworld_action = action_to_osworld_pyautogui(action)
            debug = action_debug_string(action)

        steps = self.state.get("steps", [])
        step_total = len(steps) if isinstance(steps, list) else 0
        plan_step_idx = int(self.state.get("plan_step_idx", 0) or 0)
        current_goal = ""
        if (
            isinstance(steps, list)
            and 0 <= plan_step_idx < len(steps)
            and isinstance(steps[plan_step_idx], dict)
        ):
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

        self._update_observation(instruction, obs)

        self.state["steps"] = []
        self.state["plan_step_idx"] = 0
        self.state["step_fails"] = 0
        self.state["needs_review"] = False
        self.state["needs_replan"] = False
        self.state["need_replan"] = False
        self.state["override_queue"] = []
        self.state["recovery_hint"] = ""

        out = self.graph.invoke(self.state, config={"recursion_limit": 50})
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

        self._update_observation(instruction, obs)

        self.state.setdefault("steps", [])
        self.state.setdefault("plan_step_idx", 0)
        self.state.setdefault("step_fails", 0)
        self.state.setdefault("override_queue", [])
        self.state.setdefault("recovery_hint", "")
        self.state.setdefault("needs_review", bool(self.state.get("last_action")))
        self.state.setdefault("needs_replan", False)
        self.state.setdefault("need_replan", False)

        # OSWorld calls predict() after env.step() executed the previous action.
        # Therefore this next call is the correct place to review the post-step
        # screenshot before producing another action.
        previous_action = self.state.get("last_action") or {}
        self.state["needs_review"] = bool(
            previous_action and previous_action.get("action") != "done_task"
        )

        out = self.graph.invoke(self.state, config={"recursion_limit": 100})
        return self._finalize_predict(out)
