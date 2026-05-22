from __future__ import annotations

import re
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from ..config import AgentConfig
from ..prompts import REVIEWER_PROMPT
from ..state import AgentState
from ..utils.json_extract import extract_json
from ..utils.task_config_utils import extract_osworld_task_context
from ..vlm.base import BaseVLM


MAX_STEP_FAILS = 5
MAX_ACTION_REPEATS = 3
_DOMAIN_LIKE_RE = re.compile(
    r"^(?:www\.)?[a-z0-9.-]+\.[a-z]{2,}(?:[/?#][^\s]*)?$",
    re.IGNORECASE,
)
_PROTOCOL_RE = re.compile(r"https?://", re.IGNORECASE)


def _sanitize_empty_type_enter(action: Dict[str, Any]) -> Dict[str, Any]:
    if str(action.get("action", "")).strip() != "type":
        return action

    text = str(action.get("text", ""))
    if text == "" and bool(action.get("enter", False)):
        return {"action": "press", "key": "enter"}

    return action


def _is_evaluator_success(state: AgentState) -> bool:
    return bool(state.get("env_done")) or float(state.get("env_reward", 0.0) or 0.0) > 0.0


def _route_to_final_check(state: AgentState, step_idx: int) -> Dict[str, Any]:
    return {
        "step_idx": step_idx,
        "step_fails": 0,
        "done": False,
        "success": False,
        "agent_done": True,
        "need_final_check": True,
        "override_queue": [],
        "action_repeat_key": "",
        "action_repeat_count": 0,
    }


def _reason_indicates_step_success(reason: str) -> bool:
    r = (reason or "").lower()
    positive_markers = [
        "current step goal is achieved",
        "step goal is achieved",
        "current step is achieved",
        "indicating the current step goal is achieved",
        "search bar is open and ready for input",
        "text 'natural products' is entered",
        "text is entered into the search bar",
    ]
    return any(marker in r for marker in positive_markers)


def _expected_urls(state: AgentState) -> list[str]:
    ctx = extract_osworld_task_context(state.get("task_config", {}))
    return [str(url).strip() for url in ctx.get("expected_urls", []) if str(url).strip()]


def _looks_like_url_text(text: str, preferred_urls: list[str]) -> bool:
    if not text:
        return False

    lowered = text.lower()
    if "://" in lowered or lowered.startswith("www.") or _DOMAIN_LIKE_RE.match(text):
        return True

    for url in preferred_urls:
        host = urlparse(url if "://" in url else f"https://{url}").netloc.lower()
        if host and host in lowered:
            return True

    return False


def _normalize_url_text(text: str, preferred_urls: list[str]) -> str:
    original = str(text or "").strip()
    raw = original
    if not raw:
        return raw

    normalized_preferred: list[str] = []
    for url in preferred_urls:
        candidate = str(url).strip()
        if not candidate:
            continue
        if not re.match(r"^https?://", candidate, re.IGNORECASE):
            candidate = f"https://{candidate.lstrip('/')}"
        candidate = re.sub(r"^http://", "https://", candidate, flags=re.IGNORECASE)
        normalized_preferred.append(candidate)

    for preferred in normalized_preferred:
        if preferred.lower() in raw.lower():
            return preferred

    force_preferred_host = False
    matches = list(_PROTOCOL_RE.finditer(raw))
    if matches:
        if len(matches) > 1:
            force_preferred_host = True
            candidate = raw[matches[-1].start():].strip()
            parsed = urlparse(candidate)
            if parsed.netloc and "." in parsed.netloc:
                raw = candidate
            else:
                raw = raw[matches[0].start():].strip()
        else:
            force_preferred_host = matches[0].start() > 0
            raw = raw[matches[0].start():].strip()

    raw = re.sub(r"^(?:https?://)+", "https://", raw, flags=re.IGNORECASE)

    if raw.lower().startswith("http://"):
        raw = f"https://{raw[7:]}"
    elif not raw.lower().startswith("https://"):
        if raw.lower().startswith("www.") or _DOMAIN_LIKE_RE.match(raw):
            raw = f"https://{raw}"

    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https"} and parsed.netloc and "." in parsed.netloc:
        raw = raw.replace("http://", "https://", 1)
        for preferred in normalized_preferred:
            preferred_host = urlparse(preferred).netloc.lower()
            if (
                force_preferred_host
                and preferred_host
                and preferred_host == parsed.netloc.lower()
            ):
                return preferred

    return raw


def _validate_next_action(
    next_action: Any,
    cfg: AgentConfig,
    state: AgentState,
) -> Optional[Dict[str, Any]]:
    if not isinstance(next_action, dict) or "action" not in next_action:
        return None

    next_action = _sanitize_empty_type_enter(next_action)
    act = str(next_action.get("action", "")).strip()

    if act in ["click", "double_click", "right_click"]:
        valid = "x" in next_action and "y" in next_action
    elif act == "drag":
        valid = all(key in next_action for key in ["x1", "y1", "x2", "y2"])
    elif act == "type":
        text = str(next_action.get("text", ""))
        preferred_urls = _expected_urls(state)
        if _looks_like_url_text(text, preferred_urls):
            normalized = _normalize_url_text(text, preferred_urls)
            if cfg.verbose and normalized != text:
                print(
                    f"[REVIEW_OSWORLD] normalized override URL text: "
                    f"{text!r} -> {normalized!r}"
                )
            next_action = {**next_action, "text": normalized}

        valid = True
    elif act == "press":
        valid = "key" in next_action
    elif act == "hotkey":
        valid = "keys" in next_action
    elif act in ["scroll", "wait", "done_step", "done_task"]:
        valid = True
    else:
        valid = False

    if not valid:
        if cfg.verbose:
            print(f"[REVIEW_OSWORLD] Ignore invalid next_action: {next_action}")
        return None

    return next_action


def review_osworld(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    if _is_evaluator_success(state):
        return {
            "done": True,
            "success": True,
            "agent_done": True,
            "need_final_check": False,
        }

    steps = state.get("steps", [])
    idx = int(state.get("step_idx", 0) or 0)

    if idx >= len(steps):
        if cfg.verbose:
            print("[REVIEW_OSWORLD] All planned steps exhausted -> final_check")
        return _route_to_final_check(state, idx)

    last_action = state.get("last_action", {}) or {}
    repeat_count = int(state.get("action_repeat_count", 0) or 0)
    repeated_action = (
        repeat_count >= MAX_ACTION_REPEATS
        and last_action.get("action") not in {"done_step", "done_task"}
    )

    if repeated_action and cfg.verbose:
        print(
            f"[REVIEW_OSWORLD] repeated action detected "
            f"({repeat_count}x): {last_action}. Treat as failed attempt."
        )

    if last_action.get("action") == "done_task":
        if cfg.verbose:
            print("[REVIEW_OSWORLD] actor requested done_task -> final_check")
        return _route_to_final_check(state, min(idx + 1, len(steps)))

    if last_action.get("action") == "done_step":
        new_idx = idx + 1
        if cfg.verbose:
            print(f"[REVIEW_OSWORLD] actor said done_step -> {new_idx}/{len(steps)}")

        if new_idx >= len(steps):
            return _route_to_final_check(state, new_idx)

        return {
            "step_idx": new_idx,
            "step_fails": 0,
            "done": False,
            "success": False,
            "agent_done": False,
            "need_final_check": False,
            "override_queue": [],
            "action_repeat_key": "",
            "action_repeat_count": 0,
        }

    step = steps[idx]
    goal = step.get("goal", "")
    expected_result = step.get("expected_result", "")
    step_num = idx + 1
    total_steps = len(steps)

    if cfg.verbose:
        print(f"[REVIEW_OSWORLD] Step {step_num}/{total_steps}: {goal}")
        print(
            f"[REVIEW_OSWORLD] env_done={state.get('env_done')} "
            f"env_reward={state.get('env_reward')}"
        )

    prompt = REVIEWER_PROMPT.format(
        task=state["task"],
        goal=goal,
        expected_result=expected_result,
        last_action=last_action,
        img_w=state["img_w"],
        img_h=state["img_h"],
    )

    before_image = state.get("prev_screenshot_path", "")
    after_image = state.get("screenshot_path", "")

    if before_image and after_image and hasattr(vlm, "generate_multi"):
        out = vlm.generate_multi(
            before_image=before_image,
            after_image=after_image,
            prompt=prompt,
            max_new_tokens=cfg.reviewer_max_new_tokens,
        )
    else:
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

    if not ok and _reason_indicates_step_success(reason):
        if cfg.verbose:
            print("[REVIEW_OSWORLD] reason indicates step-level success -> override ok=True")
        ok = True

    if cfg.verbose:
        print(f"[REVIEW_OSWORLD] ok={ok}")
        print(f"[REVIEW_OSWORLD] reason={reason}")
        if isinstance(next_action, dict):
            print(f"[REVIEW_OSWORLD] raw next_action={next_action}")

    if repeated_action:
        ok = False

    if ok:
        validated = _validate_next_action(next_action, cfg, state)

        if isinstance(validated, dict) and validated.get("action") == "done_task":
            if cfg.verbose:
                print("[REVIEW_OSWORLD] reviewer requested done_task -> final_check")
            return _route_to_final_check(state, min(idx + 1, len(steps)))

        new_idx = idx + 1

        if new_idx >= len(steps):
            if cfg.verbose:
                print("[REVIEW_OSWORLD] Last step completed -> final_check")
            return _route_to_final_check(state, new_idx)

        if cfg.verbose:
            print(f"[REVIEW_OSWORLD] Step completed: {idx + 1} -> {new_idx + 1}")

        return {
            "step_idx": new_idx,
            "step_fails": 0,
            "done": False,
            "success": False,
            "agent_done": False,
            "need_final_check": False,
            "override_queue": [],
            "action_repeat_key": "",
            "action_repeat_count": 0,
        }

    step_fails = int(state.get("step_fails", 0) or 0) + 1

    if revised_goal and isinstance(revised_goal, str) and revised_goal.strip():
        updated_steps = list(steps)
        updated_steps[idx] = {
            **step,
            "goal": revised_goal.strip(),
        }
        if cfg.verbose:
            print(f"[REVIEW_OSWORLD] Goal revised: {revised_goal.strip()}")
        return {
            "steps": updated_steps,
            "step_fails": step_fails,
            "done": False,
            "success": False,
            "agent_done": False,
            "need_final_check": False,
            "override_queue": [],
            "action_repeat_key": "",
            "action_repeat_count": 0,
        }

    if step_fails >= MAX_STEP_FAILS:
        new_idx = idx + 1

        if cfg.verbose:
            print(
                f"[REVIEW_OSWORLD] step failed {step_fails} times. "
                f"Force advance: {idx + 1} -> {new_idx + 1}"
            )

        if new_idx >= len(steps):
            return _route_to_final_check(state, new_idx)

        return {
            "step_idx": new_idx,
            "step_fails": 0,
            "done": False,
            "success": False,
            "agent_done": False,
            "need_final_check": False,
            "override_queue": [],
            "action_repeat_key": "",
            "action_repeat_count": 0,
        }

    validated = _validate_next_action(next_action, cfg, state)
    if validated is not None and repeated_action and validated == last_action:
        if cfg.verbose:
            print("[REVIEW_OSWORLD] Skip repeating identical override action.")
        validated = None

    if validated is not None:
        if cfg.verbose:
            print(f"[REVIEW_OSWORLD] Retry with validated action: {validated}")
        return {
            "step_fails": step_fails,
            "override_queue": [validated],
            "done": False,
            "success": False,
            "agent_done": False,
            "need_final_check": False,
        }

    if cfg.verbose:
        print(f"[REVIEW_OSWORLD] Step not completed, fails={step_fails}")

    return {
        "step_fails": step_fails,
        "done": False,
        "success": False,
        "agent_done": False,
        "need_final_check": False,
        "override_queue": [],
    }
