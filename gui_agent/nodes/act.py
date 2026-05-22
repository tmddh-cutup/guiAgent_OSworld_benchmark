import re
from typing import Any, Dict, List
from urllib.parse import urlparse

from ..config import AgentConfig
from ..state import AgentState
from ..vlm.base import BaseVLM
from ..utils.json_extract import extract_json
from ..utils.task_config_utils import extract_osworld_task_context
from ..prompts import ACTOR_PROMPT


_DOMAIN_LIKE_RE = re.compile(r"^(?:www\.)?[a-z0-9.-]+\.[a-z]{2,}(?:[/?#][^\s]*)?$", re.IGNORECASE)
_PROTOCOL_RE = re.compile(r"https?://", re.IGNORECASE)


def _sanitize_empty_type_enter(action: Dict[str, Any]) -> Dict[str, Any]:
    if str(action.get("action", "")).strip() != "type":
        return action

    text = str(action.get("text", ""))
    if text == "" and bool(action.get("enter", False)):
        return {"action": "press", "key": "enter"}

    return action


def _expected_urls(state: AgentState) -> List[str]:
    ctx = extract_osworld_task_context(state.get("task_config", {}))
    return [str(url).strip() for url in ctx.get("expected_urls", []) if str(url).strip()]


def _looks_like_url_text(text: str, preferred_urls: List[str]) -> bool:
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


def _normalize_url_text(text: str, preferred_urls: List[str]) -> str:
    original = str(text or "").strip()
    raw = original
    if not raw:
        return raw

    normalized_preferred: List[str] = []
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


def _normalize_type_action(action: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
    action = _sanitize_empty_type_enter(action)
    if str(action.get("action", "")).strip() != "type":
        return action

    text = str(action.get("text", ""))
    preferred_urls = _expected_urls(state)
    if not _looks_like_url_text(text, preferred_urls):
        return action

    normalized = _normalize_url_text(text, preferred_urls)
    return {**action, "text": normalized}


def act(cfg: AgentConfig, vlm: BaseVLM, state: AgentState) -> Dict[str, Any]:
    oq = state.get("override_queue", [])
    if oq:
        action = oq[0]
        if isinstance(action, dict):
            original_action = action
            action = _normalize_type_action(action, state)
            if cfg.verbose and action != original_action:
                print(
                    f"[ACT] sanitized queued action: "
                    f"{original_action!r} -> {action!r}"
                )
        rest = oq[1:]
        if cfg.verbose:
            print("\n[ACT] using override_queue action:", action)
        return {"last_action": action, "override_queue": rest}

    steps = state.get("steps", [])
    idx = state.get("step_idx", 0)
    if idx >= len(steps):
        return {
            "last_action": {"action": "done_task", "note": "planned steps exhausted"},
            "agent_done": True,
            "need_final_check": True,
            "done": False,
        }

    step = steps[idx]
    total_steps = len(steps)
    step_num = idx + 1
    goal = step.get("goal", "")
    
    if cfg.verbose:
        print(f"\n[ACT] Step {step_num}/{total_steps}: {goal}")

    prompt = ACTOR_PROMPT.format(
        task=state["task"],
        goal=goal,
        img_w=state["img_w"],
        img_h=state["img_h"],
    )

    out = vlm.generate(state["screenshot_path"], prompt, max_new_tokens=cfg.actor_max_new_tokens)
    action = extract_json(out)
    if not isinstance(action, dict) or "action" not in action:
        raise ValueError(f"Actor returned invalid action. Output head:\n{out[:200]}")

    if isinstance(action, dict):
        original_action = action
        action = _normalize_type_action(action, state)
        if cfg.verbose and action != original_action:
            print(f"[ACT] sanitized action: {original_action!r} -> {action!r}")

    if cfg.verbose:
        print(f"[ACT] Step {step_num}/{total_steps} action:", action)

    return {"last_action": action}
