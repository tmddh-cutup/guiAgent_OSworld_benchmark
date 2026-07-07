from __future__ import annotations

import json
from typing import Any, Dict, List


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def get_history_limit(cfg: Any, default: int = 4) -> int:
    """Return the number of recent history records passed to the VLM."""
    try:
        return int(getattr(cfg, "history_n", default) or default)
    except Exception:
        return default


def compact_action(action: Any) -> Dict[str, Any]:
    """
    Keep only action fields useful for prompt history/debugging.

    This prevents oversized or irrelevant model/action metadata from being
    repeatedly injected into the VLM prompt.
    """
    a = _safe_dict(action)

    keys = [
        "action",
        "key",
        "keys",
        "text",
        "enter",
        "x",
        "y",
        "button",
        "clicks",
        "x1",
        "y1",
        "x2",
        "y2",
        "duration",
        "seconds",
        "note",
    ]

    return {k: a[k] for k in keys if k in a}


def action_key(action: Any) -> str:
    """
    Stable action signature used for repetition detection.
    """
    try:
        return json.dumps(compact_action(action), sort_keys=True, ensure_ascii=True)
    except Exception:
        return str(action)


def trim_history(history: Any, limit: int) -> List[Dict[str, Any]]:
    """
    Keep valid dict records only, then return the most recent `limit` items.
    If limit <= 0, return all cleaned records.
    """
    if not isinstance(history, list):
        return []

    cleaned = [h for h in history if isinstance(h, dict)]

    if limit <= 0:
        return cleaned

    return cleaned[-limit:]


def append_action_history(
    history: Any,
    record: Dict[str, Any] | None = None,
    *,
    env_step: int | None = None,
    mode: str | None = None,
    action: Dict[str, Any] | None = None,
    task: str | None = None,
    plan_step_idx: int | None = None,
    plan_step_total: int | None = None,
    goal: str | None = None,
    expected_result: str | None = None,
    review_status: str | None = None,
    review_reason: str | None = None,
    review_ok: bool | None = None,
    observation: str | None = None,
    step_fails: int | None = None,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """
    Append one action-history record.

    Supports both styles:

    1) Old style:
        append_action_history(history, record, limit=20)

    2) New structured style:
        append_action_history(
            history,
            env_step=1,
            mode="act_only",
            action={...},
            task="...",
            limit=20,
        )
    """
    base = [h for h in history if isinstance(h, dict)] if isinstance(history, list) else []

    if record is not None:
        clean_record = dict(record)
    else:
        clean_record = {}

    if env_step is not None:
        clean_record["env_step"] = env_step
        # Backward-compatible alias for old format_action_history output.
        clean_record.setdefault("step", env_step)

    if mode is not None:
        clean_record["mode"] = mode

    if action is not None:
        clean_record["action"] = action

    if task:
        clean_record["task"] = task

    if plan_step_idx is not None:
        clean_record["plan_step_idx"] = plan_step_idx

    if plan_step_total is not None:
        clean_record["plan_step_total"] = plan_step_total

    if goal:
        clean_record["goal"] = goal
        # Backward-compatible alias.
        clean_record.setdefault("plan_step_goal", goal)

    if expected_result:
        clean_record["expected_result"] = expected_result

    if review_status:
        clean_record["review_status"] = review_status

    if review_reason:
        clean_record["review_reason"] = review_reason

    if review_ok is not None:
        clean_record["review_ok"] = review_ok

    if observation:
        clean_record["observation"] = observation

    if step_fails is not None:
        clean_record["step_fails"] = step_fails

    clean_record["action"] = compact_action(clean_record.get("action", {}))

    base.append(clean_record)

    return trim_history(base, limit)


def update_last_history_review(
    history: Any,
    *,
    review_status: str,
    review_reason: str = "",
    review_ok: bool | None = None,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """
    Update the most recent action history record with review result.

    This is mainly for plan_act:
    action 생성 시 history에 먼저 append하고,
    다음 predict에서 review한 뒤 마지막 action record에 review 결과를 붙인다.
    """
    base = [h for h in history if isinstance(h, dict)] if isinstance(history, list) else []

    if not base:
        return base

    last = dict(base[-1])
    last["review_status"] = review_status

    if review_reason:
        last["review_reason"] = review_reason

    if review_ok is not None:
        last["review_ok"] = review_ok

    base[-1] = last

    return trim_history(base, limit)


def format_history_for_prompt(history: Any, limit: int = 4) -> str:
    """
    Compact JSON string for direct prompt injection.

    Recommended for act_only and plan generation because it preserves
    structured information such as review_status/review_reason.
    """
    recent = trim_history(history, limit)

    if not recent:
        return "[]"

    return json.dumps(recent, ensure_ascii=False, indent=2)


def format_action_history(history: Any, limit: int = 4) -> str:
    """
    Human-readable action history for prompt/debugging.

    This is useful when the prompt should be concise and readable instead of
    raw JSON.
    """
    recent = trim_history(history, max(1, int(limit)))

    if not recent:
        return "No previous actions."

    rows: List[str] = []

    for item in recent:
        step = item.get("env_step", item.get("step", "?"))
        mode = item.get("mode", "?")
        plan_idx = item.get("plan_step_idx", "?")
        plan_total = item.get("plan_step_total", "?")

        goal = str(
            item.get("goal", item.get("plan_step_goal", ""))
        ).strip()

        expected = str(item.get("expected_result", "")).strip()
        action = compact_action(item.get("action", {}))

        review_status = str(item.get("review_status", "")).strip()
        review_reason = str(item.get("review_reason", "")).strip()
        review_ok = item.get("review_ok", None)

        obs = str(item.get("observation", "")).strip()
        fail = item.get("step_fails", 0)

        row = (
            f"- env_step={step}, mode={mode}, "
            f"plan_step={plan_idx}/{plan_total}, fails={fail}, "
            f"goal={goal!r}, expected={expected!r}, "
            f"action={action}"
        )

        if review_status:
            row += f", review_status={review_status!r}"

        if review_ok is not None:
            row += f", review_ok={review_ok}"

        if review_reason:
            row += f", review_reason={review_reason!r}"

        if obs:
            row += f", obs={obs!r}"

        rows.append(row)

    return "\n".join(rows) if rows else "No previous actions."


def last_action_repetition_count(history: Any, action: Any | None = None) -> int:
    """
    Count how many times the same action appears consecutively from the end.

    Useful for detecting repeated click/type/wait loops.
    """
    cleaned = trim_history(history, limit=0)

    if not cleaned:
        return 0

    if action is None:
        action = cleaned[-1].get("action", {})

    target = action_key(action)

    count = 0
    for item in reversed(cleaned):
        if action_key(item.get("action", {})) != target:
            break
        count += 1

    return count


def forbidden_recent_actions(history: Any, limit: int = 3) -> str:
    """
    Return recent actions as a prompt hint to discourage immediate repetition.
    """
    recent = trim_history(history, max(1, int(limit)))

    if not recent:
        return "None."

    actions = [
        compact_action(h.get("action", {}))
        for h in recent
        if isinstance(h, dict)
    ]

    if not actions:
        return "None."

    return "\n".join(f"- {a}" for a in actions)