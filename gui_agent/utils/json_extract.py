import ast
import json
from typing import Any

def extract_json(text: str) -> Any:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`").strip()
        if t.lower().startswith("json"):
            t = t[4:].strip()

    start = None
    for i, ch in enumerate(t):
        if ch in "{[":
            start = i
            break
    if start is None:
        raise ValueError(f"No JSON start found. Output head:\n{t[:200]}")

    stack = []
    in_str = False
    esc = False

    for j in range(start, len(t)):
        ch = t[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                continue
            top = stack.pop()
            if (top == "{" and ch != "}") or (top == "[" and ch != "]"):
                raise ValueError("Mismatched JSON brackets.")
            if not stack:
                blob = t[start : j + 1]
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    # Fallback: python-literal style dict/list (single quotes etc.)
                    # This matches the robustness behavior used in gui_agent_langgraph_local_v2.py.
                    try:
                        obj = ast.literal_eval(blob)
                    except Exception as e:
                        raise ValueError(
                            "Failed to parse model output as JSON or python-literal.\n"
                            f"Raw blob head:\n{blob[:200]}\nError: {type(e).__name__}: {e}"
                        )
                    if isinstance(obj, (dict, list, str, int, float, bool)) or obj is None:
                        return obj
                    raise ValueError(f"Unsupported parsed type: {type(obj)}")

    raise ValueError("Unclosed JSON in model output.")
