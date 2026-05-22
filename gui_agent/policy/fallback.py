from typing import Any, Dict, List, Optional

def build_override_queue(step: Dict[str, Any], step_fails: int) -> Optional[List[Dict[str, Any]]]:
 
    goal = (step.get("goal", "") or "").lower()

    # Example: open chrome fallback after 2 fails
    if step_fails >= 2 and "chrome" in goal and any(k in goal for k in ["open", "launch", "start"]):
        return [
            {"action": "press", "key": "win"},
            {"action": "type", "text": "chrome", "enter": True},
        ]

    return None
