from __future__ import annotations
from ..config import AgentConfig
from ..state import AgentState
from ..osworld.env_adapter import OSWorldEnvAdapter


# gui_agent/nodes/capture_osworld.py


from typing import Any, Dict


def capture_osworld(prefix: str, cfg: AgentConfig, state: AgentState, env_adapter: OSWorldEnvAdapter) -> Dict[str, Any]:
    meta = env_adapter.save_current_screenshot(prefix=prefix)

    return {
        "prev_screenshot_path": state.get("screenshot_path", ""),
        "screenshot_path": meta["path"],
        "img_w": meta["img_w"],
        "img_h": meta["img_h"],
        "iters": state.get("iters", 0) + 1,
        "env_done": env_adapter.is_done(),
        "env_reward": env_adapter.get_last_reward(),
        "env_info": env_adapter.get_last_info(),
    }
