from typing import Any, Dict
from ..config import AgentConfig
from ..state import AgentState
from ..utils.screenshot import capture_screenshot_unique

def capture(prefix: str, cfg: AgentConfig, state: AgentState) -> Dict[str, Any]:
    meta = capture_screenshot_unique(cfg.tmp_dir, prefix=prefix, retries=cfg.screenshot_retries)
    return {
        "screenshot_path": meta["path"],
        "img_w": meta["img_w"],
        "img_h": meta["img_h"],
        "iters": state.get("iters", 0) + 1,
    }
