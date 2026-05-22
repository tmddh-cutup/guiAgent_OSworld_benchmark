from typing import Any, Dict
from ..config import AgentConfig
from ..state import AgentState
from ..utils.coord import map_img_xy_to_screen
from ..tools import primitives as T

def execute(cfg: AgentConfig, state: AgentState) -> Dict[str, Any]:
    a = state.get("last_action", {})
    act = a.get("action", "")

    try:
        obs = ""
        auto_wait_needed = False
        
        if act == "press":
            key = str(a.get("key", "enter"))
            obs = T.press(key)
            # Windows key or Enter after typing often needs UI to respond
            if key.lower() in ["win", "enter"]:
                auto_wait_needed = True

        elif act == "hotkey":
            obs = T.hotkey(list(a.get("keys", [])))
            # Hotkeys often trigger UI changes
            auto_wait_needed = True

        elif act == "type":
            obs = T.type_text(str(a.get("text", "")), enter=bool(a.get("enter", False)))
            # Typing in search boxes may need time for suggestions to appear
            if not a.get("enter", False):
                auto_wait_needed = True

        elif act == "click":
            x = int(a["x"]); y = int(a["y"])
            button = str(a.get("button", "left"))
            clicks = int(a.get("clicks", 1))
            sx, sy = map_img_xy_to_screen(x, y, state["img_w"], state["img_h"])
            obs = T.click(sx, sy, button=button, clicks=clicks)
            # Clicks need time for UI to update, especially for calculator buttons
            auto_wait_needed = True

        elif act == "scroll":
            obs = T.scroll(int(a.get("clicks", -300)))

        elif act == "drag":
            x1 = int(a["x1"]); y1 = int(a["y1"])
            x2 = int(a["x2"]); y2 = int(a["y2"])
            dur = float(a.get("duration", 0.25))
            sx1, sy1 = map_img_xy_to_screen(x1, y1, state["img_w"], state["img_h"])
            sx2, sy2 = map_img_xy_to_screen(x2, y2, state["img_w"], state["img_h"])
            obs = T.drag(sx1, sy1, sx2, sy2, duration=dur)
            auto_wait_needed = True

        elif act == "wait":
            obs = T.wait(float(a.get("seconds", 0.6)))

        elif act == "done_step":
            obs = "done_step"

        elif act == "done_task":
            obs = "done_task"
            
        elif act == "double_click":
            x = int(a["x"]); y = int(a["y"])
            sx, sy = map_img_xy_to_screen(x, y, state["img_w"], state["img_h"])
            obs = T.click(sx, sy, button="left", clicks=2)
            auto_wait_needed = True
        else:
            obs = f"unknown_action({act})"

        # Add automatic small wait after actions that typically need UI response
        # This ensures screenshots capture the updated state
        if auto_wait_needed:
            import time
            time.sleep(0.3)  # Small buffer for UI to update before next screenshot

        if cfg.verbose:
            print("[EXEC]", obs)

        return {"last_obs": obs, "done": (act == "done_task"), "error": None}

    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
