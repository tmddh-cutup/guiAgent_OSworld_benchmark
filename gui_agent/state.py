from typing import Any, Dict, List, Optional, TypedDict

class AgentState(TypedDict):
    task: str
    task_config: Dict[str, Any]

    screenshot_path: str
    prev_screenshot_path: str
    img_w: int
    img_h: int

    steps: List[Dict[str, Any]]
    step_idx: int

    # Single-writer: ONLY act node writes last_action
    last_action: Dict[str, Any]

    # reviewer writes override_queue; act consumes one-by-one
    override_queue: List[Dict[str, Any]]

    last_obs: str
    iters: int
    step_fails: int

    done: bool
    success: bool
    agent_done: bool
    need_final_check: bool
    error: Optional[str]
    replan_count: int
    max_replans: int
    action_repeat_key: str
    action_repeat_count: int

    # OSWorld state
    env_done: bool
    env_reward: float
    env_info: dict
