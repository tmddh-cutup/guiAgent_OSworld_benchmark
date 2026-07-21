from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    task: str
    task_config: Dict[str, Any]

    screenshot_path: str
    prev_screenshot_path: str
    img_w: int
    img_h: int

    steps: List[Dict[str, Any]]
    step_idx: int
    plan_step_idx: int

    last_action: Dict[str, Any]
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
    needs_review: bool
    needs_replan: bool
    need_replan: bool
    recovery_hint: str
    last_review_response: str
    last_review_reason: str
    force_strategy_change: bool

    action_repeat_key: str
    action_repeat_count: int

    env_done: bool
    env_reward: float
    env_info: Dict[str, Any]
    instruction: str
    osworld_call: int
    env_step: int

    screenshot_history: List[str]
    response_history: List[str]
    last_response: str
    action_history: List[Dict[str, Any]]

    current_plan: Dict[str, Any]
    current_action_plan: Dict[str, Any]
