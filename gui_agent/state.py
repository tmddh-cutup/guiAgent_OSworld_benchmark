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
    plan_step_idx: int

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
    env_info: Dict[str, Any]

    # OSWorld predict-wrapper state.
    # These keys are required by graph_osworld_compare.py. LangGraph only
    # propagates keys declared in the State schema, so omitting them causes
    # symptoms such as review always seeing needs_review=False, env_step being
    # reset inside actor, and screenshot/response history staying at length 1.
    instruction: str
    osworld_call: int
    env_step: int

    # Plan-Act OSWorld state
    plan_step_idx: int
    needs_review: bool
    needs_replan: bool
    recovery_hint: str
    last_review_response: str

    # Qwen3-style prompt history state
    screenshot_history: List[str]
    response_history: List[str]
    last_response: str

    # comparison-agent state
    action_history: List[Dict[str, Any]]
    current_plan: Dict[str, Any]
    current_action_plan: Dict[str, Any]
    need_replan: bool
    force_strategy_change: bool
    last_review_reason: str

    # Consecutive clean wait actions and the reason for terminal conversion.
    wait_streak: int
    termination_reason: str
