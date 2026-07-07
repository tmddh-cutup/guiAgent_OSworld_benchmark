from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from .config import AgentConfig
from .nodes.act_only_osworld import act_only_osworld
from .nodes.plan_act_actor_osworld import plan_act_actor_osworld
from .nodes.plan_steps_osworld import plan_steps_osworld
from .nodes.review_plan_step_osworld import review_plan_step_osworld
from .state import AgentState
from .vlm.base import BaseVLM


def _has_usable_steps(state: AgentState) -> bool:
    """
    Return True only when plan_act has a valid current plan step.

    Important:
    - OSWorld trajectory step and plan_step_idx are different.
    - plan_step_idx should advance only through review_plan_step_osworld.
    """
    steps = state.get("steps", [])
    idx = int(state.get("plan_step_idx", 0) or 0)

    return isinstance(steps, list) and bool(steps) and 0 <= idx < len(steps)


def _route_after_review(state: AgentState) -> Literal["plan_steps", "actor", "end"]:
    """
    Route after reviewing the previous action in plan_act mode.

    review_plan_step_osworld is responsible for:
    - checking whether the previous action completed the current plan step
    - advancing plan_step_idx only when expected_result is satisfied
    - setting needs_replan when the current plan is no longer usable
    - setting done when the task is complete

    This graph never increments plan_step_idx directly.
    """
    if state.get("error"):
        return "end"

    if state.get("done") or state.get("agent_done"):
        return "end"

    if state.get("needs_replan") or state.get("need_replan"):
        return "plan_steps"

    if not _has_usable_steps(state):
        return "plan_steps"

    return "actor"


def _route_after_plan_steps(state: AgentState) -> Literal["actor", "end"]:
    """
    Route after plan generation.

    If planning failed to create usable steps, end the graph for this predict call.
    Otherwise, generate one action for the current plan step.
    """
    if state.get("error"):
        return "end"

    if state.get("done") or state.get("agent_done"):
        return "end"

    if not _has_usable_steps(state):
        return "end"

    return "actor"


def build_act_only_predict_graph(cfg: AgentConfig, actor: BaseVLM):
    """
    True act-only OSWorld predict graph.

    Each OSWorld predict() call:
        current screenshot + task + action_history
        -> act_only_osworld
        -> last_action
        -> END

    No planning.
    No review.
    No plan_step_idx.
    No terminal conversion node.

    OSWorld pyautogui string conversion should happen outside this graph,
    inside gui_agent.osworld.compare_agents._finalize_predict().
    """
    graph = StateGraph(AgentState)

    graph.add_node(
        "act_only",
        lambda state: act_only_osworld(cfg, actor, state),
    )

    graph.add_edge(START, "act_only")
    graph.add_edge("act_only", END)

    return graph.compile()


def build_plan_act_predict_graph(
    cfg: AgentConfig,
    planner: BaseVLM,
    actor: BaseVLM,
    reviewer: BaseVLM,
):
    """
    Plan-act OSWorld predict graph.

    Each OSWorld predict() call:
        current screenshot
        -> review previous action if needed
        -> generate/reuse task-level plan
        -> generate one action for the current plan step
        -> END

    Key rule:
        OSWorld trajectory step != plan_step_idx

    OSWorld trajectory step increases every time OSWorld executes the returned
    pyautogui action. plan_step_idx should advance only when review confirms
    that the current step's expected_result is satisfied.
    """
    graph = StateGraph(AgentState)

    graph.add_node(
        "review_previous",
        lambda state: review_plan_step_osworld(cfg, reviewer, state),
    )
    graph.add_node(
        "plan_steps",
        lambda state: plan_steps_osworld(cfg, planner, state),
    )
    graph.add_node(
        "actor",
        lambda state: plan_act_actor_osworld(cfg, actor, state),
    )

    graph.add_edge(START, "review_previous")

    graph.add_conditional_edges(
        "review_previous",
        _route_after_review,
        {
            "plan_steps": "plan_steps",
            "actor": "actor",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "plan_steps",
        _route_after_plan_steps,
        {
            "actor": "actor",
            "end": END,
        },
    )

    graph.add_edge("actor", END)

    return graph.compile()