from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .config import AgentConfig
from .nodes.act import act
from .nodes.capture_osworld import capture_osworld
from .nodes.execute_osworld import execute_osworld
from .nodes.final_check_osworld import final_check_osworld
from .nodes.single_plan_osworld import single_plan_osworld
from .osworld.action_adapter import OSWorldActionAdapter
from .osworld.env_adapter import OSWorldEnvAdapter
from .state import AgentState
from .vlm.base import BaseVLM


def _is_evaluator_success(state: AgentState) -> bool:
    return bool(state.get("env_done")) or float(state.get("env_reward", 0.0) or 0.0) > 0.0


def _route_after_plan(state: AgentState) -> str:
    if state.get("error"):
        return "end"
    if _is_evaluator_success(state):
        return "end"
    if state.get("need_final_check") or state.get("agent_done"):
        return "final_check"
    if not state.get("steps"):
        return "final_check"
    return "act"


def _route_after_execute(cfg: AgentConfig, state: AgentState) -> str:
    if state.get("error"):
        return "end"
    if _is_evaluator_success(state):
        return "end"
    if state.get("need_final_check") or state.get("agent_done"):
        return "final_check"
    if int(state.get("iters", 0) or 0) >= cfg.max_iters:
        return "end"
    return "capture_plan"


def _route_after_final_check(state: AgentState) -> str:
    if state.get("error"):
        return "end"
    if state.get("done") or _is_evaluator_success(state):
        return "end"
    return "capture_plan"


def build_osworld_plan_act_baseline_graph(
    cfg: AgentConfig,
    planner: BaseVLM,
    actor: BaseVLM,
    env_adapter: OSWorldEnvAdapter,
    action_adapter: OSWorldActionAdapter,
):
    """
    OSWorld baseline graph:
      capture current OSWorld screenshot
      -> generate exactly one current-screen plan
      -> generate one action for that plan
      -> execute through OSWorld env.step()
      -> capture the changed screenshot and replan

    No review node is used. The only success authority is the OSWorld evaluator.
    """
    g = StateGraph(AgentState)

    g.add_node("capture_plan", lambda s: capture_osworld("plan_act", cfg, s, env_adapter))
    g.add_node("single_plan", lambda s: single_plan_osworld(cfg, planner, s))
    g.add_node("act", lambda s: act(cfg, actor, s))
    g.add_node("execute", lambda s: execute_osworld(cfg, s, env_adapter, action_adapter))
    g.add_node("final_check", lambda s: final_check_osworld(cfg, s, env_adapter))

    g.add_edge(START, "capture_plan")
    g.add_edge("capture_plan", "single_plan")
    g.add_conditional_edges(
        "single_plan",
        _route_after_plan,
        {"act": "act", "final_check": "final_check", "end": END},
    )
    g.add_edge("act", "execute")
    g.add_conditional_edges(
        "execute",
        lambda s: _route_after_execute(cfg, s),
        {"capture_plan": "capture_plan", "final_check": "final_check", "end": END},
    )
    g.add_conditional_edges(
        "final_check",
        _route_after_final_check,
        {"capture_plan": "capture_plan", "end": END},
    )

    return g.compile()
