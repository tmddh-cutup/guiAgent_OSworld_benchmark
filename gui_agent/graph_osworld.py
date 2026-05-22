from __future__ import annotations

# gui_agent/graph_osworld.py

from langgraph.graph import StateGraph, START, END

from .config import AgentConfig
from .state import AgentState
from .vlm.base import BaseVLM

from .nodes.capture_osworld import capture_osworld
from .nodes.plan_osworld import plan_osworld
from .nodes.act import act
from .nodes.execute_osworld import execute_osworld
from .nodes.review_osworld import review_osworld
from .nodes.final_check_osworld import final_check_osworld

from .osworld.env_adapter import OSWorldEnvAdapter
from .osworld.action_adapter import OSWorldActionAdapter


def _is_evaluator_success(state: AgentState) -> bool:
    return bool(state.get("env_done")) or float(state.get("env_reward", 0.0) or 0.0) > 0.0


def _route_after_review(state: AgentState) -> str:
    if state.get("error"):
        return "end"

    if _is_evaluator_success(state):
        return "end"

    if state.get("need_final_check"):
        return "final_check"

    # OSWorld 모드에서 done=True인데 evaluator 성공이 아니면 바로 END가 아니라 final_check
    if state.get("done"):
        return "final_check"

    return "capture_act"


def _route_after_final_check(state: AgentState) -> str:
    if state.get("error"):
        return "end"

    if state.get("done"):
        return "end"

    if _is_evaluator_success(state):
        return "end"

    # final_check 실패 시 final_check_osworld가 steps=[]로 초기화함
    # 따라서 현재 화면을 다시 capture하고 plan 재생성
    return "capture_plan"


def build_osworld_graph(
    cfg: AgentConfig,
    planner: BaseVLM,
    actor: BaseVLM,
    reviewer: BaseVLM,
    env_adapter: OSWorldEnvAdapter,
    action_adapter: OSWorldActionAdapter,
):
    g = StateGraph(AgentState)

    g.add_node("capture_plan", lambda s: capture_osworld("plan", cfg, s, env_adapter))
    g.add_node("plan", lambda s: plan_osworld(cfg, planner, s))
    g.add_node("capture_act", lambda s: capture_osworld("act", cfg, s, env_adapter))
    g.add_node("act", lambda s: act(cfg, actor, s))
    g.add_node("execute", lambda s: execute_osworld(cfg, s, env_adapter, action_adapter))
    g.add_node("capture_review", lambda s: capture_osworld("review", cfg, s, env_adapter))
    g.add_node("review", lambda s: review_osworld(cfg, reviewer, s))
    g.add_node("final_check", lambda s: final_check_osworld(cfg, s, env_adapter))

    g.add_edge(START, "capture_plan")
    g.add_edge("capture_plan", "plan")
    g.add_edge("plan", "capture_act")
    g.add_edge("capture_act", "act")
    g.add_edge("act", "execute")
    g.add_edge("execute", "capture_review")
    g.add_edge("capture_review", "review")

    g.add_conditional_edges(
        "review",
        _route_after_review,
        {
            "capture_act": "capture_act",
            "final_check": "final_check",
            "end": END,
        },
    )

    g.add_conditional_edges(
        "final_check",
        _route_after_final_check,
        {
            "capture_plan": "capture_plan",
            "end": END,
        },
    )

    return g.compile()