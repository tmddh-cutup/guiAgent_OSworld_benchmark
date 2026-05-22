from typing import Literal
from langgraph.graph import StateGraph, START, END

from .config import AgentConfig
from .state import AgentState
from .vlm.base import BaseVLM

from .nodes.capture import capture
from .nodes.plan import plan
from .nodes.act import act
from .nodes.execute import execute
from .nodes.review import review

def build_graph(cfg: AgentConfig, planner: BaseVLM, actor: BaseVLM, reviewer: BaseVLM):
    g = StateGraph(AgentState)

    g.add_node("capture_plan",   lambda s: capture("plan", cfg, s))
    g.add_node("plan",           lambda s: plan(cfg, planner, s))
    g.add_node("capture_act",    lambda s: capture("act", cfg, s))
    g.add_node("act",            lambda s: act(cfg, actor, s))
    g.add_node("execute",        lambda s: execute(cfg, s))
    g.add_node("capture_review", lambda s: capture("review", cfg, s))
    g.add_node("review",         lambda s: review(cfg, reviewer, s))

    g.add_edge(START, "capture_plan")
    g.add_edge("capture_plan", "plan")
    g.add_edge("plan", "capture_act")
    g.add_edge("capture_act", "act")
    g.add_edge("act", "execute")
    g.add_edge("execute", "capture_review")
    g.add_edge("capture_review", "review")

    def route_after_review(state: AgentState) -> Literal["loop", "end"]:
        if state.get("error"):
            return "end"
        if state.get("done"):
            return "end"
        if state.get("iters", 0) >= cfg.max_iters:
            return "end"
        if state.get("step_fails", 0) >= cfg.max_step_fails:
            return "end"
        if state.get("step_idx", 0) >= len(state.get("steps", [])):
            return "end"
        return "loop"

    g.add_conditional_edges("review", route_after_review, {"loop": "capture_act", "end": END})
    return g.compile()
