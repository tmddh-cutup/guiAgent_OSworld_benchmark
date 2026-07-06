from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from .config import AgentConfig
from .nodes.act import act
from .nodes.capture import capture
from .nodes.execute import execute
from .nodes.single_plan import single_plan
from .state import AgentState
from .vlm.base import BaseVLM


def _route_after_plan(state: AgentState) -> Literal["act", "end"]:
    if state.get("error"):
        return "end"
    if state.get("done"):
        return "end"
    if not state.get("steps"):
        return "end"
    return "act"


def _route_after_execute(cfg: AgentConfig, state: AgentState) -> Literal["loop", "end"]:
    if state.get("error"):
        return "end"
    if state.get("done"):
        return "end"
    if int(state.get("iters", 0) or 0) >= cfg.max_iters:
        return "end"
    return "loop"


def build_plan_act_baseline_graph(cfg: AgentConfig, planner: BaseVLM, actor: BaseVLM):
    """
    Baseline graph:
      capture current screen
      -> generate exactly one current-screen plan
      -> generate one action for that plan
      -> execute the action
      -> capture the changed screen and repeat

    There is intentionally no review node, no action history, and no previous-image
    reasoning path in this baseline.
    """
    g = StateGraph(AgentState)

    g.add_node("capture", lambda s: capture("plan_act", cfg, s))
    g.add_node("single_plan", lambda s: single_plan(cfg, planner, s))
    g.add_node("act", lambda s: act(cfg, actor, s))
    g.add_node("execute", lambda s: execute(cfg, s))

    g.add_edge(START, "capture")
    g.add_edge("capture", "single_plan")
    g.add_conditional_edges(
        "single_plan",
        _route_after_plan,
        {"act": "act", "end": END},
    )
    g.add_edge("act", "execute")
    g.add_conditional_edges(
        "execute",
        lambda s: _route_after_execute(cfg, s),
        {"loop": "capture", "end": END},
    )

    return g.compile()
