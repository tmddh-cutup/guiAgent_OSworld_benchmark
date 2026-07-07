"""OSWorld integration exports.

The lightweight helper modules in this package should be importable even when
OSWorld/LangGraph runtime dependencies are not installed. Agent classes are
therefore imported lazily/optionally.
"""

from __future__ import annotations

try:  # pragma: no cover - depends on runtime OSWorld/LangGraph installation
    from gui_agent.osworld.agent_wrapper import GUIAgentOSWorld
except Exception:  # noqa: BLE001
    GUIAgentOSWorld = None  # type: ignore[assignment]

try:  # pragma: no cover
    from gui_agent.osworld.act_baseline_agent import GUIAgentOSWorldActBaseline
except Exception:  # noqa: BLE001
    GUIAgentOSWorldActBaseline = None  # type: ignore[assignment]

try:  # pragma: no cover
    from gui_agent.osworld.compare_agents import GUIAgentActOnlyOSWorld, GUIAgentPlanActOSWorld
except Exception:  # noqa: BLE001
    GUIAgentActOnlyOSWorld = None  # type: ignore[assignment]
    GUIAgentPlanActOSWorld = None  # type: ignore[assignment]

__all__ = [
    "GUIAgentOSWorld",
    "GUIAgentOSWorldActBaseline",
    "GUIAgentActOnlyOSWorld",
    "GUIAgentPlanActOSWorld",
]
