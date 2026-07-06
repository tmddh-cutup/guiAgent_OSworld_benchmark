from __future__ import annotations

from gui_agent.config import AgentConfig
from gui_agent.graph_plan_act_baseline import build_plan_act_baseline_graph
from gui_agent.utils.screenshot import init_pil
from gui_agent.vlm.factory import load_vlm


def main() -> None:
    cfg = AgentConfig.from_env()
    init_pil(cfg.allow_truncated)

    if cfg.verbose:
        print("[INFO] backend:", cfg.model_backend)
        print("[INFO] model_path:", cfg.model_path)
        print("[INFO] graph: single-step plan-act baseline")

    vlm = load_vlm(cfg.model_backend, cfg.model_path)
    planner = vlm
    actor = vlm

    task = input("Enter your task: ").strip()
    if not task:
        print("Empty task. Exit.")
        return

    graph = build_plan_act_baseline_graph(cfg, planner, actor)

    init_state = {
        "task": task,
        "task_config": {},
        "screenshot_path": "",
        "prev_screenshot_path": "",
        "img_w": 0,
        "img_h": 0,
        "steps": [],
        "step_idx": 0,
        "last_action": {},
        "override_queue": [],
        "last_obs": "",
        "iters": 0,
        "step_fails": 0,
        "done": False,
        "success": False,
        "agent_done": False,
        "need_final_check": False,
        "error": None,
        "replan_count": 0,
        "max_replans": 0,
        "action_repeat_key": "",
        "action_repeat_count": 0,
        "env_done": False,
        "env_reward": 0.0,
        "env_info": {},
    }

    out = graph.invoke(init_state, config={"recursion_limit": cfg.max_iters * 10})

    print("\n=== PLAN-ACT BASELINE FINISHED ===")
    print("done:", out.get("done"))
    print("iters:", out.get("iters"))
    print("last_action:", out.get("last_action"))
    if out.get("error"):
        print("error:", out["error"])


if __name__ == "__main__":
    main()
