from gui_agent.config import AgentConfig
from gui_agent.utils.screenshot import init_pil
from gui_agent.vlm.factory import load_vlm
from gui_agent.graph import build_graph

def main():
    cfg = AgentConfig.from_env()
    init_pil(cfg.allow_truncated)

    if cfg.verbose:
        print("[INFO] backend:", cfg.model_backend)
        print("[INFO] model_path:", cfg.model_path)

    vlm = load_vlm(cfg.model_backend, cfg.model_path)
    planner = vlm
    actor = vlm
    reviewer = vlm

    task = input("Enter your task (e.g., 'Open Google Chrome'): ").strip()
    if not task:
        print("Empty task. Exit.")
        return

    print("\n[INFO] Starting GUI agent.")
    print("[INFO] Safety: move mouse to TOP-LEFT to abort.\n")

    # Single version: v2-style agent logic (no version switch).
    graph = build_graph(cfg, planner, actor, reviewer)

    init_state = {
        "task": task,
        "screenshot_path": "",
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
        "error": None,
    }

    out = graph.invoke(init_state, config={"recursion_limit": 800})

    print("\n=== FINISHED ===")
    print("done:", out.get("done"), "iters:", out.get("iters"), "step_idx:", out.get("step_idx"))
    if out.get("error"):
        print("error:", out["error"])

if __name__ == "__main__":
    main()
