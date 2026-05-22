from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def _add_to_sys_path(path: Path) -> None:
    resolved = str(path.resolve())
    if path.is_dir() and resolved not in sys.path:
        sys.path.insert(0, resolved)


def _bootstrap_import_paths() -> None:
    repo_root = Path(__file__).resolve().parent

    if importlib.util.find_spec("langgraph") is None:
        _add_to_sys_path(repo_root / ".venv" / "Lib" / "site-packages")

    if importlib.util.find_spec("desktop_env") is None:
        exe_root = Path(sys.executable).resolve().parents[2]
        env_root = os.environ.get("OSWORLD_PROJECT_ROOT", "")
        candidates = [Path(env_root)] if env_root else []
        candidates.extend([Path.cwd(), exe_root])
        for candidate in candidates:
            _add_to_sys_path(candidate)


def _require_module(module_name: str, install_hint: str) -> None:
    if importlib.util.find_spec(module_name) is None:
        raise ModuleNotFoundError(
            f"No module named '{module_name}'. {install_hint}"
        )


import os

_bootstrap_import_paths()
_require_module("langgraph", "Install project dependencies with `uv sync` or `pip install -r requirements.txt`.")
_require_module(
    "desktop_env",
    "Install or expose the OSWorld repo on PYTHONPATH, or set `OSWORLD_PROJECT_ROOT` to the OSWorld checkout root.",
)

from gui_agent.config import AgentConfig
from gui_agent.graph_osworld import build_osworld_graph
from gui_agent.osworld.action_adapter import OSWorldActionAdapter
from gui_agent.osworld.env_adapter import OSWorldEnvAdapter, install_vmware_state_detection_patch
from gui_agent.utils.screenshot import init_pil
from gui_agent.vlm.factory import load_vlm


def _validate_vmware_path(path_to_vm: str) -> Path:
    vmx_path = Path(path_to_vm).expanduser()
    if not vmx_path.exists():
        raise FileNotFoundError(f"VMware .vmx file not found: {vmx_path}")
    if not vmx_path.is_file():
        raise ValueError(f"VMware path is not a file: {vmx_path}")
    if vmx_path.suffix.lower() != ".vmx":
        raise ValueError(f"VMware path must point to a .vmx file: {vmx_path}")
    return vmx_path.resolve()


def _summarize_task_config(task_config):
    if not isinstance(task_config, dict):
        return {}

    evaluator = task_config.get("evaluator")
    return {
        "id": task_config.get("id"),
        "instruction": task_config.get("instruction"),
        "snapshot": task_config.get("snapshot"),
        "related_apps": task_config.get("related_apps"),
        "evaluator_keys": sorted(evaluator.keys()) if isinstance(evaluator, dict) else None,
    }

def load_task_config(path: str): # task_config 로드 함수 추가
    if not path:
        return None

    import json
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"task_config file not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        task_config = json.load(f)

    print("[INFO] Loaded OSWorld task_config:", p)
    print("[INFO] task_config keys:", list(task_config.keys()))
    print("[INFO] instruction:", task_config.get("instruction"))

    return task_config


def make_osworld_env_safe(args):
    from desktop_env.desktop_env import DesktopEnv
    import inspect

    print("[DEBUG] DesktopEnv signature:", inspect.signature(DesktopEnv))
    install_vmware_state_detection_patch(DesktopEnv)

    if args.provider_name == "vmware" and not args.path_to_vm:
        raise ValueError("vmware usage requires --path_to_vm.")

    resolved_path_to_vm = None
    if args.provider_name == "vmware":
        resolved_path_to_vm = _validate_vmware_path(args.path_to_vm)
        print(f"[DEBUG] VMware .vmx path: {resolved_path_to_vm}")
        print(f"[DEBUG] VMware snapshot_name: {args.snapshot_name}")

    print(
        "[DEBUG] DesktopEnv args:",
        {
            "provider_name": args.provider_name,
            "path_to_vm": str(resolved_path_to_vm) if resolved_path_to_vm else None,
            "snapshot_name": args.snapshot_name,
            "screen_size": (1920, 1080),
        },
    )

    return DesktopEnv(
        provider_name=args.provider_name,
        path_to_vm=str(resolved_path_to_vm) if resolved_path_to_vm else None,
        snapshot_name=args.snapshot_name,
        action_space="pyautogui",
        screen_size=(1920, 1080),
        headless=False,
        require_a11y_tree=False,
        require_terminal=False,
        os_type="Ubuntu",
    )





def make_osworld_env(args):
    from desktop_env.desktop_env import DesktopEnv
    import inspect

    print("[DEBUG] DesktopEnv signature:", inspect.signature(DesktopEnv))

    if args.provider_name == "vmware" and not args.path_to_vm:
        raise ValueError("vmware 사용 시 --path_to_vm 필수입니다.")
    
    env = DesktopEnv(
        provider_name=args.provider_name,
        path_to_vm=args.path_to_vm if args.path_to_vm else None,
        snapshot_name=args.snapshot_name,
        action_space="pyautogui",
        screen_size=(1920, 1080),
        headless=False,
        require_a11y_tree=False,
        require_terminal=False,
        os_type="Ubuntu",
    )
    return env  
    


def print_experiment_mode(cfg):
    exp = getattr(cfg, "experiment", None)
    if exp is None:
        return

    print("\n[EXPERIMENT MODE]")
    print(f"- Normalize Context: {'ON' if exp.use_normalize_context else 'OFF'}")
    print(f"- Review 2-Shot: {'ON' if exp.use_pre_post_review else 'OFF'}")
    print(f"- Improved Review: {'ON' if exp.use_improved_review else 'OFF'}")
    print(f"- Alt Graph: {'ON' if exp.use_alt_graph else 'OFF'}")
    print("")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_config_path", type=str, required=True)
    parser.add_argument("--task_id", type=str, default="")
    parser.add_argument("--max_iters", type=int, default=80)

    parser.add_argument("--provider_name", type=str, default="vmware")
    parser.add_argument("--path_to_vm", type=str, default="")
    parser.add_argument("--snapshot_name", type=str, default="init_state")
    args = parser.parse_args()

    cfg = AgentConfig.from_env()
    init_pil(cfg.allow_truncated)

    if cfg.verbose:
        print("[INFO] backend:", cfg.model_backend)
        print("[INFO] model_path:", cfg.model_path)

    print_experiment_mode(cfg)

    vlm = load_vlm(cfg.model_backend, cfg.model_path)
    planner = vlm
    actor = vlm
    reviewer = vlm

    env = make_osworld_env_safe(args)
    env_adapter = OSWorldEnvAdapter(env=env, tmp_dir=cfg.tmp_dir, verbose=cfg.verbose)
    action_adapter = OSWorldActionAdapter(verbose=cfg.verbose)

    task_config = load_task_config(args.task_config_path)

    if task_config is None:
        raise ValueError(
            "--task_config_path로 OSWorld 공식 task JSON 파일 전체를 지정해야 합니다. "
            "--task_id만으로는 evaluator/config 정보를 planner에 전달할 수 없습니다."
        )

    print(
        "[DEBUG] Reset context:",
        json.dumps(
            {
                "provider_name": args.provider_name,
                "path_to_vm": args.path_to_vm,
                "snapshot_name": args.snapshot_name,
                "task_config": _summarize_task_config(task_config),
            },
            ensure_ascii=True,
        ),
    )

    reset_data = env_adapter.reset(task_config=task_config)

    task_text = task_config.get("instruction", "").strip()

    if not task_text:
        raise ValueError("task_config에 instruction 필드가 없습니다.")

    print("[INFO] OSWorld task id:", task_config.get("id", ""))
    print("[INFO] OSWorld snapshot:", task_config.get("snapshot", ""))
    print("[INFO] OSWorld evaluator:", task_config.get("evaluator", {}))

    print("\n[INFO] Starting OSWorld GUI agent.")
    print("[INFO] Task:", task_text)

    graph = build_osworld_graph(
        cfg=cfg,
        planner=planner,
        actor=actor,
        reviewer=reviewer,
        env_adapter=env_adapter,
        action_adapter=action_adapter,
    )

    init_state = {
        "task": task_text,
        "task_config": task_config,
        
        "screenshot_path": "",
        "img_w": 0,
        "img_h": 0,
        
        "steps": [],
        "step_idx": 0,
        "step_fails": 0,

        "last_action": {},
        "override_queue": [],
        "last_obs": "",
        "iters": 0,
        
        "need_final_check": False,
        "replan_count": 0,
        "max_replans": 3,

        "success": False,
        "agent_done": False,
        "done": False,
        "env_done": False,
        "env_reward": 0.0,
        "env_info": {},
        "need_final_check": False,
        "action_repeat_key": "",
        "action_repeat_count": 0,
        "error": None,
    }

    out = graph.invoke(init_state, config={"recursion_limit": args.max_iters * 10})

    print("\n=== OSWORLD FINISHED ===")
    print("success:", out.get("success"))
    print("agent_done:", out.get("agent_done"))
    print("done:", out.get("done"))
    print("env_done:", out.get("env_done"))
    print("env_reward:", out.get("env_reward"))
    print("replan_count:", out.get("replan_count"))
    print("iters:", out.get("iters"))
    print("step_idx:", out.get("step_idx"))
    if out.get("error"):
        print("error:", out["error"])


if __name__ == "__main__":
    main()
