# gui_agent/osworld/env_adapter.py
from __future__ import annotations

import os
import re
import subprocess
import time
import uuid
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import numpy as np
from PIL import Image


_DOMAIN_LIKE_RE = re.compile(
    r"^(?:www\.)?[a-z0-9.-]+\.[a-z]{2,}(?:[/?#][^\s]*)?$",
    re.IGNORECASE,
)


def _looks_like_url_text(text: str) -> bool:
    if not text:
        return False

    lowered = text.lower()
    return "://" in lowered or lowered.startswith("www.") or bool(_DOMAIN_LIKE_RE.match(text))


def _normalize_url_text(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return raw

    if raw.lower().startswith("http://"):
        raw = f"https://{raw[7:]}"
    elif not raw.lower().startswith("https://"):
        if raw.lower().startswith("www.") or _DOMAIN_LIKE_RE.match(raw):
            raw = f"https://{raw}"

    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https"} and parsed.netloc and "." in parsed.netloc:
        return raw.replace("http://", "https://", 1)

    return raw


def _truncate_debug_value(value: Any, max_len: int = 300) -> str:
    text = repr(value)
    if len(text) <= max_len:
        return text
    return f"{text[:max_len - 3]}..."


def _is_vmware_env(env: Any) -> bool:
    return getattr(env, "provider_name", None) == "vmware" and bool(getattr(env, "path_to_vm", None))


def _normalize_vm_path(path_to_vm: str) -> str:
    return os.path.abspath(os.path.normpath(str(path_to_vm)))


def _vmware_vmrun_type_args() -> list[str]:
    return ["-T", "ws"]


def _run_vmrun(args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["vmrun", *_vmware_vmrun_type_args(), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )


def _is_powered_off_message(text: str) -> bool:
    return "The virtual machine is not powered on" in str(text or "")


def _is_vm_running(path_to_vm: str) -> bool:
    normalized_path = _normalize_vm_path(path_to_vm)
    result = _run_vmrun(["list"])
    if result.returncode != 0:
        return False

    running_paths = [
        _normalize_vm_path(line.strip())
        for line in result.stdout.splitlines()
        if line.strip().lower().endswith(".vmx")
    ]
    return normalized_path in running_paths


def _snapshot_exists(path_to_vm: str, snapshot_name: str) -> Optional[bool]:
    if not snapshot_name:
        return None

    result = _run_vmrun(["listSnapshots", path_to_vm], timeout=20)
    combined = "\n".join(part for part in [result.stdout, result.stderr] if part).strip()
    if result.returncode != 0:
        print(f"[WARN] Unable to validate VMware snapshot '{snapshot_name}': {combined}")
        return None

    snapshots = {
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip() and not line.lower().startswith("total snapshots")
    }
    return snapshot_name in snapshots


def _refresh_vm_controllers(env: Any, vm_ip_ports: str) -> None:
    from desktop_env.controllers.python import PythonController
    from desktop_env.controllers.setup import SetupController

    parts = str(vm_ip_ports).strip().split(":")
    env.vm_ip = parts[0]
    if len(parts) > 1:
        env.server_port = int(parts[1])
        env.chromium_port = int(parts[2])
        env.vnc_port = int(parts[3])
        env.vlc_port = int(parts[4])

    env.controller = PythonController(vm_ip=env.vm_ip, server_port=env.server_port)
    env.setup_controller = SetupController(
        vm_ip=env.vm_ip,
        server_port=env.server_port,
        chromium_port=env.chromium_port,
        vlc_port=env.vlc_port,
        cache_dir=env.cache_dir_base,
        client_password=env.client_password,
        screen_width=env.screen_width,
        screen_height=env.screen_height,
    )


def _attach_to_running_vm(env: Any, retries: int = 3, retry_delay: float = 3.0) -> str:
    path_to_vm = getattr(env, "path_to_vm", None)
    if not path_to_vm:
        raise RuntimeError("Cannot attach to VMware VM without path_to_vm.")

    last_error = None
    for attempt in range(1, retries + 1):
        running = _is_vm_running(path_to_vm)
        print(
            f"[DEBUG] VMware attach attempt {attempt}/{retries}: "
            f"path={path_to_vm!r}, running={running}"
        )

        result = _run_vmrun(["getGuestIPAddress", path_to_vm, "-wait"], timeout=60)
        stdout = (result.stdout or "").strip()
        stderr = (result.stderr or "").strip()
        combined = "\n".join(part for part in [stdout, stderr] if part)

        if result.returncode == 0 and stdout and not _is_powered_off_message(stdout):
            _refresh_vm_controllers(env, stdout)
            return stdout

        last_error = combined or f"vmrun exited with code {result.returncode}"
        if running and _is_powered_off_message(last_error):
            print(
                "[WARN] VMware reported 'not powered on' while vmrun list says the VM is running. "
                "Retrying controller attachment."
            )
        else:
            print(f"[WARN] VMware attach failed on attempt {attempt}: {last_error}")

        if attempt < retries:
            time.sleep(retry_delay)

    raise RuntimeError(
        "Failed to attach to the running VMware VM after retries. "
        f"path_to_vm={path_to_vm!r}, last_error={last_error!r}"
    )


def install_vmware_state_detection_patch(target: Any) -> None:
    if getattr(target, "_gui_agent_vmware_patch_installed", False):
        return

    original_start_emulator = target._start_emulator

    def _patched_start_emulator(self: Any) -> None:
        if not _is_vmware_env(self):
            return original_start_emulator(self)

        path_to_vm = getattr(self, "path_to_vm", None)
        running = _is_vm_running(path_to_vm)
        print(f"[DEBUG] VMware _start_emulator path={path_to_vm!r}, running={running}")

        if running:
            print("[DEBUG] VMware VM already running; skipping power-on and attaching controllers.")
            try:
                _attach_to_running_vm(self, retries=5, retry_delay=3.0)
                return
            except Exception as exc:
                print(f"[WARN] Direct attach to running VMware VM failed; falling back to OSWorld startup flow: {exc}")

        try:
            return original_start_emulator(self)
        except Exception as exc:
            if _is_powered_off_message(str(exc)) and _is_vm_running(path_to_vm):
                print(
                    "[WARN] Inconsistent VMware state detected: OSWorld reported 'not powered on' "
                    "but vmrun list shows the VM is running. Retrying attachment."
                )
                _attach_to_running_vm(self, retries=5, retry_delay=3.0)
                return
            raise

    target._start_emulator = _patched_start_emulator
    target._gui_agent_vmware_patch_installed = True


class OSWorldEnvAdapter:
    """
    OSWorld env를 감싸는 어댑터.
    실제 OSWorld의 reset/step 시그니처 차이는 여기서 흡수한다.
    """

    def __init__(self, env: Any, tmp_dir: str, verbose: bool = False):
        self.env = env
        self.tmp_dir = tmp_dir
        self.verbose = verbose

        os.makedirs(self.tmp_dir, exist_ok=True)

        self._last_observation: Optional[Any] = None
        self._last_info: Dict[str, Any] = {}
        self._last_reward: float = 0.0
        self._last_done: bool = False

    def _reset_debug_context(self, task_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        snapshot = None
        if isinstance(task_config, dict):
            snapshot = task_config.get("snapshot")

        return {
            "provider_name": getattr(self.env, "provider_name", None),
            "path_to_vm": getattr(self.env, "path_to_vm", None),
            "snapshot_name": getattr(self.env, "snapshot_name", None),
            "screen_size": getattr(self.env, "screen_size", None),
            "task_snapshot": snapshot,
        }

    def _raise_vmware_startup_error(self, exc: Exception, task_config: Optional[Dict[str, Any]]) -> None:
        context = self._reset_debug_context(task_config)
        troubleshooting = (
            "VMware VM failed to power on during OSWorld reset. "
            "Check VMware Workstation, VM lock/suspend state, leftover .lck files, "
            "snapshot name, and path_to_vm."
        )
        print(f"[ERROR] {troubleshooting}")
        print(f"[ERROR] Reset context: {_truncate_debug_value(context)}")
        raise RuntimeError(
            "OSWorld reset failed because the VMware VM did not power on successfully. "
            "Check VMware Workstation, whether the VM is already locked or suspended, "
            "leftover .lck files, the configured snapshot name, and the path_to_vm. "
            f"Reset context: {context}"
        ) from exc

    def _call_env_reset(self, task_config: Optional[Dict[str, Any]] = None) -> Any:
        if task_config is None:
            return self.env.reset()

        tried = []
        for mode in [
            lambda: self.env.reset(task_config=task_config),
            lambda: self.env.reset(task_config),
            lambda: self.env.reset(options=task_config),
            lambda: self.env.reset(**task_config),
        ]:
            try:
                return mode()
            except TypeError as e:
                tried.append(str(e))

        raise TypeError(f"env.reset() call signature did not match. errors={tried}")

    def reset(self, task_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        debug_context = self._reset_debug_context(task_config)
        print(f"[DEBUG] OSWorld reset context: {_truncate_debug_value(debug_context)}")

        if _is_vmware_env(self.env):
            install_vmware_state_detection_patch(self.env.__class__)

            path_to_vm = getattr(self.env, "path_to_vm", None)
            running = _is_vm_running(path_to_vm)
            print(f"[DEBUG] VMware VM path: {path_to_vm}")
            print(f"[DEBUG] VMware running detection result: {running}")

            snapshot_name = getattr(self.env, "snapshot_name", None)
            if getattr(self.env, "is_environment_used", False) and snapshot_name:
                snapshot_status = _snapshot_exists(path_to_vm, snapshot_name)
                print(f"[DEBUG] VMware snapshot validation: name={snapshot_name!r}, exists={snapshot_status}")
                if snapshot_status is False:
                    raise RuntimeError(
                        f"Required VMware snapshot '{snapshot_name}' was not found for VM: {path_to_vm}"
                    )

        try:
            out = self._call_env_reset(task_config)
        except Exception as exc:
            if _is_powered_off_message(str(exc)) and _is_vmware_env(self.env):
                path_to_vm = getattr(self.env, "path_to_vm", None)
                running = _is_vm_running(path_to_vm)
                print(
                    "[WARN] env.reset() raised 'The virtual machine is not powered on'. "
                    f"path={path_to_vm!r}, running={running}"
                )
                if running:
                    print("[DEBUG] Reset retry path: inconsistent state detected, retrying controller attachment.")
                    _attach_to_running_vm(self.env, retries=5, retry_delay=3.0)
                    print("[DEBUG] Reset retry path: controller attachment succeeded, retrying env.reset().")
                    out = self._call_env_reset(task_config)
                else:
                    self._raise_vmware_startup_error(exc, task_config)
            elif _is_powered_off_message(str(exc)):
                self._raise_vmware_startup_error(exc, task_config)
            else:
                raise

        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}

        self._last_observation = obs
        self._last_info = info or {}
        self._last_reward = 0.0
        self._last_done = False

        return {
            "observation": obs,
            "info": self._last_info,
            "task": self.get_task_text(),
        }

    def _to_command_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(action, dict):
            raise TypeError(f"Action must be dict, got {type(action)}")

        # 이미 command가 있어도 action_type 계열 필드 유지
        if "action_type" not in action and "action" in action:
            action = dict(action)
            action["action_type"] = action["action"]

        action_type = action.get("action_type")
        if not action_type:
            raise KeyError(f"action_type missing in action: {action}")

        action = dict(action)  # 원본 보호

        if action_type == "click":
            x = int(action["x"])
            y = int(action["y"])
            button = str(action.get("button", "left"))
            clicks = int(action.get("clicks", 1))
            action["command"] = f"pyautogui.click({x}, {y}, clicks={clicks}, button='{button}')"
            action["x"] = x
            action["y"] = y
            action["button"] = button
            action["clicks"] = clicks
            return action

        elif action_type == "double_click":
            x = int(action["x"])
            y = int(action["y"])
            action["action_type"] = "click"
            action["button"] = "left"
            action["clicks"] = 2
            action["x"] = x
            action["y"] = y
            action["command"] = f"pyautogui.doubleClick({x}, {y})"
            return action

        elif action_type == "right_click":
            x = int(action["x"])
            y = int(action["y"])
            action["action_type"] = "click"
            action["button"] = "right"
            action["clicks"] = 1
            action["x"] = x
            action["y"] = y
            action["command"] = f"pyautogui.click({x}, {y}, button='right')"
            return action

        elif action_type == "type":
            text = str(action.get("text", ""))
            enter = bool(action.get("enter", False))
            action["text"] = text
            action["enter"] = enter
            if _looks_like_url_text(text):
                normalized_url = _normalize_url_text(text)
                action["text"] = normalized_url
                if enter:
                    action["command"] = (
                        "pyautogui.hotkey('ctrl', 'l')\n"
                        f"pyautogui.write({normalized_url!r}, interval=0.02)\n"
                        "pyautogui.press('enter')"
                    )
                else:
                    action["command"] = (
                        "pyautogui.hotkey('ctrl', 'l')\n"
                        f"pyautogui.write({normalized_url!r}, interval=0.02)"
                    )
            elif enter:
                action["command"] = (
                    f"pyautogui.write({text!r}, interval=0.02)\n"
                    f"pyautogui.press('enter')"
                )
            else:
                action["command"] = f"pyautogui.write({text!r}, interval=0.02)"
            return action

        elif action_type == "press":
            key = str(action["key"])
            action["key"] = key
            action["command"] = f"pyautogui.press({key!r})"
            return action

        elif action_type == "hotkey":
            keys = list(action.get("keys", []))
            action["keys"] = keys
            key_args = ", ".join(repr(k) for k in keys)
            action["command"] = f"pyautogui.hotkey({key_args})"
            return action

        elif action_type == "scroll":
            clicks = int(action.get("clicks", -300))
            action["clicks"] = clicks
            action["command"] = f"pyautogui.scroll({clicks})"
            return action

        elif action_type == "drag":
            x1 = int(action["x1"]); y1 = int(action["y1"])
            x2 = int(action["x2"]); y2 = int(action["y2"])
            duration = float(action.get("duration", 0.25))
            action["x1"] = x1
            action["y1"] = y1
            action["x2"] = x2
            action["y2"] = y2
            action["duration"] = duration
            action["command"] = (
                f"pyautogui.moveTo({x1}, {y1})\n"
                f"pyautogui.dragTo({x2}, {y2}, duration={duration}, button='left')"
            )
            return action

        elif action_type == "wait":
            seconds = float(action.get("seconds", 0.6))
            action["seconds"] = seconds
            action["command"] = f"import time; time.sleep({seconds})"
            return action

        elif action_type in ["done_step", "done_task"]:
            action["command"] = ""
            return action

        raise ValueError(f"Unsupported action_type: {action_type}")

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if self.verbose:
            print("[ENV_ADAPTER.step] incoming action:", action)
            print("[ENV_ADAPTER.step] incoming keys:", list(action.keys()) if isinstance(action, dict) else type(action))
        """
        OSWorld env.step() 결과를 통일한다.
        가능한 경우들:
        - obs, reward, done, info
        - obs, reward, terminated, truncated, info
        """
        env_action = self._to_command_action(action)

        if self.verbose:
            print("[ENV_ADAPTER] incoming action:", action)
            print("[ENV_ADAPTER] converted env_action:", env_action)

        out = self.env.step(env_action)

        if not isinstance(out, tuple):
            raise ValueError(f"env.step() returned unexpected type: {type(out)}")

        if len(out) == 4:
            obs, reward, done, info = out
        elif len(out) == 5:
            obs, reward, terminated, truncated, info = out
            done = bool(terminated or truncated)
        else:
            raise ValueError(f"Unsupported env.step() return length: {len(out)}")

        self._last_observation = obs
        self._last_info = info or {}
        self._last_reward = float(reward)
        self._last_done = bool(done)

        return {
            "observation": obs,
            "reward": float(reward),
            "done": bool(done),
            "info": self._last_info,
        }

    def get_current_observation(self) -> Any:
        if self._last_observation is None:
            raise RuntimeError("No observation available. Call reset() first.")
        return self._last_observation

    def get_last_info(self) -> Dict[str, Any]:
        return self._last_info

    def get_task_text(self) -> str:
        info = self._last_info or {}
        for key in ["task", "instruction", "goal", "task_description", "query"]:
            val = info.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    def _extract_image_array(self, observation: Any) -> np.ndarray:
        if isinstance(observation, dict):
            for key in [
                "screenshot", "image", "rgb", "pixels", "screen",
                "pixel_values", "frame"
            ]:
                if key in observation and observation[key] is not None:
                    arr = observation[key]

                    if isinstance(arr, np.ndarray):
                        return arr
                    if isinstance(arr, Image.Image):
                        return np.asarray(arr)
                    return np.asarray(arr)

            for key, val in observation.items():
                if isinstance(val, dict):
                    for subkey in ["screenshot", "image", "rgb", "pixels", "screen"]:
                        if subkey in val and val[subkey] is not None:
                            arr = val[subkey]
                            if isinstance(arr, np.ndarray):
                                return arr
                            if isinstance(arr, Image.Image):
                                return np.asarray(arr)
                            return np.asarray(arr)

        if isinstance(observation, np.ndarray):
            return observation

        if isinstance(observation, Image.Image):
            return np.asarray(observation)

        raise KeyError(
            f"Could not find image array in observation. "
            f"type={type(observation)}, "
            f"keys={list(observation.keys()) if isinstance(observation, dict) else None}"
        )

    def save_current_screenshot(self, prefix: str) -> Dict[str, Any]:
        obs = self.get_current_observation()
        raw = self._extract_image_array(obs)

        if isinstance(raw, np.ndarray) and raw.dtype.kind in ("S", "U", "O"):
            raw2 = raw.item() if raw.ndim == 0 else raw.reshape(-1)[0]
            if isinstance(raw2, (bytes, bytearray)):
                import io
                img = Image.open(io.BytesIO(raw2)).convert("RGB")
                arr = np.array(img)
            elif isinstance(raw2, str) and os.path.exists(raw2):
                img = Image.open(raw2).convert("RGB")
                arr = np.array(img)
            else:
                raise TypeError(f"Unsupported ndarray payload: {type(raw2)}")
        elif isinstance(raw, np.ndarray):
            arr = raw
        elif isinstance(raw, Image.Image):
            arr = np.array(raw.convert("RGB"))
        else:
            raise TypeError(f"Unsupported screenshot type: {type(raw)}")

        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        img = Image.fromarray(arr)
        filename = f"{prefix}_{int(time.time()*1000)}_{uuid.uuid4().hex[:8]}.png"
        path = os.path.join(self.tmp_dir, filename)
        img.save(path, format="PNG")

        w, h = img.size
        return {"path": path, "img_w": w, "img_h": h}

    def is_done(self) -> bool:
        return self._last_done

    def get_last_reward(self) -> float:
        return self._last_reward
