from gui_agent.osworld import GUIAgentOSWorld
from gui_agent.osworld.action_adapter import to_osworld_pyautogui_action


def main():
    print("[TEST] Import GUIAgentOSWorld")
    print(GUIAgentOSWorld)

    samples = [
        {"action": "click", "x": 100, "y": 200},
        {"action": "type", "text": "hello", "enter": True},
        {"action": "hotkey", "keys": ["ctrl", "l"]},
        {"action": "press", "key": "enter"},
        {"action": "scroll", "clicks": -500},
        {"action": "done_task"},
    ]

    for s in samples:
        print(s, "=>", to_osworld_pyautogui_action(s))


if __name__ == "__main__":
    main()