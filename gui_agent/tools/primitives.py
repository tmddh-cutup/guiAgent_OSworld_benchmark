import time
from typing import List
import pyautogui

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.12

def press(key: str) -> str:
    pyautogui.press(key)
    return f"press({key})"

def hotkey(keys: List[str]) -> str:
    pyautogui.hotkey(*keys)
    return f"hotkey({'+'.join(keys)})"

def type_text(text: str, enter: bool = False) -> str:
    pyautogui.typewrite(text, interval=0.02)
    if enter:
        pyautogui.press("enter")
    return f"type(len={len(text)}, enter={enter})"

def click(x: int, y: int, button: str = "left", clicks: int = 1) -> str:
    sw, sh = pyautogui.size()
    x = max(0, min(sw - 1, int(x)))
    y = max(0, min(sh - 1, int(y)))
    pyautogui.click(x, y, button=button, clicks=int(clicks))
    return f"click({x},{y},button={button},clicks={clicks})"

def scroll(clicks: int) -> str:
    pyautogui.scroll(int(clicks))
    return f"scroll({clicks})"

def drag(x1: int, y1: int, x2: int, y2: int, duration: float = 0.25) -> str:
    sw, sh = pyautogui.size()
    x1 = max(0, min(sw - 1, int(x1))); y1 = max(0, min(sh - 1, int(y1)))
    x2 = max(0, min(sw - 1, int(x2))); y2 = max(0, min(sh - 1, int(y2)))
    pyautogui.moveTo(x1, y1)
    pyautogui.dragTo(x2, y2, duration=float(duration), button="left")
    return f"drag(({x1},{y1})->({x2},{y2}), dur={duration})"

def wait(seconds: float = 0.6) -> str:
    time.sleep(max(0.0, min(10.0, float(seconds))))
    return f"wait({seconds})"
