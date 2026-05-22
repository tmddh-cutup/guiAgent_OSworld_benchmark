import pyautogui

def map_img_xy_to_screen(img_x: int, img_y: int, img_w: int, img_h: int) -> tuple[int, int]:
    sw, sh = pyautogui.size()
    img_x = max(0, min(img_w - 1, int(img_x)))
    img_y = max(0, min(img_h - 1, int(img_y)))
    sx = int(round(img_x * sw / max(1, img_w)))
    sy = int(round(img_y * sh / max(1, img_h)))
    return max(0, min(sw - 1, sx)), max(0, min(sh - 1, sy))
