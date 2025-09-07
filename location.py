import pyautogui
import time

print("Move your mouse to the TOP-LEFT corner of the game window in 5 seconds...")
time.sleep(5)

x, y = pyautogui.position()
print(f"Top-left corner coordinates: x={x}, y={y}")