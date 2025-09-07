from ultralytics import YOLO
import mss
import numpy as np
import cv2
import pydirectinput
import time

pydirectinput.FAILSAFE = False

model = YOLO("runs/detect/enemy_weapon_model2/weights/best.pt")
monitor = {"top": 158, "left": 277, "width": 1366, "height": 768}
shot_delay = 0.05
last_shot = 0
center_radius = 100

# Mini GUI settings - slightly larger for better visibility
mini_width = 280
mini_height = 160
scale_factor = mini_width / monitor["width"]  # Scale down factor

def get_closest_enemy(boxes, center_x, center_y):
    closest = None
    min_dist = float('inf')
    
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        dist = ((cx - center_x)**2 + (cy - center_y)**2)**0.5
        
        if dist < min_dist:
            min_dist = dist
            closest = (cx, cy, x1, y1, x2, y2)
    
    return closest

def create_mini_game_view(frame, enemy_boxes, target, shot_fired, screen_center_x, screen_center_y):
    # Resize the game frame to mini size
    mini_frame = cv2.resize(frame, (mini_width, mini_height))
    
    # Scale coordinates for mini view
    mini_center_x = int(screen_center_x * scale_factor)
    mini_center_y = int(screen_center_y * scale_factor)
    mini_radius = int(center_radius * scale_factor)
    
    # Draw crosshair circle (green)
    cv2.circle(mini_frame, (mini_center_x, mini_center_y), mini_radius, (0, 255, 0), 2)
    
    # Draw center dot
    cv2.circle(mini_frame, (mini_center_x, mini_center_y), 2, (0, 255, 0), -1)
    
    # Draw all enemy boxes
    for box in enemy_boxes:
        x1, y1, x2, y2 = map(int, box)
        # Scale coordinates
        mini_x1 = int(x1 * scale_factor)
        mini_y1 = int(y1 * scale_factor)
        mini_x2 = int(x2 * scale_factor)
        mini_y2 = int(y2 * scale_factor)
        
        # Draw enemy box (red)
        cv2.rectangle(mini_frame, (mini_x1, mini_y1), (mini_x2, mini_y2), (0, 0, 255), 1)
    
    # Highlight target enemy if exists
    if target:
        cx, cy, x1, y1, x2, y2 = target
        # Scale target coordinates
        mini_cx = int(cx * scale_factor)
        mini_cy = int(cy * scale_factor)
        mini_x1 = int(x1 * scale_factor)
        mini_y1 = int(y1 * scale_factor)
        mini_x2 = int(x2 * scale_factor)
        mini_y2 = int(y2 * scale_factor)
        
        # Draw target box (yellow/orange)
        cv2.rectangle(mini_frame, (mini_x1, mini_y1), (mini_x2, mini_y2), (0, 165, 255), 2)
        
        # Draw line from center to target
        cv2.line(mini_frame, (mini_center_x, mini_center_y), (mini_cx, mini_cy), (255, 255, 0), 1)
        
        # Target dot
        cv2.circle(mini_frame, (mini_cx, mini_cy), 2, (0, 165, 255), -1)
    
    # Add status text overlay
    status_y = 18
    
    # Enemy count
    cv2.putText(mini_frame, f"Enemies: {len(enemy_boxes)}", (5, status_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    
    # Target status
    status_y += 15
    if target:
        cv2.putText(mini_frame, "TARGET LOCKED", (5, status_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    else:
        cv2.putText(mini_frame, "SCANNING...", (5, status_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
    
    # Shot indicator
    if shot_fired:
        status_y += 15
        cv2.putText(mini_frame, "SHOT!", (5, status_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    
    # Add border
    cv2.rectangle(mini_frame, (0, 0), (mini_width-1, mini_height-1), (100, 100, 100), 1)
    
    # Bottom status bar with larger text
    cv2.rectangle(mini_frame, (0, mini_height-25), (mini_width, mini_height), (0, 0, 0), -1)
    cv2.putText(mini_frame, "AIMBOT ACTIVE - Press Q to quit", (5, mini_height-5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    return mini_frame

with mss.mss() as sct:
    screen_center_x = monitor["width"] // 2
    screen_center_y = monitor["height"] // 2
    
    # Create window and position it
    cv2.namedWindow("Mini Aimbot", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Mini Aimbot", mini_width, mini_height)
    
    # Position in bottom-right corner
    cv2.moveWindow("Mini Aimbot", 1700, 900)  # Adjust for your screen
    
    while True:
        frame = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        
        results = model.predict(frame, conf=0.5)
        
        enemy_boxes = []
        for r in results:
            for box in r.boxes.xyxy:
                enemy_boxes.append(box)
        
        target = get_closest_enemy(enemy_boxes, screen_center_x, screen_center_y)
        shot_fired = False
        
        if target:
            cx, cy, x1, y1, x2, y2 = target
            
            # Shoot if enemy is within crosshair radius
            if abs(cx - screen_center_x) < center_radius and abs(cy - screen_center_y) < center_radius:
                if time.time() - last_shot > shot_delay:
                    pydirectinput.click()
                    last_shot = time.time()
                    shot_fired = True
        
        # Create mini game view with all markings
        mini_view = create_mini_game_view(frame, enemy_boxes, target, shot_fired,
                                         screen_center_x, screen_center_y)
        
        cv2.imshow("Mini Aimbot", mini_view)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()