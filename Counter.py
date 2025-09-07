from ultralytics import YOLO

model = YOLO("runs/detect/enemy_weapon_model2/weights/best.pt")

results = model.predict("test_images/Screenshot 2025-09-04 211430.png", show=True, save=True, conf=0.1)

for r in results:
    print(r.boxes)  # prints detected boxes, scores, class IDs
