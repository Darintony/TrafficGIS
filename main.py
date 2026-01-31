
import cv2
from ultralytics import YOLO
import json
import time

# Load YOLOv8 model (Nano version for speed)
model = YOLO("yolov8n.pt")

# Load your video file
cap = cv2.VideoCapture("video.mp4")

# Counting Line Configuration
line_y = 350
offset = 15
car_count = 0
counted_ids = set()

last_save_time = time.time()
SAVE_INTERVAL = 5  # Export data every 5 seconds

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 600))

    # AI Tracking: Lower confidence to catch more vehicles
    results = model.track(
        frame,
        persist=True,
        conf=0.2,
        classes=[2, 3, 5, 7],  # Car, Motorbike, Bus, Truck
        verbose=False
    )

    # Draw the yellow counting line
    cv2.line(frame, (0, line_y), (800, line_y), (0, 255, 255), 2)

    for result in results:
        if result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # Counting Logic
                if (line_y - offset) < cy < (line_y + offset):
                    if track_id not in counted_ids:
                        counted_ids.add(track_id)
                        car_count += 1

                # Visuals: Bounding boxes and centroids
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    # UI Overlay on video
    cv2.putText(frame, f"Vehicle Count: {car_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)

    # GIS Data Bridge: Matches HTML 'congestion' key
    current_time = time.time()
    if current_time - last_save_time >= SAVE_INTERVAL:
        traffic_data = {
            "camera_id": "Kochi_Vyttila_01",
            "geometry": {
                "type": "Point",
                "coordinates": [76.3167, 9.9667]  # Lon, Lat
            },
            "count": car_count,
            "congestion": "Heavy" if car_count > 15 else "Normal",
            "timestamp": time.ctime()
        }

        with open("live_traffic.json", "w") as f:
            json.dump(traffic_data, f, indent=4)

        last_save_time = current_time

    cv2.imshow("Mapathon AI Backend", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()