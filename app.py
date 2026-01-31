from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import json
import time

app = Flask(__name__)
model = YOLO("yolov8n.pt")

# Configuration
line_y, offset, car_count, counted_ids = 350, 15, 0, set()

def generate_frames():
    """AI Logic: Tracks vehicles and yields processed video frames."""
    global car_count
    cap = cv2.VideoCapture("video.mp4")
    last_save_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop video for demo
            continue

        frame = cv2.resize(frame, (800, 600))
        # Filter classes: 2:car, 3:motorcycle, 5:bus, 7:truck
        results = model.track(frame, persist=True, conf=0.2, classes=[2,3,5,7], verbose=False)
        
        cv2.line(frame, (0, line_y), (800, line_y), (0, 255, 255), 2)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                # Logic: Count vehicle when crossing the line
                if (line_y - offset) < cy < (line_y + offset) and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    car_count += 1
                
                # Draw visual tracking proof on the frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{track_id}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        # Encode frame as JPEG to stream to the browser
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- Routes Must Be Defined Before app.run() ---

@app.route('/')
def index():
    """Serves the main dashboard page."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Streams the AI-processed video with tracking boxes."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/traffic_data')
def traffic_data():
    """Feeds live counts and statuses to the GIS map and graph."""
    global car_count
    data = {
        "Vyttila_Hub": {
            "location": [9.9667, 76.3167],
            "count": car_count,
            "congestion": "Heavy" if car_count > 15 else "Normal"
        },
        "Edappally_Junction": {
            "location": [10.0251, 76.3115],
            "count": 12, 
            "congestion": "Normal"
        },
        "MG_Road": {
            "location": [9.9723, 76.2844],
            "count": 42,
            "congestion": "Heavy"
        }
    }
    return jsonify(data)

# --- Start the Server ---
if __name__ == "__main__":
    # Ensure this is the very last line
    app.run(debug=True, port=5000)