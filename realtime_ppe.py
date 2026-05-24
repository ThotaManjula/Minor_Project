import cv2
from ultralytics import YOLO
from flask import Flask, Response

# Load YOLO model
model = YOLO("best.pt")

# Map only the classes we want
DISPLAY_CLASSES = {4: "Helmet", 6: "Person", 7: "Vest"}

# OpenCV video capture
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

app = Flask(__name__)  # <-- fixed here

def generate_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        class_ids = results.boxes.cls.int().cpu().tolist()

        annotated = frame.copy()
        person_count = 0
        helmet_count = 0
        vest_count = 0

        for i, cls_id in enumerate(class_ids):
            if cls_id not in DISPLAY_CLASSES:
                continue

            class_name = DISPLAY_CLASSES[cls_id]
            x1, y1, x2, y2 = map(int, boxes[i])

            if class_name == "Person":
                person_count += 1
                label = f"Person {person_count}"
                color = (0, 255, 255)
            elif class_name == "Helmet":
                helmet_count += 1
                label = "Helmet"
                color = (0, 255, 0)
            elif class_name == "Vest":
                vest_count += 1
                label = "Vest"
                color = (255, 255, 0)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Dashboard background
        cv2.rectangle(annotated, (30, 30), (330, 150), (0, 0, 0), -1)

        # Dashboard text
        cv2.putText(annotated, f"Persons : {person_count}", (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(annotated, f"Helmets : {helmet_count}", (50, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, f"Vests   : {vest_count}", (50, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', annotated)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return """
    <html>
    <head>
        <title>PPE Dashboard</title>
    </head>
    <body>
        <h1>PPE Dashboard Stream</h1>
        <img src="/video_feed" width="1280" height="720"/>
    </body>
    </html>
    """

if __name__ == "__main__":  # <-- fixed here
    app.run(host='0.0.0.0', port=5000, debug=False)
