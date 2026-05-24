import cv2
from ultralytics import YOLO

# Load your trained YOLOv11 model
model = YOLO("best.pt")

# Get class names
names = model.names
print("✅ Model loaded successfully!")
print("Classes:", names)

# Define helper function
def is_overlapping(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB
    return not (ax2 < bx1 or ax1 > bx2 or ay2 < by1 or ay1 > by2)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    detections = results[0]
    persons, helmets, vests = [], [], []

    # Parse detections
    for box in detections.boxes:
        cls_id = int(box.cls[0])
        label = names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = (255, 255, 255)
        if label == "Person":
            persons.append((x1, y1, x2, y2))
        elif label == "Helmet":
            helmets.append((x1, y1, x2, y2))
            color = (0, 255, 0)
        elif label == "Vest":
            vests.append((x1, y1, x2, y2))
            color = (255, 165, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Highlight missing PPE
    for person_box in persons:
        has_vest = any(is_overlapping(person_box, vbox) for vbox in vests)
        has_helmet = any(is_overlapping(person_box, hbox) for hbox in helmets)

        if not has_vest or not has_helmet:
            x1, y1, x2, y2 = person_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            missing = []
            if not has_helmet:
                missing.append("Helmet")
            if not has_vest:
                missing.append("Vest")
            cv2.putText(frame, f"Missing: {', '.join(missing)}",
                        (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Show output
    cv2.imshow("Real-Time PPE Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
