import cv2
import time
from ultralytics import YOLO
from tracker_utils import draw_tracks
from object_analytics import count_object, log_event

# -------------------------
# Load YOLOv8 Model
# -------------------------
model = YOLO("yolov8m.pt")

# -------------------------
# Video Source
# -------------------------
cap = cv2.VideoCapture(0)

# Optional: Set higher camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# -------------------------
# CREATE RESIZABLE WINDOW ✅
# -------------------------
window_name = "Advanced YOLO Analytics System"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)   # allows resize
cv2.resizeWindow(window_name, 1280, 720)          # default size

# allow maximize/minimize normally
cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_NORMAL
)

# -------------------------
# Parameters
# -------------------------
line_y = 300
prev_time = 0

# -------------------------
# Main Loop
# -------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------------------------
    # Detection + Tracking
    # -------------------------
    results = model.track(
        frame,
        persist=True,
        conf=0.4
    )

    annotated_frame = frame.copy()

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        for box, track_id, cls in zip(boxes, ids, classes):

            x1, y1, x2, y2 = map(int, box)
            track_id = int(track_id)
            label = model.names[int(cls)]

            # Draw Bounding Box
            cv2.rectangle(annotated_frame,
                          (x1, y1),
                          (x2, y2),
                          (0, 255, 0), 2)

            cv2.putText(annotated_frame,
                        f"{label} ID:{track_id}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0), 2)

            # Draw trajectory
            cx, cy = draw_tracks(annotated_frame,
                                 track_id,
                                 box)

            # Counting logic
            in_c, out_c = count_object(track_id, cy, line_y)

            # Log event
            log_event(label, track_id)

    # -------------------------
    # Draw Counting Line
    # -------------------------
    cv2.line(annotated_frame,
             (0, line_y),
             (frame.shape[1], line_y),
             (0, 0, 255), 3)

    # -------------------------
    # FPS Calculation
    # -------------------------
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time

    cv2.putText(annotated_frame,
                f"FPS: {int(fps)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0), 2)

    cv2.putText(annotated_frame,
                f"IN: {in_c}  OUT: {out_c}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255), 2)

    # -------------------------
    # SHOW WINDOW (Resizable)
    # -------------------------
    cv2.imshow(window_name, annotated_frame)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------
# Cleanup
# -------------------------
cap.release()
cv2.destroyAllWindows()