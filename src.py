import cv2
import time
import numpy as np
from ultralytics import YOLO
import platform
from datetime import datetime
import os

# --------------------- Platform beep ---------------------
def beep_alert():
    if platform.system() == "Windows":
        import winsound
        winsound.Beep(1000, 300)
    else:
        import os
        os.system('echo -e "\a"')

# --------------------- Camera setup ---------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Camera not found. Check connection and permissions.")

# --------------------- YOLO model ---------------------
model = YOLO("yolov8n.pt")

# --------------------- Logging & tracking ---------------------
object_memory = {}
unique_objects = set()
frame_count = 0
start_time = time.time()

log_file = open("detection_log.txt", "w")
log_file.write("=== AI Drone Detection Log ===\n\n")

person_folder = "detected_persons"
os.makedirs(person_folder, exist_ok=True)

# --------------------- Constants ---------------------
FOCAL_LENGTH = 600
KNOWN_WIDTH = 0.5  # meters
SPEED_THRESHOLD = 50  # pixels/sec
MIN_OBSTACLE_DISTANCE = 1.2  # meters

# --------------------- Helper Functions ---------------------
def log_event(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_file.write(f"[{timestamp}] {message}\n")
    log_file.flush()

def estimate_distance(box_width):
    return (KNOWN_WIDTH * FOCAL_LENGTH / box_width) if box_width else 0

def obstacle_movement(distance, x_center, frame_width):
    move_distance = max(0, MIN_OBSTACLE_DISTANCE - distance)
    if distance >= MIN_OBSTACLE_DISTANCE:
        return "SAFE", 0
    if x_center < frame_width / 3:
        return "MOVE RIGHT", move_distance
    elif x_center > 2 * frame_width / 3:
        return "MOVE LEFT", move_distance
    else:
        return "MOVE BACK", move_distance

def detect_red_landing_pad(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 100, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 50])
    upper_red2 = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.GaussianBlur(mask, (5,5), 0)
    landing_pads = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:
            continue
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.array(box, dtype=np.int32)
        landing_pads.append(box)
    return landing_pads

def draw_arrow_to_pad(frame, pad):
    frame_h, frame_w = frame.shape[:2]
    pad_center = np.mean(pad, axis=0).astype(int)
    frame_center = (frame_w//2, frame_h//2)
    cv2.arrowedLine(frame, tuple(frame_center), tuple(pad_center), (0,255,255), 2, tipLength=0.1)
    cv2.putText(frame, "Go to Landing Pad", (10, frame_h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

def draw_heatmap_legend(heatmap_frame):
    h, w = heatmap_frame.shape[:2]
    legend = np.zeros((h, 50, 3), dtype=np.uint8)
    for i in range(h):
        ratio = i / h
        color = cv2.applyColorMap(np.array([[int(255 * ratio)]], dtype=np.uint8), cv2.COLORMAP_JET)[0][0]
        legend[h-i-1,:] = color
    heatmap_frame[:, -60:-10] = legend
    cv2.putText(heatmap_frame, "High Motion", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    cv2.putText(heatmap_frame, "Low Motion", (5, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

# --------------------- Motion heatmap initialization ---------------------
ret, frame = cap.read()
frame_h, frame_w = frame.shape[:2]
heatmap_accum = np.zeros((frame_h, frame_w), dtype=np.float32)
prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# --------------------- Main loop ---------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_diff = cv2.absdiff(gray, prev_gray)
    _, motion_mask = cv2.threshold(frame_diff, 25, 1, cv2.THRESH_BINARY)
    heatmap_accum += motion_mask
    prev_gray = gray.copy()

    results = model.track(frame, persist=True)
    closest_distance = 999
    obstacle_direction = "SAFE"
    move_distance = 0

    for result in results:
        if not hasattr(result, "boxes") or result.boxes is None or len(result.boxes) == 0:
            continue
        boxes = result.boxes

        for box in boxes:
            if not hasattr(box, "cls") or not hasattr(box, "conf"):
                continue

            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            confidence = float(box.conf[0]) * 100

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame_w, x2), min(frame_h, y2)
            x_center = (x1 + x2) // 2
            y_center = (y1 + y2) // 2
            box_width = x2 - x1
            distance = estimate_distance(box_width)

            if distance < closest_distance:
                closest_distance = distance
                obstacle_direction, move_distance = obstacle_movement(distance, x_center, frame_w)

            prev_pos = object_memory.get(label, None)
            if prev_pos:
                dx = x_center - prev_pos[0]
                dy = y_center - prev_pos[1]
                dt = max(1 / max(frame_count/(time.time()-start_time), 1), 0.001)
                speed = np.sqrt(dx**2 + dy**2)/dt
                if speed > SPEED_THRESHOLD:
                    log_event(f"ALERT: {label} moving fast! Speed: {speed:.2f} px/s | Confidence: {confidence:.1f}%")
                    beep_alert()
                    cv2.arrowedLine(frame, prev_pos, (x_center, y_center), (0,0,255), 2, tipLength=0.2)
            object_memory[label] = (x_center, y_center)

            if label not in unique_objects:
                unique_objects.add(label)
                log_event(f"{label} detected | Distance: {distance:.2f}m | Confidence: {confidence:.1f}%")

            if label.lower() == "person":
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{person_folder}/person_{timestamp}_{int(confidence)}.jpg"
                person_crop = frame[y1:y2, x1:x2]
                cv2.imwrite(filename, person_crop)

            if distance < 0.5:
                color = (0,0,255)
            elif distance < 1.0:
                color = (0,255,255)
            else:
                color = (0,255,0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {distance:.2f}m", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    landing_pads = detect_red_landing_pad(frame)
    for idx, pad in enumerate(landing_pads):
        if idx == 0:
            cv2.drawContours(frame, [pad], 0, (0,0,255), 2)
            draw_arrow_to_pad(frame, pad)
    if landing_pads:
        log_event(f"Landing pad detected at {len(landing_pads)} location(s)")

    heatmap_normalized = cv2.normalize(heatmap_accum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)
    # Mark safe zones (low motion)
    safe_mask = heatmap_accum < 1
    heatmap_colored[safe_mask] = [0,255,0]
    draw_heatmap_legend(heatmap_colored)

    dashboard = np.hstack((frame, heatmap_colored))
    fps = frame_count / (time.time() - start_time)
    cv2.putText(dashboard, f"FPS: {fps:.2f}", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
    cv2.putText(dashboard, f"Obstacle: {obstacle_direction} {move_distance:.2f}m", (10,45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

    cv2.imshow("Drone Dashboard", dashboard)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
log_file.close()