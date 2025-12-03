import cv2
import time
import numpy as np
from yolo_model import YOLOModel
from collections import deque

# --- CONFIG ---
YOLO_CFG = r"C:\Users\sumir\Desktop\New folder\car-speed-detector\yolov4-tiny.cfg"
YOLO_WEIGHTS = r"C:\Users\sumir\Desktop\New folder\car-speed-detector\yolov4-tiny.weights"
YOLO_NAMES = r"C:\Users\sumir\Desktop\New folder\car-speed-detector\coco.names"

# --- PARAMETERS ---
REAL_WORLD_DISTANCE = 30  # meters between entry and exit (region selected)
DIRECTION = 'top-to-bottom'  # or 'top-to-bottom'

# --- GLOBALS FOR INTERFACE ---
entry_line = None
exit_line = None
setting_entry = True

# --- MOUSE CALLBACK ---
def set_line(event, x, y, flags, param):
    global entry_line, exit_line, setting_entry
    if event == cv2.EVENT_LBUTTONDOWN:
        if setting_entry:
            entry_line = ((0, y), (param['width'], y))
            setting_entry = False
        else:
            exit_line = ((0, y), (param['width'], y))
            print("Entry and exit lines set. Close window to start detection.")

# --- TRACKING ---
class Track:
    def __init__(self, maxlen=30):
        self.centroids = deque(maxlen=maxlen)
        self.entry_time = None
        self.exit_time = None
        self.speed = None
        self.final_speed = None
        self.missed_frames = 0  # Track smoothing: count missed frames

VIDEO_SOURCE = r"C:\Users\sumir\Desktop\New folder\car-speed-detector\test3.mp4"
FPS = 30  # Set your video FPS here

ssd_model = YOLOModel(YOLO_CFG, YOLO_WEIGHTS, YOLO_NAMES)
cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

ret, frame = cap.read()
height, width = frame.shape[:2]

# --- SET ENTRY/EXIT LINES ---
cv2.namedWindow('Set Entry/Exit Lines')
cv2.setMouseCallback('Set Entry/Exit Lines', set_line, {'width': width})

while True:
    temp = frame.copy()
    if entry_line:
        cv2.line(temp, entry_line[0], entry_line[1], (255,0,0), 2)
    if exit_line:
        cv2.line(temp, exit_line[0], exit_line[1], (0,0,255), 2)
    msg = 'Click to set ENTRY line' if setting_entry else 'Click to set EXIT line'
    cv2.putText(temp, msg, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
    cv2.imshow('Set Entry/Exit Lines', temp)
    if cv2.waitKey(1) & 0xFF == ord('q') or (entry_line and exit_line):
        break
cv2.destroyWindow('Set Entry/Exit Lines')

# --- MAIN DETECTION LOOP ---
car_tracks = {}
car_id = 0
frame_num = 0
SMOOTHING_FRAMES = 5  # Number of frames to keep track alive if not detected

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1
    boxes = ssd_model.detect_cars(frame)
    centroids = []
    matched_tracks = set()
    # --- Draw bounding boxes for each detection and write speed under box ---
    for box in boxes:
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Track car by centroid
        found = False
        for tid, track in car_tracks.items():
            if len(track.centroids) > 0 and np.linalg.norm(np.array(track.centroids[-1]) - np.array([cx, cy])) < 50:
                track.centroids.append((cx, cy))
                track.missed_frames = 0  # Reset missed frames on match
                matched_tracks.add(tid)
                found = True
                break
        if not found:
            car_tracks[car_id] = Track()
            car_tracks[car_id].centroids.append((cx, cy))
            car_id += 1
        centroids.append((cx, cy))

    # Track smoothing: increment missed_frames for unmatched tracks
    for tid, track in list(car_tracks.items()):
        if tid not in matched_tracks:
            track.missed_frames += 1
        else:
            track.missed_frames = 0
        if track.missed_frames > SMOOTHING_FRAMES:
            del car_tracks[tid]

    # --- Check for line crossing and calculate speed ---
    for tid, track in car_tracks.items():
        if len(track.centroids) < 2:
            continue
        prev = track.centroids[-2]
        curr = track.centroids[-1]
        entry_y = entry_line[0][1]
        exit_y = exit_line[0][1]
        # 1. Car enters entry region
        if DIRECTION == 'bottom-to-top':
            crossed_entry = prev[1] > entry_y and curr[1] <= entry_y
            crossed_exit = prev[1] > exit_y and curr[1] <= exit_y
        else:
            crossed_entry = prev[1] < entry_y and curr[1] >= entry_y
            crossed_exit = prev[1] < exit_y and curr[1] >= exit_y
        if crossed_entry and track.entry_time is None:
            track.entry_time = frame_num / FPS
        # 2. Car exits exit region
        if crossed_exit and track.exit_time is None and track.entry_time is not None:
            track.exit_time = frame_num / FPS
            time_taken = track.exit_time - track.entry_time
            if time_taken > 0:
                # 3. Calculate speed
                track.speed = (REAL_WORLD_DISTANCE / time_taken) * 3.6  # m/s to km/h
                # 4. Save to file
                with open("car_speeds.txt", "a") as f:
                    f.write(f"Car {tid}: {track.speed:.2f} km/h\n")

    # --- Draw everything ---
    for box in boxes:
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        # Find matching track for this box
        matched_speed = None
        for tid, track in car_tracks.items():
            if len(track.centroids) > 0:
                tcx, tcy = track.centroids[-1]
                if abs(cx - tcx) < 20 and abs(cy - tcy) < 20:
                    # Only update speed if it has been set (car exited region)
                    if hasattr(track, 'final_speed') and track.final_speed is not None:
                        matched_speed = track.final_speed
                    elif track.speed:
                        matched_speed = track.speed
                        # Save final speed so it doesn't change after exit
                        track.final_speed = track.speed
                    break
        if matched_speed is None:
            matched_speed = 0.0
        text = f"Speed: {matched_speed:.2f} km/h"
        cv2.putText(frame, text, (x1, y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    if entry_line:
        cv2.line(frame, entry_line[0], entry_line[1], (255,0,0), 2)
    if exit_line:
        cv2.line(frame, exit_line[0], exit_line[1], (0,0,255), 2)
    cv2.imshow('Car Speed Detector', frame)
    # Slow down video playback for better detection
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()