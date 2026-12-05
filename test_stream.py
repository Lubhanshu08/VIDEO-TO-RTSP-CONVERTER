import json
import os
import sys
import time
import cv2


def resolve_rtsp_url():
    if len(sys.argv) > 1:
        arg = sys.argv[1].strip()
        if arg.isdigit():
            return f"rtsp://localhost:{arg}/live"
        return arg

    state_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".controller_state.json")
    if os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            if state.get("rtsp_url"):
                return state["rtsp_url"]
        except Exception:
            pass

    return "rtsp://localhost:8554/live"


rtsp_url = resolve_rtsp_url()
print(f"Connecting to RTSP Stream: {rtsp_url}")

cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print("Error: Could not open RTSP stream.")
    exit(1)

print("Successfully connected to RTSP stream!")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Stream Resolution: {width}x{height} @ {fps:.1f} FPS")

frame_count = 0
start_time = time.time()

while frame_count < 30:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break
    frame_count += 1

elapsed = time.time() - start_time
print(f"Read {frame_count} frames in {elapsed:.2f}s ({frame_count/elapsed:.1f} FPS)")

cap.release()
print("RTSP Stream test completed successfully!")
