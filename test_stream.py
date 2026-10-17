import cv2
import time

rtsp_url = "rtsp://localhost:8554/live"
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
