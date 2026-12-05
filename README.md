# ANPR RTSP Video Stream & Live Controller

A complete RTSP streaming server and interactive controller for `recording.mp4` designed specifically for ANPR / Computer Vision testing.

---

## 🚀 Quick Start

1. **Start the Controller & Stream:**
   Double-click [`start_controller.bat`](start_controller.bat) (or run `python stream_controller.py`).
   This automatically starts:
   - MediaMTX RTSP Server (default port `8554`, automatically switches to the next free port if busy)
   - Low-latency H.264 stream pipeline
   - Web Control Dashboard (default at [http://localhost:5000](http://localhost:5000), automatically switches to the next free port if busy)

   Optional flags: `python stream_controller.py --video path/to/video.mp4 --port 5000 --rtsp-port 8554 --no-browser`

2. **Stop the Controller & Stream:**
   Double-click [`stop_controller.bat`](stop_controller.bat).

---

## 🎮 How to Control the Stream

Open the **Web Dashboard** at **[http://localhost:5000](http://localhost:5000)** (or from your phone/laptop on the same Wi-Fi using `http://<YOUR_LAN_IP>:5000`).

### Dashboard Features:
- **Change Recording Directly in the UI:** Switch videos on the fly without editing code — pick from workspace/recent videos, browse folders & drives on the PC, use the native OS **Browse PC...** file picker, paste a file path, or drag-and-drop upload a video file.
- **Live Video Preview:** Monitor what the RTSP stream is currently broadcasting with resolution, FPS, and timeline hover preview.
- **⏯ Play / Pause:** Freezes the stream on the current frame. Connected ANPR clients / VLC stay connected without dropping or timing out.
- **🔁 Loop Toggle:** Toggle continuous looping on or off.
- **⏮ Restart:** Instantly resets the video to `00:00:00`.
- **🎚 Interactive Timeline Scrubber:** Drag the slider to seek to any point in the recording.
- **⏪ -10s / +10s ⏩:** Quick skip buttons.
- **◀ 1 Frame / 1 Frame ▶:** Step frame-by-frame (ideal for zooming in on license plates!).
- **⏱ Playback Speed:** Change speed to `0.25x`, `0.5x`, `1.0x`, `1.5x`, `2.0x`, or `4.0x`.

### Keyboard Shortcuts (in the Web Dashboard):
- <kbd>Space</kbd> : Play / Pause
- <kbd>R</kbd> : Restart from Beginning
- <kbd>L</kbd> : Toggle Loop
- <kbd>O</kbd> : Open Recording Switcher
- <kbd>&larr;</kbd> / <kbd>&rarr;</kbd> : Skip -10s / +10s
- <kbd>,</kbd> / <kbd>.</kbd> : Previous / Next Frame

---

## 📡 RTSP Stream URLs for ANPR

| Destination | RTSP URL |
| :--- | :--- |
| **Local Machine** | `rtsp://localhost:8554/live` |
| **Local Network (Ethernet)** | `rtsp://192.168.1.101:8554/live` |
| **Local Network (Wi-Fi)** | `rtsp://192.168.0.26:8554/live` |

---

## 🤖 REST API for Programmatic Control

You can also control the stream via HTTP requests from your ANPR scripts:

- **Play:** `POST http://localhost:5000/api/play`
- **Pause:** `POST http://localhost:5000/api/pause`
- **Toggle:** `POST http://localhost:5000/api/toggle`
- **Restart from Beginning:** `POST http://localhost:5000/api/restart`
- **Seek to Time (seconds):** `POST http://localhost:5000/api/seek` with body `{"seconds": 120.0}`
- **Seek Relative (+/- seconds):** `POST http://localhost:5000/api/seek_delta` with body `{"delta": 10}`
- **Step Frame (+/- frames):** `POST http://localhost:5000/api/step` with body `{"delta": 1}`
- **Set Speed:** `POST http://localhost:5000/api/speed` with body `{"speed": 0.5}`
- **Set Loop:** `POST http://localhost:5000/api/loop` with body `{"loop": true}`
- **List Recordings:** `GET http://localhost:5000/api/videos/list`
- **Switch Recording:** `POST http://localhost:5000/api/videos/select` with body `{"path": "C:/videos/sample.mp4"}`
- **Upload Recording:** `POST http://localhost:5000/api/videos/upload` (`multipart/form-data` `file`)
- **Get Status:** `GET http://localhost:5000/api/status`

---

## 🐍 OpenCV Python Receiver Example

Run `python test_stream.py` to test reading from the stream:

```python
import cv2

cap = cv2.VideoCapture("rtsp://localhost:8554/live")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Process frame with your ANPR / YOLO model
    
    cv2.imshow("ANPR Live Stream", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```
