"""
ANPR RTSP Stream Controller & Web Dashboard
Provides full playback control over the RTSP live stream:
- Play / Pause (freezes stream without disconnecting clients)
- Restart from beginning (00:00:00)
- Seek to any timestamp / timeline scrubbing
- Frame-by-frame forward / backward step
- Playback speed control (0.25x to 4.0x)
- Web UI & REST API for programmatic / remote control
"""

import os
import sys
import time
import socket
import threading
import subprocess
import cv2
from flask import Flask, render_template_string, Response, jsonify, request
import webbrowser

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_FILE = os.path.join(WORKSPACE_DIR, "recording.mp4")
MEDIAMTX_EXE = os.path.join(WORKSPACE_DIR, "mediamtx.exe")
MEDIAMTX_CONF = os.path.join(WORKSPACE_DIR, "mediamtx.yml")
RTSP_URL = "rtsp://localhost:8554/live"

app = Flask(__name__)

def get_lan_ips():
    ips = []
    try:
        hostname = socket.gethostname()
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.append(ip)
    except Exception:
        pass
    return ips

class RTSPStreamController:
    def __init__(self, video_path):
        self.video_path = video_path
        self.lock = threading.Lock()
        
        # Probe video
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {self.video_path}")
        
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_seconds = self.total_frames / self.fps
        cap.release()

        # State
        self.is_running = True
        self.is_paused = False
        self.speed = 1.0
        self.loop = True
        self.current_frame = 0
        self.seek_target_frame = None
        self.step_delta = 0
        
        # Frames cache for preview & holding pause
        self.last_frame_bytes = None
        self.last_frame_bgr = None
        self.last_preview_jpeg = None
        
        # Subprocesses
        self.mediamtx_proc = None
        self.ffmpeg_proc = None
        
        # Threads
        self.stream_thread = None

    def start_mediamtx_if_needed(self):
        # Check if port 8554 is open
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.5)
        is_port_open = False
        try:
            s.connect(("127.0.0.1", 8554))
            is_port_open = True
        except Exception:
            is_port_open = False
        finally:
            s.close()
            
        if not is_port_open:
            print("[Controller] Starting MediaMTX server...")
            cmd = [MEDIAMTX_EXE, MEDIAMTX_CONF]
            self.mediamtx_proc = subprocess.Popen(
                cmd,
                cwd=WORKSPACE_DIR,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            time.sleep(1.0)
            print("[Controller] MediaMTX server started.")
        else:
            print("[Controller] MediaMTX is already running on port 8554.")

    def start_ffmpeg_pipeline(self):
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "warning",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}",
            "-pix_fmt", "bgr24",
            "-r", f"{int(round(self.fps))}",
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-tune", "zerolatency",
            "-b:v", "4500k",
            "-maxrate", "6000k",
            "-bufsize", "8000k",
            "-g", f"{int(round(self.fps))}",
            "-pix_fmt", "yuv420p",
            "-rtsp_transport", "tcp",
            "-f", "rtsp",
            RTSP_URL
        ]
        return subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    def run_stream_loop(self):
        cap = cv2.VideoCapture(self.video_path)
        self.ffmpeg_proc = self.start_ffmpeg_pipeline()
        
        base_interval = 1.0 / self.fps
        next_tick = time.monotonic()
        
        # Read first frame
        ret, frame = cap.read()
        if ret:
            self.last_frame_bgr = frame
            self.last_frame_bytes = frame.tobytes()
            self.current_frame = 1
            self._update_preview_jpeg(frame)
        
        while self.is_running:
            start_loop_time = time.monotonic()
            
            with self.lock:
                # 1. Handle Seek
                if self.seek_target_frame is not None:
                    target = max(0, min(self.total_frames - 1, self.seek_target_frame))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    self.current_frame = target
                    self.seek_target_frame = None
                    ret, frame = cap.read()
                    if ret:
                        self.current_frame += 1
                        self.last_frame_bgr = frame
                        self.last_frame_bytes = frame.tobytes()
                        self._update_preview_jpeg(frame)

                # 2. Handle Step (while paused)
                elif self.step_delta != 0:
                    target = max(0, min(self.total_frames - 1, self.current_frame + self.step_delta - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    self.current_frame = target
                    self.step_delta = 0
                    ret, frame = cap.read()
                    if ret:
                        self.current_frame += 1
                        self.last_frame_bgr = frame
                        self.last_frame_bytes = frame.tobytes()
                        self._update_preview_jpeg(frame)

                # 3. Handle Normal Playback or Paused
                elif not self.is_paused:
                    ret, frame = cap.read()
                    if not ret:
                        if self.loop:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            self.current_frame = 0
                            ret, frame = cap.read()
                        else:
                            self.is_paused = True
                    
                    if ret:
                        self.current_frame += 1
                        self.last_frame_bgr = frame
                        self.last_frame_bytes = frame.tobytes()
                        if self.current_frame % 5 == 0:
                            self._update_preview_jpeg(frame)
                
                cur_speed = self.speed
                is_p = self.is_paused

            # Push frame to FFmpeg (even if paused, repeat the frame so the RTSP connection is kept active!)
            if self.last_frame_bytes and self.ffmpeg_proc and self.ffmpeg_proc.stdin:
                try:
                    self.ffmpeg_proc.stdin.write(self.last_frame_bytes)
                except (BrokenPipeError, OSError):
                    print("[Controller] FFmpeg pipe broken, restarting FFmpeg...")
                    try:
                        self.ffmpeg_proc.kill()
                    except Exception:
                        pass
                    self.ffmpeg_proc = self.start_ffmpeg_pipeline()
                    time.sleep(0.2)

            # Precise timing
            interval = base_interval if is_p else (base_interval / max(0.1, cur_speed))
            next_tick += interval
            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
            elif sleep_time < -0.5:
                next_tick = time.monotonic()

        cap.release()
        if self.ffmpeg_proc:
            try:
                self.ffmpeg_proc.stdin.close()
                self.ffmpeg_proc.terminate()
            except Exception:
                pass

    def _update_preview_jpeg(self, frame):
        # Resize to 640x360 for fast web transmission
        try:
            small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            _, buf = cv2.imencode('.jpg', small, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            self.last_preview_jpeg = buf.tobytes()
        except Exception:
            pass

    def start(self):
        self.start_mediamtx_if_needed()
        self.stream_thread = threading.Thread(target=self.run_stream_loop, daemon=True)
        self.stream_thread.start()

    def play(self):
        with self.lock:
            self.is_paused = False

    def pause(self):
        with self.lock:
            self.is_paused = True

    def toggle(self):
        with self.lock:
            self.is_paused = not self.is_paused
            return self.is_paused

    def restart(self):
        with self.lock:
            self.seek_target_frame = 0
            self.is_paused = False

    def seek_seconds(self, seconds):
        with self.lock:
            target_frame = int(seconds * self.fps)
            self.seek_target_frame = target_frame

    def seek_delta(self, seconds_delta):
        with self.lock:
            cur_sec = self.current_frame / self.fps
            target_sec = max(0, min(self.duration_seconds, cur_sec + seconds_delta))
            self.seek_target_frame = int(target_sec * self.fps)

    def step(self, frames_delta):
        with self.lock:
            self.is_paused = True
            self.step_delta = frames_delta

    def set_speed(self, speed):
        with self.lock:
            self.speed = float(speed)

    def set_loop(self, loop):
        with self.lock:
            self.loop = bool(loop)

    def get_status(self):
        with self.lock:
            cur_sec = self.current_frame / self.fps
            return {
                "is_paused": self.is_paused,
                "current_time": cur_sec,
                "current_time_str": self._format_time(cur_sec),
                "total_time": self.duration_seconds,
                "total_time_str": self._format_time(self.duration_seconds),
                "current_frame": self.current_frame,
                "total_frames": self.total_frames,
                "fps": self.fps,
                "speed": self.speed,
                "loop": self.loop,
                "rtsp_url": RTSP_URL,
                "lan_ips": get_lan_ips()
            }

    @staticmethod
    def _format_time(seconds):
        seconds = max(0, int(seconds))
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    def stop(self):
        self.is_running = False
        if self.ffmpeg_proc:
            try:
                self.ffmpeg_proc.kill()
            except Exception:
                pass
        if self.mediamtx_proc:
            try:
                self.mediamtx_proc.kill()
            except Exception:
                pass

controller = RTSPStreamController(VIDEO_FILE)

# Flask Web UI
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ANPR RTSP Stream Controller</title>
  <style>
    :root {
      --bg: #0f172a;
      --card-bg: #1e293b;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --text: #f8fafc;
      --muted: #94a3b8;
      --border: #334155;
      --danger: #ef4444;
      --success: #10b981;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 24px 16px;
    }
    .container {
      width: 100%;
      max-width: 900px;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    .header h1 {
      font-size: 1.5rem;
      font-weight: 700;
      letter-spacing: -0.5px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: 9999px;
      font-size: 0.85rem;
      font-weight: 600;
      background: rgba(16, 185, 129, 0.15);
      color: var(--success);
      border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge.paused {
      background: rgba(239, 68, 68, 0.15);
      color: var(--danger);
      border-color: rgba(239, 68, 68, 0.3);
    }
    .pulse-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: currentColor;
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      box-shadow: 0 10px 25px -5px rgba(0,0,0,0.4);
    }
    .preview-box {
      width: 100%;
      aspect-ratio: 16/9;
      background: #000;
      border-radius: 10px;
      overflow: hidden;
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .preview-box img {
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .timeline-container {
      display: flex;
      flex-direction: column;
      gap: 8px;
      margin-top: 15px;
    }
    .timeline-slider {
      -webkit-appearance: none;
      width: 100%;
      height: 8px;
      border-radius: 4px;
      background: var(--border);
      outline: none;
      cursor: pointer;
      transition: background 0.2s;
    }
    .timeline-slider::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: var(--accent);
      cursor: pointer;
      box-shadow: 0 0 10px rgba(59, 130, 246, 0.5);
    }
    .time-labels {
      display: flex;
      justify-content: space-between;
      font-size: 0.9rem;
      font-family: monospace;
      color: var(--muted);
    }
    .controls-grid {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      align-items: center;
      gap: 12px;
      margin-top: 15px;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 10px 18px;
      border-radius: 8px;
      font-size: 0.95rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: #273549;
      color: var(--text);
      cursor: pointer;
      user-select: none;
      transition: all 0.15s ease;
    }
    .btn:hover {
      background: #334155;
      border-color: #475569;
    }
    .btn:active {
      transform: scale(0.97);
    }
    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      padding: 12px 24px;
      font-size: 1.05rem;
    }
    .btn-primary:hover {
      background: var(--accent-hover);
    }
    .btn-danger {
      background: rgba(239, 68, 68, 0.15);
      border-color: rgba(239, 68, 68, 0.4);
      color: var(--danger);
    }
    .btn-danger:hover {
      background: rgba(239, 68, 68, 0.25);
    }
    .chips-group {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .chip {
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 0.85rem;
      background: #273549;
      color: var(--muted);
      border: 1px solid var(--border);
      cursor: pointer;
      transition: all 0.15s;
    }
    .chip.active {
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
      font-weight: 600;
    }
    .urls-card {
      font-size: 0.9rem;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .url-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: #111827;
      padding: 10px 14px;
      border-radius: 8px;
      font-family: monospace;
      border: 1px solid #1f2937;
      word-break: break-all;
    }
    .copy-btn {
      background: none;
      border: none;
      color: var(--accent);
      cursor: pointer;
      font-size: 0.85rem;
      font-weight: 600;
      margin-left: 10px;
      white-space: nowrap;
    }
    .shortcuts-hint {
      color: var(--muted);
      font-size: 0.8rem;
      text-align: center;
      margin-top: 10px;
    }
    .shortcuts-hint kbd {
      background: #334155;
      padding: 2px 6px;
      border-radius: 4px;
      color: #f1f5f9;
      border: 1px solid #475569;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>📹 ANPR RTSP Stream Controller</h1>
      <div id="liveBadge" class="badge">
        <div class="pulse-dot"></div>
        <span id="liveStatusText">LIVE STREAMING</span>
      </div>
    </div>

    <div class="card">
      <div class="preview-box">
        <img id="videoPreview" src="/video_feed" alt="Live Preview">
      </div>

      <div class="timeline-container">
        <input type="range" id="timeSlider" class="timeline-slider" min="0" max="100" value="0" step="0.5">
        <div class="time-labels">
          <span id="currentTime">00:00:00</span>
          <span id="frameCounter">Frame: 0 / 0</span>
          <span id="totalTime">00:00:00</span>
        </div>
      </div>

      <div class="controls-grid">
        <button class="btn btn-danger" onclick="cmd('restart')">⏮ Start from Beginning</button>
        <button class="btn" onclick="cmd('seek_delta', {delta: -10})">⏪ -10s</button>
        <button class="btn" onclick="cmd('step', {delta: -1})">◀ 1 Frame</button>
        <button id="playBtn" class="btn btn-primary" onclick="cmd('toggle')">⏸ Pause</button>
        <button class="btn" onclick="cmd('step', {delta: 1})">1 Frame ▶</button>
        <button class="btn" onclick="cmd('seek_delta', {delta: 10})">+10s ⏩</button>
      </div>

      <div class="controls-grid" style="margin-top: 14px;">
        <span style="color: var(--muted); font-size: 0.85rem;">Playback Speed:</span>
        <div class="chips-group">
          <button class="chip" onclick="setSpeed(0.25)">0.25x</button>
          <button class="chip" onclick="setSpeed(0.5)">0.5x</button>
          <button class="chip active" id="speed-1.0" onclick="setSpeed(1.0)">1.0x</button>
          <button class="chip" onclick="setSpeed(1.5)">1.5x</button>
          <button class="chip" onclick="setSpeed(2.0)">2.0x</button>
        </div>
      </div>

      <div class="shortcuts-hint">
        Keyboard Shortcuts: <kbd>Space</kbd> Play/Pause &bull; <kbd>R</kbd> Restart &bull; <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> Seek &bull; <kbd>,</kbd>/<kbd>.</kbd> Step Frames
      </div>
    </div>

    <div class="card urls-card">
      <div style="font-weight: 600; margin-bottom: 4px;">📡 RTSP Stream Links for your ANPR software:</div>
      <div class="url-row">
        <span>rtsp://localhost:8554/live</span>
        <button class="copy-btn" onclick="copyUrl('rtsp://localhost:8554/live')">Copy Local</button>
      </div>
      <div id="lanUrls"></div>
    </div>
  </div>

  <script>
    let isDraggingSlider = false;
    let totalDuration = 1;

    const timeSlider = document.getElementById('timeSlider');
    const currentTimeEl = document.getElementById('currentTime');
    const totalTimeEl = document.getElementById('totalTime');
    const frameCounterEl = document.getElementById('frameCounter');
    const playBtn = document.getElementById('playBtn');
    const liveBadge = document.getElementById('liveBadge');
    const liveStatusText = document.getElementById('liveStatusText');

    timeSlider.addEventListener('mousedown', () => { isDraggingSlider = true; });
    timeSlider.addEventListener('touchstart', () => { isDraggingSlider = true; });

    timeSlider.addEventListener('change', () => {
      isDraggingSlider = false;
      const targetTime = parseFloat(timeSlider.value);
      cmd('seek', { seconds: targetTime });
    });

    timeSlider.addEventListener('input', () => {
      currentTimeEl.innerText = formatTime(timeSlider.value);
    });

    function formatTime(sec) {
      sec = Math.max(0, Math.floor(sec));
      const h = String(Math.floor(sec / 3600)).padStart(2, '0');
      const m = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
      const s = String(sec % 60).padStart(2, '0');
      return `${h}:${m}:${s}`;
    }

    async function cmd(action, params = {}) {
      try {
        await fetch(`/api/${action}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(params)
        });
        updateStatus();
      } catch (e) {
        console.error(e);
      }
    }

    function setSpeed(speed) {
      document.querySelectorAll('.chip').forEach(el => el.classList.remove('active'));
      event.target.classList.add('active');
      cmd('speed', { speed: speed });
    }

    async function updateStatus() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();
        
        totalDuration = data.total_time;
        timeSlider.max = data.total_time;
        totalTimeEl.innerText = data.total_time_str;
        frameCounterEl.innerText = `Frame: ${data.current_frame} / ${data.total_frames}`;

        if (!isDraggingSlider) {
          timeSlider.value = data.current_time;
          currentTimeEl.innerText = data.current_time_str;
        }

        if (data.is_paused) {
          playBtn.innerHTML = '▶ Play';
          playBtn.className = 'btn btn-primary';
          liveBadge.className = 'badge paused';
          liveStatusText.innerText = 'PAUSED';
        } else {
          playBtn.innerHTML = '⏸ Pause';
          playBtn.className = 'btn btn-primary';
          liveBadge.className = 'badge';
          liveStatusText.innerText = 'LIVE STREAMING';
        }

        // Render LAN IPs
        if (data.lan_ips && data.lan_ips.length > 0) {
          const lanContainer = document.getElementById('lanUrls');
          lanContainer.innerHTML = data.lan_ips.map(ip => `
            <div class="url-row" style="margin-top: 6px;">
              <span>rtsp://${ip}:8554/live</span>
              <button class="copy-btn" onclick="copyUrl('rtsp://${ip}:8554/live')">Copy LAN</button>
            </div>
          `).join('');
        }
      } catch (err) {
        console.error("Status update error", err);
      }
    }

    function copyUrl(text) {
      navigator.clipboard.writeText(text);
      alert('Copied to clipboard: ' + text);
    }

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        cmd('toggle');
      } else if (e.code === 'KeyR') {
        cmd('restart');
      } else if (e.code === 'ArrowLeft') {
        cmd('seek_delta', { delta: -10 });
      } else if (e.code === 'ArrowRight') {
        cmd('seek_delta', { delta: 10 });
      } else if (e.code === 'Comma') {
        cmd('step', { delta: -1 });
      } else if (e.code === 'Period') {
        cmd('step', { delta: 1 });
      }
    });

    setInterval(updateStatus, 500);
    updateStatus();
  </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/api/status')
def api_status():
    return jsonify(controller.get_status())

@app.route('/api/play', methods=['POST'])
def api_play():
    controller.play()
    return jsonify({"success": True})

@app.route('/api/pause', methods=['POST'])
def api_pause():
    controller.pause()
    return jsonify({"success": True})

@app.route('/api/toggle', methods=['POST'])
def api_toggle():
    is_paused = controller.toggle()
    return jsonify({"success": True, "is_paused": is_paused})

@app.route('/api/restart', methods=['POST'])
def api_restart():
    controller.restart()
    return jsonify({"success": True})

@app.route('/api/seek', methods=['POST'])
def api_seek():
    data = request.get_json() or {}
    sec = float(data.get('seconds', 0))
    controller.seek_seconds(sec)
    return jsonify({"success": True})

@app.route('/api/seek_delta', methods=['POST'])
def api_seek_delta():
    data = request.get_json() or {}
    delta = float(data.get('delta', 0))
    controller.seek_delta(delta)
    return jsonify({"success": True})

@app.route('/api/step', methods=['POST'])
def api_step():
    data = request.get_json() or {}
    delta = int(data.get('delta', 1))
    controller.step(delta)
    return jsonify({"success": True})

@app.route('/api/speed', methods=['POST'])
def api_speed():
    data = request.get_json() or {}
    speed = float(data.get('speed', 1.0))
    controller.set_speed(speed)
    return jsonify({"success": True})

@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            if controller.last_preview_jpeg:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + controller.last_preview_jpeg + b'\r\n')
            time.sleep(0.08) # ~12 fps preview stream to save bandwidth
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

def main():
    print("=" * 60)
    print("Starting ANPR RTSP Stream Controller...")
    print(f"Video File: {VIDEO_FILE}")
    print(f"RTSP Stream URL: {RTSP_URL}")
    print("Web Dashboard: http://localhost:5000")
    print("=" * 60)

    controller.start()

    # Open browser automatically after 1.5 seconds
    def open_browser():
        time.sleep(1.5)
        webbrowser.open("http://localhost:5000")
    
    threading.Thread(target=open_browser, daemon=True).start()

    try:
        # Run Flask server
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\nStopping controller...")
    finally:
        controller.stop()

if __name__ == "__main__":
    main()
