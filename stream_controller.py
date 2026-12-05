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
import json
import errno
import string
import socket
import argparse
import threading
import subprocess
from collections import deque
import cv2
import numpy as np
from flask import Flask, render_template_string, Response, jsonify, request
from werkzeug.serving import make_server
from werkzeug.utils import secure_filename
import webbrowser

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_FILE = os.path.join(WORKSPACE_DIR, "recording.mp4")
MEDIAMTX_EXE = os.path.join(WORKSPACE_DIR, "mediamtx.exe")
MEDIAMTX_CONF = os.path.join(WORKSPACE_DIR, "mediamtx.yml")
RUNTIME_STATE_FILE = os.path.join(WORKSPACE_DIR, ".controller_state.json")
SETTINGS_FILE = os.path.join(WORKSPACE_DIR, ".controller_settings.json")
RECORDINGS_DIR = os.path.join(WORKSPACE_DIR, "recordings")
UPLOADS_DIR = os.path.join(WORKSPACE_DIR, "uploads")

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".m4v", ".webm", ".ts", ".mts", ".flv", ".wmv", ".mpg", ".mpeg"
}

DEFAULT_WEB_PORT = 5000
DEFAULT_RTSP_PORT = 8554
DEFAULT_RTP_PORT = 8000
DEFAULT_RTCP_PORT = 8001
DEFAULT_HLS_PORT = 8888
DEFAULT_WEBRTC_PORT = 8889
DEFAULT_WEBRTC_UDP_PORT = 8189

RTSP_URL = f"rtsp://localhost:{DEFAULT_RTSP_PORT}/live"

app = Flask(__name__)


def format_file_size(size_bytes):
    size = float(max(0, size_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024.0
    return "0 B"


def is_video_filename(filename):
    return os.path.splitext(filename)[1].lower() in VIDEO_EXTENSIONS


def load_settings():
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_settings(settings):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
    except OSError:
        pass


def record_recent_video(path):
    norm_path = os.path.abspath(path)
    settings = load_settings()
    recent = [
        p for p in settings.get("recent_videos", [])
        if isinstance(p, str) and os.path.normcase(os.path.abspath(p)) != os.path.normcase(norm_path)
        and os.path.isfile(p)
    ]
    recent.insert(0, norm_path)
    settings["last_video"] = norm_path
    settings["recent_videos"] = recent[:10]
    save_settings(settings)


def _video_entry(path):
    abs_path = os.path.abspath(path)
    stat = os.stat(abs_path)
    return {
        "name": os.path.basename(abs_path),
        "path": abs_path,
        "folder": os.path.dirname(abs_path),
        "size_bytes": stat.st_size,
        "size_human": format_file_size(stat.st_size),
        "modified": stat.st_mtime,
    }


def list_workspace_videos():
    seen = set()
    entries = []
    for folder in (WORKSPACE_DIR, RECORDINGS_DIR, UPLOADS_DIR):
        if not os.path.isdir(folder):
            continue
        try:
            names = sorted(os.listdir(folder), key=str.lower)
        except OSError:
            continue
        for name in names:
            full = os.path.abspath(os.path.join(folder, name))
            key = os.path.normcase(full)
            if key in seen or not os.path.isfile(full) or not is_video_filename(name):
                continue
            seen.add(key)
            try:
                entries.append(_video_entry(full))
            except OSError:
                continue
    return entries


def get_recent_videos():
    settings = load_settings()
    entries = []
    seen = set()
    for p in settings.get("recent_videos", []):
        if not isinstance(p, str):
            continue
        abs_p = os.path.abspath(p)
        key = os.path.normcase(abs_p)
        if key in seen or not os.path.isfile(abs_p) or not is_video_filename(abs_p):
            continue
        seen.add(key)
        try:
            entries.append(_video_entry(abs_p))
        except OSError:
            continue
    return entries


def probe_video_file(path):
    """Validate and inspect a video file, returning (metadata, first_frame_bgr)."""
    if not path or not isinstance(path, str):
        raise ValueError("No video path provided.")
    norm_path = os.path.abspath(os.path.expanduser(path.strip().strip('"')))
    if not os.path.isfile(norm_path):
        raise ValueError(f"Video file not found: {norm_path}")

    cap = cv2.VideoCapture(norm_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"OpenCV could not open video file: {norm_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 240:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            raise ValueError(f"Could not decode any video frames from: {norm_path}")
        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]
    finally:
        cap.release()

    duration_seconds = (total_frames / fps) if total_frames > 0 else 0.0
    meta = {
        "path": norm_path,
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_seconds": duration_seconds,
    }
    return meta, first_frame


def resolve_initial_video(explicit_path=None):
    """Pick the initial video from CLI/env, saved settings, default recording.mp4, or workspace."""
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    env_video = os.environ.get("VIDEO_FILE")
    if env_video:
        candidates.append(env_video)
    last_video = load_settings().get("last_video")
    if last_video:
        candidates.append(last_video)
    candidates.append(VIDEO_FILE)
    for item in list_workspace_videos():
        candidates.append(item["path"])

    for candidate in candidates:
        if not candidate:
            continue
        abs_candidate = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isfile(abs_candidate):
            try:
                probe_video_file(abs_candidate)
                return abs_candidate
            except ValueError:
                continue
    return None


def browse_directory(target_dir=None):
    """Return quick shortcuts/drives or directory contents for the in-browser file picker."""
    quick_places = []
    home = os.path.expanduser("~")
    for label, path in (
        ("Project Folder", WORKSPACE_DIR),
        ("Uploads", UPLOADS_DIR),
        ("Recordings", RECORDINGS_DIR),
        ("Downloads", os.path.join(home, "Downloads")),
        ("Videos", os.path.join(home, "Videos")),
        ("Desktop", os.path.join(home, "Desktop")),
    ):
        if os.path.isdir(path):
            quick_places.append({"name": label, "path": os.path.abspath(path)})

    drives = []
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            drive = f"{letter}:\\"
            if os.path.isdir(drive):
                drives.append({"name": drive, "path": drive})
    else:
        drives.append({"name": "/", "path": "/"})

    if not target_dir:
        return {
            "current_dir": "",
            "parent_dir": "",
            "quick_places": quick_places,
            "drives": drives,
            "folders": [],
            "videos": list_workspace_videos(),
        }

    resolved = os.path.abspath(os.path.expanduser(target_dir.strip()))
    if not os.path.isdir(resolved):
        raise ValueError(f"Folder not found: {resolved}")

    parent = os.path.dirname(resolved)
    if parent == resolved:
        parent = ""

    folders = []
    videos = []
    try:
        names = sorted(os.listdir(resolved), key=str.lower)
    except OSError as exc:
        raise ValueError(f"Cannot read folder {resolved}: {exc}") from exc

    for name in names:
        full = os.path.join(resolved, name)
        try:
            if os.path.isdir(full):
                folders.append({"name": name, "path": full})
            elif os.path.isfile(full) and is_video_filename(name):
                videos.append(_video_entry(full))
        except OSError:
            continue

    return {
        "current_dir": resolved,
        "parent_dir": parent,
        "quick_places": quick_places,
        "drives": drives,
        "folders": folders,
        "videos": videos,
    }


def open_native_file_dialog(initial_dir=None):
    """Launch a foreground OS file picker in a helper process to keep Flask threads safe."""
    start_dir = initial_dir if initial_dir and os.path.isdir(initial_dir) else WORKSPACE_DIR
    ext_patterns = " ".join(f"*{ext}" for ext in sorted(VIDEO_EXTENSIONS))
    script = (
        "import json, sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        "root.update()\n"
        "path = filedialog.askopenfilename("
        "parent=root, "
        "title='Select Video Recording for RTSP Stream', "
        "initialdir=sys.argv[1], "
        "filetypes=[('Video Files', sys.argv[2]), ('All Files', '*.*')]"
        ")\n"
        "root.destroy()\n"
        "print(json.dumps({'path': path or ''}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, start_dir, ext_patterns],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "Could not open native file dialog.")
    payload = json.loads((proc.stdout or "{}").strip().splitlines()[-1])
    return payload.get("path") or None


def make_placeholder_frame(width=1280, height=720):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (22, 17, 13)  # BGR dark slate
    cv2.putText(
        frame,
        "NO RECORDING LOADED",
        (width // 2 - 235, height // 2 - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Choose or upload a video in the Web Dashboard",
        (width // 2 - 275, height // 2 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    return frame


def _parse_port_env(name, default):
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        port = int(raw)
        return port if 1 <= port <= 65535 else default
    except ValueError:
        return default


def _can_bind(family, sock_type, host, port, ignore_unsupported=False):
    """Return True if (host, port) can be bound exclusively for the given socket type."""
    sock = None
    try:
        sock = socket.socket(family, sock_type)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        return True
    except OSError as exc:
        if ignore_unsupported:
            win_err = getattr(exc, "winerror", None)
            if exc.errno in (
                errno.EAFNOSUPPORT,
                errno.EADDRNOTAVAIL,
                errno.EPROTONOSUPPORT,
            ) or win_err in (10047, 10049, 10043):
                return True
        return False
    finally:
        if sock is not None:
            sock.close()


def is_port_available(port, proto="tcp"):
    """Check whether a TCP or UDP port is free across IPv4 and IPv6 addresses."""
    if not (1 <= port <= 65535):
        return False
    sock_type = socket.SOCK_STREAM if proto == "tcp" else socket.SOCK_DGRAM
    if not _can_bind(socket.AF_INET, sock_type, "0.0.0.0", port):
        return False
    if proto == "tcp" and not _can_bind(socket.AF_INET, sock_type, "127.0.0.1", port):
        return False
    if socket.has_ipv6 and not _can_bind(
        socket.AF_INET6, sock_type, "::", port, ignore_unsupported=True
    ):
        return False
    if proto == "tcp":
        # Some servers (e.g. Go/MediaMTX on Windows) allow SO_REUSEADDR binds while listening.
        if _is_tcp_listening("127.0.0.1", port, timeout=0.03):
            return False
        if socket.has_ipv6 and _is_tcp_listening(
            "::1", port, timeout=0.03, family=socket.AF_INET6
        ):
            return False
    return True


def find_free_port(preferred_port, proto="tcp", exclude=None):
    """Return the first available port starting at preferred_port, skipping excluded ports."""
    excluded = set(exclude or ())
    for port in range(preferred_port, 65536):
        if port not in excluded and is_port_available(port, proto=proto):
            return port
    for port in range(1024, preferred_port):
        if port not in excluded and is_port_available(port, proto=proto):
            return port
    raise RuntimeError(f"No free {proto.upper()} ports available (preferred {preferred_port}).")


def find_free_udp_pair(preferred_even_port, exclude=None):
    """Return a consecutive (even, even+1) pair of available UDP ports for RTP/RTCP."""
    excluded = set(exclude or ())
    start = preferred_even_port if preferred_even_port % 2 == 0 else preferred_even_port + 1
    for port in range(start, 65535, 2):
        if (
            port not in excluded
            and (port + 1) not in excluded
            and is_port_available(port, proto="udp")
            and is_port_available(port + 1, proto="udp")
        ):
            return port, port + 1
    for port in range(1024, start, 2):
        if (
            port not in excluded
            and (port + 1) not in excluded
            and is_port_available(port, proto="udp")
            and is_port_available(port + 1, proto="udp")
        ):
            return port, port + 1
    raise RuntimeError(
        f"No free consecutive UDP port pair available (preferred {preferred_even_port})."
    )


def _is_tcp_listening(host, port, timeout=0.15, family=socket.AF_INET):
    sock = None
    try:
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0
    except OSError:
        return False
    finally:
        if sock is not None:
            sock.close()


def _drain_stream(pipe, buffer):
    """Continuously drain subprocess output into a bounded deque so pipes never block."""
    try:
        for line in pipe:
            buffer.append(line.rstrip())
    except Exception:
        pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass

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
    def __init__(self, video_path=None, preferred_rtsp_port=DEFAULT_RTSP_PORT, web_port=DEFAULT_WEB_PORT):
        self.lock = threading.Lock()
        self.preferred_rtsp_port = preferred_rtsp_port
        self.rtsp_port = preferred_rtsp_port
        self.web_port = web_port
        self.hls_port = DEFAULT_HLS_PORT
        self.webrtc_port = DEFAULT_WEBRTC_PORT
        self.reserved_tcp_ports = set()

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

        # Subprocesses & threads
        self.mediamtx_proc = None
        self.ffmpeg_proc = None
        self._runtime_state_active = False
        self._pending_switch = None
        self.stream_thread = None

        # Initialize video source (or standby placeholder if none exists yet)
        self.video_path = ""
        self.has_video = False
        self.width = 1280
        self.height = 720
        self.fps = 25.0
        self.total_frames = 0
        self.duration_seconds = 0.0

        if video_path:
            self._apply_initial_video(video_path)
        else:
            placeholder = make_placeholder_frame(self.width, self.height)
            self.last_frame_bgr = placeholder
            self.last_frame_bytes = placeholder.tobytes()
            self._update_preview_jpeg(placeholder)

    def _apply_initial_video(self, video_path):
        meta, first_frame = probe_video_file(video_path)
        self.video_path = meta["path"]
        self.has_video = True
        self.width = meta["width"]
        self.height = meta["height"]
        self.fps = meta["fps"]
        self.total_frames = meta["total_frames"]
        self.duration_seconds = meta["duration_seconds"]
        self.last_frame_bgr = first_frame
        self.last_frame_bytes = first_frame.tobytes()
        self._update_preview_jpeg(first_frame)

    @property
    def rtsp_url(self):
        return f"rtsp://localhost:{self.rtsp_port}/live"

    def _allocate_mediamtx_ports(self, exclude_tcp, exclude_udp):
        """Select available TCP and UDP ports for MediaMTX listeners without overlap."""
        used_tcp = set(exclude_tcp)
        used_udp = set(exclude_udp)

        rtsp_port = find_free_port(self.preferred_rtsp_port, proto="tcp", exclude=used_tcp)
        used_tcp.add(rtsp_port)

        hls_port = find_free_port(DEFAULT_HLS_PORT, proto="tcp", exclude=used_tcp)
        used_tcp.add(hls_port)

        webrtc_port = find_free_port(DEFAULT_WEBRTC_PORT, proto="tcp", exclude=used_tcp)
        used_tcp.add(webrtc_port)

        rtp_port, rtcp_port = find_free_udp_pair(DEFAULT_RTP_PORT, exclude=used_udp)
        used_udp.update((rtp_port, rtcp_port))

        webrtc_udp_port = find_free_port(DEFAULT_WEBRTC_UDP_PORT, proto="udp", exclude=used_udp)
        used_udp.add(webrtc_udp_port)

        return {
            "rtsp": rtsp_port,
            "hls": hls_port,
            "webrtc": webrtc_port,
            "rtp": rtp_port,
            "rtcp": rtcp_port,
            "webrtc_udp": webrtc_udp_port,
        }

    def start_mediamtx(self):
        """Start MediaMTX on the preferred RTSP port or automatically fall back if busy."""
        failed_tcp = set()
        failed_udp = set()
        max_attempts = 5

        for attempt in range(1, max_attempts + 1):
            ports = self._allocate_mediamtx_ports(failed_tcp, failed_udp)
            if attempt == 1 and ports["rtsp"] != self.preferred_rtsp_port:
                print(
                    f"[Controller] RTSP port {self.preferred_rtsp_port} is busy, "
                    f"using port {ports['rtsp']} instead."
                )

            env = os.environ.copy()
            env.update({
                "MTX_RTSPADDRESS": f":{ports['rtsp']}",
                "MTX_RTPADDRESS": f":{ports['rtp']}",
                "MTX_RTCPADDRESS": f":{ports['rtcp']}",
                "MTX_HLSADDRESS": f":{ports['hls']}",
                "MTX_WEBRTCADDRESS": f":{ports['webrtc']}",
                "MTX_WEBRTCLOCALUDPADDRESS": f":{ports['webrtc_udp']}",
            })
            # Disable protocols unused by this controller unless explicitly enabled in env.
            env.setdefault("MTX_RTMP", "no")
            env.setdefault("MTX_SRT", "no")
            env.setdefault("MTX_MOQ", "no")

            print(f"[Controller] Starting MediaMTX server on RTSP port {ports['rtsp']}...")
            proc = subprocess.Popen(
                [MEDIAMTX_EXE, MEDIAMTX_CONF],
                cwd=WORKSPACE_DIR,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            log_lines = deque(maxlen=50)
            threading.Thread(
                target=_drain_stream, args=(proc.stdout, log_lines), daemon=True
            ).start()

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                if _is_tcp_listening("127.0.0.1", ports["rtsp"]):
                    # Allow subsequent MediaMTX listeners (HLS/WebRTC) to finish binding.
                    time.sleep(0.25)
                    if proc.poll() is not None:
                        break
                    self.mediamtx_proc = proc
                    self.rtsp_port = ports["rtsp"]
                    self.hls_port = ports["hls"]
                    self.webrtc_port = ports["webrtc"]
                    self.reserved_tcp_ports = {ports["rtsp"], ports["hls"], ports["webrtc"]}
                    print(f"[Controller] MediaMTX server started on port {self.rtsp_port}.")
                    return
                time.sleep(0.1)

            # Either exited prematurely or timed out; clean up and try fresh ports.
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()

            err_tail = " | ".join(list(log_lines)[-3:])
            print(
                f"[Controller] MediaMTX startup attempt {attempt} failed on RTSP port "
                f"{ports['rtsp']} ({err_tail or 'no output'}), retrying on another port..."
            )
            failed_tcp.update((ports["rtsp"], ports["hls"], ports["webrtc"]))
            failed_udp.update((ports["rtp"], ports["rtcp"], ports["webrtc_udp"]))

        raise RuntimeError("Failed to start MediaMTX after multiple port fallback attempts.")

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
            self.rtsp_url
        ]
        return subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    def _stop_ffmpeg(self):
        proc = self.ffmpeg_proc
        self.ffmpeg_proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def _apply_pending_switch(self, cap, stream_sig):
        with self.lock:
            pending = self._pending_switch
            self._pending_switch = None
        if pending is None:
            return cap, stream_sig, False

        new_path, meta, first_frame, done_event, result = pending
        new_cap = cv2.VideoCapture(new_path)
        if not new_cap.isOpened():
            result["error"] = f"Could not open video file: {new_path}"
            done_event.set()
            return cap, stream_sig, False

        if cap is not None:
            cap.release()
        cap = new_cap

        ret, frame = cap.read()
        if not ret or frame is None:
            frame = first_frame

        new_sig = (meta["width"], meta["height"], int(round(meta["fps"])))
        needs_ffmpeg_restart = (self.ffmpeg_proc is None) or (new_sig != stream_sig)

        with self.lock:
            self.video_path = new_path
            self.has_video = True
            self.width = meta["width"]
            self.height = meta["height"]
            self.fps = meta["fps"]
            self.total_frames = meta["total_frames"]
            self.duration_seconds = meta["duration_seconds"]
            self.current_frame = 1 if ret else 0
            self.seek_target_frame = None
            self.step_delta = 0
            self.is_paused = False
            self.last_frame_bgr = frame
            self.last_frame_bytes = frame.tobytes()
            self._update_preview_jpeg(frame)

        if needs_ffmpeg_restart:
            self._stop_ffmpeg()
            # Give MediaMTX a brief moment to release the previous publisher session on /live.
            time.sleep(0.15)
            self.ffmpeg_proc = self.start_ffmpeg_pipeline()
            if self._runtime_state_active:
                _write_runtime_state(self.web_port)
            stream_sig = new_sig

        print(
            f"[Controller] Switched recording to: {os.path.basename(new_path)} "
            f"({self.width}x{self.height} @ {self.fps:.2f} FPS)"
        )
        done_event.set()
        return cap, stream_sig, True

    def switch_video(self, new_path):
        """Validate and hot-swap the active recording without restarting the server."""
        meta, first_frame = probe_video_file(new_path)
        norm_path = meta["path"]

        if self.stream_thread is not None and self.stream_thread.is_alive():
            done_event = threading.Event()
            result = {}
            with self.lock:
                self._pending_switch = (norm_path, meta, first_frame, done_event, result)
            if not done_event.wait(timeout=10.0):
                raise RuntimeError("Timed out switching video recording.")
            if result.get("error"):
                raise RuntimeError(result["error"])
        else:
            with self.lock:
                self._apply_initial_video(norm_path)
                self.current_frame = 0
                self.seek_target_frame = None
                self.step_delta = 0
                self.is_paused = False

        record_recent_video(norm_path)
        return self.get_status()

    def run_stream_loop(self):
        cap = cv2.VideoCapture(self.video_path) if (self.has_video and self.video_path) else None
        stream_sig = (self.width, self.height, int(round(self.fps)))
        self.ffmpeg_proc = self.start_ffmpeg_pipeline()
        if self._runtime_state_active:
            _write_runtime_state(self.web_port)

        base_interval = 1.0 / max(1.0, self.fps)
        next_tick = time.monotonic()

        if cap is not None and cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                self.last_frame_bgr = frame
                self.last_frame_bytes = frame.tobytes()
                self.current_frame = 1
                self._update_preview_jpeg(frame)

        while self.is_running:
            cap, stream_sig, switched = self._apply_pending_switch(cap, stream_sig)
            if switched:
                base_interval = 1.0 / max(1.0, self.fps)
                next_tick = time.monotonic()

            with self.lock:
                if not switched and cap is not None and self.has_video:
                    max_frame = max(0, self.total_frames - 1) if self.total_frames > 0 else 0

                    # 1. Handle Seek
                    if self.seek_target_frame is not None:
                        target = max(0, min(max_frame, self.seek_target_frame)) if self.total_frames > 0 else max(0, self.seek_target_frame)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                        self.current_frame = target
                        self.seek_target_frame = None
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            self.current_frame += 1
                            self.last_frame_bgr = frame
                            self.last_frame_bytes = frame.tobytes()
                            self._update_preview_jpeg(frame)

                    # 2. Handle Step (while paused)
                    elif self.step_delta != 0:
                        target = max(0, min(max_frame, self.current_frame + self.step_delta - 1)) if self.total_frames > 0 else max(0, self.current_frame + self.step_delta - 1)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                        self.current_frame = target
                        self.step_delta = 0
                        ret, frame = cap.read()
                        if ret and frame is not None:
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

                        if ret and frame is not None:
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
                    if not self.is_running:
                        break
                    print("[Controller] FFmpeg pipe broken, restarting FFmpeg...")
                    self._stop_ffmpeg()
                    self.ffmpeg_proc = self.start_ffmpeg_pipeline()
                    if self._runtime_state_active:
                        _write_runtime_state(self.web_port)
                    time.sleep(0.2)

            # Precise timing
            interval = base_interval if is_p else (base_interval / max(0.1, cur_speed))
            next_tick += interval
            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
            elif sleep_time < -0.5:
                next_tick = time.monotonic()

        if cap is not None:
            cap.release()
        self._stop_ffmpeg()

    def _update_preview_jpeg(self, frame):
        try:
            h, w = frame.shape[:2]
            scale = min(768.0 / max(1, w), 432.0 / max(1, h), 1.0)
            target_size = (max(2, int(round(w * scale))), max(2, int(round(h * scale))))
            small = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
            _, buf = cv2.imencode('.jpg', small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            self.last_preview_jpeg = buf.tobytes()
        except Exception:
            pass

    def start(self):
        self.start_mediamtx()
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
            cur_sec = (self.current_frame / self.fps) if self.fps > 0 else 0.0
            return {
                "has_video": self.has_video,
                "video_path": self.video_path,
                "video_name": os.path.basename(self.video_path) if self.video_path else "No recording loaded",
                "width": self.width,
                "height": self.height,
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
                "rtsp_url": self.rtsp_url,
                "rtsp_port": self.rtsp_port,
                "web_port": self.web_port,
                "hls_port": self.hls_port,
                "webrtc_port": self.webrtc_port,
                "hls_url": f"http://localhost:{self.hls_port}/live/index.m3u8",
                "webrtc_url": f"http://localhost:{self.webrtc_port}/live",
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
        self._stop_ffmpeg()
        if self.mediamtx_proc is not None:
            try:
                if self.mediamtx_proc.poll() is None:
                    self.mediamtx_proc.kill()
                self.mediamtx_proc.wait(timeout=2.0)
            except Exception:
                pass


controller = RTSPStreamController(resolve_initial_video())

# Flask Web UI
HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ANPR RTSP Studio</title>
  <style>
    :root {
      --bg: #070b14;
      --bg-glow-1: rgba(59, 130, 246, 0.14);
      --bg-glow-2: rgba(16, 185, 129, 0.09);
      --panel: rgba(15, 23, 42, 0.86);
      --panel-solid: #0f172a;
      --surface: #162033;
      --surface-hover: #1e293b;
      --border: rgba(148, 163, 184, 0.16);
      --border-strong: rgba(148, 163, 184, 0.28);
      --text: #f8fafc;
      --text-soft: #cbd5e1;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --accent-soft: rgba(59, 130, 246, 0.16);
      --success: #10b981;
      --success-soft: rgba(16, 185, 129, 0.14);
      --amber: #f59e0b;
      --amber-soft: rgba(245, 158, 11, 0.14);
      --danger: #ef4444;
      --danger-soft: rgba(239, 68, 68, 0.14);
      --radius: 16px;
      --radius-sm: 10px;
      --shadow: 0 20px 50px -15px rgba(0, 0, 0, 0.65);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background-color: var(--bg);
      background-image:
        radial-gradient(ellipse 80% 55% at 15% -10%, var(--bg-glow-1), transparent),
        radial-gradient(ellipse 65% 45% at 90% 0%, var(--bg-glow-2), transparent);
      color: var(--text);
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      min-height: 100vh;
      padding: 20px 24px 36px;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }

    .app-shell {
      max-width: 1320px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }

    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 14px;
      padding: 14px 20px;
      background: var(--panel);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-icon {
      width: 40px;
      height: 40px;
      border-radius: 12px;
      background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%);
      display: grid;
      place-items: center;
      color: #fff;
      box-shadow: 0 8px 20px -6px rgba(59, 130, 246, 0.7);
      flex-shrink: 0;
    }

    .brand-title {
      font-size: 1.1rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text);
    }

    .brand-sub {
      font-size: 0.78rem;
      color: var(--muted);
    }

    .topbar-right {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }

    .source-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      font-size: 0.82rem;
      color: var(--text-soft);
      max-width: 300px;
    }

    .source-pill span {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .status-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 13px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      background: var(--success-soft);
      color: var(--success);
      border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .status-badge.paused {
      background: var(--amber-soft);
      color: var(--amber);
      border-color: rgba(245, 158, 11, 0.35);
    }

    .status-badge.standby {
      background: var(--surface);
      color: var(--muted);
      border-color: var(--border);
    }

    .pulse-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: currentColor;
      box-shadow: 0 0 0 0 currentColor;
      animation: pulse 1.8s infinite;
    }

    .status-badge.paused .pulse-dot,
    .status-badge.standby .pulse-dot {
      animation: none;
    }

    @keyframes pulse {
      0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65); }
      70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
      100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    .workspace-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.6fr) minmax(320px, 1fr);
      gap: 20px;
      align-items: start;
    }

    @media (max-width: 1020px) {
      .workspace-grid {
        grid-template-columns: 1fr;
      }
    }

    .panel {
      background: var(--panel);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
      box-shadow: var(--shadow);
    }

    .panel-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 14px;
    }

    .panel-title {
      font-size: 0.92rem;
      font-weight: 600;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .viewport {
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #03060c;
      border-radius: 12px;
      overflow: hidden;
      border: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .viewport img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }

    .hud-row {
      position: absolute;
      top: 12px;
      left: 12px;
      right: 12px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      pointer-events: none;
      gap: 8px;
    }

    .hud-chip {
      background: rgba(7, 11, 20, 0.72);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      color: #e2e8f0;
      padding: 4px 10px;
      border-radius: 8px;
      font-size: 0.75rem;
      font-weight: 500;
      font-variant-numeric: tabular-nums;
    }

    .switching-overlay {
      position: absolute;
      inset: 0;
      background: rgba(7, 11, 20, 0.78);
      backdrop-filter: blur(6px);
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 10px;
      font-size: 0.95rem;
      font-weight: 600;
      color: var(--text);
      z-index: 5;
    }

    .switching-overlay.active {
      display: flex;
    }

    .spinner {
      width: 28px;
      height: 28px;
      border: 3px solid rgba(59, 130, 246, 0.25);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin 0.75s linear infinite;
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }

    .timeline-wrap {
      margin-top: 16px;
      position: relative;
    }

    .timeline-tooltip {
      position: absolute;
      top: -32px;
      transform: translateX(-50%);
      background: #0f172a;
      color: #f8fafc;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 0.75rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      pointer-events: none;
      opacity: 0;
      transition: opacity 0.12s;
      white-space: nowrap;
    }

    .timeline-wrap:hover .timeline-tooltip.visible {
      opacity: 1;
    }

    .timeline-slider {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 7px;
      border-radius: 999px;
      background: linear-gradient(
        to right,
        var(--accent) 0%,
        var(--accent) var(--progress, 0%),
        rgba(148, 163, 184, 0.2) var(--progress, 0%),
        rgba(148, 163, 184, 0.2) 100%
      );
      outline: none;
      cursor: pointer;
    }

    .timeline-slider::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: #fff;
      border: 3px solid var(--accent);
      box-shadow: 0 0 12px rgba(59, 130, 246, 0.65);
      cursor: pointer;
      transition: transform 0.12s ease;
    }

    .timeline-slider::-webkit-slider-thumb:hover {
      transform: scale(1.18);
    }

    .telemetry-bar {
      margin-top: 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.82rem;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-variant-numeric: tabular-nums;
    }

    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
      padding: 9px 14px;
      border-radius: var(--radius-sm);
      font-size: 0.86rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      cursor: pointer;
      user-select: none;
      transition: all 0.15s ease;
      white-space: nowrap;
    }

    .btn:hover:not(:disabled) {
      background: var(--surface-hover);
      border-color: var(--border-strong);
      transform: translateY(-1px);
    }

    .btn:active:not(:disabled) {
      transform: translateY(0);
    }

    .btn:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }

    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      box-shadow: 0 8px 20px -8px rgba(59, 130, 246, 0.8);
    }

    .btn-primary:hover:not(:disabled) {
      background: var(--accent-hover);
      border-color: var(--accent-hover);
    }

    .btn-play {
      padding: 11px 22px;
      font-size: 0.94rem;
    }

    .btn-soft-danger {
      background: var(--danger-soft);
      border-color: rgba(239, 68, 68, 0.35);
      color: #fca5a5;
    }

    .btn-soft-danger:hover:not(:disabled) {
      background: rgba(239, 68, 68, 0.24);
      border-color: rgba(239, 68, 68, 0.55);
    }

    .btn-active {
      background: var(--accent-soft);
      border-color: rgba(59, 130, 246, 0.5);
      color: #93c5fd;
    }

    .btn-sm {
      padding: 6px 10px;
      font-size: 0.78rem;
      border-radius: 8px;
    }

    .transport-row {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      align-items: center;
      gap: 9px;
      margin-top: 16px;
    }

    .speed-bar {
      margin-top: 14px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }

    .segmented {
      display: inline-flex;
      background: #0a101d;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 3px;
      gap: 2px;
      flex-wrap: wrap;
    }

    .seg-btn {
      padding: 6px 11px;
      border: none;
      background: transparent;
      color: var(--muted);
      font-size: 0.8rem;
      font-weight: 600;
      border-radius: 7px;
      cursor: pointer;
      transition: all 0.14s ease;
    }

    .seg-btn:hover {
      color: var(--text);
    }

    .seg-btn.active {
      background: var(--accent);
      color: #fff;
    }

    .shortcuts {
      font-size: 0.76rem;
      color: var(--muted);
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }

    .shortcuts kbd {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 1px 6px;
      font-family: ui-monospace, monospace;
      color: var(--text-soft);
      font-size: 0.72rem;
    }

    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 20px;
    }

    .source-card-meta {
      background: #0a101d;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .source-filename {
      font-weight: 700;
      font-size: 0.96rem;
      color: var(--text);
      word-break: break-all;
    }

    .source-path {
      font-size: 0.75rem;
      color: var(--muted);
      font-family: ui-monospace, monospace;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .meta-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 4px;
    }

    .meta-chip {
      font-size: 0.73rem;
      color: var(--text-soft);
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 3px 8px;
      border-radius: 6px;
      font-variant-numeric: tabular-nums;
    }

    .source-actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 12px;
    }

    .quick-list-label {
      margin-top: 14px;
      margin-bottom: 8px;
      font-size: 0.76rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .quick-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-height: 205px;
      overflow-y: auto;
      padding-right: 2px;
    }

    .video-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      width: 100%;
      text-align: left;
      padding: 9px 11px;
      border-radius: 10px;
      background: #0a101d;
      border: 1px solid var(--border);
      color: var(--text);
      cursor: pointer;
      transition: all 0.14s ease;
    }

    .video-item:hover {
      background: var(--surface);
      border-color: var(--border-strong);
    }

    .video-item.active {
      background: var(--accent-soft);
      border-color: rgba(59, 130, 246, 0.55);
    }

    .video-item-main {
      min-width: 0;
      flex: 1;
    }

    .video-item-name {
      font-size: 0.84rem;
      font-weight: 600;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .video-item-sub {
      font-size: 0.72rem;
      color: var(--muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .active-tag {
      font-size: 0.68rem;
      font-weight: 700;
      color: #93c5fd;
      background: rgba(59, 130, 246, 0.22);
      padding: 2px 7px;
      border-radius: 999px;
      flex-shrink: 0;
    }

    .dropzone {
      margin-top: 12px;
      border: 1.5px dashed var(--border-strong);
      border-radius: 12px;
      padding: 14px;
      text-align: center;
      background: rgba(10, 16, 29, 0.65);
      cursor: pointer;
      transition: all 0.15s ease;
    }

    .dropzone:hover,
    .dropzone.dragover {
      border-color: var(--accent);
      background: var(--accent-soft);
    }

    .dropzone-title {
      font-size: 0.83rem;
      font-weight: 600;
      color: var(--text-soft);
    }

    .dropzone-sub {
      font-size: 0.73rem;
      color: var(--muted);
      margin-top: 2px;
    }

    .url-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .url-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 9px 12px;
      border-radius: 10px;
      background: #0a101d;
      border: 1px solid var(--border);
    }

    .url-info {
      min-width: 0;
      flex: 1;
    }

    .url-label {
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }

    .url-value {
      font-size: 0.8rem;
      font-family: ui-monospace, monospace;
      color: var(--text-soft);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(3, 6, 12, 0.78);
      backdrop-filter: blur(8px);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 16px;
      z-index: 50;
    }

    .modal-backdrop.open {
      display: flex;
    }

    .modal {
      width: 100%;
      max-width: 740px;
      max-height: 88vh;
      background: var(--panel-solid);
      border: 1px solid var(--border-strong);
      border-radius: 18px;
      box-shadow: 0 30px 80px -15px rgba(0, 0, 0, 0.85);
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .modal-header {
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }

    .modal-title {
      font-size: 1rem;
      font-weight: 700;
    }

    .modal-tabs {
      display: flex;
      gap: 8px;
      padding: 12px 20px 0;
      border-bottom: 1px solid var(--border);
    }

    .tab-btn {
      padding: 8px 14px 10px;
      border: none;
      background: transparent;
      color: var(--muted);
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
      border-bottom: 2px solid transparent;
    }

    .tab-btn.active {
      color: var(--text);
      border-bottom-color: var(--accent);
    }

    .modal-body {
      padding: 18px 20px 20px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .tab-pane { display: none; flex-direction: column; gap: 14px; }
    .tab-pane.active { display: flex; }

    .path-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }

    .input {
      flex: 1;
      min-width: 200px;
      padding: 9px 12px;
      border-radius: 10px;
      border: 1px solid var(--border-strong);
      background: #070b14;
      color: var(--text);
      font-size: 0.86rem;
      font-family: ui-monospace, monospace;
      outline: none;
    }

    .input:focus {
      border-color: var(--accent);
    }

    .places-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }

    .place-chip {
      padding: 5px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-soft);
      font-size: 0.77rem;
      cursor: pointer;
    }

    .place-chip:hover {
      border-color: var(--accent);
      color: #fff;
    }

    .browser-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      background: #0a101d;
      padding: 8px 10px;
      border-radius: 10px;
      border: 1px solid var(--border);
    }

    .browser-cwd {
      flex: 1;
      font-size: 0.78rem;
      font-family: ui-monospace, monospace;
      color: var(--text-soft);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .browser-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-height: 290px;
      overflow-y: auto;
    }

    .progress-wrap {
      display: none;
      flex-direction: column;
      gap: 6px;
      background: #0a101d;
      border: 1px solid var(--border);
      padding: 12px;
      border-radius: 10px;
    }

    .progress-wrap.active {
      display: flex;
    }

    .progress-bar-bg {
      height: 8px;
      background: var(--surface);
      border-radius: 999px;
      overflow: hidden;
    }

    .progress-bar-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), #06b6d4);
      transition: width 0.12s linear;
    }

    .toast-stack {
      position: fixed;
      right: 20px;
      bottom: 20px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      z-index: 80;
    }

    .toast {
      padding: 11px 15px;
      border-radius: 12px;
      background: #111b2e;
      border: 1px solid var(--border-strong);
      color: var(--text);
      font-size: 0.85rem;
      font-weight: 500;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.5);
      animation: toastIn 0.18s ease;
    }

    .toast.success { border-color: rgba(16, 185, 129, 0.5); }
    .toast.error { border-color: rgba(239, 68, 68, 0.6); color: #fecaca; }

    @keyframes toastIn {
      from { opacity: 0; transform: translateY(8px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <header class="topbar">
      <div class="brand">
        <div class="brand-icon">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <path d="m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5"/>
            <rect x="2" y="6" width="14" height="12" rx="2"/>
          </svg>
        </div>
        <div>
          <div class="brand-title">ANPR RTSP Studio</div>
          <div class="brand-sub">Live Stream &amp; Recording Control Deck</div>
        </div>
      </div>

      <div class="topbar-right">
        <div class="source-pill" title="Active Recording">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/></svg>
          <span id="headerVideoName">{{ video_name }}</span>
        </div>
        <button class="btn btn-primary btn-sm" onclick="openSourceModal()">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
          Change Recording
        </button>
        <div id="liveBadge" class="status-badge">
          <div class="pulse-dot"></div>
          <span id="liveStatusText">LIVE STREAMING</span>
        </div>
      </div>
    </header>

    <div class="workspace-grid">
      <section class="panel">
        <div class="viewport">
          <img id="videoPreview" src="/video_feed" alt="RTSP Stream Preview">
          <div class="hud-row">
            <div class="hud-chip" id="hudResolution">--</div>
            <div class="hud-chip" id="hudPlayback">1.0x &bull; LOOP</div>
          </div>
          <div id="switchingOverlay" class="switching-overlay">
            <div class="spinner"></div>
            <div>Switching recording...</div>
          </div>
        </div>

        <div class="timeline-wrap" id="timelineWrap">
          <div class="timeline-tooltip" id="timelineTooltip">00:00:00</div>
          <input type="range" id="timeSlider" class="timeline-slider" min="0" max="100" value="0" step="0.5">
        </div>

        <div class="telemetry-bar">
          <span id="currentTime">00:00:00</span>
          <span id="frameCounter">Frame 0 / 0</span>
          <span id="totalTime">00:00:00</span>
        </div>

        <div class="transport-row">
          <button class="btn btn-soft-danger" onclick="cmd('restart')" title="Restart from beginning (R)">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polygon points="19 20 9 12 19 4 19 20"/><line x1="5" y1="19" x2="5" y2="5"/></svg>
            Restart
          </button>
          <button class="btn" onclick="cmd('seek_delta', {delta: -10})" title="Back 10 seconds">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polygon points="11 19 2 12 11 5 11 19"/><polygon points="22 19 13 12 22 5 22 19"/></svg>
            -10s
          </button>
          <button class="btn" onclick="cmd('step', {delta: -1})" title="Previous frame (,)">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polyline points="15 18 9 12 15 6"/></svg>
            1 Frame
          </button>
          <button id="playBtn" class="btn btn-primary btn-play" onclick="cmd('toggle')" title="Play / Pause (Space)">
            Pause
          </button>
          <button class="btn" onclick="cmd('step', {delta: 1})" title="Next frame (.)">
            1 Frame
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polyline points="9 18 15 12 9 6"/></svg>
          </button>
          <button class="btn" onclick="cmd('seek_delta', {delta: 10})" title="Forward 10 seconds">
            +10s
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polygon points="13 19 22 12 13 5 13 19"/><polygon points="2 19 11 12 2 5 2 19"/></svg>
          </button>
          <button id="loopBtn" class="btn btn-active" onclick="toggleLoop()" title="Toggle loop playback (L)">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1"><polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>
            <span id="loopBtnText">Loop</span>
          </button>
        </div>

        <div class="speed-bar">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <span style="font-size:0.8rem;color:var(--muted);font-weight:600;">Speed</span>
            <div class="segmented" id="speedGroup">
              <button class="seg-btn" data-speed="0.25" onclick="setSpeed(0.25)">0.25x</button>
              <button class="seg-btn" data-speed="0.5" onclick="setSpeed(0.5)">0.5x</button>
              <button class="seg-btn active" data-speed="1" onclick="setSpeed(1.0)">1.0x</button>
              <button class="seg-btn" data-speed="1.5" onclick="setSpeed(1.5)">1.5x</button>
              <button class="seg-btn" data-speed="2" onclick="setSpeed(2.0)">2.0x</button>
              <button class="seg-btn" data-speed="4" onclick="setSpeed(4.0)">4.0x</button>
            </div>
          </div>

          <div class="shortcuts">
            <span><kbd>Space</kbd> Play/Pause</span>
            <span><kbd>R</kbd> Restart</span>
            <span><kbd>&larr;</kbd><kbd>&rarr;</kbd> &plusmn;10s</span>
            <span><kbd>,</kbd><kbd>.</kbd> Frame</span>
            <span><kbd>L</kbd> Loop</span>
            <span><kbd>O</kbd> Switch</span>
          </div>
        </div>
      </section>

      <aside class="sidebar">
        <div class="panel">
          <div class="panel-header">
            <div class="panel-title">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18"/><line x1="7" y1="2" x2="7" y2="22"/><line x1="17" y1="2" x2="17" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/></svg>
              Active Recording
            </div>
            <button class="btn btn-sm" onclick="refreshVideos()">Refresh</button>
          </div>

          <div class="source-card-meta">
            <div class="source-filename" id="cardVideoName">{{ video_name }}</div>
            <div class="source-path" id="cardVideoPath" title="">--</div>
            <div class="meta-chips">
              <span class="meta-chip" id="chipRes">--</span>
              <span class="meta-chip" id="chipFps">--</span>
              <span class="meta-chip" id="chipDur">--</span>
            </div>
          </div>

          <div class="source-actions">
            <button class="btn btn-primary" onclick="openSourceModal()">Change Recording</button>
            <button class="btn" id="browseNativeBtn" onclick="browseNativeFile()">Browse PC...</button>
          </div>

          <div class="quick-list-label">
            <span>Available &amp; Recent Videos</span>
            <span id="videoCountBadge">0</span>
          </div>
          <div class="quick-list" id="quickVideoList"></div>

          <div class="dropzone" id="quickDropzone" onclick="document.getElementById('quickFileInput').click()">
            <div class="dropzone-title">Drop a video file here or click to upload</div>
            <div class="dropzone-sub">MP4, MKV, AVI, MOV, TS, WEBM &mdash; auto-switches stream</div>
            <input type="file" id="quickFileInput" accept="video/*,.mkv,.ts,.mts,.avi,.mov,.flv,.wmv" style="display:none">
          </div>
          <div class="progress-wrap" id="quickUploadProgress" style="margin-top:10px;">
            <div style="display:flex;justify-content:space-between;font-size:0.78rem;">
              <span id="quickUploadLabel">Uploading...</span>
              <span id="quickUploadPct">0%</span>
            </div>
            <div class="progress-bar-bg"><div class="progress-bar-fill" id="quickUploadFill"></div></div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <div class="panel-title">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="2"/><path d="M16.24 7.76a6 6 0 0 1 0 8.49m-8.48-.01a6 6 0 0 1 0-8.49m11.31-2.82a10 10 0 0 1 0 14.14m-14.14 0a10 10 0 0 1 0-14.14"/></svg>
              RTSP &amp; Stream Endpoints
            </div>
          </div>

          <div class="url-list">
            <div class="url-item">
              <div class="url-info">
                <div class="url-label">Local RTSP Stream</div>
                <div class="url-value" id="localRtspUrl">{{ rtsp_url }}</div>
              </div>
              <button class="btn btn-sm" onclick="copyUrl(currentRtspUrl, this)">Copy</button>
            </div>
            <div id="lanUrls" class="url-list"></div>
            <div class="url-item">
              <div class="url-info">
                <div class="url-label">WebRTC Preview</div>
                <div class="url-value" id="webrtcUrlValue">--</div>
              </div>
              <button class="btn btn-sm" onclick="copyUrl(currentWebrtcUrl, this)">Copy</button>
            </div>
            <div class="url-item">
              <div class="url-info">
                <div class="url-label">Dashboard &amp; REST API</div>
                <div class="url-value" id="dashboardUrlValue">--</div>
              </div>
              <button class="btn btn-sm" onclick="copyUrl(window.location.origin, this)">Copy</button>
            </div>
          </div>
        </div>
      </aside>
    </div>
  </div>

  <div class="modal-backdrop" id="sourceModal" onclick="if(event.target === this) closeSourceModal()">
    <div class="modal">
      <div class="modal-header">
        <div class="modal-title">Change Stream Recording</div>
        <button class="btn btn-sm" onclick="closeSourceModal()">Close</button>
      </div>
      <div class="modal-tabs">
        <button class="tab-btn active" id="tabBtnBrowse" onclick="switchModalTab('browse')">Browse PC &amp; Library</button>
        <button class="tab-btn" id="tabBtnUpload" onclick="switchModalTab('upload')">Upload Video File</button>
      </div>
      <div class="modal-body">
        <div class="tab-pane active" id="tabBrowse">
          <div class="path-row">
            <input type="text" id="manualPathInput" class="input" placeholder="Paste full file path, e.g. C:\Videos\traffic.mp4">
            <button class="btn btn-primary" onclick="selectVideo(document.getElementById('manualPathInput').value)">Load Path</button>
            <button class="btn" onclick="browseNativeFile()">Explorer...</button>
          </div>

          <div class="places-row" id="quickPlacesRow"></div>

          <div class="browser-bar">
            <button class="btn btn-sm" id="browserUpBtn" onclick="browseFolder(currentBrowseParent)">Up</button>
            <div class="browser-cwd" id="browserCwd">Project &amp; Drives</div>
          </div>

          <div class="browser-list" id="browserList"></div>
        </div>

        <div class="tab-pane" id="tabUpload">
          <div class="dropzone" id="modalDropzone" style="padding:36px 20px;" onclick="document.getElementById('modalFileInput').click()">
            <div class="dropzone-title" style="font-size:1rem;">Drag &amp; drop a video file or click to select</div>
            <div class="dropzone-sub" style="margin-top:6px;">Saved into uploads/ and streamed immediately without restarting</div>
            <input type="file" id="modalFileInput" accept="video/*,.mkv,.ts,.mts,.avi,.mov,.flv,.wmv" style="display:none">
          </div>

          <div class="progress-wrap" id="modalUploadProgress">
            <div style="display:flex;justify-content:space-between;font-size:0.84rem;">
              <span id="modalUploadLabel">Uploading...</span>
              <span id="modalUploadPct">0%</span>
            </div>
            <div class="progress-bar-bg"><div class="progress-bar-fill" id="modalUploadFill"></div></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="toast-stack" id="toastStack"></div>

  <script>
    let isDraggingSlider = false;
    let currentRtspUrl = {{ rtsp_url | tojson }};
    let currentRtspPort = {{ rtsp_port }};
    let currentWebrtcUrl = '';
    let currentVideoPath = '';
    let currentLoop = true;
    let currentBrowseDir = '';
    let currentBrowseParent = '';

    const timeSlider = document.getElementById('timeSlider');
    const timelineWrap = document.getElementById('timelineWrap');
    const timelineTooltip = document.getElementById('timelineTooltip');
    const currentTimeEl = document.getElementById('currentTime');
    const totalTimeEl = document.getElementById('totalTime');
    const frameCounterEl = document.getElementById('frameCounter');
    const playBtn = document.getElementById('playBtn');
    const liveBadge = document.getElementById('liveBadge');
    const liveStatusText = document.getElementById('liveStatusText');
    const localRtspUrlEl = document.getElementById('localRtspUrl');
    const loopBtn = document.getElementById('loopBtn');
    const loopBtnText = document.getElementById('loopBtnText');

    function escapeHtml(str) {
      return String(str ?? '').replace(/[&<>"']/g, ch => (
        { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
      ));
    }

    function showToast(message, type = 'success') {
      const stack = document.getElementById('toastStack');
      const el = document.createElement('div');
      el.className = `toast ${type}`;
      el.textContent = message;
      stack.appendChild(el);
      setTimeout(() => { el.remove(); }, 3400);
    }

    function formatTime(sec) {
      sec = Math.max(0, Math.floor(sec || 0));
      const h = String(Math.floor(sec / 3600)).padStart(2, '0');
      const m = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
      const s = String(sec % 60).padStart(2, '0');
      return `${h}:${m}:${s}`;
    }

    function updateSliderFill() {
      const maxVal = parseFloat(timeSlider.max) || 0;
      const val = parseFloat(timeSlider.value) || 0;
      const pct = maxVal > 0 ? Math.min(100, Math.max(0, (val / maxVal) * 100)) : 0;
      timeSlider.style.setProperty('--progress', `${pct}%`);
    }

    timeSlider.addEventListener('mousedown', () => { isDraggingSlider = true; });
    timeSlider.addEventListener('touchstart', () => { isDraggingSlider = true; });
    timeSlider.addEventListener('change', () => {
      isDraggingSlider = false;
      cmd('seek', { seconds: parseFloat(timeSlider.value) });
    });
    timeSlider.addEventListener('input', () => {
      currentTimeEl.innerText = formatTime(timeSlider.value);
      updateSliderFill();
    });

    timelineWrap.addEventListener('mousemove', (e) => {
      const maxVal = parseFloat(timeSlider.max) || 0;
      if (maxVal <= 0) {
        timelineTooltip.classList.remove('visible');
        return;
      }
      const rect = timeSlider.getBoundingClientRect();
      const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      timelineTooltip.style.left = `${ratio * 100}%`;
      timelineTooltip.textContent = formatTime(ratio * maxVal);
      timelineTooltip.classList.add('visible');
    });
    timelineWrap.addEventListener('mouseleave', () => {
      timelineTooltip.classList.remove('visible');
    });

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
      cmd('speed', { speed: speed });
    }

    function toggleLoop() {
      cmd('loop', { loop: !currentLoop });
    }

    function syncSpeedButtons(speed) {
      document.querySelectorAll('#speedGroup .seg-btn').forEach(btn => {
        const s = parseFloat(btn.dataset.speed);
        btn.classList.toggle('active', Math.abs(s - speed) < 0.01);
      });
    }

    async function updateStatus() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();

        currentVideoPath = data.video_path || '';
        currentLoop = !!data.loop;

        timeSlider.max = data.total_time || 0;
        totalTimeEl.innerText = data.total_time_str;
        frameCounterEl.innerText = `Frame ${Number(data.current_frame || 0).toLocaleString()} / ${Number(data.total_frames || 0).toLocaleString()}`;

        if (!isDraggingSlider) {
          timeSlider.value = data.current_time || 0;
          currentTimeEl.innerText = data.current_time_str;
          updateSliderFill();
        }

        const headerName = document.getElementById('headerVideoName');
        const cardName = document.getElementById('cardVideoName');
        const cardPath = document.getElementById('cardVideoPath');
        headerName.textContent = data.video_name || 'No recording loaded';
        cardName.textContent = data.video_name || 'No recording loaded';
        cardPath.textContent = data.video_path || 'Select or upload a video recording';
        cardPath.title = data.video_path || '';

        const resText = `${data.width}x${data.height}`;
        const fpsText = `${Number(data.fps || 25).toFixed(1)} FPS`;
        document.getElementById('chipRes').textContent = resText;
        document.getElementById('chipFps').textContent = fpsText;
        document.getElementById('chipDur').textContent = data.total_time_str;
        document.getElementById('hudResolution').textContent = `${data.video_name} • ${resText} • ${fpsText}`;
        document.getElementById('hudPlayback').textContent = `${Number(data.speed || 1).toFixed(2).replace(/\.00$/, '.0')}x • ${currentLoop ? 'LOOP ON' : 'LOOP OFF'}`;

        syncSpeedButtons(data.speed || 1.0);
        loopBtn.classList.toggle('btn-active', currentLoop);
        loopBtnText.textContent = currentLoop ? 'Loop On' : 'Loop Off';

        if (!data.has_video) {
          playBtn.innerHTML = 'Play';
          liveBadge.className = 'status-badge standby';
          liveStatusText.innerText = 'STANDBY';
        } else if (data.is_paused) {
          playBtn.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 3 20 12 6 21 6 3"/></svg> Play';
          liveBadge.className = 'status-badge paused';
          liveStatusText.innerText = 'PAUSED';
        } else {
          playBtn.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg> Pause';
          liveBadge.className = 'status-badge';
          liveStatusText.innerText = 'LIVE STREAMING';
        }

        if (data.rtsp_url) {
          currentRtspUrl = data.rtsp_url;
          localRtspUrlEl.innerText = data.rtsp_url;
        }
        if (data.rtsp_port) {
          currentRtspPort = data.rtsp_port;
        }
        if (data.webrtc_url) {
          currentWebrtcUrl = data.webrtc_url;
          document.getElementById('webrtcUrlValue').textContent = data.webrtc_url;
        }
        document.getElementById('dashboardUrlValue').textContent = window.location.origin;

        const lanContainer = document.getElementById('lanUrls');
        if (data.lan_ips && data.lan_ips.length > 0) {
          lanContainer.innerHTML = data.lan_ips.map(ip => {
            const url = `rtsp://${ip}:${currentRtspPort}/live`;
            return `
              <div class="url-item">
                <div class="url-info">
                  <div class="url-label">LAN RTSP Stream</div>
                  <div class="url-value">${escapeHtml(url)}</div>
                </div>
                <button class="btn btn-sm" onclick="copyUrl('${escapeHtml(url)}', this)">Copy</button>
              </div>
            `;
          }).join('');
        } else {
          lanContainer.innerHTML = '';
        }
      } catch (err) {
        console.error('Status update error', err);
      }
    }

    async function refreshVideos() {
      try {
        const res = await fetch('/api/videos/list');
        const data = await res.json();
        const combined = [];
        const seen = new Set();

        for (const item of [...(data.workspace_videos || []), ...(data.recent_videos || [])]) {
          const key = item.path.toLowerCase();
          if (seen.has(key)) continue;
          seen.add(key);
          combined.push(item);
        }

        document.getElementById('videoCountBadge').textContent = combined.length;
        const listEl = document.getElementById('quickVideoList');
        if (combined.length === 0) {
          listEl.innerHTML = '<div style="font-size:0.8rem;color:var(--muted);padding:10px;">No videos found yet. Browse PC or upload a video below.</div>';
          return;
        }

        listEl.innerHTML = combined.map(item => {
          const isActive = currentVideoPath && item.path.toLowerCase() === currentVideoPath.toLowerCase();
          return `
            <button class="video-item ${isActive ? 'active' : ''}" onclick='selectVideo(${JSON.stringify(item.path)})'>
              <div class="video-item-main">
                <div class="video-item-name">${escapeHtml(item.name)}</div>
                <div class="video-item-sub">${escapeHtml(item.size_human)} &bull; ${escapeHtml(item.folder)}</div>
              </div>
              ${isActive ? '<span class="active-tag">ACTIVE</span>' : ''}
            </button>
          `;
        }).join('');
      } catch (err) {
        console.error('Failed to list videos', err);
      }
    }

    async function selectVideo(path) {
      if (!path || !path.trim()) {
        showToast('Enter or select a valid video path.', 'error');
        return;
      }
      const overlay = document.getElementById('switchingOverlay');
      overlay.classList.add('active');
      try {
        const res = await fetch('/api/videos/select', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: path.trim() })
        });
        const data = await res.json();
        if (!res.ok || !data.success) {
          showToast(data.error || 'Could not load video recording.', 'error');
          return;
        }
        closeSourceModal();
        await updateStatus();
        await refreshVideos();
        showToast(`Streaming: ${data.status.video_name}`, 'success');
      } catch (err) {
        showToast('Failed to switch recording.', 'error');
      } finally {
        overlay.classList.remove('active');
      }
    }

    async function browseNativeFile() {
      const btn = document.getElementById('browseNativeBtn');
      btn.disabled = true;
      const overlay = document.getElementById('switchingOverlay');
      try {
        const res = await fetch('/api/videos/browse_native', { method: 'POST' });
        const data = await res.json();
        if (!res.ok || !data.success) {
          showToast(data.error || 'Could not open file picker.', 'error');
          return;
        }
        if (data.cancelled) return;
        overlay.classList.add('active');
        closeSourceModal();
        await updateStatus();
        await refreshVideos();
        showToast(`Streaming: ${data.status.video_name}`, 'success');
      } catch (err) {
        showToast('File picker failed.', 'error');
      } finally {
        btn.disabled = false;
        overlay.classList.remove('active');
      }
    }

    async function browseFolder(dirPath = '') {
      try {
        const url = dirPath ? `/api/videos/browse?dir=${encodeURIComponent(dirPath)}` : '/api/videos/browse';
        const res = await fetch(url);
        const data = await res.json();
        if (!res.ok) {
          showToast(data.error || 'Cannot open folder.', 'error');
          return;
        }

        currentBrowseDir = data.current_dir || '';
        currentBrowseParent = data.parent_dir || '';
        document.getElementById('browserCwd').textContent = currentBrowseDir || 'Project & System Drives';
        document.getElementById('browserUpBtn').disabled = !currentBrowseDir;

        const placesEl = document.getElementById('quickPlacesRow');
        placesEl.innerHTML = [
          `<button class="place-chip" onclick="browseFolder('')">Drives &amp; Root</button>`,
          ...(data.quick_places || []).map(p => `<button class="place-chip" onclick='browseFolder(${JSON.stringify(p.path)})'>${escapeHtml(p.name)}</button>`),
          ...(!currentBrowseDir ? (data.drives || []).map(d => `<button class="place-chip" onclick='browseFolder(${JSON.stringify(d.path)})'>${escapeHtml(d.name)}</button>`) : [])
        ].join('');

        const listEl = document.getElementById('browserList');
        const folderRows = (data.folders || []).map(f => `
          <button class="video-item" onclick='browseFolder(${JSON.stringify(f.path)})'>
            <div class="video-item-main">
              <div class="video-item-name">&#128193; ${escapeHtml(f.name)}</div>
            </div>
            <span style="font-size:0.74rem;color:var(--muted);">Folder</span>
          </button>
        `);
        const videoRows = (data.videos || []).map(v => {
          const isActive = currentVideoPath && v.path.toLowerCase() === currentVideoPath.toLowerCase();
          return `
            <button class="video-item ${isActive ? 'active' : ''}" onclick='selectVideo(${JSON.stringify(v.path)})'>
              <div class="video-item-main">
                <div class="video-item-name">&#127916; ${escapeHtml(v.name)}</div>
                <div class="video-item-sub">${escapeHtml(v.size_human)}</div>
              </div>
              ${isActive ? '<span class="active-tag">ACTIVE</span>' : '<span style="font-size:0.74rem;color:#93c5fd;">Select</span>'}
            </button>
          `;
        });
        const html = [...folderRows, ...videoRows].join('');
        listEl.innerHTML = html || '<div style="font-size:0.82rem;color:var(--muted);padding:12px;">No folders or supported video files here.</div>';
      } catch (err) {
        showToast('Failed to browse folder.', 'error');
      }
    }

    function uploadVideoFile(file, prefix) {
      if (!file) return;
      const progressWrap = document.getElementById(`${prefix}UploadProgress`);
      const labelEl = document.getElementById(`${prefix}UploadLabel`);
      const pctEl = document.getElementById(`${prefix}UploadPct`);
      const fillEl = document.getElementById(`${prefix}UploadFill`);

      progressWrap.classList.add('active');
      labelEl.textContent = `Uploading ${file.name}...`;
      pctEl.textContent = '0%';
      fillEl.style.width = '0%';

      const formData = new FormData();
      formData.append('file', file);

      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/videos/upload');
      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable) {
          const pct = Math.round((evt.loaded / evt.total) * 100);
          pctEl.textContent = `${pct}%`;
          fillEl.style.width = `${pct}%`;
          if (pct === 100) {
            labelEl.textContent = `Loading ${file.name}...`;
          }
        }
      };
      xhr.onload = async () => {
        progressWrap.classList.remove('active');
        try {
          const data = JSON.parse(xhr.responseText || '{}');
          if (xhr.status >= 200 && xhr.status < 300 && data.success) {
            closeSourceModal();
            await updateStatus();
            await refreshVideos();
            showToast(`Uploaded & streaming: ${data.status.video_name}`, 'success');
          } else {
            showToast(data.error || 'Upload failed.', 'error');
          }
        } catch {
          showToast('Upload failed.', 'error');
        }
      };
      xhr.onerror = () => {
        progressWrap.classList.remove('active');
        showToast('Network error during upload.', 'error');
      };
      xhr.send(formData);
    }

    function bindDropzone(dropEl, inputEl, prefix) {
      inputEl.addEventListener('change', () => {
        if (inputEl.files && inputEl.files[0]) {
          uploadVideoFile(inputEl.files[0], prefix);
          inputEl.value = '';
        }
      });
      dropEl.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropEl.classList.add('dragover');
      });
      dropEl.addEventListener('dragleave', () => {
        dropEl.classList.remove('dragover');
      });
      dropEl.addEventListener('drop', (e) => {
        e.preventDefault();
        dropEl.classList.remove('dragover');
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
          uploadVideoFile(e.dataTransfer.files[0], prefix);
        }
      });
    }

    function openSourceModal(tab = 'browse') {
      document.getElementById('sourceModal').classList.add('open');
      switchModalTab(tab);
      browseFolder(currentBrowseDir || '');
    }

    function closeSourceModal() {
      document.getElementById('sourceModal').classList.remove('open');
    }

    function switchModalTab(tab) {
      document.getElementById('tabBtnBrowse').classList.toggle('active', tab === 'browse');
      document.getElementById('tabBtnUpload').classList.toggle('active', tab === 'upload');
      document.getElementById('tabBrowse').classList.toggle('active', tab === 'browse');
      document.getElementById('tabUpload').classList.toggle('active', tab === 'upload');
    }

    async function copyUrl(text, btn) {
      try {
        await navigator.clipboard.writeText(text);
        if (btn) {
          const orig = btn.textContent;
          btn.textContent = 'Copied!';
          setTimeout(() => { btn.textContent = orig; }, 1400);
        }
        showToast(`Copied: ${text}`, 'success');
      } catch {
        showToast('Copy failed. Please copy manually.', 'error');
      }
    }

    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (e.code === 'Escape') {
        closeSourceModal();
      } else if (e.code === 'Space') {
        e.preventDefault();
        cmd('toggle');
      } else if (e.code === 'KeyR') {
        cmd('restart');
      } else if (e.code === 'KeyL') {
        toggleLoop();
      } else if (e.code === 'KeyO') {
        openSourceModal();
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

    bindDropzone(document.getElementById('quickDropzone'), document.getElementById('quickFileInput'), 'quick');
    bindDropzone(document.getElementById('modalDropzone'), document.getElementById('modalFileInput'), 'modal');

    setInterval(updateStatus, 500);
    setInterval(refreshVideos, 6000);
    updateStatus().then(refreshVideos);
  </script>
</body>
</html>
"""

@app.route('/')
def index():
    status = controller.get_status()
    return render_template_string(
        HTML_PAGE,
        rtsp_url=status["rtsp_url"],
        rtsp_port=status["rtsp_port"],
        video_name=status["video_name"],
    )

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

@app.route('/api/loop', methods=['POST'])
def api_loop():
    data = request.get_json() or {}
    loop = bool(data.get('loop', True))
    controller.set_loop(loop)
    return jsonify({"success": True, "loop": loop})

@app.route('/api/videos/list')
def api_videos_list():
    return jsonify({
        "current_video": controller.video_path,
        "workspace_videos": list_workspace_videos(),
        "recent_videos": get_recent_videos(),
    })

@app.route('/api/videos/browse')
def api_videos_browse():
    target_dir = request.args.get('dir', '').strip()
    try:
        return jsonify(browse_directory(target_dir or None))
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

@app.route('/api/videos/select', methods=['POST'])
def api_videos_select():
    data = request.get_json() or {}
    path = data.get('path', '')
    try:
        status = controller.switch_video(path)
        return jsonify({"success": True, "status": status})
    except (ValueError, RuntimeError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

@app.route('/api/videos/browse_native', methods=['POST'])
def api_videos_browse_native():
    initial_dir = os.path.dirname(controller.video_path) if controller.video_path else WORKSPACE_DIR
    try:
        chosen = open_native_file_dialog(initial_dir=initial_dir)
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500
    if not chosen:
        return jsonify({"success": True, "cancelled": True})
    try:
        status = controller.switch_video(chosen)
        return jsonify({"success": True, "cancelled": False, "path": chosen, "status": status})
    except (ValueError, RuntimeError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

@app.route('/api/videos/upload', methods=['POST'])
def api_videos_upload():
    uploaded = request.files.get('file')
    if uploaded is None or not uploaded.filename:
        return jsonify({"success": False, "error": "No file uploaded."}), 400

    safe_name = secure_filename(uploaded.filename)
    if not safe_name or not is_video_filename(safe_name):
        return jsonify({"success": False, "error": "Unsupported or invalid video filename."}), 400

    os.makedirs(UPLOADS_DIR, exist_ok=True)
    stem, ext = os.path.splitext(safe_name)
    dest_path = os.path.join(UPLOADS_DIR, safe_name)
    counter = 1
    while os.path.exists(dest_path):
        dest_path = os.path.join(UPLOADS_DIR, f"{stem}_{counter}{ext}")
        counter += 1

    try:
        uploaded.save(dest_path)
        status = controller.switch_video(dest_path)
        return jsonify({"success": True, "path": dest_path, "status": status})
    except Exception as exc:
        try:
            if os.path.exists(dest_path):
                os.remove(dest_path)
        except OSError:
            pass
        return jsonify({"success": False, "error": str(exc)}), 400

@app.route('/video_feed')
def video_feed():
    def gen():
        while controller.is_running:
            if controller.last_preview_jpeg:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + controller.last_preview_jpeg + b'\r\n')
            time.sleep(0.08) # ~12 fps preview stream to save bandwidth
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')


def create_http_server(host, preferred_port, wsgi_app, exclude=None):
    """Bind a Werkzeug threaded WSGI server on preferred_port or the next available port."""
    attempted = set(exclude or ())
    noticed_busy = False

    for _ in range(200):
        port = find_free_port(preferred_port, proto="tcp", exclude=attempted)
        attempted.add(port)
        if port != preferred_port and not noticed_busy:
            print(f"[Controller] Web port {preferred_port} is busy, using port {port} instead.")
            noticed_busy = True
        try:
            server = make_server(host, port, wsgi_app, threaded=True)
            return server, port
        except (OSError, SystemExit):
            print(f"[Controller] Web port {port} could not be bound, trying next port...")
    raise RuntimeError(f"Could not bind web server starting from port {preferred_port}.")


def _write_runtime_state(web_port):
    state = {
        "pid": os.getpid(),
        "web_port": web_port,
        "rtsp_port": controller.rtsp_port,
        "rtsp_url": controller.rtsp_url,
        "video_path": controller.video_path,
        "mediamtx_pid": controller.mediamtx_proc.pid if controller.mediamtx_proc else None,
        "ffmpeg_pid": controller.ffmpeg_proc.pid if controller.ffmpeg_proc else None,
    }
    try:
        with open(RUNTIME_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except OSError:
        pass


def _cleanup_runtime_state():
    try:
        if not os.path.exists(RUNTIME_STATE_FILE):
            return
        with open(RUNTIME_STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
        if state.get("pid") == os.getpid():
            os.remove(RUNTIME_STATE_FILE)
    except Exception:
        pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ANPR RTSP Stream Controller & Web Dashboard")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to initial video recording (can also be changed live in the Web Dashboard)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_parse_port_env("PORT", DEFAULT_WEB_PORT),
        help=f"Preferred Web Dashboard port (default: {DEFAULT_WEB_PORT}, auto-switches if busy)",
    )
    parser.add_argument(
        "--rtsp-port",
        type=int,
        default=_parse_port_env("RTSP_PORT", DEFAULT_RTSP_PORT),
        help=f"Preferred MediaMTX RTSP port (default: {DEFAULT_RTSP_PORT}, auto-switches if busy)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the Web Dashboard in a browser",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    controller.preferred_rtsp_port = args.rtsp_port
    server = None

    try:
        if args.video:
            controller.switch_video(args.video)

        controller.start()
        server, web_port = create_http_server(
            "0.0.0.0",
            args.port,
            app,
            exclude=controller.reserved_tcp_ports,
        )
        controller.web_port = web_port
        controller._runtime_state_active = True
        _write_runtime_state(web_port)

        dashboard_url = f"http://localhost:{web_port}"
        print("=" * 60)
        print("ANPR RTSP Stream Controller is running!")
        print(f"Video File:    {controller.video_path or '(none loaded - select in dashboard)'}")
        print(f"RTSP Stream:   {controller.rtsp_url}")
        print(f"Web Dashboard: {dashboard_url}")
        print("=" * 60)

        if not args.no_browser:
            def open_browser():
                time.sleep(1.0)
                webbrowser.open(dashboard_url)

            threading.Thread(target=open_browser, daemon=True).start()

        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping controller...")
    finally:
        if server is not None:
            try:
                server.server_close()
            except Exception:
                pass
        controller.stop()
        _cleanup_runtime_state()


if __name__ == "__main__":
    main()
