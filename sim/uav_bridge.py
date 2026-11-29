"""WSL2 Bridge: Gazebo GstCameraPlugin (UDP 5600) -> HTTP MJPEG (:8085/uav.mjpg) + MAVLink Telemetry (:8085/telemetry)."""
import argparse
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np


class BridgeState:
    def __init__(self, world_name="forest_fire", udp_port=5600, mavlink_url="udpin:0.0.0.0:14551"):
        self.world_name = world_name
        self.udp_port = int(udp_port)
        self.mavlink_url = mavlink_url
        self.stop_event = threading.Event()
        self.frame_cond = threading.Condition()
        self.jpeg = self._placeholder_jpeg("Waiting for Gazebo UAV camera · UDP 5600...")
        self.frame_seq = 0
        self.has_live_video = False

        self.tel_lock = threading.Lock()
        self.telemetry = {
            "connected": False,
            "lat": 14.160000,
            "lon": 108.000000,
            "alt_rel": 0.0,
            "heading": 0.0,
            "groundspeed": 0.0,
            "mode": "WAIT",
            "armed": False,
            "battery": 100,
            "gimbal_pitch": -50.0,
            "world": world_name,
            "updated_at": 0.0,
        }

    @staticmethod
    def _placeholder_jpeg(msg):
        img = np.full((360, 640, 3), (22, 28, 24), dtype=np.uint8)
        cv2.putText(img, "FireWatch UAV 3D Bridge", (165, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 240, 232), 2, cv2.LINE_AA)
        cv2.putText(img, msg, (90, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 195, 160), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else b""

    def set_frame(self, jpg_bytes):
        with self.frame_cond:
            self.jpeg = jpg_bytes
            self.frame_seq += 1
            self.has_live_video = True
            self.frame_cond.notify_all()

    def get_telemetry(self):
        with self.tel_lock:
            out = dict(self.telemetry)
            out["live_video"] = self.has_live_video
            if out["updated_at"] > 0 and (time.time() - out["updated_at"]) > 5.0:
                out["connected"] = False
            return out

    def enable_gazebo_stream_loop(self):
        """Periodically poke Gazebo GstCameraPlugin enable_streaming & pitch gimbal down."""
        topics = [
            f"/world/{self.world_name}/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image/enable_streaming",
            "/world/iris_runway/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image/enable_streaming",
        ]
        while not self.stop_event.is_set():
            if not self.has_live_video:
                for topic in topics:
                    try:
                        subprocess.run(
                            ["gz", "topic", "-t", topic, "-m", "gz.msgs.Boolean", "-p", "data: 1"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=2.0,
                            check=False,
                        )
                    except Exception:
                        pass
            self.stop_event.wait(2.5)

    def gst_reader_loop(self):
        """Decode H.264 RTP UDP stream from Gazebo GstCameraPlugin into continuous JPEG frames."""
        cmd = [
            "gst-launch-1.0",
            "-q",
            "udpsrc",
            f"port={self.udp_port}",
            "caps=application/x-rtp,media=(string)video,clock-rate=(int)90000,encoding-name=(string)H264",
            "!",
            "rtph264depay",
            "!",
            "avdec_h264",
            "!",
            "videoconvert",
            "!",
            "jpegenc",
            "quality=84",
            "!",
            "fdsink",
            "fd=1",
        ]
        while not self.stop_event.is_set():
            proc = None
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                buf = bytearray()
                while not self.stop_event.is_set():
                    chunk = proc.stdout.read(16384)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi < 0:
                            if len(buf) > 131072:
                                buf.clear()
                            break
                        if soi > 0:
                            del buf[:soi]
                        eoi = buf.find(b"\xff\xd9", 2)
                        if eoi < 0:
                            break
                        jpg = bytes(buf[: eoi + 2])
                        del buf[: eoi + 2]
                        if len(jpg) > 1024:
                            self.set_frame(jpg)
            except Exception:
                pass
            finally:
                if proc is not None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2)
                    except Exception:
                        pass
            self.stop_event.wait(1.0)

    def mavlink_loop(self):
        """Listen to ArduPilot SITL MAVLink telemetry over UDP."""
        try:
            from pymavlink import mavutil
        except ImportError:
            return

        while not self.stop_event.is_set():
            try:
                conn = mavutil.mavlink_connection(self.mavlink_url)
                while not self.stop_event.is_set():
                    msg = conn.recv_match(
                        type=["GLOBAL_POSITION_INT", "VFR_HUD", "HEARTBEAT", "SYS_STATUS"],
                        blocking=True,
                        timeout=1.0,
                    )
                    if msg is None:
                        continue
                    mtype = msg.get_type()
                    now = time.time()
                    with self.tel_lock:
                        self.telemetry["connected"] = True
                        self.telemetry["updated_at"] = now
                        if mtype == "GLOBAL_POSITION_INT":
                            self.telemetry["lat"] = round(msg.lat / 1e7, 6)
                            self.telemetry["lon"] = round(msg.lon / 1e7, 6)
                            self.telemetry["alt_rel"] = round(msg.relative_alt / 1000.0, 1)
                            if msg.hdg != 65535:
                                self.telemetry["heading"] = round(msg.hdg / 100.0, 1)
                        elif mtype == "VFR_HUD":
                            self.telemetry["groundspeed"] = round(float(msg.groundspeed), 1)
                            self.telemetry["heading"] = round(float(msg.heading), 1)
                        elif mtype == "HEARTBEAT":
                            self.telemetry["armed"] = bool(
                                msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                            )
                            mode_str = mavutil.mode_string_v10(msg)
                            if mode_str:
                                self.telemetry["mode"] = mode_str
                        elif mtype == "SYS_STATUS" and msg.battery_remaining >= 0:
                            self.telemetry["battery"] = int(msg.battery_remaining)
            except Exception:
                self.stop_event.wait(1.5)


def make_handler(state: BridgeState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path.startswith("/telemetry"):
                payload = json.dumps(state.get_telemetry()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path.startswith("/snapshot.jpg"):
                with state.frame_cond:
                    jpg = state.jpeg
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if self.path.startswith("/uav.mjpg") or self.path == "/":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_seq = -1
                try:
                    while not state.stop_event.is_set():
                        with state.frame_cond:
                            if state.frame_seq == last_seq:
                                state.frame_cond.wait(timeout=0.5)
                            jpg = state.jpeg
                            last_seq = state.frame_seq
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="FireWatch Gazebo UAV Camera & Telemetry HTTP Bridge")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--udp-port", type=int, default=5600)
    parser.add_argument("--world", default="forest_fire")
    parser.add_argument("--mavlink", default="udpin:0.0.0.0:14551")
    args = parser.parse_args()

    state = BridgeState(world_name=args.world, udp_port=args.udp_port, mavlink_url=args.mavlink)
    for fn in (state.enable_gazebo_stream_loop, state.gst_reader_loop, state.mavlink_loop):
        threading.Thread(target=fn, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[FireWatch UAV Bridge] MJPEG Stream: http://127.0.0.1:{args.port}/uav.mjpg")
    print(f"[FireWatch UAV Bridge] Telemetry API: http://127.0.0.1:{args.port}/telemetry")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
