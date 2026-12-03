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

        self.thermal_cond = threading.Condition()
        self.thermal_jpeg = self._placeholder_jpeg("Waiting for Gazebo thermal sensor...")
        self.thermal_raw_png = self._empty_thermal_png()
        self._latest_temp_c = None
        self._thermal_jpg_seq = -1
        self.thermal_seq = 0
        self.has_live_thermal = False
        self.min_temp_c = 25.0
        self.max_temp_c = 25.0
        self.thermal_updated_at = 0.0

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

        self.cmd_lock = threading.Lock()
        self.mission_cmd = {
            "seq": 0,
            "action": "patrol",
            "target_lat": None,
            "target_lon": None,
            "standoff_lat": None,
            "standoff_lon": None,
            "alt_m": 15.0,
            "yaw_deg": 0.0,
            "gimbal_pitch_deg": 54.0,
            "dwell_s": 18.0,
            "updated_at": 0.0,
        }
        self.mission_state = "PATROL"
        self.inspect_target = None

    @staticmethod
    def _placeholder_jpeg(msg):
        img = np.full((360, 640, 3), (22, 28, 24), dtype=np.uint8)
        cv2.putText(img, "FireWatch UAV 3D Bridge", (165, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 240, 232), 2, cv2.LINE_AA)
        cv2.putText(img, msg, (90, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 195, 160), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else b""

    @staticmethod
    def _empty_thermal_png():
        arr = np.full((72, 128), 3, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        return buf.tobytes() if ok else b""

    def set_frame(self, jpg_bytes):
        with self.frame_cond:
            self.jpeg = jpg_bytes
            self.frame_seq += 1
            self.has_live_video = True
            self.frame_cond.notify_all()

    def set_thermal_frame(self, temp_c: np.ndarray):
        min_c = float(np.percentile(temp_c, 1.0))
        max_c = float(np.percentile(temp_c, 99.8))
        raw_u8 = np.clip((temp_c - 20.0) / 400.0 * 255.0, 0.0, 255.0).astype(np.uint8)
        ok_png, png_buf = cv2.imencode(".png", raw_u8)
        with self.thermal_cond:
            if ok_png:
                self.thermal_raw_png = png_buf.tobytes()
            self._latest_temp_c = temp_c.copy()
            self.min_temp_c = round(min_c, 1)
            self.max_temp_c = round(max_c, 1)
            self.thermal_seq += 1
            self.has_live_thermal = True
            self.thermal_updated_at = time.time()
            self.thermal_cond.notify_all()

    def _render_thermal_jpeg(self, temp_c: np.ndarray, max_c: float) -> bytes | None:
        span = max(60.0, max_c - 15.0)
        disp_u8 = np.clip((temp_c - 20.0) / span * 255.0, 0.0, 255.0).astype(np.uint8)
        color = cv2.applyColorMap(disp_u8, cv2.COLORMAP_INFERNO)
        ok_jpg, jpg_buf = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 84])
        return jpg_buf.tobytes() if ok_jpg else None

    def get_telemetry(self):
        with self.tel_lock:
            out = dict(self.telemetry)
            out["live_video"] = self.has_live_video
            if out["updated_at"] > 0 and (time.time() - out["updated_at"]) > 5.0:
                out["connected"] = False
        with self.thermal_cond:
            live_th = self.has_live_thermal and (time.time() - self.thermal_updated_at) <= 5.0
            out["live_thermal"] = live_th
            out["min_temp_c"] = self.min_temp_c
            out["max_temp_c"] = self.max_temp_c
        with self.cmd_lock:
            out["mission_state"] = self.mission_state
            out["inspect_target"] = dict(self.inspect_target) if isinstance(self.inspect_target, dict) else None
        return out

    def get_command(self):
        with self.cmd_lock:
            return dict(self.mission_cmd)

    def set_inspect_command(self, data: dict):
        tlat = float(data["target_lat"])
        tlon = float(data["target_lon"])
        slat = float(data["standoff_lat"])
        slon = float(data["standoff_lon"])
        alt_m = float(data.get("alt_m", 15.0))
        yaw_deg = float(data.get("yaw_deg", 0.0))
        gp_deg = float(data.get("gimbal_pitch_deg", 54.0))
        dwell_s = max(5.0, min(60.0, float(data.get("dwell_s", 18.0))))
        with self.cmd_lock:
            seq = int(self.mission_cmd["seq"]) + 1
            self.mission_cmd = {
                "seq": seq,
                "action": "inspect",
                "target_lat": round(tlat, 6),
                "target_lon": round(tlon, 6),
                "standoff_lat": round(slat, 6),
                "standoff_lon": round(slon, 6),
                "alt_m": round(alt_m, 1),
                "yaw_deg": round(yaw_deg, 1),
                "gimbal_pitch_deg": round(gp_deg, 1),
                "dwell_s": round(dwell_s, 1),
                "updated_at": time.time(),
            }
            self.mission_state = "ENROUTE"
            self.inspect_target = {
                "lat": round(tlat, 6),
                "lon": round(tlon, 6),
                "standoff_lat": round(slat, 6),
                "standoff_lon": round(slon, 6),
                "alt_m": round(alt_m, 1),
            }
            return dict(self.mission_cmd)

    def set_resume_command(self):
        with self.cmd_lock:
            seq = int(self.mission_cmd["seq"]) + 1
            self.mission_cmd = {
                "seq": seq,
                "action": "patrol",
                "target_lat": None,
                "target_lon": None,
                "standoff_lat": None,
                "standoff_lon": None,
                "alt_m": 22.0,
                "yaw_deg": 0.0,
                "gimbal_pitch_deg": 50.0,
                "dwell_s": 0.0,
                "updated_at": time.time(),
            }
            self.mission_state = "PATROL"
            self.inspect_target = None
            return dict(self.mission_cmd)

    def set_mission_state(self, state_str: str, gimbal_pitch=None, target=None):
        norm = str(state_str or "PATROL").strip().upper()
        if norm not in {"PATROL", "ENROUTE", "INSPECTING"}:
            norm = "PATROL"
        with self.cmd_lock:
            self.mission_state = norm
            if norm == "PATROL":
                self.inspect_target = None
            elif isinstance(target, dict) and target.get("lat") is not None and target.get("lon") is not None:
                self.inspect_target = dict(target)
        if gimbal_pitch is not None:
            with self.tel_lock:
                self.telemetry["gimbal_pitch"] = round(-abs(float(gimbal_pitch)), 1)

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

    def rgb_gz_loop(self) -> bool:
        """Subscribe directly to Gazebo RGB camera topic over gz-transport (zero H.264 pipeline overhead)."""
        try:
            from gz.msgs10.image_pb2 import Image, PixelFormatType
            from gz.transport13 import Node
        except ImportError:
            return False

        node = Node()
        topics = [
            "/firewatch/rgb/image",
            f"/world/{self.world_name}/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image",
        ]

        def on_rgb(msg: Image):
            h, w = int(msg.height), int(msg.width)
            if h <= 0 or w <= 0 or not msg.data:
                return
            try:
                fmt = msg.pixel_format_type
                if fmt == PixelFormatType.RGB_INT8 and len(msg.data) >= h * w * 3:
                    arr = np.frombuffer(msg.data[: h * w * 3], dtype=np.uint8).reshape((h, w, 3))
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                elif fmt == PixelFormatType.RGBA_INT8 and len(msg.data) >= h * w * 4:
                    arr = np.frombuffer(msg.data[: h * w * 4], dtype=np.uint8).reshape((h, w, 4))
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                elif fmt == PixelFormatType.BGR_INT8 and len(msg.data) >= h * w * 3:
                    bgr = np.frombuffer(msg.data[: h * w * 3], dtype=np.uint8).reshape((h, w, 3))
                else:
                    return
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    self.set_frame(buf.tobytes())
            except Exception:
                pass

        subscribed = False
        while not self.stop_event.is_set() and not subscribed:
            for topic in topics:
                if node.subscribe(Image, topic, on_rgb):
                    subscribed = True
                    break
            if not subscribed:
                self.stop_event.wait(0.8)

        while not self.stop_event.is_set():
            self.stop_event.wait(0.5)
        return True

    def thermal_gz_loop(self):
        """Subscribe to Gazebo Harmonic thermal_camera topic (/firewatch/thermal/image)."""
        try:
            from gz.msgs10.image_pb2 import Image, PixelFormatType
            from gz.transport13 import Node
        except ImportError:
            return

        node = Node()
        topic = "/firewatch/thermal/image"

        def on_thermal(msg: Image):
            h, w = int(msg.height), int(msg.width)
            if h <= 0 or w <= 0 or not msg.data:
                return
            try:
                if msg.pixel_format_type == PixelFormatType.L_INT16 and len(msg.data) >= h * w * 2:
                    arr = np.frombuffer(msg.data[: h * w * 2], dtype=np.uint16).reshape((h, w))
                    temp_c = arr.astype(np.float32) * 0.01 - 273.15
                elif len(msg.data) >= h * w:
                    arr = np.frombuffer(msg.data[: h * w], dtype=np.uint8).reshape((h, w))
                    temp_c = (280.0 + arr.astype(np.float32) * (420.0 / 255.0)) - 273.15
                else:
                    return
                self.set_thermal_frame(temp_c)
            except Exception:
                pass

        while not self.stop_event.is_set():
            if node.subscribe(Image, topic, on_thermal):
                break
            self.stop_event.wait(1.0)
        while not self.stop_event.is_set():
            self.stop_event.wait(0.5)


def make_handler(state: BridgeState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path.startswith("/command"):
                payload = json.dumps(state.get_command()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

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

            if self.path.startswith("/thermal_raw.png"):
                with state.thermal_cond:
                    png = state.thermal_raw_png
                    live = state.has_live_thermal and (time.time() - state.thermal_updated_at) <= 5.0
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Temp-Min-C", "20.0")
                self.send_header("X-Temp-Max-C", "420.0")
                self.send_header("X-Thermal-Live", "1" if live else "0")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
                return

            if self.path.startswith("/thermal.mjpg"):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_seq = -1
                try:
                    while not state.stop_event.is_set():
                        with state.thermal_cond:
                            if state.thermal_seq == last_seq:
                                state.thermal_cond.wait(timeout=0.5)
                            last_seq = state.thermal_seq
                            needs_render = state._latest_temp_c is not None and state._thermal_jpg_seq != last_seq
                            temp_snapshot = state._latest_temp_c if needs_render else None
                            max_snapshot = state.max_temp_c
                            jpg = state.thermal_jpeg
                        if temp_snapshot is not None:
                            rendered = state._render_thermal_jpeg(temp_snapshot, max_snapshot)
                            if rendered is not None:
                                with state.thermal_cond:
                                    state.thermal_jpeg = rendered
                                    state._thermal_jpg_seq = last_seq
                                jpg = rendered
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

        def _send_json(self, code: int, obj: dict):
            payload = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            try:
                clen = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                clen = 0
            if clen < 0 or clen > 16384:
                self._send_json(400, {"error": "Payload too large"})
                return
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except Exception:
                self._send_json(400, {"error": "Invalid JSON"})
                return
            if not isinstance(data, dict):
                self._send_json(400, {"error": "JSON object required"})
                return

            if self.path.startswith("/command/inspect"):
                try:
                    cmd = state.set_inspect_command(data)
                    self._send_json(200, {"ok": True, "command": cmd})
                except (KeyError, TypeError, ValueError) as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if self.path.startswith("/command/resume"):
                cmd = state.set_resume_command()
                self._send_json(200, {"ok": True, "command": cmd})
                return

            if self.path.startswith("/command/state"):
                state.set_mission_state(
                    data.get("mission_state", "PATROL"),
                    gimbal_pitch=data.get("gimbal_pitch"),
                    target=data.get("target"),
                )
                self._send_json(200, {"ok": True})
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
    try:
        import gz.transport13  # noqa: F401
        has_gz = True
    except ImportError:
        has_gz = False
    loops = (
        (state.rgb_gz_loop, state.thermal_gz_loop, state.mavlink_loop)
        if has_gz
        else (state.enable_gazebo_stream_loop, state.gst_reader_loop, state.thermal_gz_loop, state.mavlink_loop)
    )
    for fn in loops:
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
