import json
import math
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
import cv2
import numpy as np
from .demo import demo_frame, demo_thermal_c
from .detector import AlarmGate, ColorDetector, YoloDetector
from .thermal import (
    THERMAL_MAX_C,
    THERMAL_MIN_C,
    VALID_VIEW_MODES,
    compose_view_frame,
    decode_thermal_raw,
    fuse_rgb_thermal_detections,
)
from .geo import (
    DEFAULT_HOME_LAT,
    DEFAULT_HOME_LON,
    INSPECT_DEFAULT_ALT_M,
    INSPECT_STANDOFF_M,
    bearing_deg,
    classify_fire_risk,
    compute_camera_fov_polygon,
    compute_inspection_standoff,
    demo_telemetry,
    meters_between,
    project_box_to_ground,
)


class _LatestFrameGrabber:
    """Async reader thread for live camera/RTSP streams so inference always processes the latest frame."""

    def __init__(self, cap, stop_signal):
        self.cap = cap
        self.stop_signal = stop_signal
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._frame = None
        self._failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self.stop_signal.is_set():
            ok, frame = self.cap.read()
            with self._lock:
                if not ok:
                    self._failed = True
                    self._ready.set()
                    return
                self._frame = frame
                self._ready.set()

    def read(self, timeout=5.0):
        if not self._ready.wait(timeout=timeout):
            return False, None
        with self._lock:
            if self._failed or self._frame is None:
                return False, None
            frame = self._frame
            self._frame = None
            self._ready.clear()
            return True, frame

    def close(self):
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class _HttpMjpegGrabber:
    """Async MJPEG byte-stream reader decoding only the latest JPEG when consumed by inference."""

    def __init__(self, resp, stop_signal):
        self.resp = resp
        self.stop_signal = stop_signal
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._jpeg_bytes = None
        self._failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        buf = bytearray()
        read_fn = getattr(self.resp, 'read1', self.resp.read)
        try:
            while not self.stop_signal.is_set():
                chunk = read_fn(16384)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    soi = buf.find(b'\xff\xd8')
                    if soi < 0:
                        if len(buf) > 131072:
                            buf.clear()
                        break
                    if soi > 0:
                        del buf[:soi]
                    eoi = buf.find(b'\xff\xd9', 2)
                    if eoi < 0:
                        break
                    jpg = bytes(buf[:eoi + 2])
                    del buf[:eoi + 2]
                    if len(jpg) > 512:
                        with self._lock:
                            self._jpeg_bytes = jpg
                            self._ready.set()
        except Exception:
            pass
        finally:
            with self._lock:
                self._failed = True
                self._ready.set()

    def read(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0 or not self._ready.wait(timeout=rem):
                return False, None
            with self._lock:
                if self._failed or self._jpeg_bytes is None:
                    return False, None
                jpg = self._jpeg_bytes
                self._jpeg_bytes = None
                self._ready.clear()
            arr = np.frombuffer(jpg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                return True, frame

    def close(self):
        try:
            self.resp.close()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class Engine:
    def __init__(self, root, store):
        self.root, self.store = root, store
        self.lock = threading.RLock()
        self.frame_cond = threading.Condition(self.lock)
        self.frame_seq = 0
        self.control = threading.Lock()
        self.stop_signal = threading.Event()
        self.thread = None
        self._live_telemetry = None
        self._live_telemetry_ts = 0.0
        self._live_thermal_c = None
        self._live_thermal_ts = 0.0
        self._inspect_mission = None
        self.jpeg = cv2.imencode('.jpg', demo_frame(0))[1].tobytes()
        self.status = dict(
            running=False,
            state='IDLE',
            source='Chưa kết nối',
            mode='baseline',
            view_mode='rgb',
            thermal_fusion=True,
            thermal_active=False,
            max_temp_c=None,
            fps=0,
            media_seconds=0,
            count=0,
            score=0,
            last_event_id=0,
            error='',
            detector='',
            session='',
            risk=classify_fire_risk([], (960, 544), 'IDLE'),
            uav=None,
            geo_targets=[],
            fire_pins=[],
            fov_polygon=[],
            flight_path=[],
            inspect_mission=None,
        )

    def set_view_mode(self, mode):
        mode_s = str(mode or '').strip().lower()
        if mode_s not in VALID_VIEW_MODES:
            raise ValueError('Chế độ hiển thị phải là rgb, thermal, fusion hoặc split.')
        with self.lock:
            self.status['view_mode'] = mode_s
        return mode_s

    def set_live_telemetry(self, tel):
        if not isinstance(tel, dict) or not tel.get('connected'):
            return
        with self.lock:
            self._live_telemetry = dict(tel)
            self._live_telemetry_ts = time.monotonic()
            if self._inspect_mission is not None:
                live_ms = str(tel.get('mission_state') or '').upper()
                age = time.monotonic() - float(self._inspect_mission.get('started_at', 0.0))
                if self._inspect_mission.get('dispatched_live') and live_ms == 'PATROL' and age >= 3.0:
                    self._inspect_mission = None
                    self.status['inspect_mission'] = None
                elif live_ms in {'ENROUTE', 'INSPECTING'}:
                    self._inspect_mission['mission_state'] = live_ms
                    if isinstance(self.status.get('inspect_mission'), dict):
                        self.status['inspect_mission']['mission_state'] = live_ms

    def clear_fire_pins(self):
        with self.lock:
            self.status['fire_pins'] = []

    @staticmethod
    def _public_inspect_dict(mission):
        if not isinstance(mission, dict):
            return None
        return {
            'active': bool(mission.get('active', True)),
            'mission_state': str(mission.get('mission_state', 'ENROUTE')),
            'target_lat': mission['target_lat'],
            'target_lon': mission['target_lon'],
            'standoff_lat': mission['standoff_lat'],
            'standoff_lon': mission['standoff_lon'],
            'alt_m': mission['alt_m'],
            'standoff_m': mission['standoff_m'],
            'yaw_deg': mission['yaw_deg'],
            'gimbal_pitch_deg': mission['gimbal_pitch_deg'],
            'dwell_s': mission['dwell_s'],
            'dispatched_live': bool(mission.get('dispatched_live', False)),
        }

    def request_inspect(self, lat, lon, alt_m=INSPECT_DEFAULT_ALT_M, standoff_m=INSPECT_STANDOFF_M, dwell_s=18.0):
        try:
            dwell_val = float(dwell_s)
        except (TypeError, ValueError):
            raise ValueError('Thời gian quan sát không hợp lệ.')
        if not math.isfinite(dwell_val) or not (5.0 <= dwell_val <= 60.0):
            raise ValueError('Thời gian quan sát phải từ 5 đến 60 giây.')

        with self.lock:
            cur_uav = None
            if self._live_telemetry is not None and (time.monotonic() - self._live_telemetry_ts) < 5.0:
                cur_uav = self._live_telemetry
            elif isinstance(self.status.get('uav'), dict):
                cur_uav = self.status['uav']
            uav_lat = cur_uav.get('lat', DEFAULT_HOME_LAT) if cur_uav else DEFAULT_HOME_LAT
            uav_lon = cur_uav.get('lon', DEFAULT_HOME_LON) if cur_uav else DEFAULT_HOME_LON
            uav_alt = float(cur_uav.get('alt_rel', 22.0) or 22.0) if cur_uav else 22.0

        plan = compute_inspection_standoff(
            lat,
            lon,
            uav_lat=uav_lat,
            uav_lon=uav_lon,
            alt_m=alt_m,
            standoff_m=standoff_m,
        )

        dispatched_live = False
        payload = json.dumps({**plan, 'dwell_s': round(dwell_val, 1)}).encode('utf-8')
        req = urllib.request.Request(
            'http://127.0.0.1:8765/command/inspect',
            data=payload,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                if resp.status == 200:
                    dispatched_live = True
        except Exception:
            dispatched_live = False

        mission = {
            **plan,
            'active': True,
            'mission_state': 'ENROUTE',
            'dwell_s': round(dwell_val, 1),
            'dispatched_live': dispatched_live,
            'started_at': time.monotonic(),
            'origin_lat': float(uav_lat),
            'origin_lon': float(uav_lon),
            'origin_alt': uav_alt,
        }
        pub = self._public_inspect_dict(mission)
        with self.lock:
            self._inspect_mission = mission
            self.status['inspect_mission'] = dict(pub)
        return pub

    def resume_patrol(self):
        with self.lock:
            self._inspect_mission = None
            self.status['inspect_mission'] = None
        req = urllib.request.Request(
            'http://127.0.0.1:8765/command/resume',
            data=b'{}',
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=0.6):
                pass
        except Exception:
            pass
        return {'ok': True, 'mission_state': 'PATROL'}

    def _demo_telemetry_with_inspect(self, media_t):
        with self.lock:
            m = self._inspect_mission
            if m is None or not m.get('active'):
                return demo_telemetry(media_t)
            elapsed = max(0.0, time.monotonic() - float(m['started_at']))
            dist = meters_between(m['origin_lat'], m['origin_lon'], m['standoff_lat'], m['standoff_lon'])
            travel_s = max(1.0, dist / 6.5)
            dwell_s = float(m.get('dwell_s', 18.0))
            if elapsed >= travel_s + dwell_s:
                self._inspect_mission = None
                self.status['inspect_mission'] = None
                return demo_telemetry(media_t)

            if elapsed < travel_s:
                frac = elapsed / travel_s
                lat = m['origin_lat'] + (m['standoff_lat'] - m['origin_lat']) * frac
                lon = m['origin_lon'] + (m['standoff_lon'] - m['origin_lon']) * frac
                alt_rel = m['origin_alt'] + (m['alt_m'] - m['origin_alt']) * frac
                heading = bearing_deg(m['origin_lat'], m['origin_lon'], m['standoff_lat'], m['standoff_lon'])
                g_pitch = -50.0
                gs = 6.5
                ms = 'ENROUTE'
            else:
                lat = m['standoff_lat']
                lon = m['standoff_lon']
                alt_rel = m['alt_m']
                heading = m['yaw_deg']
                g_pitch = -float(m['gimbal_pitch_deg'])
                gs = 0.0
                ms = 'INSPECTING'

            m['mission_state'] = ms
            if isinstance(self.status.get('inspect_mission'), dict):
                self.status['inspect_mission']['mission_state'] = ms
            return {
                'connected': True,
                'simulated': True,
                'lat': round(lat, 6),
                'lon': round(lon, 6),
                'alt_rel': round(alt_rel, 1),
                'heading': round(heading, 1),
                'groundspeed': gs,
                'mode': 'INSPECT',
                'mission_state': ms,
                'armed': True,
                'battery': 96,
                'gimbal_pitch': round(g_pitch, 1),
            }

    def _active_telemetry(self, config, media_t):
        with self.lock:
            if self._live_telemetry is not None and (time.monotonic() - self._live_telemetry_ts) < 5.0:
                if self._live_telemetry.get('connected'):
                    return dict(self._live_telemetry)
        if config.get('kind') == 'demo':
            return self._demo_telemetry_with_inspect(media_t)
        return None

    def snapshot(self):
        with self.lock:
            snap = dict(self.status)
            snap['risk'] = dict(self.status['risk'])
            snap['uav'] = dict(self.status['uav']) if isinstance(self.status.get('uav'), dict) else None
            snap['geo_targets'] = [dict(t) for t in self.status.get('geo_targets', [])]
            snap['fire_pins'] = [dict(p) for p in self.status.get('fire_pins', [])]
            snap['fov_polygon'] = [list(pt) for pt in self.status.get('fov_polygon', [])]
            snap['flight_path'] = [list(pt) for pt in self.status.get('flight_path', [])]
            snap['inspect_mission'] = (
                dict(self.status['inspect_mission']) if isinstance(self.status.get('inspect_mission'), dict) else None
            )
            return snap

    def map_snapshot(self):
        with self.lock:
            return {
                'risk': dict(self.status['risk']),
                'uav': dict(self.status['uav']) if isinstance(self.status.get('uav'), dict) else None,
                'geo_targets': [dict(t) for t in self.status.get('geo_targets', [])],
                'fire_pins': [dict(p) for p in self.status.get('fire_pins', [])],
                'fov_polygon': [list(pt) for pt in self.status.get('fov_polygon', [])],
                'flight_path': [list(pt) for pt in self.status.get('flight_path', [])],
                'inspect_mission': (
                    dict(self.status['inspect_mission']) if isinstance(self.status.get('inspect_mission'), dict) else None
                ),
                'home': {'lat': DEFAULT_HOME_LAT, 'lon': DEFAULT_HOME_LON},
            }

    def stop(self):
        with self.control:
            self._stop()

    def _stop(self):
        self.stop_signal.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=12)
            if self.thread.is_alive():
                raise ValueError('Nguồn đang chờ phản hồi. Chờ vài giây rồi dừng lại.')
        with self.lock:
            self._inspect_mission = None
            self.status.update(running=False, state='STOPPED', fps=0, inspect_mission=None)

    def start(self, config):
        with self.control:
            self._stop()
            self.stop_signal.clear()
            with self.lock:
                view_mode = str(config.get('view_mode') or self.status.get('view_mode') or 'rgb').lower()
                if view_mode not in VALID_VIEW_MODES:
                    view_mode = 'rgb'
                thermal_fusion = bool(config.get('thermal_fusion', True))
                self._live_thermal_c = None
                self._live_thermal_ts = 0.0
                self._inspect_mission = None
                self.status.update(
                    running=True,
                    state='CONNECTING',
                    source=config['label'],
                    mode=config['mode'],
                    view_mode=view_mode,
                    thermal_fusion=thermal_fusion,
                    thermal_active=False,
                    max_temp_c=None,
                    fps=0,
                    count=0,
                    score=0,
                    media_seconds=0,
                    error='',
                    detector='',
                    session=uuid.uuid4().hex,
                    risk=classify_fire_risk([], (960, 544), 'CONNECTING'),
                    uav=None,
                    geo_targets=[],
                    fire_pins=[],
                    fov_polygon=[],
                    flight_path=[],
                    inspect_mission=None,
                )
            self.thread = threading.Thread(target=self._run, args=(config,), daemon=True)
            self.thread.start()

    @staticmethod
    def _cluster_fire_pins(existing_pins, geo_targets, risk_code):
        pins = [dict(p) for p in existing_pins]
        now_iso = datetime.now(timezone.utc).isoformat()
        for gt in geo_targets:
            matched = None
            for pin in pins:
                if pin['label'] == gt['label'] and meters_between(pin['lat'], pin['lon'], gt['lat'], gt['lon']) <= 10.0:
                    matched = pin
                    break
            if matched is not None:
                matched['lat'] = round(matched['lat'] * 0.65 + gt['lat'] * 0.35, 6)
                matched['lon'] = round(matched['lon'] * 0.65 + gt['lon'] * 0.35, 6)
                matched['score'] = round(max(float(matched['score']), float(gt['score'])), 3)
                matched['distance_m'] = gt['distance_m']
                matched['risk_level'] = risk_code
                matched['hits'] = int(matched.get('hits', 1)) + 1
                matched['updated_at'] = now_iso
            else:
                pins.append({
                    'id': f"{gt['label']}-{int(time.time() * 1000) % 100000}-{len(pins) + 1}",
                    'label': gt['label'],
                    'score': round(float(gt['score']), 3),
                    'risk_level': risk_code,
                    'lat': gt['lat'],
                    'lon': gt['lon'],
                    'distance_m': gt['distance_m'],
                    'hits': 1,
                    'updated_at': now_iso,
                })
        return pins[-30:]

    @staticmethod
    def _draw_detection(frame, det):
        x1, y1, x2, y2 = det.box
        is_smoke = det.label == 'smoke'
        # BGR colors: vivid ember-orange for fire, warm amber-cyan for smoke
        color = (200, 175, 55) if is_smoke else (36, 92, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        # Draw tactical corner ticks
        tick = max(6, min(16, (x2 - x1) // 5, (y2 - y1) // 5))
        for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(frame, (cx, cy), (cx + dx * tick, cy), color, 3, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + dy * tick), color, 3, cv2.LINE_AA)
        tag = 'SMOKE' if is_smoke else 'FIRE'
        tid = f' #{det.track_id}' if getattr(det, 'track_id', None) is not None else ''
        temp_val = getattr(det, 'temp_c', None)
        temp_txt = f' · {int(round(temp_val))}C' if temp_val is not None else ''
        text = f'{tag}{tid} {det.score:.1%}{temp_txt}'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty = y1 - 6 if y1 >= th + 12 else y1 + th + 8
        bg_y1 = max(0, ty - th - 5)
        bg_y2 = min(frame.shape[0], ty + 4)
        bg_x2 = min(frame.shape[1], x1 + tw + 10)
        cv2.rectangle(frame, (x1, bg_y1), (bg_x2, bg_y2), (18, 28, 24), -1)
        cv2.rectangle(frame, (x1, bg_y1), (bg_x2, bg_y2), color, 1)
        cv2.putText(frame, text, (x1 + 5, ty - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 250, 248), 1, cv2.LINE_AA)

    def _run(self, config):
        cap = None
        grabber = None
        tel_stop = threading.Event()
        tel_thread = None
        try:
            sahi_enabled = bool(config.get('sahi', False))
            thermal_fusion = bool(config.get('thermal_fusion', True))
            if config['mode'] == 'yolo':
                weights = self.root / 'models' / 'best.pt'
                onnx_weights = self.root / 'models' / 'best.onnx'
                if not weights.is_file() and not onnx_weights.is_file():
                    raise ValueError('Chưa có models/best.pt. Xem docs/AI_TRAINING.md hoặc dùng chế độ Đa đặc trưng.')
                detector = YoloDetector(
                    weights if weights.is_file() else onnx_weights,
                    config['confidence'],
                    config['min_area'],
                    sahi=sahi_enabled,
                )
            else:
                detector = ColorDetector(config['min_area'])
            gate = AlarmGate(config['confirm_seconds'], config['clear_seconds'])
            fps = 15.0
            is_live = config['kind'] in {'camera', 'stream'}
            if config['kind'] != 'demo':
                if config['kind'] == 'stream' and str(config['source']).lower().startswith(('http://', 'https://')):
                    try:
                        resp = urllib.request.urlopen(config['source'], timeout=5.0)
                        ctype = str(resp.headers.get('Content-Type', '')).lower()
                        if 'multipart/x-mixed-replace' in ctype:
                            grabber = _HttpMjpegGrabber(resp, self.stop_signal)
                        else:
                            resp.close()
                    except Exception:
                        grabber = None
                if grabber is None:
                    if config['kind'] == 'stream':
                        cap = cv2.VideoCapture(
                            config['source'],
                            cv2.CAP_FFMPEG,
                            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
                        )
                    else:
                        cap = cv2.VideoCapture(config['source'])
                    if not cap.isOpened():
                        raise ValueError('Không mở được nguồn. Kiểm tra camera, đường truyền hoặc codec video.')
                    raw_fps = cap.get(cv2.CAP_PROP_FPS)
                    fps = raw_fps if 1 <= raw_fps <= 240 else 25.0
                    if is_live:
                        grabber = _LatestFrameGrabber(cap, self.stop_signal)

            if config['kind'] == 'stream':
                src_lower = str(config.get('source', '')).lower()
                is_local_bridge = '127.0.0.1:8765' in src_lower or 'localhost:8765' in src_lower

                def _poll_live_telemetry():
                    while not self.stop_signal.is_set() and not tel_stop.is_set():
                        with self.lock:
                            cur_view_mode = str(self.status.get('view_mode') or 'rgb')
                        try:
                            with urllib.request.urlopen('http://127.0.0.1:8765/telemetry', timeout=0.35) as resp:
                                payload = json.loads(resp.read().decode('utf-8'))
                                if isinstance(payload, dict) and payload.get('connected'):
                                    self.set_live_telemetry(payload)
                        except Exception:
                            pass
                        if is_local_bridge:
                            try:
                                with urllib.request.urlopen('http://127.0.0.1:8765/thermal_raw.png', timeout=0.35) as tresp:
                                    if tresp.headers.get('X-Thermal-Live') == '1':
                                        min_c = float(tresp.headers.get('X-Temp-Min-C', THERMAL_MIN_C))
                                        max_c = float(tresp.headers.get('X-Temp-Max-C', THERMAL_MAX_C))
                                        tgrid = decode_thermal_raw(tresp.read(), min_c=min_c, max_c=max_c)
                                        if tgrid is not None:
                                            with self.lock:
                                                self._live_thermal_c = tgrid
                                                self._live_thermal_ts = time.monotonic()
                            except Exception:
                                pass
                        poll_interval = (0.25 if cur_view_mode == 'rgb' else 0.15) if is_local_bridge else 0.5
                        tel_stop.wait(poll_interval)

                tel_thread = threading.Thread(target=_poll_live_telemetry, daemon=True)
                tel_thread.start()

            index = 0
            ema_fps = 0.0
            started = time.monotonic()
            max_width = 1280 if (config['mode'] == 'yolo' and sahi_enabled) else 960
            flight_path = []
            with self.lock:
                self.status['detector'] = detector.name

            while not self.stop_signal.is_set():
                tick = time.monotonic()
                if config['kind'] == 'demo':
                    media_t = index / fps
                    frame = demo_frame(media_t)
                else:
                    ok, frame = grabber.read() if grabber is not None else cap.read()
                    if not ok:
                        if config['kind'] == 'file':
                            with self.lock:
                                self.status.update(running=False, state='ENDED', fps=0)
                            return
                        raise ValueError('Mất hình ảnh camera/luồng video. Cần kết nối lại.')
                    media_t = index / fps if config['kind'] == 'file' else tick - started
                h, w = frame.shape[:2]
                if w > max_width:
                    frame = cv2.resize(frame, (max_width, round(h * max_width / w)))
                    h, w = frame.shape[:2]
                detections = detector.detect(frame)
                temp_c = None
                max_temp_c = None
                if config['kind'] == 'demo':
                    temp_c = demo_thermal_c(media_t, w, h)
                elif config['kind'] == 'stream':
                    with self.lock:
                        if self._live_thermal_c is not None and (time.monotonic() - self._live_thermal_ts) < 4.0:
                            temp_c = self._live_thermal_c
                if temp_c is not None:
                    if thermal_fusion:
                        detections, max_temp_c = fuse_rgb_thermal_detections(
                            detections,
                            temp_c,
                            (h, w),
                            rgb_frame=frame,
                            strict_veto=(config['kind'] == 'demo'),
                        )
                    else:
                        max_temp_c = round(float(np.percentile(temp_c, 99.8)), 1)

                state, new_event = gate.update(bool(detections), media_t)
                risk = classify_fire_risk(detections, (w, h), state)

                active_tel = self._active_telemetry(config, media_t)
                geo_targets = []
                fov_polygon = []
                uav_payload = None
                if active_tel is not None:
                    uav_lat = float(active_tel['lat'])
                    uav_lon = float(active_tel['lon'])
                    uav_payload = dict(active_tel)
                    fov_polygon = compute_camera_fov_polygon(active_tel, (w, h))
                    if not flight_path or meters_between(flight_path[-1][0], flight_path[-1][1], uav_lat, uav_lon) >= 1.0:
                        flight_path.append([round(uav_lat, 6), round(uav_lon, 6)])
                        if len(flight_path) > 150:
                            flight_path = flight_path[-150:]
                    for d in detections:
                        proj = project_box_to_ground(d.box, (w, h), active_tel, label=d.label)
                        if proj is not None:
                            geo_targets.append({
                                'id': getattr(d, 'track_id', None),
                                'label': d.label,
                                'score': round(float(d.score), 3),
                                'lat': proj['lat'],
                                'lon': proj['lon'],
                                'distance_m': proj['distance_m'],
                            })

                with self.lock:
                    cur_view_mode = self.status.get('view_mode', 'rgb')
                frame = compose_view_frame(frame, temp_c, cur_view_mode)
                for d in detections:
                    self._draw_detection(frame, d)
                badge_color = (36, 82, 235) if state == 'ALERT' else (40, 155, 225) if state == 'SUSPECT' else (55, 130, 85)
                cv2.rectangle(frame, (20, 52), (168, 82), (16, 26, 22), -1)
                cv2.rectangle(frame, (20, 52), (168, 82), badge_color, 1)
                cv2.putText(frame, state, (30, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                            (240, 248, 244), 1, cv2.LINE_AA)
                encoded, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not encoded:
                    raise ValueError('Không mã hóa được khung hình.')
                event_id = None
                score = max((d.score for d in detections), default=0)
                if new_event:
                    filename = uuid.uuid4().hex + '.jpg'
                    snapshots = self.root / 'data' / 'snapshots'
                    snapshots.mkdir(parents=True, exist_ok=True)
                    (snapshots / filename).write_bytes(buffer.tobytes())
                    fires = sorted((g for g in geo_targets if g['label'] == 'fire'), key=lambda g: g['score'], reverse=True)
                    top_gt = fires[0] if fires else (geo_targets[0] if geo_targets else None)
                    event_id = self.store.add(
                        config['label'],
                        config['mode'],
                        ', '.join(sorted({d.label for d in detections})),
                        score,
                        media_t,
                        filename,
                        risk_level=risk['code'],
                        lat=top_gt['lat'] if top_gt else None,
                        lon=top_gt['lon'] if top_gt else None,
                        uav_lat=uav_payload['lat'] if uav_payload else None,
                        uav_lon=uav_payload['lon'] if uav_payload else None,
                        uav_alt=uav_payload.get('alt_rel') if uav_payload else None,
                        area_pct=risk['area_pct'],
                    )
                elapsed = time.monotonic() - tick
                wait = max(0, 1 / fps - elapsed) if config['kind'] in {'demo', 'file'} else 0
                inst_fps = 1.0 / max(0.001, elapsed + wait)
                ema_fps = inst_fps if ema_fps <= 0.0 else (0.7 * ema_fps + 0.3 * inst_fps)
                with self.lock:
                    updated_pins = (
                        self._cluster_fire_pins(self.status['fire_pins'], geo_targets, risk['code'])
                        if geo_targets
                        else [dict(p) for p in self.status['fire_pins']]
                    )
                    self.jpeg = buffer.tobytes()
                    self.frame_seq += 1
                    self.frame_cond.notify_all()
                    self.status.update(
                        state=state,
                        count=len(detections),
                        score=score,
                        media_seconds=round(media_t, 1),
                        fps=round(ema_fps, 1),
                        thermal_active=(temp_c is not None),
                        max_temp_c=max_temp_c,
                        risk=risk,
                        uav=uav_payload,
                        geo_targets=geo_targets,
                        fire_pins=updated_pins,
                        fov_polygon=fov_polygon,
                        flight_path=[list(pt) for pt in flight_path],
                    )
                    if event_id:
                        self.status['last_event_id'] = event_id
                index += 1
                self.stop_signal.wait(wait)
        except Exception as exc:
            # Never expose stream URLs or credentials through third-party exceptions.
            message = str(exc) if isinstance(exc, ValueError) else 'Lỗi xử lý nguồn hoặc mô hình. Kiểm tra thư viện và tệp đầu vào.'
            with self.lock:
                self.status.update(running=False, state='ERROR', error=message, fps=0)
        finally:
            tel_stop.set()
            if tel_thread is not None and tel_thread.is_alive():
                tel_thread.join(timeout=1.0)
            if grabber is not None:
                grabber.close()
            if cap is not None:
                cap.release()
            with self.lock:
                self.status['running'] = False
                if self.stop_signal.is_set():
                    self.status.update(state='STOPPED', fps=0)
                self.frame_cond.notify_all()
