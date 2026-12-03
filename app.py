"""Local-only academic MVP. Run: python app.py"""
import csv
import io
import json
import math
import re
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import urlsplit
import cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from firewatch.engine import Engine
from firewatch.storage import EventStore


def create_app(data_root=None):
    project = Path(__file__).resolve().parent
    root = Path(data_root) if data_root else project
    app = Flask(__name__, template_folder=str(project/'templates'), static_folder=str(project/'static'))
    app.config['MAX_CONTENT_LENGTH'] = 300 * 1024 * 1024
    store = EventStore(root/'data')
    engine = Engine(root, store)
    app.extensions['engine'] = engine
    app.extensions['store'] = store

    @app.before_request
    def local_only():
        if request.host.split(':')[0] not in {'127.0.0.1', 'localhost'}:
            return jsonify(error='Ứng dụng chỉ phục vụ trên máy cục bộ.'), 403
        if request.method == 'POST' and request.headers.get('X-Requested-With') != 'FireWatch':
            return jsonify(error='Yêu cầu không hợp lệ.'), 403
        origin = request.headers.get('Origin')
        if request.method == 'POST' and origin and origin != request.host_url.rstrip('/'):
            return jsonify(error='Nguồn yêu cầu không hợp lệ.'), 403

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error='Video vượt giới hạn 300 MB.'), 413

    @app.errorhandler(ValueError)
    def bad_request(exc):
        return jsonify(error=str(exc)), 400

    @app.get('/')
    def index():
        return render_template('index.html')

    @app.get('/api/status')
    def status():
        return jsonify(engine.snapshot())

    @app.get('/api/telemetry')
    def telemetry():
        snap = engine.snapshot()
        if snap.get('running') and isinstance(snap.get('uav'), dict) and snap['uav'].get('simulated'):
            uav = dict(snap['uav'])
            uav['connected'] = True
            uav['simulated'] = True
            return jsonify(uav)
        try:
            with urllib.request.urlopen('http://127.0.0.1:8765/telemetry', timeout=0.35) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                if isinstance(data, dict) and data.get('connected'):
                    engine.set_live_telemetry(data)
                    data['simulated'] = False
                    return jsonify(data)
        except Exception:
            pass
        if snap.get('running') and isinstance(snap.get('uav'), dict):
            uav = dict(snap['uav'])
            uav['connected'] = True
            uav['simulated'] = True
            return jsonify(uav)
        return jsonify(connected=False)

    @app.get('/api/map')
    def map_data():
        return jsonify(engine.map_snapshot())

    @app.post('/api/view-mode')
    def view_mode():
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            raise ValueError('Chế độ hiển thị không hợp lệ.')
        mode = engine.set_view_mode(data.get('view_mode'))
        return jsonify(ok=True, view_mode=mode)

    @app.post('/api/map/clear-pins')
    def clear_map_pins():
        engine.clear_fire_pins()
        return jsonify(ok=True)

    @app.post('/api/uav/inspect')
    def uav_inspect():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError('Dữ liệu điều phối UAV không hợp lệ.')
        if 'lat' not in data or 'lon' not in data:
            raise ValueError('Thiếu tọa độ mục tiêu lat và lon.')
        alt_m = number(data, 'alt_m', 15.0, 12.0, 35.0)
        standoff_m = number(data, 'standoff_m', 11.0, 5.0, 30.0)
        dwell_s = number(data, 'dwell_s', 18.0, 5.0, 60.0)
        mission = engine.request_inspect(
            data['lat'],
            data['lon'],
            alt_m=alt_m,
            standoff_m=standoff_m,
            dwell_s=dwell_s,
        )
        return jsonify(ok=True, mission=mission)

    @app.post('/api/uav/resume')
    def uav_resume():
        return jsonify(engine.resume_patrol())

    @app.get('/api/frame')
    def frame():
        with engine.lock:
            payload = engine.jpeg
        return Response(payload, mimetype='image/jpeg', headers={'Cache-Control':'no-store'})

    @app.get('/api/stream')
    def stream():
        once = request.args.get('once') == '1'

        def generate():
            last_seq = -1
            try:
                while True:
                    with engine.lock:
                        if last_seq != -1 and engine.frame_seq == last_seq:
                            engine.frame_cond.wait(timeout=0.5)
                        payload = engine.jpeg
                        last_seq = engine.frame_seq
                    yield (
                        b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                        + str(len(payload)).encode('ascii')
                        + b'\r\n\r\n'
                        + payload
                        + b'\r\n'
                    )
                    if once:
                        return
            except GeneratorExit:
                return

        return Response(
            generate(),
            mimetype='multipart/x-mixed-replace; boundary=frame',
            headers={'Cache-Control': 'no-cache, no-store, must-revalidate', 'Pragma': 'no-cache'},
        )

    def number(data, key, default, low, high):
        try:
            value = float(data.get(key, default))
        except (ValueError, TypeError):
            raise ValueError(f'{key}: cần nhập một số.')
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'{key}: phải từ {low} đến {high}.')
        return value

    @app.post('/api/start')
    def start():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError('Cấu hình không hợp lệ.')
        kind, mode = data.get('kind', 'demo'), data.get('mode', 'baseline')
        if kind not in {'demo', 'file', 'camera', 'stream'} or mode not in {'baseline', 'yolo'}:
            raise ValueError('Nguồn hoặc chế độ không hợp lệ.')
        config = dict(kind=kind, mode=mode,
                      confidence=number(data,'confidence',.30,.05,.99),
                      min_area=number(data,'min_area',.003,.0001,.5),
                      confirm_seconds=number(data,'confirm_seconds',1.5,.2,15),
                      clear_seconds=number(data,'clear_seconds',3,.2,30),
                      sahi=bool(data.get('sahi', False)),
                      view_mode=str(data.get('view_mode', 'rgb')),
                      thermal_fusion=bool(data.get('thermal_fusion', True)))
        if kind == 'demo':
            config.update(source='', label='Cảnh tổng hợp • DEMO')
        elif kind == 'file':
            token = str(data.get('file_id', ''))
            if not re.fullmatch(r'[a-f0-9]{32}\.(mp4|avi|mov|mkv)', token):
                raise ValueError('Hãy tải video lên trước.')
            path = root / 'data' / 'uploads' / token
            if not path.is_file():
                raise ValueError('Không tìm thấy video đã tải.')
            config.update(source=str(path), label='Video • '+token[:8])
        elif kind == 'camera':
            value = number(data, 'camera_index', 0, 0, 10)
            if not value.is_integer():
                raise ValueError('Chỉ số camera phải là số nguyên.')
            config.update(source=int(value), label=f'Camera USB {int(value)}')
        else:
            url = str(data.get('url', '')).strip()
            parsed = urlsplit(url)
            if parsed.scheme not in {'rtsp', 'http', 'https'} or not parsed.hostname:
                raise ValueError('Cần URL RTSP hoặc HTTP hợp lệ do camera cung cấp.')
            config.update(source=url, label='Luồng camera UAV')
        engine.start(config)
        return jsonify(ok=True)

    @app.post('/api/stop')
    def stop():
        engine.stop()
        return jsonify(ok=True)

    @app.post('/api/upload')
    def upload():
        file = request.files.get('video')
        suffix = Path(file.filename or '').suffix.lower() if file else ''
        if suffix not in {'.mp4', '.avi', '.mov', '.mkv'}:
            raise ValueError('Chọn video MP4, AVI, MOV hoặc MKV.')
        folder = root/'data'/'uploads'
        folder.mkdir(parents=True, exist_ok=True)
        filename = uuid.uuid4().hex + suffix
        path = folder/filename
        file.save(path)
        cap = cv2.VideoCapture(str(path))
        ok, decoded = cap.read()
        cap.release()
        if not ok or decoded is None:
            path.unlink(missing_ok=True)
            raise ValueError('Không đọc được video. Thử MP4 H.264 hoặc AVI MJPEG.')
        return jsonify(file_id=filename)

    @app.get('/api/events')
    def events():
        return jsonify(store.list())

    @app.post('/api/events/<int:event_id>/review')
    def review(event_id):
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            raise ValueError('Nội dung xác nhận không hợp lệ.')
        if not store.review(event_id, str(data.get('review')), str(data.get('note', ''))):
            return jsonify(error='Không tìm thấy sự kiện.'), 404
        return jsonify(ok=True)

    @app.get('/snapshots/<name>')
    def snapshot(name):
        return send_from_directory(root/'data'/'snapshots', name)

    @app.get('/api/export')
    def export():
        stream = io.StringIO()
        fields = [
            'id', 'created_at', 'source', 'mode', 'labels', 'risk_level',
            'score', 'area_pct', 'lat', 'lon', 'media_seconds',
            'review', 'note', 'reviewed_at', 'snapshot',
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for event in store.list(limit=1000000):
            # Prevent user notes from becoming formulas when opened in Excel.
            writer.writerow({k: "'"+v if isinstance(v,str) and v.lstrip().startswith(('=', '+', '-', '@')) else v
                             for k,v in event.items()})
        return Response('\ufeff'+stream.getvalue(), content_type='text/csv; charset=utf-8',
                        headers={'Content-Disposition':'attachment; filename=firewatch-events.csv'})

    return app


if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=5000, debug=False, threaded=True)
