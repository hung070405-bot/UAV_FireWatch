import io
import time
from pathlib import Path
import cv2
import numpy as np
import pytest
from app import create_app
from firewatch.detector import (
    AlarmGate,
    ColorDetector,
    Detection,
    YoloDetector,
    _box_containment,
    _dedup_fire_boxes,
)
from firewatch.demo import demo_frame
from firewatch.storage import EventStore

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'models' / 'best.pt'

HEADERS = {'X-Requested-With': 'FireWatch'}


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path)
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client
    app.extensions['engine'].stop()


def test_color_baseline():
    detector = ColorDetector()
    assert detector.detect(demo_frame(0)) == []
    assert detector.detect(demo_frame(7))
    assert detector.detect(np.full((100,100,3),255,np.uint8)) == []


def test_gate_persistence_and_rearm():
    gate = AlarmGate(1.5, 3)
    assert gate.update(True, 0) == ('SUSPECT', False)
    assert gate.update(True, 1.5) == ('ALERT', True)
    assert gate.update(True, 2) == ('ALERT', False)
    assert gate.update(False, 4) == ('ALERT', False)
    assert gate.update(False, 5) == ('MONITORING', False)
    assert gate.update(True, 6) == ('SUSPECT', False)
    assert gate.update(True, 7.5) == ('ALERT', True)


def test_short_flash_does_not_trigger():
    gate = AlarmGate(1.5, 3)
    gate.update(True, 0)
    assert gate.update(False, 1) == ('MONITORING', False)
    assert gate.update(True, 2) == ('SUSPECT', False)
    assert gate.update(True, 3) == ('SUSPECT', False)


def test_store_persistence_and_review(tmp_path):
    db = EventStore(tmp_path)
    event = db.add('demo', 'baseline', 'hot', .1, 6, 'a.jpg')
    assert db.review(event, 'false_alarm', 'Áo màu cam')
    assert EventStore(tmp_path).list()[0]['note'] == 'Áo màu cam'
    assert not db.review(999, 'confirmed', '')
    with pytest.raises(ValueError):
        db.review(event, 'invalid', '')


def test_http_home_and_frame(client):
    assert client.get('/').status_code == 200
    assert client.get('/api/frame').data.startswith(b'\xff\xd8')
    assert client.get('/api/status').json['state'] == 'IDLE'


@pytest.mark.parametrize('data', [
    {'kind':'invalid'}, {'mode':'x'}, {'confirm_seconds':-1},
    {'confirm_seconds':'nan'}, {'min_area':1}, {'kind':'file','file_id':'../events.db'},
    {'kind':'stream','url':'file:///etc/passwd'}, {'kind':'camera','camera_index':.5}, []])
def test_invalid_config(client, data):
    assert client.post('/api/start',json=data,headers=HEADERS).status_code == 400


def test_local_request_guard(client):
    assert client.post('/api/stop', json={}).status_code == 403
    assert client.get('/',headers={'Host':'evil.example'}).status_code == 403
    assert client.post('/api/stop',json={},headers={**HEADERS,'Origin':'https://evil.example'}).status_code == 403


def test_bad_upload(client):
    response=client.post('/api/upload',data={'video':(io.BytesIO(b'bad'),'bad.mp4')},headers=HEADERS)
    assert response.status_code == 400


def test_csv_and_review(client):
    store=client.application.extensions['store']
    event=store.add('demo','baseline','hot',.01,6,'a.jpg')
    r=client.post(f'/api/events/{event}/review',json={'review':'confirmed','note':'=2+2'},headers=HEADERS)
    assert r.status_code == 200
    assert "'=2+2" in client.get('/api/export').data.decode('utf-8-sig')
    assert client.post('/api/events/999/review',json={'review':'confirmed'},headers=HEADERS).status_code == 404


def test_missing_ai_weights_reports_error(client):
    assert client.post('/api/start',json={'mode':'yolo'},headers=HEADERS).status_code == 200
    for _ in range(30):
        status=client.get('/api/status').json
        if status['state']=='ERROR': break
        time.sleep(.05)
    assert status['state']=='ERROR'
    assert 'best.pt' in status['error']


def test_uploaded_video_event_and_eof(client, tmp_path):
    path=tmp_path/'test.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),20,(320,180))
    assert writer.isOpened()
    for i in range(35):
        writer.write(cv2.resize(demo_frame(7 if i<20 else 0),(320,180)))
    writer.release()
    response=client.post('/api/upload',data={'video':(io.BytesIO(path.read_bytes()),'test.avi')},headers=HEADERS)
    assert response.status_code == 200
    r=client.post('/api/start',json={'kind':'file','file_id':response.json['file_id'],'confirm_seconds':.2,'clear_seconds':.2},headers=HEADERS)
    assert r.status_code == 200
    for _ in range(100):
        status=client.get('/api/status').json
        if not status['running']: break
        time.sleep(.05)
    assert status['state']=='ENDED', status
    events=client.get('/api/events').json
    assert len(events)==1
    assert client.get('/snapshots/'+events[0]['snapshot']).status_code==200


def test_start_stop(client):
    client.post('/api/start',json={},headers=HEADERS)
    time.sleep(.15)
    assert client.get('/api/status').json['running']
    assert client.post('/api/stop',json={},headers=HEADERS).status_code==200
    assert client.get('/api/status').json['state']=='STOPPED'


def test_dedup_fire_boxes_merges_nested_bidirectionally():
    outer = Detection('fire', 0.45, (100, 100, 220, 220))
    inner_high = Detection('fire', 0.85, (130, 130, 170, 170))
    far = Detection('fire', 0.60, (400, 200, 460, 260))
    merged = _dedup_fire_boxes([outer, inner_high, far])
    assert len(merged) == 2
    assert merged[0].box == (100, 100, 220, 220)
    assert merged[0].score == pytest.approx(0.85)
    assert merged[1].box == (400, 200, 460, 260)


@pytest.mark.skipif(not WEIGHTS.is_file(), reason='models/best.pt not present')
def test_yolo_hybrid_detector_comprehensive():
    detector = YoloDetector(WEIGHTS, confidence=0.30)
    assert detector.detect(demo_frame(0)) == []
    assert detector.detect(np.full((100, 100, 3), 255, np.uint8)) == []

    demo_dets = detector.detect(demo_frame(7))
    assert any(d.label == 'fire' for d in demo_dets)

    sample = ROOT / 'data' / 'uploads' / 'c6e13c58bd71476d8c86fcdaed49509e.mp4'
    if sample.is_file():
        cap = cv2.VideoCapture(str(sample))
        ok0, frame0 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 240)
        ok, frame = cap.read()
        cap.release()
        assert ok0 and ok
        frame0 = cv2.resize(frame0, (960, round(frame0.shape[0] * 960 / frame0.shape[1])))
        frame = cv2.resize(frame, (960, round(frame.shape[0] * 960 / frame.shape[1])))
        dets = detector.detect(frame)
        fires = [d for d in dets if d.label == 'fire']
        smokes = [d for d in dets if d.label == 'smoke']
        assert len(fires) >= 3
        assert len(smokes) >= 1
        for i, a in enumerate(fires):
            for b in fires[i + 1:]:
                assert _box_containment(a.box, b.box) < 0.65

        soil_crop = np.ascontiguousarray(frame0[320:, 650:])
        lower_soil_crop = np.ascontiguousarray(frame[420:, 650:])
        sky_forest_crop = np.ascontiguousarray(frame[:300, 650:])
        detector._tracked = []
        assert detector.detect(soil_crop) == []
        detector._tracked = []
        assert detector.detect(lower_soil_crop) == []
        detector._tracked = []
        assert detector.detect(sky_forest_crop) == []

    truck_vid = next(
        (
            ROOT / 'data' / 'uploads' / name
            for name in ('0ed9fc90b68d4fcf82928f6af1c07f06.mp4', 'e722453acb284fb1bb01b088e7b56208.mp4')
            if (ROOT / 'data' / 'uploads' / name).is_file()
        ),
        None,
    )
    if truck_vid is not None:
        cap = cv2.VideoCapture(str(truck_vid))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 560)
        ok, tframe = cap.read()
        cap.release()
        assert ok
        tframe = cv2.resize(tframe, (960, round(tframe.shape[0] * 960 / tframe.shape[1])))
        detector._tracked = []
        tdets = detector.detect(tframe)
        tfires = [d for d in tdets if d.label == 'fire']
        assert len(tfires) >= 4
        truck_box = (588, 216, 701, 277)
        for fd in tfires:
            assert _box_containment(fd.box, truck_box) < 0.35


def test_yolo_emissive_roi_rejects_muted_vehicle_haze():
    # Uniform warm smoke haze (BGR ~ 115, 130, 152) surrounding a pale vehicle should fail
    frame = np.full((240, 320, 3), (115, 130, 152), dtype=np.uint8)
    frame[80:140, 100:200] = (126, 141, 165)
    assert not YoloDetector._is_emissive_fire_roi(frame, (95, 75, 205, 145))

    # Vivid emissive flame patch inside dark smoke must pass
    frame[90:130, 120:170] = (95, 125, 235)
    assert YoloDetector._is_emissive_fire_roi(frame, (110, 80, 180, 140))


def test_bytetracker_persistent_ids_and_low_conf_rescue():
    from firewatch.tracker import ByteTracker

    tracker = ByteTracker(high_thresh=0.45, low_thresh=0.15, match_iou=0.25, low_iou=0.20)
    # Frame 1: high-confidence fire spawns track #1
    out1 = tracker.update([Detection('fire', 0.80, (100, 100, 180, 180))])
    assert len(out1) == 1 and out1[0].track_id == 1

    # Frame 2: confidence drops temporarily (smoke occlusion) -> Stage-2 rescue keeps ID #1
    out2 = tracker.update([Detection('fire', 0.22, (104, 102, 184, 182))])
    assert len(out2) == 1 and out2[0].track_id == 1

    # Frame 3: unmatched low-confidence detection should not spawn a new track
    out3 = tracker.update([Detection('fire', 0.20, (400, 400, 460, 460))])
    assert out3 == []


def test_independent_smoke_detection_without_fire():
    detector = ColorDetector()
    # Static frame 0: no motion -> no smoke
    base = np.full((360, 640, 3), (45, 72, 42), dtype=np.uint8)
    assert detector.detect(base) == []

    # Frame 1: rising/billowing neutral gray smoke plume appears with zero fire pixels
    plume = base.copy()
    cv2.circle(plume, (300, 210), 75, (182, 184, 186), -1)
    cv2.circle(plume, (335, 165), 65, (192, 194, 196), -1)
    plume = cv2.GaussianBlur(plume, (15, 15), 0)
    dets = detector.detect(plume)
    assert any(d.label == 'smoke' for d in dets)
    assert not any(d.label == 'fire' for d in dets)


def test_temporal_flicker_analyzer_distinguishes_static_vs_flicker():
    from firewatch.tracker import TemporalAnalyzer

    ta = TemporalAnalyzer()
    bg = np.full((240, 320), 80, dtype=np.uint8)
    ta.push(bg)
    # Identical second frame -> zero flicker excess
    ta.push(bg.copy())
    assert ta.box_flicker_excess((100, 80, 180, 160)) == pytest.approx(0.0)

    # Flickering intensity inside box -> high excess flicker
    flick = bg.copy()
    flick[90:150, 110:170] = 195
    ta.push(flick)
    assert ta.box_flicker_excess((100, 80, 180, 160)) >= 50.0


@pytest.mark.skipif(not WEIGHTS.is_file(), reason='models/best.pt not present')
def test_yolo_sahi_and_onnx_backend_integration(client):
    detector = YoloDetector(WEIGHTS, confidence=0.30, sahi=True)
    assert 'SAHI' in detector.name
    demo_dets = detector.detect(demo_frame(7))
    assert any(d.label == 'fire' and d.track_id is not None for d in demo_dets)

    # API accepts sahi boolean without error
    r = client.post('/api/start', json={'kind': 'demo', 'mode': 'baseline', 'sahi': True}, headers=HEADERS)
    assert r.status_code == 200
    client.post('/api/stop', json={}, headers=HEADERS)


def test_telemetry_endpoint_and_sim_world(client):
    import xml.etree.ElementTree as ET

    r = client.get('/api/telemetry')
    assert r.status_code == 200
    assert 'connected' in r.json

    world = ROOT / 'sim' / 'worlds' / 'forest_fire.sdf'
    assert world.is_file()
    tree = ET.parse(world)
    text = world.read_text(encoding='utf-8')
    assert 'iris_with_gimbal' in text
    assert 'wildfire_alpha' in text
    assert tree.getroot().tag == 'sdf'


def test_sky_region_filter_rejects_sky_keeps_billowing_smoke():
    from firewatch.detector import _is_sky_region

    # Uniform gray overcast sky strip at top of frame -> rejected
    frame = np.full((360, 640, 3), (45, 70, 42), dtype=np.uint8)
    frame[:70, :] = (200, 198, 195)
    assert _is_sky_region(frame, (0, 0, 640, 68))

    # Blue sky strip at top of frame -> rejected
    frame[:70, :] = (230, 175, 110)
    assert _is_sky_region(frame, (10, 0, 500, 65))

    # Textured billowing gray smoke below horizon -> NOT sky
    rng = np.random.default_rng(7)
    smoke_patch = np.clip(165 + rng.normal(0, 22, (120, 160, 1)), 90, 230).astype(np.uint8)
    frame[120:240, 220:380] = np.repeat(smoke_patch, 3, axis=2)
    assert not _is_sky_region(frame, (220, 120, 380, 240))

    # Sky box overlapping dark treeline along bottom half -> upper strip still caught as sky
    assert _is_sky_region(frame, (0, 0, 640, 120))


def test_color_detector_rejects_yellow_helipad_marking():
    detector = ColorDetector()
    frame = np.full((360, 640, 3), (65, 62, 60), dtype=np.uint8)
    cv2.circle(frame, (320, 180), 75, (36, 199, 242), 18)
    assert detector.detect(frame) == []


def test_mjpeg_stream_endpoint(client):
    resp = client.get('/api/stream?once=1')
    assert resp.status_code == 200
    assert 'multipart/x-mixed-replace' in resp.content_type
    assert b'\xff\xd8' in resp.data


def test_yolo_strong_isolated_flame_catches_spot_fire_rejects_muted_haze():
    frame = np.full((240, 320, 3), (45, 72, 48), dtype=np.uint8)
    # Small isolated spot fire (BGR=(60, 170, 230), ~18x22 px)
    frame[100:122, 140:158] = (60, 170, 230)
    assert YoloDetector._is_strong_isolated_flame(frame, (138, 98, 160, 124))

    # Muted warm brown/gray patch -> must be rejected
    haze = np.full((240, 320, 3), (110, 130, 155), dtype=np.uint8)
    assert not YoloDetector._is_strong_isolated_flame(haze, (100, 80, 160, 140))


def test_geo_projection_fov_and_demo_telemetry():
    from firewatch.geo import (
        compute_camera_fov_polygon,
        demo_telemetry,
        project_box_to_ground,
    )

    grounded = {'lat': 14.16, 'lon': 108.0, 'alt_rel': 0.5, 'heading': 0.0, 'gimbal_pitch': -50.0}
    assert project_box_to_ground((440, 240, 520, 300), (960, 544), grounded) is None
    assert compute_camera_fov_polygon(grounded) == []

    # Facing North at 22m height, center box projects North of UAV
    airborne = {'lat': 14.16, 'lon': 108.0, 'alt_rel': 22.0, 'heading': 0.0, 'gimbal_pitch': -50.0}
    proj_n = project_box_to_ground((460, 220, 500, 296), (960, 544), airborne)
    assert proj_n is not None
    assert proj_n['lat'] > airborne['lat']
    assert proj_n['north_m'] > 5.0 and abs(proj_n['east_m']) < 2.0
    assert 5.0 <= proj_n['distance_m'] <= 60.0

    # Facing East (90 deg) projects East of UAV
    east_uav = {'lat': 14.16, 'lon': 108.0, 'alt_rel': 22.0, 'heading': 90.0, 'gimbal_pitch': -50.0}
    proj_e = project_box_to_ground((460, 220, 500, 296), (960, 544), east_uav)
    assert proj_e is not None and proj_e['lon'] > east_uav['lon'] and proj_e['east_m'] > 5.0

    poly = compute_camera_fov_polygon(airborne, (960, 544))
    assert len(poly) == 5
    assert poly[0] == [airborne['lat'], airborne['lon']]

    dt0 = demo_telemetry(0.0)
    dt9 = demo_telemetry(9.0)
    assert dt0['connected'] and dt0['simulated']
    assert dt0['lat'] != dt9['lat'] or dt0['lon'] != dt9['lon']


def test_classify_fire_risk_tiers():
    from firewatch.geo import classify_fire_risk

    safe = classify_fire_risk([], (960, 544), 'MONITORING')
    assert safe['level'] == 1 and safe['code'] == 'LOW'

    smoke_only = classify_fire_risk([Detection('smoke', 0.65, (100, 100, 200, 200))], (960, 544), 'SUSPECT')
    assert smoke_only['level'] == 2 and smoke_only['code'] == 'MEDIUM'

    small_suspect = classify_fire_risk([Detection('fire', 0.60, (100, 100, 140, 140))], (960, 544), 'SUSPECT')
    assert small_suspect['level'] == 2 and small_suspect['code'] == 'MEDIUM'

    confirmed = classify_fire_risk([Detection('fire', 0.85, (100, 100, 140, 140))], (960, 544), 'ALERT')
    assert confirmed['level'] == 3 and confirmed['code'] == 'HIGH'

    combo = classify_fire_risk(
        [Detection('fire', 0.70, (100, 100, 140, 140)), Detection('smoke', 0.70, (120, 50, 260, 180))],
        (960, 544),
        'SUSPECT',
    )
    assert combo['level'] == 3 and combo['code'] == 'HIGH'

    for tier in (safe, smoke_only, confirmed):
        assert '(' not in tier['label'] and ')' not in tier['label']
        assert '(' not in tier['detail'] and ')' not in tier['detail']


def test_map_endpoints_geotagged_storage_and_csv(client, tmp_path):
    r = client.get('/api/map')
    assert r.status_code == 200
    assert r.json['risk']['code'] == 'LOW'
    assert r.json['home']['lat'] == pytest.approx(14.16)

    # Clear pins requires X-Requested-With header
    assert client.post('/api/map/clear-pins', json={}).status_code == 403

    store = client.application.extensions['store']
    ev_id = store.add(
        'DEMO', 'baseline', 'fire', 0.42, 7.5, 'demo.jpg',
        risk_level='HIGH', lat=14.16042, lon=108.00018, uav_lat=14.1602, uav_lon=108.0001, uav_alt=22.0, area_pct=3.1,
    )
    events = client.get('/api/events').json
    row = next(e for e in events if e['id'] == ev_id)
    assert row['risk_level'] == 'HIGH'
    assert row['lat'] == pytest.approx(14.16042)
    assert row['lon'] == pytest.approx(108.00018)

    csv_text = client.get('/api/export').data.decode('utf-8-sig')
    assert 'risk_level,score,area_pct,lat,lon' in csv_text
    assert 'HIGH' in csv_text

    # Run short DEMO to trigger simulated telemetry + fire pin, then clear pins
    assert client.post(
        '/api/start',
        json={'kind': 'demo', 'mode': 'baseline', 'confirm_seconds': 0.5, 'clear_seconds': 2.0},
        headers=HEADERS,
    ).status_code == 200
    found_pin = False
    for _ in range(160):
        st = client.get('/api/status').json
        if st.get('fire_pins') and st.get('uav') and st.get('fov_polygon'):
            found_pin = True
            break
        time.sleep(0.08)
    assert found_pin
    assert client.get('/api/telemetry').json['simulated'] is True
    assert client.post('/api/map/clear-pins', json={}, headers=HEADERS).status_code == 200
    assert client.get('/api/map').json['fire_pins'] == []
    client.post('/api/stop', json={}, headers=HEADERS)


def test_http_mjpeg_grabber_reads_latest_frame():
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from firewatch.engine import _HttpMjpegGrabber

    sent_all = threading.Event()
    frames_bgr = [
        np.full((120, 160, 3), (220, 20, 20), dtype=np.uint8),
        np.full((120, 160, 3), (20, 220, 20), dtype=np.uint8),
        np.full((120, 160, 3), (20, 20, 220), dtype=np.uint8),
    ]
    encoded_jpegs = [cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for img in frames_bgr]

    class MjpegHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                for jpg in encoded_jpegs:
                    self.wfile.write(
                        b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                        + str(len(jpg)).encode('ascii')
                        + b'\r\n\r\n'
                        + jpg
                        + b'\r\n'
                    )
                    self.wfile.flush()
                sent_all.set()
                time.sleep(1.5)
            except OSError:
                pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), MjpegHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    stop_sig = threading.Event()
    grabber = None
    try:
        resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/uav.mjpg', timeout=3.0)
        grabber = _HttpMjpegGrabber(resp, stop_sig)
        assert sent_all.wait(timeout=2.0)
        time.sleep(0.15)
        ok, decoded = grabber.read(timeout=2.0)
        assert ok and decoded is not None and decoded.shape[:2] == (120, 160)
        # Latest frame should overwrite earlier frames (red channel dominant in BGR)
        mean_bgr = decoded.mean(axis=(0, 1))
        assert mean_bgr[2] > mean_bgr[0] and mean_bgr[2] > mean_bgr[1]
    finally:
        stop_sig.set()
        if grabber is not None:
            grabber.close()
        server.shutdown()
        server.server_close()


def test_gazebo_presets_and_procedural_meshes():
    import xml.etree.ElementTree as ET
    from sim.generate_forest_world import terrain_z

    assert terrain_z(0.0, 0.0) == 0.0
    assert terrain_z(4.0, -3.0) == 0.0
    assert terrain_z(24.0, 36.0) != 0.0

    worlds_dir = ROOT / 'sim' / 'worlds'
    expected = {
        'forest_fire': False,
        'forest_fire_sunset': True,
        'forest_fire_night': True,
    }
    for world_name, expect_emissive in expected.items():
        sdf_path = worlds_dir / f'{world_name}.sdf'
        assert sdf_path.is_file()
        tree = ET.parse(sdf_path)
        root_el = tree.getroot()
        assert root_el.tag == 'sdf'
        world_el = root_el.find('world')
        assert world_el is not None and world_el.attrib.get('name') == world_name

        text = sdf_path.read_text(encoding='utf-8')
        assert '_sparks' in text
        assert '_dark_smoke' in text
        assert 'forest_ground_normal.png' in text
        if expect_emissive:
            assert 'forest_ground_emissive.png' in text

        for uri_el in root_el.findall('.//mesh/uri'):
            uri = (uri_el.text or '').strip()
            if uri.startswith('meshes/'):
                mesh_file = worlds_dir / uri
                assert mesh_file.is_file() and mesh_file.stat().st_size > 100

        assert '<color_start>' not in text
        assert '<color_range_image>' not in text
        assert 'FireWatchParticleFix' in text
        assert 'gz-sim-thermal-system' in text
        assert '<atmosphere type="adiabatic">' in text
        emit_sizes = root_el.findall('.//particle_emitter/size')
        assert len(emit_sizes) >= 8
        for sz_el in emit_sizes:
            parts = (sz_el.text or '').split()
            assert len(parts) == 3 and float(parts[2]) <= 1.0

        assert len(root_el.findall('.//particle_emitter/material/render_order')) >= 8
        for tex_tag in ('albedo_map', 'normal_map', 'emissive_map'):
            for tex_el in root_el.findall(f'.//{tex_tag}'):
                tex_rel = (tex_el.text or '').strip()
                tex_file = worlds_dir / tex_rel
                assert tex_file.is_file() and tex_file.stat().st_size > 100

    gimbal_sdf = ROOT / 'sim' / 'models' / 'gimbal_small_3d' / 'model.sdf'
    assert gimbal_sdf.is_file()
    gimbal_text = gimbal_sdf.read_text(encoding='utf-8')
    assert 'type="thermal"' in gimbal_text
    assert 'gz-sim-thermal-sensor-system' in gimbal_text
    assert '/firewatch/thermal/image' in gimbal_text
    assert 'CameraZoomPlugin' not in gimbal_text
    assert gimbal_text.count('<horizontal_fov>1.38</horizontal_fov>') == 2


def test_smoke_track_persistence_across_missed_frames():
    from firewatch.tracker import ByteTracker

    tracker = ByteTracker(
        high_thresh=0.28,
        low_thresh=0.15,
        match_iou=0.22,
        low_iou=0.14,
        max_lost=10,
        alpha=0.58,
        coast_frames=2,
        smoke_coast_frames=6,
    )
    fire_det = Detection('fire', 0.85, (120, 240, 180, 320))
    smoke_det = Detection('smoke', 0.56, (105, 110, 195, 245))

    # Build >= 2 confirmed hits for both fire and smoke tracks
    out1 = tracker.update([fire_det, smoke_det], frame_shape=(480, 640))
    out2 = tracker.update([fire_det, smoke_det], frame_shape=(480, 640))
    smoke_id = next(d.track_id for d in out2 if d.label == 'smoke')
    fire_id = next(d.track_id for d in out2 if d.label == 'fire')
    assert len(out1) == 2 and len(out2) == 2

    # Smoke drops for 1 frame while fire remains -> smoke track stays visible via coasting
    out3 = tracker.update([fire_det], frame_shape=(480, 640), allow_coast=True)
    coasted_smoke = [d for d in out3 if d.label == 'smoke']
    assert len(coasted_smoke) == 1 and coasted_smoke[0].track_id == smoke_id

    # Complete blackout: fire holds for 2 missed frames (lost <= 2) then stops at frame 3 (lost == 3),
    # while smoke continues holding up to smoke_coast_frames=6
    out4 = tracker.update([], frame_shape=(480, 640), allow_coast=True)
    out5 = tracker.update([], frame_shape=(480, 640), allow_coast=True)
    assert any(d.label == 'fire' and d.track_id == fire_id for d in out4)
    assert any(d.label == 'fire' and d.track_id == fire_id for d in out5)
    out6 = tracker.update([], frame_shape=(480, 640), allow_coast=True)
    assert not any(d.label == 'fire' for d in out6)
    assert any(d.label == 'smoke' and d.track_id == smoke_id for d in out6)

    # Low-confidence smoke detection returns and rescues the same persistent smoke track ID
    rescued = tracker.update([Detection('smoke', 0.19, (108, 108, 196, 244))], frame_shape=(480, 640))
    assert len(rescued) == 1 and rescued[0].track_id == smoke_id


def test_plume_smoke_supplement_captures_column_without_sky():
    rng = np.random.default_rng(19)
    frame = np.full((480, 640, 3), (34, 66, 36), dtype=np.uint8)
    frame[:120, :] = (225, 170, 95)  # Blue sky above ridge

    # Textured gray-charcoal smoke plume above fire (should merge with partial YOLO smoke)
    smoke_patch = np.clip(136 + rng.normal(0, 16, (170, 110, 1)), 82, 200).astype(np.uint8)
    frame[150:320, 260:370] = np.repeat(smoke_patch, 3, axis=2)
    frame[146:324, 256:374] = cv2.GaussianBlur(frame[146:324, 256:374], (5, 5), 0)
    frame[310:390, 280:350] = (50, 175, 252)

    det = YoloDetector.__new__(YoloDetector)
    assert det._supplement_plume_smoke(frame, [], []) == []

    fire_list = [Detection('fire', 0.85, (280, 310, 350, 390))]
    partial_yolo = [Detection('smoke', 0.55, (285, 235, 345, 295))]
    merged = det._supplement_plume_smoke(frame, fire_list, partial_yolo)
    assert len(merged) == 1
    box = merged[0].box
    assert merged[0].score >= 0.55
    assert box[1] >= 120 and box[1] < 210
    assert box[3] >= 295


def test_helipad_h_next_to_fire_not_detected_as_smoke():
    rng = np.random.default_rng(7)
    frame = np.full((480, 640, 3), (38, 68, 40), dtype=np.uint8)

    # Gray concrete helipad with crisp white ring & H letter next to wildfire
    cv2.circle(frame, (150, 260), 62, (92, 95, 98), -1)
    cv2.circle(frame, (150, 260), 50, (225, 228, 232), 5)
    cv2.rectangle(frame, (128, 235), (138, 285), (225, 228, 232), -1)
    cv2.rectangle(frame, (162, 235), (172, 285), (225, 228, 232), -1)
    cv2.rectangle(frame, (138, 255), (162, 265), (225, 228, 232), -1)

    # Active wildfire front at (260..390, 270..350) with rising smoke plume above it
    frame[275:345, 265:385] = (45, 165, 250)
    smoke_patch = np.clip(145 + rng.normal(0, 14, (130, 110, 1)), 90, 210).astype(np.uint8)
    frame[135:265, 270:380] = np.repeat(smoke_patch, 3, axis=2)

    det = YoloDetector.__new__(YoloDetector)
    fires = [Detection('fire', 0.85, (265, 275, 385, 345))]
    smokes = det._supplement_plume_smoke(frame, fires, [])
    helipad_box = (88, 198, 212, 322)
    for sd in smokes:
        assert _box_containment(sd.box, helipad_box) < 0.20


def test_skin_tone_and_white_shirt_rejected_as_fire():
    person = np.full((360, 640, 3), (70, 95, 75), dtype=np.uint8)
    # Human skin tone face & arm + bright white shirt + warm tan jacket
    cv2.circle(person, (320, 130), 35, (115, 145, 195), -1)
    cv2.rectangle(person, (275, 165), (365, 300), (242, 244, 246), -1)
    cv2.rectangle(person, (440, 160), (500, 260), (105, 136, 178), -1)

    assert ColorDetector().detect(person) == []
    assert not YoloDetector._has_incandescent_core(person, (270, 90, 370, 305))
    assert not YoloDetector._is_emissive_fire_roi(person, (275, 90, 365, 170))
    if WEIGHTS.is_file():
        yd = YoloDetector(WEIGHTS, confidence=0.30)
        assert yd.detect(person) == []


def test_thermal_fusion_veto_and_night_hotspot_rescue():
    from firewatch.thermal import compose_view_frame, decode_thermal_raw, fuse_rgb_thermal_detections

    # 1. Cold RGB false positive (e.g. orange vehicle / person at 37C) is vetoed
    cold_grid = np.full((360, 640), 28.0, dtype=np.float32)
    cold_grid[120:200, 220:300] = 37.0
    fused_cold, max_c = fuse_rgb_thermal_detections(
        [Detection('fire', 0.72, (220, 120, 300, 200)), Detection('smoke', 0.65, (210, 60, 310, 120))],
        cold_grid,
        (360, 640),
    )
    assert all(d.label != 'fire' for d in fused_cold)
    assert any(d.label == 'smoke' for d in fused_cold)
    assert max_c < 40.0

    # 2. Nighttime pitch-black frame (0 RGB detections) + 340C hotspot -> rescued by thermal IR
    night_grid = np.full((360, 640), 22.0, dtype=np.float32)
    cv2.circle(night_grid, (420, 210), 24, 340.0, -1)
    rescued, night_max = fuse_rgb_thermal_detections([], night_grid, (360, 640))
    assert night_max >= 300.0
    assert len(rescued) == 1 and rescued[0].label == 'fire'
    assert rescued[0].temp_c >= 300.0

    # 3. True hot RGB fire gets confidence boost + temp_c attached
    hot_dets, _ = fuse_rgb_thermal_detections([Detection('fire', 0.62, (395, 185, 445, 235))], night_grid, (360, 640))
    assert len(hot_dets) == 1 and hot_dets[0].score > 0.70 and hot_dets[0].temp_c >= 300.0

    # 4. Raw PNG roundtrip & view composition modes preserve frame shape
    raw_u8 = np.clip((night_grid - 20.0) / 400.0 * 255.0, 0, 255).astype(np.uint8)
    ok, png_buf = cv2.imencode('.png', raw_u8)
    assert ok
    decoded = decode_thermal_raw(png_buf.tobytes())
    assert decoded is not None and decoded.shape == (360, 640) and float(decoded.max()) > 300.0
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    for mode in ('rgb', 'thermal', 'fusion', 'split'):
        out = compose_view_frame(rgb, night_grid, mode)
        assert out.shape == (360, 640, 3)


def test_view_mode_endpoint_and_demo_thermal(client):
    assert client.post('/api/view-mode', json={'view_mode': 'thermal'}).status_code == 403
    assert client.post('/api/view-mode', json={'view_mode': 'invalid'}, headers=HEADERS).status_code == 400
    r = client.post('/api/view-mode', json={'view_mode': 'fusion'}, headers=HEADERS)
    assert r.status_code == 200 and r.json['view_mode'] == 'fusion'

    # Run DEMO through peak fire window (t >= 5s) and verify thermal telemetry
    assert client.post(
        '/api/start',
        json={'kind': 'demo', 'mode': 'baseline', 'view_mode': 'split', 'confirm_seconds': 0.5, 'clear_seconds': 2.0},
        headers=HEADERS,
    ).status_code == 200
    saw_hot_demo = False
    for _ in range(160):
        st = client.get('/api/status').json
        if st.get('thermal_active') and (st.get('max_temp_c') or 0) > 150.0:
            saw_hot_demo = True
            assert st['view_mode'] == 'split'
            break
        time.sleep(0.08)
    assert saw_hot_demo
    client.post('/api/stop', json={}, headers=HEADERS)


def test_inspection_standoff_geometry_and_guardrails():
    from firewatch.geo import (
        DEFAULT_HOME_LAT,
        DEFAULT_HOME_LON,
        compute_inspection_standoff,
        meters_between,
        offset_latlon,
    )

    tlat, tlon = offset_latlon(DEFAULT_HOME_LAT, DEFAULT_HOME_LON, 30.0, 20.0)
    plan = compute_inspection_standoff(tlat, tlon, uav_lat=DEFAULT_HOME_LAT, uav_lon=DEFAULT_HOME_LON, alt_m=15.0, standoff_m=11.0)
    assert 9.5 <= meters_between(plan['standoff_lat'], plan['standoff_lon'], tlat, tlon) <= 12.5
    assert plan['alt_m'] == pytest.approx(15.0)
    assert 35.0 <= plan['gimbal_pitch_deg'] <= 75.0
    # Target is NE of Home/UAV -> UAV should face roughly NE (0..90 deg)
    assert 10.0 <= plan['yaw_deg'] <= 65.0

    # Geofence rejects targets > 120 m away from Home
    far_lat, far_lon = offset_latlon(DEFAULT_HOME_LAT, DEFAULT_HOME_LON, 180.0, 0.0)
    with pytest.raises(ValueError):
        compute_inspection_standoff(far_lat, far_lon)

    # Altitude outside [12, 35] m rejected
    with pytest.raises(ValueError):
        compute_inspection_standoff(tlat, tlon, alt_m=5.0)
    with pytest.raises(ValueError):
        compute_inspection_standoff(tlat, tlon, alt_m=60.0)


def test_uav_inspect_and_resume_endpoints_and_demo_flight(client):
    from firewatch.geo import DEFAULT_HOME_LAT, DEFAULT_HOME_LON, offset_latlon

    tlat, tlon = offset_latlon(DEFAULT_HOME_LAT, DEFAULT_HOME_LON, 25.0, 15.0)
    assert client.post('/api/uav/inspect', json={'lat': tlat, 'lon': tlon}).status_code == 403
    assert client.post('/api/uav/inspect', json={'lat': 'bad'}, headers=HEADERS).status_code == 400

    far_lat, far_lon = offset_latlon(DEFAULT_HOME_LAT, DEFAULT_HOME_LON, 200.0, 0.0)
    assert client.post('/api/uav/inspect', json={'lat': far_lat, 'lon': far_lon}, headers=HEADERS).status_code == 400

    # Start DEMO and dispatch inspection
    assert client.post('/api/start', json={'kind': 'demo', 'mode': 'baseline'}, headers=HEADERS).status_code == 200
    r = client.post('/api/uav/inspect', json={'lat': tlat, 'lon': tlon, 'alt_m': 15.0, 'dwell_s': 15.0}, headers=HEADERS)
    assert r.status_code == 200
    assert r.json['ok'] and r.json['mission']['active'] is True

    saw_inspect_mode = False
    for _ in range(50):
        st = client.get('/api/status').json
        if st.get('inspect_mission') and st['inspect_mission'].get('active') and (st.get('uav') or {}).get('mode') == 'INSPECT':
            saw_inspect_mode = True
            break
        time.sleep(0.08)
    assert saw_inspect_mode

    res = client.post('/api/uav/resume', json={}, headers=HEADERS)
    assert res.status_code == 200 and res.json['mission_state'] == 'PATROL'
    assert client.get('/api/status').json['inspect_mission'] is None
    client.post('/api/stop', json={}, headers=HEADERS)


def test_uav_bridge_command_state():
    from sim.uav_bridge import BridgeState

    bs = BridgeState()
    assert bs.get_command()['action'] == 'patrol'
    assert bs.get_telemetry()['mission_state'] == 'PATROL'

    cmd = bs.set_inspect_command({
        'target_lat': 14.1603,
        'target_lon': 108.0002,
        'standoff_lat': 14.1602,
        'standoff_lon': 108.0001,
        'alt_m': 15.0,
        'yaw_deg': 42.0,
        'gimbal_pitch_deg': 54.0,
        'dwell_s': 18.0,
    })
    assert cmd['seq'] == 1 and cmd['action'] == 'inspect'
    assert bs.get_telemetry()['mission_state'] == 'ENROUTE'

    bs.set_mission_state('INSPECTING', gimbal_pitch=54.0)
    tel = bs.get_telemetry()
    assert tel['mission_state'] == 'INSPECTING'
    assert tel['gimbal_pitch'] == pytest.approx(-54.0)

    rcmd = bs.set_resume_command()
    assert rcmd['seq'] == 2 and rcmd['action'] == 'patrol'
    assert bs.get_telemetry()['mission_state'] == 'PATROL'

    tarr = np.full((72, 128), 26.0, dtype=np.float32)
    tarr[20:40, 60:90] = 350.0
    bs.set_thermal_frame(tarr)
    assert bs.has_live_thermal and bs._latest_temp_c is not None
    jpg = bs._render_thermal_jpeg(tarr, bs.max_temp_c)
    assert jpg is not None and jpg.startswith(b'\xff\xd8')


def test_live_stream_thermal_fusion_preserves_rgb_fire_no_misaligned_ghost():
    from firewatch.detector import Detection
    from firewatch.thermal import fuse_rgb_thermal_detections

    # Realistic Gazebo shaded green forest canopy daytime frame (BGR mean ~55, gray ~66)
    day_rgb = np.full((180, 320, 3), (45, 78, 42), dtype=np.uint8)
    temp = np.full((180, 320), 27.0, dtype=np.float32)
    # Shifted thermal hotspot simulating gimbal/motion lag relative to RGB fire box
    temp[30:72, 48:92] = 381.0

    rgb_fire = Detection('fire', 0.82, (82, 34, 134, 80), track_id=41)
    cold_fp = Detection('fire', 0.42, (220, 100, 260, 145), track_id=99)

    fused, max_c = fuse_rgb_thermal_detections(
        [rgb_fire, cold_fp],
        temp,
        (180, 320),
        rgb_frame=day_rgb,
        strict_veto=False,
    )
    assert max_c >= 370.0
    fire_ids = [d.track_id for d in fused if d.label == 'fire']
    assert fire_ids == [41]
    assert fused[0].score >= 0.82

    # 2. Even with 0 RGB detections in daytime over green grass/trees, a shifted 381C hotspot does NOT spawn a ghost box
    fused_grass, _ = fuse_rgb_thermal_detections(
        [],
        temp,
        (180, 320),
        rgb_frame=day_rgb,
        strict_veto=False,
    )
    assert len(fused_grass) == 0

    # 3. Daytime hotspot hidden behind neutral gray smoke plume (not green grass) IS rescued
    smoke_day = day_rgb.copy()
    smoke_day[25:76, 44:96] = (135, 138, 136)
    rescued_smoke, _ = fuse_rgb_thermal_detections(
        [],
        temp,
        (180, 320),
        rgb_frame=smoke_day,
        strict_veto=False,
    )
    assert len(rescued_smoke) == 1 and rescued_smoke[0].label == 'fire' and rescued_smoke[0].temp_c >= 320.0

    # 4. Night scene with zero RGB detections still rescues 340C thermal hotspot
    night_rgb = np.full((180, 320, 3), 12, dtype=np.uint8)
    rescued_night, _ = fuse_rgb_thermal_detections(
        [],
        temp,
        (180, 320),
        rgb_frame=night_rgb,
        strict_veto=False,
    )
    assert len(rescued_night) == 1 and rescued_night[0].label == 'fire' and rescued_night[0].temp_c >= 320.0





