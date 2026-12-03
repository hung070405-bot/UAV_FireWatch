"""Geospatial projection, camera FOV footprint, DEMO flight path, and fire risk classification."""
import math

DEFAULT_HOME_LAT = 14.160000
DEFAULT_HOME_LON = 108.000000

INSPECT_GEOFENCE_M = 120.0
INSPECT_MIN_ALT_M = 12.0
INSPECT_MAX_ALT_M = 35.0
INSPECT_DEFAULT_ALT_M = 15.0
INSPECT_STANDOFF_M = 11.0

_DEMO_PATROL_WAYPOINTS_M = (
    (12.0, 10.0),
    (25.0, 20.0),
    (39.0, 20.0),
    (33.0, 3.0),
    (28.0, -14.0),
    (14.0, -4.0),
)


def offset_latlon(lat, lon, north_m, east_m):
    """Convert local (north_m, east_m) meter offsets to WGS84 (lat, lon)."""
    dlat = north_m / 111320.0
    cos_lat = max(1e-6, abs(math.cos(math.radians(lat))))
    dlon = east_m / (111320.0 * cos_lat)
    return lat + dlat, lon + dlon


def meters_between(lat1, lon1, lat2, lon2):
    """Return approximate horizontal distance in meters between two WGS84 points."""
    dn = (float(lat2) - float(lat1)) * 111320.0
    de = (float(lon2) - float(lon1)) * 111320.0 * max(1e-6, abs(math.cos(math.radians(float(lat1)))))
    return math.hypot(dn, de)


def bearing_deg(lat1, lon1, lat2, lon2):
    """Return clockwise compass bearing in degrees [0, 360) from (lat1, lon1) to (lat2, lon2)."""
    dn = (float(lat2) - float(lat1)) * 111320.0
    de = (float(lon2) - float(lon1)) * 111320.0 * max(1e-6, abs(math.cos(math.radians(float(lat1)))))
    if math.hypot(dn, de) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(de, dn)) % 360.0


def compute_inspection_standoff(
    target_lat,
    target_lon,
    uav_lat=None,
    uav_lon=None,
    alt_m=INSPECT_DEFAULT_ALT_M,
    standoff_m=INSPECT_STANDOFF_M,
    home_lat=DEFAULT_HOME_LAT,
    home_lon=DEFAULT_HOME_LON,
):
    """Compute a geofenced standoff inspection point, heading yaw, and gimbal pitch toward a fire target."""
    try:
        tlat = float(target_lat)
        tlon = float(target_lon)
        alt_val = float(alt_m)
        st_val = float(standoff_m)
    except (TypeError, ValueError):
        raise ValueError("Tọa độ hoặc tham số kiểm tra không hợp lệ.")
    if not (math.isfinite(tlat) and math.isfinite(tlon) and math.isfinite(alt_val) and math.isfinite(st_val)):
        raise ValueError("Tọa độ hoặc tham số kiểm tra không hợp lệ.")
    if not (-90.0 <= tlat <= 90.0 and -180.0 <= tlon <= 180.0):
        raise ValueError("Tọa độ WGS84 ngoài phạm vi hợp lệ.")

    dist_home = meters_between(home_lat, home_lon, tlat, tlon)
    if dist_home > INSPECT_GEOFENCE_M:
        raise ValueError("Điểm mục tiêu vượt hàng rào an toàn 120 m quanh căn cứ.")
    if not (INSPECT_MIN_ALT_M <= alt_val <= INSPECT_MAX_ALT_M):
        raise ValueError("Độ cao kiểm tra phải từ 12 m đến 35 m.")
    if not (5.0 <= st_val <= 30.0):
        raise ValueError("Khoảng cách đứng ngắm phải từ 5 m đến 30 m.")

    ref_lat, ref_lon = home_lat, home_lon
    if uav_lat is not None and uav_lon is not None:
        try:
            ulat, ulon = float(uav_lat), float(uav_lon)
            if math.isfinite(ulat) and math.isfinite(ulon):
                ref_lat, ref_lon = ulat, ulon
        except (TypeError, ValueError):
            pass

    cos_t = max(1e-6, abs(math.cos(math.radians(tlat))))
    dn = (ref_lat - tlat) * 111320.0
    de = (ref_lon - tlon) * 111320.0 * cos_t
    vec_len = math.hypot(dn, de)
    if vec_len < 1.0:
        dn = (home_lat - tlat) * 111320.0
        de = (home_lon - tlon) * 111320.0 * cos_t
        vec_len = math.hypot(dn, de)

    if vec_len < 1.0:
        off_n, off_e = -st_val, 0.0
    else:
        off_n = (dn / vec_len) * st_val
        off_e = (de / vec_len) * st_val

    slat, slon = offset_latlon(tlat, tlon, off_n, off_e)
    dist_st_home = meters_between(home_lat, home_lon, slat, slon)
    max_st_home = INSPECT_GEOFENCE_M - 2.0
    if dist_st_home > max_st_home and dist_st_home > 1e-6:
        scale = max_st_home / dist_st_home
        hn = (slat - home_lat) * 111320.0 * scale
        he = (slon - home_lon) * 111320.0 * max(1e-6, abs(math.cos(math.radians(home_lat)))) * scale
        slat, slon = offset_latlon(home_lat, home_lon, hn, he)

    actual_standoff = max(1.0, meters_between(slat, slon, tlat, tlon))
    yaw = round(bearing_deg(slat, slon, tlat, tlon), 1)
    gimbal_pitch = round(min(75.0, max(35.0, math.degrees(math.atan2(alt_val, actual_standoff)))), 1)

    return {
        "target_lat": round(tlat, 6),
        "target_lon": round(tlon, 6),
        "standoff_lat": round(slat, 6),
        "standoff_lon": round(slon, 6),
        "alt_m": round(alt_val, 1),
        "standoff_m": round(actual_standoff, 1),
        "yaw_deg": yaw,
        "gimbal_pitch_deg": gimbal_pitch,
        "distance_from_home_m": round(dist_home, 1),
    }


def _is_finite_telemetry(telemetry):
    if not isinstance(telemetry, dict):
        return False
    try:
        lat = float(telemetry.get("lat"))
        lon = float(telemetry.get("lon"))
        alt_rel = float(telemetry.get("alt_rel", 0.0))
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(alt_rel)):
        return False
    if alt_rel < 1.5:
        return False
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def _project_pixel_to_ground(px, py, frame_size, telemetry, hfov_rad=1.38, max_range_m=250.0):
    """Intersect a pinhole camera pixel ray with local flat ground around the UAV."""
    if not _is_finite_telemetry(telemetry):
        return None
    try:
        w, h = float(frame_size[0]), float(frame_size[1])
    except (TypeError, ValueError, IndexError):
        return None
    if w <= 0.0 or h <= 0.0:
        return None

    lat = float(telemetry["lat"])
    lon = float(telemetry["lon"])
    alt_rel = float(telemetry["alt_rel"])
    heading_deg = float(telemetry.get("heading") or 0.0)
    raw_pitch = telemetry.get("gimbal_pitch", -50.0)
    try:
        pitch_deg = abs(float(raw_pitch))
    except (TypeError, ValueError):
        pitch_deg = 50.0
    pitch_deg = max(5.0, min(89.0, pitch_deg))
    pitch = math.radians(pitch_deg)

    fx = (w * 0.5) / max(1e-6, math.tan(hfov_rad * 0.5))
    nx = (float(px) - w * 0.5) / fx
    ny = (float(py) - h * 0.5) / fx

    # Camera looks down by `pitch` below forward horizontal; +Y image axis tilts down & back.
    forward_v = math.cos(pitch) - ny * math.sin(pitch)
    down_v = math.sin(pitch) + ny * math.cos(pitch)
    down_v = max(0.08, down_v)

    scale = alt_rel / down_v
    fwd_m = forward_v * scale
    right_m = nx * scale

    horiz_dist = math.hypot(fwd_m, right_m)
    if horiz_dist > max_range_m and horiz_dist > 1e-6:
        ratio = max_range_m / horiz_dist
        fwd_m *= ratio
        right_m *= ratio
        horiz_dist = max_range_m

    hdg = math.radians(heading_deg)
    north_m = fwd_m * math.cos(hdg) - right_m * math.sin(hdg)
    east_m = fwd_m * math.sin(hdg) + right_m * math.cos(hdg)
    g_lat, g_lon = offset_latlon(lat, lon, north_m, east_m)

    return {
        "lat": round(g_lat, 6),
        "lon": round(g_lon, 6),
        "distance_m": round(horiz_dist, 1),
        "north_m": round(north_m, 1),
        "east_m": round(east_m, 1),
    }


def project_box_to_ground(box, frame_size, telemetry, hfov_rad=1.38, max_range_m=250.0, label="fire"):
    """Project lower base of a detection bounding box (x1, y1, x2, y2) onto WGS84 terrain."""
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    cx = (x1 + x2) * 0.5
    base_ratio = 0.90 if str(label) == "smoke" else 0.85
    cy = y1 + (y2 - y1) * base_ratio
    return _project_pixel_to_ground(cx, cy, frame_size, telemetry, hfov_rad=hfov_rad, max_range_m=max_range_m)


def compute_camera_fov_polygon(telemetry, frame_size=(960, 544), hfov_rad=1.38, max_range_m=140.0):
    """Build Leaflet polygon [[lat, lon], ...] representing UAV camera ground footprint."""
    if not _is_finite_telemetry(telemetry):
        return []
    try:
        w, h = float(frame_size[0]), float(frame_size[1])
    except (TypeError, ValueError, IndexError):
        return []
    if w <= 0.0 or h <= 0.0:
        return []

    uav_pt = [round(float(telemetry["lat"]), 6), round(float(telemetry["lon"]), 6)]
    pixel_corners = (
        (0.0, h),          # bottom-left
        (w, h),            # bottom-right
        (w, h * 0.25),     # upper-25%-right
        (0.0, h * 0.25),   # upper-25%-left
    )
    polygon = [uav_pt]
    for px, py in pixel_corners:
        proj = _project_pixel_to_ground(px, py, (w, h), telemetry, hfov_rad=hfov_rad, max_range_m=max_range_m)
        if proj is None:
            return []
        polygon.append([proj["lat"], proj["lon"]])
    return polygon


def classify_fire_risk(detections, frame_size, state):
    """Classify wildfire severity into 3 operational tiers without literal parentheses."""
    dets = list(detections or ())
    if not dets:
        return {
            "level": 1,
            "code": "LOW",
            "label": "Cấp 1 · An toàn",
            "detail": "Chưa phát hiện đám cháy",
            "fire_count": 0,
            "smoke_count": 0,
            "area_pct": 0.0,
            "max_score": 0.0,
        }

    try:
        fw, fh = max(1.0, float(frame_size[0])), max(1.0, float(frame_size[1]))
    except (TypeError, ValueError, IndexError):
        fw, fh = 960.0, 544.0
    frame_area = fw * fh

    fire_count = 0
    smoke_count = 0
    fire_area = 0.0
    max_score = 0.0

    for det in dets:
        lbl = str(getattr(det, "label", ""))
        score = float(getattr(det, "score", 0.0) or 0.0)
        if score > max_score:
            max_score = score
        if lbl == "smoke":
            smoke_count += 1
        else:
            fire_count += 1
            box = getattr(det, "box", None)
            if box is not None:
                x1, y1, x2, y2 = (float(v) for v in box)
                cw = max(0.0, min(fw, x2) - max(0.0, x1))
                ch = max(0.0, min(fh, y2) - max(0.0, y1))
                fire_area += cw * ch

    area_pct = round((fire_area / frame_area) * 100.0, 2)
    max_score = round(max_score, 3)

    if (state == "ALERT" and fire_count >= 1) or fire_count >= 2 or area_pct >= 2.2 or (fire_count >= 1 and smoke_count >= 1):
        return {
            "level": 3,
            "code": "HIGH",
            "label": "Cấp 3 · Cháy lan",
            "detail": "Phát hiện cháy xác nhận — cần ứng phó ngay",
            "fire_count": fire_count,
            "smoke_count": smoke_count,
            "area_pct": area_pct,
            "max_score": max_score,
        }

    return {
        "level": 2,
        "code": "MEDIUM",
        "label": "Cấp 2 · Nghi vấn",
        "detail": "Có dấu hiệu khói hoặc đốm lửa nhỏ",
        "fire_count": fire_count,
        "smoke_count": smoke_count,
        "area_pct": area_pct,
        "max_score": max_score,
    }


def demo_telemetry(media_seconds, home_lat=DEFAULT_HOME_LAT, home_lon=DEFAULT_HOME_LON):
    """Generate smooth looping simulated UAV telemetry around Tay Nguyen waypoints for DEMO mode."""
    pts = _DEMO_PATROL_WAYPOINTS_M
    leg_seconds = 3.0
    total_seconds = leg_seconds * len(pts)
    t = max(0.0, float(media_seconds or 0.0)) % total_seconds
    idx = int(t // leg_seconds) % len(pts)
    frac = (t % leg_seconds) / leg_seconds
    p0 = pts[idx]
    p1 = pts[(idx + 1) % len(pts)]

    north_m = p0[0] + (p1[0] - p0[0]) * frac
    east_m = p0[1] + (p1[1] - p0[1]) * frac
    dn = p1[0] - p0[0]
    de = p1[1] - p0[1]
    heading = math.degrees(math.atan2(de, dn)) % 360.0
    lat, lon = offset_latlon(home_lat, home_lon, north_m, east_m)

    return {
        "connected": True,
        "simulated": True,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "alt_rel": 22.0,
        "heading": round(heading, 1),
        "groundspeed": 4.2,
        "mode": "GUIDED",
        "armed": True,
        "battery": 96,
        "gimbal_pitch": -50.0,
    }
