"""RGB + Thermal IR fusion, false-color rendering, and thermal-only hotspot rescue."""
import cv2
import numpy as np
from .detector import Detection
from .tracker import box_area, box_intersection, box_iou

THERMAL_MIN_C = 20.0
THERMAL_MAX_C = 420.0
VALID_VIEW_MODES = ("rgb", "thermal", "fusion", "split")


def decode_thermal_raw(png_bytes: bytes, min_c: float = THERMAL_MIN_C, max_c: float = THERMAL_MAX_C) -> np.ndarray | None:
    """Decode an 8-bit grayscale thermal PNG payload into float32 degrees Celsius."""
    if not png_bytes:
        return None
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return None
    span = float(max_c - min_c)
    return min_c + (gray.astype(np.float32) / 255.0) * span


def render_thermal_colormap(temp_c: np.ndarray, size_wh: tuple[int, int] | None = None) -> np.ndarray:
    """Render a temperature map (C) into BGR Inferno false-color with a compact scale bar."""
    if size_wh is not None and (temp_c.shape[1], temp_c.shape[0]) != size_wh:
        grid = cv2.resize(temp_c, size_wh, interpolation=cv2.INTER_LINEAR)
    else:
        grid = temp_c

    min_c = float(np.percentile(grid, 1.0))
    max_c = float(np.percentile(grid, 99.8))
    lo = min(22.0, min_c)
    hi = max(lo + 60.0, max_c, 85.0)
    norm = np.clip((grid - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

    h, w = bgr.shape[:2]
    if w >= 320 and h >= 180:
        bar_w, bar_h = 110, 12
        bx2 = w - 18
        bx1 = bx2 - bar_w
        by2 = h - 42
        by1 = by2 - bar_h
        ramp = np.linspace(0, 255, bar_w, dtype=np.uint8).reshape(1, bar_w)
        ramp_bgr = cv2.applyColorMap(np.repeat(ramp, bar_h, axis=0), cv2.COLORMAP_INFERNO)
        cv2.rectangle(bgr, (bx1 - 6, by1 - 18), (bx2 + 6, by2 + 8), (12, 16, 20), -1)
        bgr[by1:by2, bx1:bx2] = ramp_bgr
        cv2.rectangle(bgr, (bx1, by1), (bx2, by2), (210, 215, 220), 1)
        cv2.putText(bgr, f"{int(round(lo))}C", (bx1, by1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 240, 244), 1, cv2.LINE_AA)
        cv2.putText(bgr, f"{int(round(hi))}C", (bx2 - 36, by1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 195, 110), 1, cv2.LINE_AA)
    return bgr


def _expand_box(box: tuple[int, int, int, int], ratio: float, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    pad_x = max(2, int(round((x2 - x1) * ratio)))
    pad_y = max(2, int(round((y2 - y1) * ratio)))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(w, x2 + pad_x),
        min(h, y2 + pad_y),
    )


def _is_dark_scene(rgb_frame: np.ndarray | None) -> bool:
    """Detect genuine night/dark scenes without confusing shaded green forest canopies for night."""
    if rgb_frame is None or rgb_frame.size == 0:
        return True
    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY) if rgb_frame.ndim == 3 else rgb_frame
    return bool(float(np.percentile(gray, 50)) < 36.0 and float(np.percentile(gray, 80)) < 52.0)


def _is_green_foliage_roi(rgb_frame: np.ndarray | None, box: tuple[int, int, int, int]) -> bool:
    """Return True when the ROI is dominated by cool green foliage/grass with no warm flame core."""
    if rgb_frame is None or rgb_frame.ndim != 3:
        return False
    fh, fw = int(rgb_frame.shape[0]), int(rgb_frame.shape[1])
    x1 = max(0, min(fw - 1, int(box[0])))
    y1 = max(0, min(fh - 1, int(box[1])))
    x2 = max(x1 + 1, min(fw, int(box[2])))
    y2 = max(y1 + 1, min(fh, int(box[3])))
    roi = rgb_frame[y1:y2, x1:x2]
    if roi.shape[0] < 4 or roi.shape[1] < 4:
        return False
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    green_frac = float(np.mean((g > r + 6) & (g > b + 6)))
    warm_frac = float(np.mean((r >= 155) & (r > g + 22)))
    return green_frac >= 0.42 and warm_frac < 0.02


def fuse_rgb_thermal_detections(
    detections: list[Detection],
    temp_c: np.ndarray,
    frame_shape: tuple[int, int],
    fire_confirm_c: float = 110.0,
    fire_veto_c: float = 65.0,
    hotspot_c: float = 165.0,
    rgb_frame: np.ndarray | None = None,
    strict_veto: bool = True,
) -> tuple[list[Detection], float]:
    """Veto cold RGB fire false positives, boost hot detections, and rescue smoky/night hotspots."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if temp_c is None or temp_c.size == 0 or h < 8 or w < 8:
        return list(detections), 0.0

    if temp_c.shape[:2] != (h, w):
        tgrid = cv2.resize(temp_c, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        tgrid = temp_c

    frame_max_c = float(np.percentile(tgrid, 99.8))
    fused: list[Detection] = []
    confirmed_fires: list[Detection] = []
    roi_pad_ratio = 0.0 if strict_veto else 0.22

    for det in detections:
        if det.label == "smoke":
            fused.append(det)
            continue
        x1 = max(0, min(w - 1, int(det.box[0])))
        y1 = max(0, min(h - 1, int(det.box[1])))
        x2 = max(x1 + 1, min(w, int(det.box[2])))
        y2 = max(y1 + 1, min(h, int(det.box[3])))
        rx1, ry1, rx2, ry2 = _expand_box((x1, y1, x2, y2), roi_pad_ratio, w, h) if roi_pad_ratio > 0 else (x1, y1, x2, y2)
        roi = tgrid[ry1:ry2, rx1:rx2]
        peak_c = float(np.percentile(roi, 95)) if roi.size >= 16 else float(np.max(roi))
        if strict_veto:
            if peak_c < fire_veto_c:
                # Cold object (sunlit roof, orange truck, human ~37C) rejected by thermal sensor
                continue
        else:
            # In live UAV streams thermal frames can lag 0.25-0.5s behind RGB during motion/yaw:
            # only veto weak RGB fires that are clearly cold even in the padded ROI.
            if float(det.score) < 0.58 and peak_c < 52.0:
                continue

        new_score = float(det.score)
        if peak_c >= fire_confirm_c:
            new_score = min(0.99, max(new_score, 0.72) + 0.12)
        attached_temp = round(peak_c, 1) if (strict_veto or peak_c >= 45.0) else None
        updated = Detection(
            det.label,
            round(new_score, 4),
            det.box,
            track_id=det.track_id,
            temp_c=attached_temp,
        )
        fused.append(updated)
        if updated.label == "fire":
            confirmed_fires.append(updated)

    is_dark_scene = _is_dark_scene(rgb_frame)
    had_rgb_fire = len(confirmed_fires) > 0

    # Rescue fires hidden behind thick smoke or darkness via thermal hotspot mask
    hot_mask = (tgrid >= hotspot_c).astype(np.uint8) * 255
    if np.any(hot_mask):
        hot_mask = cv2.morphologyEx(hot_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        hot_mask = cv2.morphologyEx(hot_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_px = max(16.0, 0.0004 * h * w)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_px:
                continue
            hx, hy, hbw, hbh = cv2.boundingRect(cnt)
            hbox = (hx, hy, hx + hbw, hy + hbh)
            already = False
            for fdet in confirmed_fires:
                fbox_check = fdet.box if strict_veto else _expand_box(fdet.box, 0.35, w, h)
                inter = box_intersection(hbox, fbox_check)
                if (
                    box_iou(hbox, fdet.box) >= (0.25 if strict_veto else 0.15)
                    or box_iou(hbox, fbox_check) >= 0.15
                    or (inter > 0.0 and inter / max(1.0, min(box_area(hbox), box_area(fbox_check))) >= (0.45 if strict_veto else 0.35))
                ):
                    already = True
                    break
            if already:
                continue
            roi = tgrid[hy : hy + hbh, hx : hx + hbw]
            peak_c = float(np.percentile(roi, 95)) if roi.size >= 16 else float(np.max(roi))
            if not (strict_veto or is_dark_scene or (not had_rgb_fire and peak_c >= 220.0)):
                continue
            if not strict_veto and not is_dark_scene and _is_green_foliage_roi(rgb_frame, hbox):
                continue
            conf = float(np.clip(0.72 + 0.23 * ((peak_c - hotspot_c) / 220.0), 0.72, 0.95))
            rescued = Detection("fire", round(conf, 4), hbox, temp_c=round(peak_c, 1))
            fused.append(rescued)
            confirmed_fires.append(rescued)

    return fused, round(frame_max_c, 1)


def compose_view_frame(rgb_frame: np.ndarray, temp_c: np.ndarray | None, view_mode: str) -> np.ndarray:
    """Compose RGB, Thermal IR, Selective Fusion Overlay, or Split-screen comparison frame."""
    if view_mode == "rgb" or temp_c is None or temp_c.size == 0:
        return rgb_frame

    h, w = rgb_frame.shape[:2]
    tgrid = cv2.resize(temp_c, (w, h), interpolation=cv2.INTER_LINEAR) if temp_c.shape[:2] != (h, w) else temp_c
    thermal_bgr = render_thermal_colormap(tgrid, (w, h))

    if view_mode == "thermal":
        out = thermal_bgr
        cv2.putText(out, "THERMAL IR", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 150), 2, cv2.LINE_AA)
        return out

    if view_mode == "split":
        mid = w // 2
        out = rgb_frame.copy()
        out[:, mid:] = thermal_bgr[:, mid:]
        cv2.line(out, (mid, 0), (mid, h), (220, 232, 240), 2)
        cv2.putText(out, "RGB", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 248, 244), 2, cv2.LINE_AA)
        cv2.putText(out, "THERMAL IR", (mid + 16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 220, 150), 2, cv2.LINE_AA)
        return out

    # Selective fusion: keep crisp RGB forest background, overlay Inferno glow only on warm >= 55C zones
    alpha = np.clip((tgrid - 55.0) / 140.0, 0.0, 0.78).astype(np.float32)
    alpha[tgrid < 55.0] = 0.0
    alpha3 = np.repeat(alpha[:, :, None], 3, axis=2)
    out = (rgb_frame.astype(np.float32) * (1.0 - alpha3) + thermal_bgr.astype(np.float32) * alpha3).astype(np.uint8)
    cv2.putText(out, "RGB + IR FUSION", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 210, 130), 2, cv2.LINE_AA)
    return out
