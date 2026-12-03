"""Detection adapters: Multi-feature Hybrid Fire/Smoke detector & GPU/ONNX-accelerated YOLO adapter."""
import ast
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from .tracker import ByteTracker, TemporalAnalyzer, box_area, box_intersection, box_iou


@dataclass
class Detection:
    label: str
    score: float
    box: tuple
    track_id: int | None = None
    temp_c: float | None = None


_box_intersection = box_intersection
_box_area = box_area
_box_iou = box_iou


def _box_containment(a, b):
    """Return overlap fraction relative to the smaller of two xyxy boxes."""
    inter = _box_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    return inter / min(_box_area(a), _box_area(b))


def _box_inside_or_near(box, zone, pad=0.15):
    """Return True if box centroid is inside padded zone or overlaps >= 40%."""
    zw, zh = zone[2] - zone[0], zone[3] - zone[1]
    padded = (zone[0] - zw * pad, zone[1] - zh * pad, zone[2] + zw * pad, zone[3] + zh * pad)
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    if padded[0] <= cx <= padded[2] and padded[1] <= cy <= padded[3]:
        return True
    return (_box_intersection(box, padded) / _box_area(box)) >= 0.4


def _dedup_fire_boxes(fires):
    """Merge overlapping or nested fire detections into clean distinct boxes."""
    if len(fires) <= 1:
        return list(fires)
    items = sorted(fires, key=lambda d: d.score, reverse=True)
    changed = True
    while changed:
        changed = False
        merged = []
        used = [False] * len(items)
        for i, det in enumerate(items):
            if used[i]:
                continue
            x1, y1, x2, y2 = det.box
            score = det.score
            for j in range(i + 1, len(items)):
                if used[j]:
                    continue
                other = items[j]
                cur = (x1, y1, x2, y2)
                if _box_iou(cur, other.box) >= 0.25 or _box_containment(cur, other.box) >= 0.65:
                    x1 = min(x1, other.box[0])
                    y1 = min(y1, other.box[1])
                    x2 = max(x2, other.box[2])
                    y2 = max(y2, other.box[3])
                    score = max(score, other.score)
                    used[j] = True
                    changed = True
            merged.append(Detection("fire", float(score), (x1, y1, x2, y2)))
        items = merged
    return items


def _is_sky_region(frame, box):
    """Return True if a candidate smoke box is actually uniform/bluish sky along the top horizon."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return True
    # Only suspect sky when the box touches or sits near the top horizon edge
    if y1 > max(10, int(h * 0.08)):
        return False
    roi = frame[y1:y2, x1:x2]
    b_ch = roi[:, :, 0].astype(np.float32)
    g_ch = roi[:, :, 1].astype(np.float32)
    r_ch = roi[:, :, 2].astype(np.float32)
    gray = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch
    std_luma = float(np.std(gray))
    blue_excess = float(np.mean(b_ch - r_ch))
    box_w = x2 - x1
    box_h = y2 - y1

    # Inspect the upper 30% strip independently so dark trees at bottom edge don't mask flat sky
    top_h = max(6, min(box_h, box_h // 3))
    top_gray = gray[:top_h, :]
    top_std = float(np.std(top_gray))
    top_mean = float(np.mean(top_gray))
    top_blue = float(np.mean(b_ch[:top_h, :] - r_ch[:top_h, :]))

    if top_std < 11.5 and top_mean >= 138.0:
        return True
    if top_blue >= 8.0 and top_std < 22.0:
        return True
    if std_luma < 9.5 and float(np.mean(gray)) >= 145.0:
        return True
    if blue_excess >= 9.0 and std_luma < 20.0:
        return True
    if y1 <= 6 and box_w >= w * 0.55 and box_h <= h * 0.35 and top_std < 15.0:
        return True
    return False


def _is_structured_hard_surface(frame, box):
    """Return True for artificial hard surfaces (helipad H markings, concrete, metal roofs) with crisp edges."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return False
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    canny_density = float((edges > 0).mean())
    if canny_density >= 0.065:
        return True
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    white_paint_frac = float(((val >= 195) & (sat <= 32)).mean())
    dark_concrete_frac = float(((val <= 120) & (sat <= 38)).mean())
    if dark_concrete_frac >= 0.16 and white_paint_frac >= 0.035 and canny_density >= 0.028:
        return True
    return False


def _is_skin_or_muted_warm(roi):
    """Return True when ROI matches human skin / muted tan clothing rather than active emissive flame."""
    if roi is None or roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    b16 = roi[:, :, 0].astype(np.int16)
    r16 = roi[:, :, 2].astype(np.int16)
    rb = r16 - b16

    skin_mask = (
        (cr >= 133)
        & (cr <= 172)
        & (cb >= 80)
        & (cb <= 128)
        & (sat >= 22)
        & (sat <= 138)
    )
    skin_frac = float(skin_mask.mean())
    if skin_frac < 0.28:
        return False

    p98_v = float(np.percentile(val, 98))
    p98_sat = float(np.percentile(sat, 98))
    p98_cr = float(np.percentile(cr, 98))
    hot_warm_frac = float(((val >= 235) & (rb >= 95)).mean())
    if p98_cr >= 164.0 or (p98_cr >= 158.0 and p98_v >= 205.0 and hot_warm_frac >= 0.01) or p98_sat >= 145.0 or hot_warm_frac >= 0.015:
        return False
    vivid_fire_frac = float(((r16 >= 210) & (sat >= 130) & (rb >= 85)).mean())
    return vivid_fire_frac < 0.02


def _dedup_smoke_boxes(smokes, gap=10):
    """Merge overlapping or adjacent smoke plume fragments into unified column boxes."""
    if len(smokes) <= 1:
        return list(smokes)
    items = sorted(smokes, key=lambda d: d.score, reverse=True)
    changed = True
    while changed:
        changed = False
        merged = []
        used = [False] * len(items)
        for i, det in enumerate(items):
            if used[i]:
                continue
            x1, y1, x2, y2 = det.box
            score = det.score
            for j in range(i + 1, len(items)):
                if used[j]:
                    continue
                other = items[j]
                cur = (x1, y1, x2, y2)
                ox1, oy1, ox2, oy2 = other.box
                adjacent = not (
                    ox1 > x2 + gap or ox2 < x1 - gap or oy1 > y2 + gap or oy2 < y1 - gap
                )
                if (
                    adjacent
                    or _box_iou(cur, other.box) >= 0.12
                    or _box_containment(cur, other.box) >= 0.45
                ):
                    x1 = min(x1, ox1)
                    y1 = min(y1, oy1)
                    x2 = max(x2, ox2)
                    y2 = max(y2, oy2)
                    score = max(score, other.score)
                    used[j] = True
                    changed = True
            merged.append(Detection("smoke", float(score), (x1, y1, x2, y2)))
        items = merged
    return items


def _smooth_detections(current, tracked, iou_thresh=0.25, alpha=0.68):
    """Smooth matched detections across consecutive frames via exponential moving average."""
    if not current:
        return [], []
    if not tracked:
        return list(current), list(current)
    out = []
    for det in current:
        best_iou = 0.0
        best_prev = None
        for prev in tracked:
            if prev.label != det.label:
                continue
            iou = _box_iou(det.box, prev.box)
            if iou > best_iou:
                best_iou = iou
                best_prev = prev
        if best_prev is not None and best_iou >= iou_thresh:
            box = tuple(
                int(round(alpha * c + (1.0 - alpha) * p))
                for c, p in zip(det.box, best_prev.box)
            )
            score = float(alpha * det.score + (1.0 - alpha) * best_prev.score)
            out.append(Detection(det.label, score, box, track_id=det.track_id))
        else:
            out.append(det)
    return out, list(out)


class ColorDetector:
    """Multi-feature hybrid fire & independent smoke detector with ByteTrack & temporal flicker filtering."""
    name = "Đa đặc trưng — Lửa, Nhiệt & Khói"

    def __init__(self, min_area=0.003):
        self.min_area = float(min_area)
        self._temporal = TemporalAnalyzer()
        self._tracker = ByteTracker(
            high_thresh=0.45,
            low_thresh=0.22,
            match_iou=0.22,
            low_iou=0.14,
            max_lost=10,
            alpha=0.60,
            coast_frames=1,
            smoke_coast_frames=5,
        )
        self._tracked_cache = []

    @property
    def _prev_gray(self):
        return self._temporal.prev_gray

    @_prev_gray.setter
    def _prev_gray(self, value):
        if value is None:
            self._temporal.reset()
        else:
            self._temporal.prev_gray = value

    @property
    def _tracked(self):
        return self._tracked_cache

    @_tracked.setter
    def _tracked(self, value):
        self._tracked_cache = list(value) if value else []
        if not self._tracked_cache:
            self._tracker.reset()
            self._temporal.reset()

    def _detect_independent_smoke(self, sat, val, cr, cb, y_ch, b16, r16, fire_mask, motion_mask, h, w, pixels):
        """Detect billowing rising smoke plumes independently even when no flames are visible."""
        if motion_mask is None or h < 180 or w < 240:
            return []
        lap = np.abs(cv2.Laplacian(y_ch, cv2.CV_16S))
        sky_cut = int(h * 0.38)
        sky_px = np.zeros((h, w), dtype=bool)
        sky_px[:sky_cut, :] = ((b16[:sky_cut, :] - r16[:sky_cut, :]) >= 8) | (
            (y_ch[:sky_cut, :] >= 175) & (lap[:sky_cut, :] <= 4)
        )
        smoke_mask = (
            (sat <= 34)
            & (val >= 132)
            & (val <= 228)
            & (cr >= 122)
            & (cr <= 135)
            & (cb >= 122)
            & (cb <= 137)
            & (lap <= 16)
            & (fire_mask == 0)
            & (~sky_px)
        ).astype(np.uint8) * 255

        # Require temporal billowing motion inside smoke region to reject static sky/clouds/walls
        active_smoke = cv2.bitwise_and(smoke_mask, motion_mask)
        if not np.any(active_smoke):
            return []

        smoke_mask = cv2.morphologyEx(
            smoke_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        smoke_mask = cv2.morphologyEx(
            smoke_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        )
        contours, _ = cv2.findContours(smoke_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for sc in contours:
            area = cv2.contourArea(sc)
            ratio = area / pixels
            if not (0.020 <= ratio <= 0.45):
                continue
            sx, sy, sbw, sbh = cv2.boundingRect(sc)
            if _is_sky_region(
                cv2.cvtColor(cv2.merge([y_ch, cr, cb]), cv2.COLOR_YCrCb2BGR),
                (sx, sy, sx + sbw, sy + sbh),
            ):
                continue
            roi_smoke = smoke_mask[sy:sy + sbh, sx:sx + sbw] > 0
            roi_motion = active_smoke[sy:sy + sbh, sx:sx + sbw] > 0
            smoke_px = int(roi_smoke.sum())
            if smoke_px == 0:
                continue
            motion_frac = float(roi_motion.sum()) / smoke_px
            if motion_frac < 0.14:
                continue
            conf = float(np.clip(0.60 + 0.25 * min(1.0, motion_frac / 0.40) + 0.10 * min(1.0, ratio / 0.15), 0.62, 0.88))
            boxes.append([sx, sy, sx + sbw, sy + sbh, conf])
        return self._merge_boxes(boxes, gap=int(min(w, h) * 0.05))[:2]

    def detect(self, frame, smooth=True, detect_smoke=True, max_dim=960):
        if frame is None or frame.size == 0:
            return []
        orig_h, orig_w = frame.shape[:2]
        if orig_h < 8 or orig_w < 8:
            return []

        # Normalize working resolution for scale-invariant morphology across 480p..4K videos
        frame_max = max(orig_h, orig_w)
        if frame_max > max_dim:
            scale = float(max_dim) / frame_max
            work = cv2.resize(frame, (max(8, round(orig_w * scale)), max(8, round(orig_h * scale))))
        else:
            scale = 1.0
            work = frame

        h, w = work.shape[:2]
        pixels = float(h * w)

        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(work, cv2.COLOR_BGR2YCrCb)
        b, g, r = cv2.split(work)
        hue, sat, val = cv2.split(hsv)
        y_ch, cr, cb = cv2.split(ycrcb)

        # Push grayscale into temporal analyzer when running standalone (smooth=True)
        if smooth:
            self._temporal.push(y_ch)

        r16 = r.astype(np.int16)
        g16 = g.astype(np.int16)
        b16 = b.astype(np.int16)
        rg = r16 - g16
        gb = g16 - b16

        # Local thermal/chrominance contrast to separate emissive flames from uniform brown haze/soil
        cr_f = cr.astype(np.float32)
        rg_f = np.maximum(0, rg).astype(np.float32)
        ksize = max(15, int(round(min(w, h) * 0.065)) | 1)
        blur_cr = cv2.GaussianBlur(cr_f, (ksize, ksize), 0)
        blur_rg = cv2.GaussianBlur(rg_f, (ksize, ksize), 0)
        diff_cr = cr_f - blur_cr
        diff_rg = rg_f - blur_rg

        hue_warm = (hue <= 32) | (hue >= 166)
        hue_red_core = (hue <= 13) | (hue >= 164)

        # 1. High-confidence vivid flame seed (captures bright/synthetic and close-range flames)
        vivid_seed = (
            hue_warm
            & (sat >= 125)
            & (val >= 170)
            & (r16 > g16)
            & (g16 >= b16)
            & (cr >= 146)
            & (cb <= 125)
            & ((val >= 210) | (hue <= 11) | (hue >= 166) | (diff_cr >= 6.0) | (diff_rg >= 12.0))
        )

        # 2. Smoke-veiled / high-altitude UAV wildfire flame seed
        veiled_seed = (
            hue_red_core
            & (sat >= 28)
            & (val >= 120)
            & (r16 >= 145)
            & (rg >= 20)
            & (rg * 10 >= gb * 9)
            & (cr >= 136)
            & (cb <= 130)
            & ((diff_cr >= 5.0) | (diff_rg >= 12.0))
        )

        seed_mask = ((vivid_seed | veiled_seed).astype(np.uint8)) * 255
        if h >= 120 and w >= 120:
            seed_mask = cv2.morphologyEx(
                seed_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )

        # 3. Hysteresis flame growth: capture smoke-veiled flame halo & white-hot core connected to seeds
        reach_px = max(7, int(round(min(w, h) * 0.055)) | 1)
        seed_reach = cv2.dilate(seed_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach_px, reach_px)))
        veiled_halo = (
            (seed_reach > 0)
            & hue_red_core
            & (sat >= 18)
            & (val >= 120)
            & (r16 >= 140)
            & (rg >= 14)
            & (rg >= gb)
            & (cr >= 132)
            & ((diff_cr >= 2.8) | (diff_rg >= 7.5))
        )
        hot_core = (
            (seed_reach > 0)
            & (val >= 220)
            & (r16 >= 215)
            & (g16 >= 165)
            & (cr >= 132)
        )

        combined = ((seed_mask > 0) | veiled_halo | hot_core).astype(np.uint8) * 255
        close_px = max(5, int(round(min(w, h) * 0.038)) | 1)
        mask = cv2.morphologyEx(
            combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        )
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        rb = r16 - b16
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_fire = []
        eff_min_area = min(self.min_area, 0.0005)
        for contour in contours:
            area = cv2.contourArea(contour)
            ratio = area / pixels
            if ratio < eff_min_area or ratio > 0.65:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            roi_mask = mask[y:y+bh, x:x+bw] > 0
            if not np.any(roi_mask):
                continue
            roi_cr_diff = diff_cr[y:y+bh, x:x+bw][roi_mask]
            roi_cr = cr[y:y+bh, x:x+bw][roi_mask]
            roi_val = val[y:y+bh, x:x+bw][roi_mask]
            roi_sat = sat[y:y+bh, x:x+bw][roi_mask]
            roi_r = r[y:y+bh, x:x+bw][roi_mask]
            roi_rg = rg[y:y+bh, x:x+bw][roi_mask]
            roi_gb = gb[y:y+bh, x:x+bw][roi_mask]
            roi_rb = rb[y:y+bh, x:x+bw][roi_mask]

            peak_cr_diff = float(np.percentile(roi_cr_diff, 90))
            peak_cr = float(np.percentile(roi_cr, 90))
            peak_val = float(np.percentile(roi_val, 90))
            peak_sat98 = float(np.percentile(roi_sat, 98))
            peak_r = float(np.percentile(roi_r, 90))
            peak_rb95 = float(np.percentile(roi_rb, 95))
            med_rg = float(np.median(roi_rg))
            med_gb = float(np.median(roi_gb))

            if peak_r < 166 or peak_cr < 139:
                continue
            # Reject pure-yellow painted markings/helipad rings (G-B >> R-G without crimson flame core)
            if med_gb > med_rg * 1.65 and peak_cr < 165:
                continue
            if med_gb > med_rg * 1.05 and peak_val < 220:
                continue
            if peak_cr_diff < 4.5 and peak_val < 225:
                continue
            if ratio < self.min_area and peak_cr_diff < 5.8:
                continue
            if peak_cr < 156.0 and peak_rb95 < 72.0 and peak_sat98 < 125.0:
                continue
            if _is_skin_or_muted_warm(work[y:y+bh, x:x+bw]):
                continue
            conf_cr = np.clip((peak_cr - 138.0) / 35.0, 0.45, 1.0)
            conf_diff = np.clip(peak_cr_diff / 22.0, 0.45, 1.0)
            conf_r = np.clip((peak_r - 160.0) / 95.0, 0.45, 1.0)
            fire_conf = float(np.clip(0.40 * conf_cr + 0.40 * conf_diff + 0.20 * conf_r, 0.65, 0.96))
            raw_fire.append([x, y, x + bw, y + bh, fire_conf])

        merged_fire = self._merge_boxes(raw_fire, gap=int(min(w, h) * 0.055))

        # 4. Associated dense smoke plume detection above/around confirmed wildfire fronts,
        #    OR independent billowing smoke detection when no flames are visible yet.
        smoke_boxes = []
        if detect_smoke and merged_fire and h >= 180 and w >= 240:
            lap = np.abs(cv2.Laplacian(y_ch, cv2.CV_16S))
            sky_cut = int(h * 0.38)
            sky_px = np.zeros((h, w), dtype=bool)
            sky_px[:sky_cut, :] = ((b16[:sky_cut, :] - r16[:sky_cut, :]) >= 8) | (
                (y_ch[:sky_cut, :] >= 175) & (lap[:sky_cut, :] <= 4)
            )
            smoke_mask = (
                (sat <= 48)
                & (val >= 68)
                & (val <= 228)
                & (cr >= 121)
                & (cr <= 135)
                & (cb >= 121)
                & (cb <= 137)
                & (lap <= 22)
                & (mask == 0)
                & (~sky_px)
            ).astype(np.uint8) * 255

            plume_zone = np.zeros_like(smoke_mask)
            for fx1, fy1, fx2, fy2, _ in merged_fire:
                fw, fh = fx2 - fx1, fy2 - fy1
                px1 = max(0, int(fx1 - fw * 1.1))
                py1 = max(0, int(fy1 - fh * 2.8))
                px2 = min(w, int(fx2 + fw * 1.1))
                py2 = min(h, int(fy2 + fh * 0.35))
                plume_zone[py1:py2, px1:px2] = 255

            smoke_mask = cv2.bitwise_and(smoke_mask, plume_zone)
            smoke_mask = cv2.morphologyEx(
                smoke_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )
            smoke_mask = cv2.morphologyEx(
                smoke_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            )
            s_contours, _ = cv2.findContours(smoke_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for sc in s_contours:
                s_area = cv2.contourArea(sc)
                s_ratio = s_area / pixels
                if 0.008 <= s_ratio <= 0.45:
                    sx, sy, sbw, sbh = cv2.boundingRect(sc)
                    if _is_sky_region(work, (sx, sy, sx + sbw, sy + sbh)):
                        continue
                    smoke_conf = float(np.clip(0.68 + 0.22 * (s_ratio / 0.14), 0.65, 0.92))
                    smoke_boxes.append([sx, sy, sx + sbw, sy + sbh, smoke_conf])
            smoke_boxes = self._merge_boxes(smoke_boxes, gap=int(min(w, h) * 0.05))[:2]
        elif detect_smoke and smooth and not merged_fire:
            motion_mask = self._temporal.motion_mask(min_delta=4.5)
            smoke_boxes = self._detect_independent_smoke(
                sat, val, cr, cb, y_ch, b16, r16, mask, motion_mask, h, w, pixels
            )

        # Map back to original frame coordinates
        inv = 1.0 / scale
        current = []
        flicker_map = {}
        for x1, y1, x2, y2, sc in merged_fire:
            box = (
                max(0, int(round(x1 * inv))),
                max(0, int(round(y1 * inv))),
                min(orig_w, int(round(x2 * inv))),
                min(orig_h, int(round(y2 * inv))),
            )
            if smooth:
                fl = self._temporal.box_flicker_excess((x1, y1, x2, y2))
                if fl is not None:
                    flicker_map[box] = fl
            current.append(Detection("fire", float(sc), box))
        for x1, y1, x2, y2, sc in smoke_boxes:
            box = (
                max(0, int(round(x1 * inv))),
                max(0, int(round(y1 * inv))),
                min(orig_w, int(round(x2 * inv))),
                min(orig_h, int(round(y2 * inv))),
            )
            current.append(Detection("smoke", float(sc), box))

        if not smooth:
            return current

        tracked = self._tracker.update(
            current,
            flicker_map=flicker_map,
            frame_shape=(orig_h, orig_w),
            allow_coast=(self._temporal.global_motion < 7.0),
        )
        # Suppress persistently static non-flickering false positives (e.g. orange roof/sign)
        filtered = []
        for det in tracked:
            if det.label == "fire" and det.track_id is not None:
                tr = self._tracker.get_track(det.track_id)
                if (
                    tr is not None
                    and tr.hits >= 5
                    and tr.flicker_ema < 1.0
                    and det.score < 0.80
                    and not YoloDetector._has_incandescent_core(frame, det.box)
                ):
                    continue
            filtered.append(det)
        self._tracked_cache = list(filtered)
        return filtered

    _iou = staticmethod(_box_iou)

    @staticmethod
    def _merge_boxes(boxes, gap=28):
        if not boxes:
            return []
        boxes = [list(b) for b in boxes]
        changed = True
        while changed:
            changed = False
            out = []
            used = [False] * len(boxes)
            for i in range(len(boxes)):
                if used[i]:
                    continue
                x1, y1, x2, y2, sc = boxes[i]
                for j in range(i + 1, len(boxes)):
                    if used[j]:
                        continue
                    bx1, by1, bx2, by2, bsc = boxes[j]
                    if not (bx1 > x2 + gap or bx2 < x1 - gap or by1 > y2 + gap or by2 < y1 - gap):
                        x1, y1 = min(x1, bx1), min(y1, by1)
                        x2, y2 = max(x2, bx2), max(y2, by2)
                        sc = max(sc, bsc)
                        used[j] = True
                        changed = True
                out.append([x1, y1, x2, y2, sc])
            boxes = out
        return boxes


class _OnnxYoloBackend:
    """Direct ONNX Runtime backend (CUDA / DirectML RTX GPU / CPU) for YOLOv8/v11 detection."""

    def __init__(self, onnx_path: Path):
        import onnxruntime as ort

        avail = ort.get_available_providers()
        preferred = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
        providers = [p for p in preferred if p in avail] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        if "DmlExecutionProvider" in providers:
            opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        active = self.session.get_providers()[0]
        label_map = {
            "CUDAExecutionProvider": "GPU CUDA",
            "DmlExecutionProvider": "GPU DirectML",
            "OpenVINOExecutionProvider": "OpenVINO",
            "CPUExecutionProvider": "ONNX CPU",
        }
        self.provider_label = label_map.get(active, active)

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.img_h = int(shape[2]) if isinstance(shape[2], int) else 640
        self.img_w = int(shape[3]) if isinstance(shape[3], int) else 640

        meta = self.session.get_modelmeta().custom_metadata_map
        self.task = meta.get("task", "detect")
        raw_names = meta.get("names", "")
        if raw_names:
            parsed = ast.literal_eval(raw_names)
            entries = parsed.items() if isinstance(parsed, dict) else enumerate(parsed)
            self.names = {int(i): str(n).strip().lower() for i, n in entries}
        else:
            self.names = {0: "smoke", 1: "fire"}

    def _letterbox(self, frame):
        h, w = frame.shape[:2]
        r = min(self.img_w / w, self.img_h / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.img_w - nw) / 2.0, (self.img_h - nh) / 2.0
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.img_h, self.img_w, 3), 114, dtype=np.uint8)
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
        canvas[top : top + nh, left : left + nw] = resized
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.expand_dims(blob, axis=0), r, left, top

    def predict(self, frame, conf_thresh=0.24, iou_thresh=0.45):
        h, w = frame.shape[:2]
        blob, r, left, top = self._letterbox(frame)
        raw = self.session.run(None, {self.input_name: blob})[0]
        preds = raw[0]
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T  # (N, 4 + C)

        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(cls_scores)), cls_ids]
        keep = scores >= conf_thresh
        if not np.any(keep):
            return []

        preds = preds[keep]
        cls_ids = cls_ids[keep]
        scores = scores[keep]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip((cx - bw * 0.5 - left) / r, 0, w)
        y1 = np.clip((cy - bh * 0.5 - top) / r, 0, h)
        x2 = np.clip((cx + bw * 0.5 - left) / r, 0, w)
        y2 = np.clip((cy + bh * 0.5 - top) / r, 0, h)

        # Class-aware NMS via offset coordinates
        max_dim = float(max(w, h)) + 1.0
        offsets = cls_ids.astype(np.float32) * max_dim
        nms_boxes = np.stack([x1 + offsets, y1 + offsets, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), float(conf_thresh), float(iou_thresh))
        if len(indices) == 0:
            return []

        out = []
        for idx in np.array(indices).reshape(-1):
            out.append(
                (
                    int(cls_ids[idx]),
                    float(scores[idx]),
                    (int(round(x1[idx])), int(round(y1[idx])), int(round(x2[idx])), int(round(y2[idx]))),
                )
            )
        return out


class YoloDetector:
    """GPU/ONNX-accelerated Hybrid YOLO + thermal/chromatic fire and smoke detector with ByteTrack & SAHI."""
    name = "YOLO + Đa đặc trưng — Lửa, nhiệt & khói"

    def __init__(self, path, confidence=0.30, min_area=0.0008, sahi=False):
        weights = Path(path)
        self.confidence = float(confidence)
        self.sahi = bool(sahi)
        self._onnx = None
        self.model = None
        self.backend_label = "PyTorch CPU"

        # Prefer ONNX Runtime GPU/DirectML/CUDA if sibling .onnx exists and is up to date
        onnx_candidate = weights if weights.suffix.lower() == ".onnx" else weights.with_suffix(".onnx")
        if onnx_candidate.is_file() and (
            weights.suffix.lower() == ".onnx"
            or not weights.is_file()
            or onnx_candidate.stat().st_mtime >= weights.stat().st_mtime
        ):
            try:
                self._onnx = _OnnxYoloBackend(onnx_candidate)
                if self._onnx.task != "detect":
                    raise ValueError("Cần mô hình object detection.")
                self.labels = dict(self._onnx.names)
                self.backend_label = self._onnx.provider_label
            except Exception:
                self._onnx = None

        if self._onnx is None:
            from ultralytics import YOLO

            self.model = YOLO(str(weights))
            if self.model.task != "detect":
                raise ValueError("Cần mô hình object detection.")
            names = self.model.names
            entries = names.items() if isinstance(names, dict) else enumerate(names)
            self.labels = {int(i): str(n).strip().lower() for i, n in entries}
            self.backend_label = "PyTorch"

        alias_map = {
            "fire": "fire",
            "flame": "fire",
            "wildfire": "fire",
            "lua": "fire",
            "smoke": "smoke",
            "khoi": "smoke",
        }
        self.allowed = {
            i: alias_map[n] for i, n in self.labels.items() if n in alias_map
        }
        if not self.allowed:
            raise ValueError("Mô hình phải có tên lớp fire hoặc smoke; COCO không phù hợp.")

        suffix = f" ({self.backend_label} • SAHI)" if self.sahi else f" ({self.backend_label})"
        self.name = f"YOLO + Đa đặc trưng{suffix}"

        self._thermal = ColorDetector(min_area=min(float(min_area), 0.0008))
        self._temporal = TemporalAnalyzer()
        self._tracker = ByteTracker(
            high_thresh=0.28,
            low_thresh=0.15,
            match_iou=0.22,
            low_iou=0.14,
            max_lost=10,
            alpha=0.58,
            coast_frames=2,
            smoke_coast_frames=3,
        )
        self._tracked_cache = []
        self._sahi_idx = 0
        self._sahi_cache = {i: ([], []) for i in range(4)}
        self._thermal_idx = 0
        self._thermal_cache = []

        # Warm up once so frame 0 maintains steady FPS
        warmup = np.zeros((360, 640, 3), dtype=np.uint8)
        self._run_backend(warmup, conf_thresh=0.5)

    @property
    def _tracked(self):
        return self._tracked_cache

    @_tracked.setter
    def _tracked(self, value):
        self._tracked_cache = list(value) if value else []
        if not self._tracked_cache:
            self._tracker.reset()
            self._temporal.reset()
            self._sahi_idx = 0
            self._sahi_cache = {i: ([], []) for i in range(4)}
            self._thermal_idx = 0
            self._thermal_cache = []

    def _run_backend(self, frame, conf_thresh):
        if self._onnx is not None:
            return self._onnx.predict(frame, conf_thresh=conf_thresh)
        result = self.model.predict(frame, conf=conf_thresh, imgsz=640, verbose=False)[0]
        raw = []
        for b in result.boxes:
            raw.append((int(b.cls.item()), float(b.conf.item()), tuple(int(v) for v in b.xyxy[0].tolist())))
        return raw

    @staticmethod
    def _has_incandescent_core(frame, box):
        """Return True when the crop holds genuine warm-hot incandescent flame pixels (rejects cold white clothing/walls)."""
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            return False
        roi = frame[y1:y2, x1:x2]
        b16 = roi[:, :, 0].astype(np.int16)
        g16 = roi[:, :, 1].astype(np.int16)
        r16 = roi[:, :, 2].astype(np.int16)
        rb = r16 - b16
        warm_core_frac = float(((r16 >= 235) & (g16 >= 180) & (rb >= 48)).mean())
        if warm_core_frac >= 0.015:
            return True
        white_core_frac = float(((r16 >= 242) & (g16 >= 230) & (b16 >= 200)).mean())
        if white_core_frac >= 0.015:
            cr = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)[:, :, 1]
            rg = r16 - g16
            rim_frac = float(((cr >= 156) & (rg >= 45) & (rb >= 75)).mean())
            return rim_frac >= 0.04
        return False

    @staticmethod
    def _ring_background_chrominance(frame, x1, y1, x2, y2, pad=24):
        """Return median (Cr, R-G) from the outer border ring around a bounding box."""
        h, w = frame.shape[:2]
        px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
        px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
        patch = frame[py1:py2, px1:px2]
        ring = np.ones((py2 - py1, px2 - px1), dtype=bool)
        ring[y1 - py1 : y2 - py1, x1 - px1 : x2 - px1] = False
        pixels = patch[ring] if np.any(ring) else patch.reshape(-1, 3)
        cr = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2YCrCb)[:, 0, 1].astype(np.float32)
        rg = pixels[:, 2].astype(np.float32) - pixels[:, 1].astype(np.float32)
        return float(np.median(cr)), float(np.median(rg))

    @classmethod
    def _is_emissive_fire_roi(cls, frame, box):
        """Verify a YOLO fire box has genuine emissive flame chrominance and contrast (rejects muted vehicles/roofs/skin)."""
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            return False
        roi = frame[y1:y2, x1:x2]
        if _is_skin_or_muted_warm(roi):
            return False
        cr = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)[:, :, 1].astype(np.float32)
        sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
        rg = roi[:, :, 2].astype(np.float32) - roi[:, :, 1].astype(np.float32)
        rb = roi[:, :, 2].astype(np.float32) - roi[:, :, 0].astype(np.float32)
        p98_cr = float(np.percentile(cr, 98))
        p98_rg = float(np.percentile(rg, 98))
        p98_rb = float(np.percentile(rb, 98))
        p98_sat = float(np.percentile(sat, 98))
        if p98_cr < 150.0 or p98_rg < 43.0 or p98_rb < 72.0:
            return False
        red_frac = float(((cr >= 152.0) & (rg >= 45.0)).mean())
        # Reject tiny isolated specular glints (e.g. car headlight/windshield reflection) inside a muted gray/brown box
        if red_frac < 0.015 and float(np.median(cr)) < 135.0:
            return False
        if p98_sat < 130.0:
            if p98_cr < 162.0:
                return False
            bg_cr, _ = cls._ring_background_chrominance(frame, x1, y1, x2, y2)
            if (p98_cr - bg_cr) < 22.0:
                return False
        if p98_cr >= 164.0 and p98_rg >= 66.0 and p98_rb >= 85.0 and red_frac >= 0.05:
            return True
        bg_cr, bg_rg = cls._ring_background_chrominance(frame, x1, y1, x2, y2)
        return (p98_cr - bg_cr) >= 15.0 and (p98_rg - bg_rg) >= 29.0 and red_frac >= 0.02

    @classmethod
    def _is_strong_isolated_flame(cls, frame, box):
        """Return True for a small isolated spot fire with incandescent core or strong local flame contrast."""
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            return False
        roi = frame[y1:y2, x1:x2]
        if _is_skin_or_muted_warm(roi):
            return False
        if cls._has_incandescent_core(frame, box):
            return True
        p98_r = float(np.percentile(roi[:, :, 2], 98))
        if p98_r < 215.0:
            return False
        cr = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)[:, :, 1].astype(np.float32)
        sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
        rg = roi[:, :, 2].astype(np.float32) - roi[:, :, 1].astype(np.float32)
        rb = roi[:, :, 2].astype(np.float32) - roi[:, :, 0].astype(np.float32)
        p98_cr = float(np.percentile(cr, 98))
        p98_rg = float(np.percentile(rg, 98))
        p98_rb = float(np.percentile(rb, 98))
        p98_sat = float(np.percentile(sat, 98))
        if p98_cr < 160.0 or p98_rg < 50.0 or p98_rb < 85.0 or p98_sat < 125.0:
            return False
        red_frac = float(((cr >= 152.0) & (rg >= 45.0)).mean())
        if red_frac < 0.04:
            return False
        bg_cr, bg_rg = cls._ring_background_chrominance(frame, x1, y1, x2, y2)
        return (p98_cr - bg_cr) >= 24.0 and (p98_rg - bg_rg) >= 38.0

    def _filter_raw_preds(self, frame, raw_preds, fire_floor, smoke_floor, ox=0, oy=0):
        fires, smokes = [], []
        for cls_id, score, (x1, y1, x2, y2) in raw_preds:
            if cls_id not in self.allowed:
                continue
            label = self.allowed[cls_id]
            box = (x1 + ox, y1 + oy, x2 + ox, y2 + oy)
            if label == "smoke":
                if score >= smoke_floor and not _is_sky_region(frame, box):
                    if score < 0.55 and _is_structured_hard_surface(frame, box):
                        continue
                    smokes.append(Detection("smoke", score, box))
            elif score >= fire_floor and self._is_emissive_fire_roi(frame, box):
                fires.append(Detection("fire", score, box))
        return fires, smokes

    def _predict_sahi_tiles(self, frame, fire_floor, smoke_floor, overlap=0.20, raw_floor=None):
        """Run overlapping 2x2 SAHI tile inference (full sweep on frame 0, round-robin 1 tile/frame after)."""
        h, w = frame.shape[:2]
        if max(h, w) < 640:
            return [], []
        tw = int(round(w * (0.5 + overlap * 0.5)))
        th = int(round(h * (0.5 + overlap * 0.5)))
        xs = [0, max(0, w - tw)]
        ys = [0, max(0, h - th)]
        coords = [(tx, ty) for ty in ys for tx in xs]

        if self._sahi_idx == 0:
            active_indices = range(len(coords))
        else:
            active_indices = [(self._sahi_idx - 1) % len(coords)]
        self._sahi_idx += 1

        tile_conf = raw_floor if raw_floor is not None else min(fire_floor, smoke_floor)
        for idx in active_indices:
            tx, ty = coords[idx]
            tile = frame[ty : ty + th, tx : tx + tw]
            raw = self._run_backend(tile, conf_thresh=tile_conf)
            tf, ts = self._filter_raw_preds(frame, raw, fire_floor, smoke_floor, ox=tx, oy=ty)
            self._sahi_cache[idx] = (tf, ts)

        fires, smokes = [], []
        active_set = set(active_indices)
        for idx, (cf, cs) in self._sahi_cache.items():
            if idx in active_set:
                fires.extend(cf)
                smokes.extend(cs)
            else:
                # Re-verify cached tile fires on current frame so panned/vanished regions drop immediately
                fires.extend(d for d in cf if self._is_emissive_fire_roi(frame, d.box))
                smokes.extend(cs)
        return fires, smokes

    def _predict_yolo(self, frame):
        """Run YOLO inference (plus optional SAHI overlapping tiles for high-altitude UAV footage)."""
        fire_floor = min(self.confidence, 0.24)
        smoke_floor = min(self.confidence, 0.28)
        smoke_rescue_floor = min(smoke_floor, 0.28)
        raw_floor = min(fire_floor, smoke_rescue_floor)
        raw = self._run_backend(frame, conf_thresh=raw_floor)
        fires, smokes = self._filter_raw_preds(frame, raw, fire_floor, smoke_rescue_floor)
        if self.sahi:
            tf, ts = self._predict_sahi_tiles(
                frame,
                fire_floor,
                smoke_rescue_floor,
                raw_floor=raw_floor,
            )
            fires = _dedup_fire_boxes(fires + tf)
        smokes = _dedup_smoke_boxes(smokes + (ts if self.sahi else []))
        return fires, smokes

    def _supplement_thermal_fires(self, frame, yolo_fires, yolo_smokes):
        """Add thermal flame spots inside YOLO smoke/fire context or with bright flame cores."""
        yolo_fires = _dedup_fire_boxes(yolo_fires)
        context_zones = [d.box for d in yolo_smokes] + [d.box for d in yolo_fires]
        scene_changed = self._temporal.frame_diff is None or self._temporal.global_motion >= 12.0
        if self._thermal_idx % 3 == 0 or scene_changed:
            thermal_fires = [
                d for d in self._thermal.detect(frame, smooth=False, detect_smoke=False, max_dim=480)
                if d.label == "fire"
            ]
            self._thermal_cache = thermal_fires
        else:
            thermal_fires = [
                d for d in self._thermal_cache
                if self._is_emissive_fire_roi(frame, d.box) or self._is_strong_isolated_flame(frame, d.box)
            ]
        self._thermal_idx += 1
        extra = []
        for det in thermal_fires:
            wrapped = [y for y in yolo_fires if _box_containment(y.box, det.box) >= 0.70]
            if len(wrapped) >= 2 and _box_area(det.box) > 1.35 * max(_box_area(y.box) for y in wrapped):
                continue
            in_context = any(_box_inside_or_near(det.box, z, pad=0.15) for z in context_zones)
            if in_context or self._is_strong_isolated_flame(frame, det.box):
                extra.append(det)
        return _dedup_fire_boxes(yolo_fires + extra)

    def _supplement_plume_smoke(self, frame, final_fires, yolo_smokes):
        """Capture dark/gray smoke plumes above confirmed fires when YOLO misses or clips them."""
        smokes = _dedup_smoke_boxes(yolo_smokes)
        if not final_fires:
            return smokes

        h, w = frame.shape[:2]
        if h < 16 or w < 16:
            return smokes

        zones = []
        ux1, uy1, ux2, uy2 = w, h, 0, 0
        for fdet in final_fires:
            fx1, fy1, fx2, fy2 = fdet.box
            fw = max(10.0, float(fx2 - fx1))
            fh = max(10.0, float(fy2 - fy1))
            px1 = max(0, int(fx1 - fw * 0.55))
            py1 = max(0, int(fy1 - fh * 2.8))
            px2 = min(w, int(fx2 + fw * 0.55))
            py2 = min(h, int(fy2 + fh * 0.15))
            if px2 > px1 and py2 > py1:
                zones.append((px1, py1, px2, py2))
                ux1 = min(ux1, px1)
                uy1 = min(uy1, py1)
                ux2 = max(ux2, px2)
                uy2 = max(uy2, py2)
        if not zones or ux2 <= ux1 + 8 or uy2 <= uy1 + 8:
            return smokes

        roi_full = frame[uy1:uy2, ux1:ux2]
        rh_full, rw_full = roi_full.shape[:2]
        plume_zone_full = np.zeros((rh_full, rw_full), dtype=np.uint8)
        for px1, py1, px2, py2 in zones:
            plume_zone_full[py1 - uy1 : py2 - uy1, px1 - ux1 : px2 - ux1] = 255

        max_roi_dim = max(rh_full, rw_full)
        if max_roi_dim > 360:
            scale = 360.0 / float(max_roi_dim)
            sw = max(8, int(round(rw_full * scale)))
            sh = max(8, int(round(rh_full * scale)))
            roi = cv2.resize(roi_full, (sw, sh), interpolation=cv2.INTER_AREA)
            plume_zone = cv2.resize(plume_zone_full, (sw, sh), interpolation=cv2.INTER_NEAREST)
        else:
            scale = 1.0
            roi = roi_full
            plume_zone = plume_zone_full
        rh, rw = roi.shape[:2]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        sat, val = hsv[:, :, 1], hsv[:, :, 2]
        y_ch, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        lap = np.abs(cv2.Laplacian(y_ch, cv2.CV_16S))
        b16 = roi[:, :, 0].astype(np.int16)
        r16 = roi[:, :, 2].astype(np.int16)

        sky_cut = int(round(max(0, int(h * 0.38) - uy1) * scale))
        sky_px = np.zeros((rh, rw), dtype=bool)
        if sky_cut > 0:
            top = min(rh, sky_cut)
            sky_px[:top, :] = ((b16[:top, :] - r16[:top, :]) >= 8) | (
                (y_ch[:top, :] >= 175) & (lap[:top, :] <= 4)
            )

        flame_px = (sat >= 85) & (val >= 145) & (r16 >= 145)
        smoke_mask = (
            (sat <= 48)
            & (val >= 68)
            & (val <= 228)
            & (cr >= 120)
            & (cr <= 136)
            & (cb >= 120)
            & (cb <= 138)
            & (lap <= 24)
            & (~flame_px)
            & (~sky_px)
            & (plume_zone > 0)
        ).astype(np.uint8) * 255

        k_open = max(3, int(round(min(h, w) * scale * 0.005)) | 1)
        k_close = max(11, int(round(min(h, w) * scale * 0.032)) | 1)
        smoke_mask = cv2.morphologyEx(
            smoke_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        )
        smoke_mask = cv2.morphologyEx(
            smoke_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        )
        contours, _ = cv2.findContours(smoke_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_pixels = float(h * w) * (scale * scale)
        extra = []
        inv_scale = 1.0 / scale
        for cnt in contours:
            area = cv2.contourArea(cnt)
            ratio = area / frame_pixels
            if not (0.004 <= ratio <= 0.45):
                continue
            sx, sy, sbw, sbh = cv2.boundingRect(cnt)
            fx = int(round(sx * inv_scale))
            fy = int(round(sy * inv_scale))
            fbw = int(round(sbw * inv_scale))
            fbh = int(round(sbh * inv_scale))
            if fbw < 12 or fbh < 14:
                continue
            box = (ux1 + fx, uy1 + fy, min(w, ux1 + fx + fbw), min(h, uy1 + fy + fbh))
            if _is_sky_region(frame, box) or _is_structured_hard_surface(frame, box):
                continue
            bcx = (box[0] + box[2]) * 0.5
            b_bot = box[3]
            anchored = any(
                (fdet.box[0] - max(10.0, fdet.box[2] - fdet.box[0]) * 0.45)
                <= bcx
                <= (fdet.box[2] + max(10.0, fdet.box[2] - fdet.box[0]) * 0.45)
                and (fdet.box[1] - max(10.0, fdet.box[3] - fdet.box[1]) * 0.35)
                <= b_bot
                <= (fdet.box[3] + max(10.0, fdet.box[3] - fdet.box[1]) * 0.25)
                for fdet in final_fires
            ) or any(_box_iou(box, sd.box) >= 0.08 for sd in smokes)
            if not anchored:
                continue
            conf = float(np.clip(0.38 + 0.30 * (ratio / 0.12), 0.36, 0.72))
            extra.append(Detection("smoke", conf, box))

        return _dedup_smoke_boxes(smokes + extra)

    def detect(self, frame):
        if frame is None or frame.size == 0:
            return []
        if frame.shape[0] < 8 or frame.shape[1] < 8:
            return []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._temporal.push(gray)

        yolo_fires, yolo_smokes = self._predict_yolo(frame)
        final_fires = self._supplement_thermal_fires(frame, yolo_fires, yolo_smokes)
        final_smokes = self._supplement_plume_smoke(frame, final_fires, yolo_smokes)
        raw = final_smokes + final_fires

        flicker_map = {}
        for det in final_fires:
            fl = self._temporal.box_flicker_excess(det.box)
            if fl is not None:
                flicker_map[det.box] = fl

        tracked = self._tracker.update(
            raw,
            flicker_map=flicker_map,
            frame_shape=frame.shape[:2],
            allow_coast=(self._temporal.global_motion < 7.0),
        )
        # Filter persistently static non-flickering false positives (parked vehicles, roofs, signs)
        filtered = []
        for det in tracked:
            if det.label == "fire" and det.track_id is not None:
                tr = self._tracker.get_track(det.track_id)
                if (
                    tr is not None
                    and tr.hits >= 5
                    and tr.flicker_ema < 1.0
                    and det.score < 0.75
                    and not self._has_incandescent_core(frame, det.box)
                ):
                    continue
            filtered.append(det)
        self._tracked_cache = list(filtered)
        return filtered


class AlarmGate:
    """One event per continuous episode; gaps reset pending evidence.

    confirmed stays latched until clear_seconds without detections.
    """
    def __init__(self, confirm_seconds=1.5, clear_seconds=3.0):
        self.confirm_seconds = confirm_seconds
        self.clear_seconds = clear_seconds
        self.since = None
        self.last_seen = None
        self.active = False

    def update(self, detected, now):
        new_event = False
        if detected:
            self.last_seen = now
            if self.since is None:
                self.since = now
            if not self.active and now - self.since >= self.confirm_seconds:
                self.active = True
                new_event = True
        else:
            self.since = None
            if self.active and now - self.last_seen >= self.clear_seconds:
                self.active = False
        state = "ALERT" if self.active else "SUSPECT" if detected else "MONITORING"
        return state, new_event
