"""Lightweight ByteTrack-style multi-object tracker and temporal flicker/motion analyzer."""
from dataclasses import dataclass
import cv2
import numpy as np


def box_intersection(a, b):
    """Return intersection area of two xyxy bounding boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def box_area(box):
    """Return clamped positive area of an xyxy bounding box."""
    return max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))


def box_iou(a, b):
    """Compute Intersection-over-Union between two xyxy bounding boxes."""
    inter = box_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    return inter / (box_area(a) + box_area(b) - inter)


@dataclass
class _Track:
    track_id: int
    label: str
    box: tuple
    score: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    lost: int = 0
    flicker_ema: float = 1.0

    def predicted_box(self):
        x1, y1, x2, y2 = self.box
        return (x1 + self.vx, y1 + self.vy, x2 + self.vx, y2 + self.vy)

    def update(self, new_box, new_score, alpha=0.68, flicker=None):
        ox1, oy1, ox2, oy2 = self.box
        nx1, ny1, nx2, ny2 = new_box
        old_cx, old_cy = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)
        new_cx, new_cy = 0.5 * (nx1 + nx2), 0.5 * (ny1 + ny2)
        self.vx = 0.5 * self.vx + 0.5 * (new_cx - old_cx)
        self.vy = 0.5 * self.vy + 0.5 * (new_cy - old_cy)
        self.box = tuple(
            int(round(alpha * n + (1.0 - alpha) * o))
            for n, o in zip(new_box, self.box)
        )
        self.score = float(alpha * new_score + (1.0 - alpha) * self.score)
        self.hits += 1
        self.lost = 0
        if flicker is not None:
            self.flicker_ema = 0.65 * self.flicker_ema + 0.35 * float(flicker)


class ByteTracker:
    """Two-stage IoU ByteTrack tracker with velocity prediction and EMA smoothing."""

    def __init__(
        self,
        high_thresh=0.45,
        low_thresh=0.15,
        match_iou=0.28,
        low_iou=0.20,
        max_lost=8,
        alpha=0.68,
        coast_frames=0,
        smoke_coast_frames=None,
    ):
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_iou = float(match_iou)
        self.low_iou = float(low_iou)
        self.max_lost = int(max_lost)
        self.alpha = float(alpha)
        self.coast_frames = max(0, int(coast_frames))
        self.smoke_coast_frames = (
            self.coast_frames
            if smoke_coast_frames is None
            else max(0, int(smoke_coast_frames))
        )
        self._next_id = 1
        self._tracks = []
        self._det_cls = None

    def reset(self):
        self._tracks = []
        self._det_cls = None

    @staticmethod
    def _associate(tracks, dets, iou_thresh):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        pairs = []
        for ti, tr in enumerate(tracks):
            pbox = tr.predicted_box()
            for di, det in enumerate(dets):
                if tr.label != det.label:
                    continue
                iou = max(box_iou(pbox, det.box), box_iou(tr.box, det.box))
                if iou >= iou_thresh:
                    pairs.append((iou, ti, di))
        pairs.sort(key=lambda item: item[0], reverse=True)
        matched, used_t, used_d = [], set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matched.append((ti, di))
        unmatched_t = [i for i in range(len(tracks)) if i not in used_t]
        unmatched_d = [i for i in range(len(dets)) if i not in used_d]
        return matched, unmatched_t, unmatched_d

    def _coast_track(self, tr, frame_shape=None):
        """Emit a damped prediction for a confirmed track across brief detection dropouts."""
        limit = self.smoke_coast_frames if tr.label == "smoke" else self.coast_frames
        if self._det_cls is None or tr.hits < 2 or tr.lost <= 0 or tr.lost > limit:
            return None
        tr.vx *= 0.35
        tr.vy *= 0.35
        dx = int(round(tr.vx))
        dy = int(round(tr.vy))
        x1, y1, x2, y2 = (int(v) for v in tr.box)
        x1 += dx
        y1 += dy
        x2 += dx
        y2 += dy
        if frame_shape is not None:
            fh, fw = int(frame_shape[0]), int(frame_shape[1])
            x1 = max(0, min(fw - 1, x1))
            y1 = max(0, min(fh - 1, y1))
            x2 = max(0, min(fw, x2))
            y2 = max(0, min(fh, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        tr.box = (x1, y1, x2, y2)
        tr.score = float(max(self.low_thresh, tr.score * 0.96))
        return self._det_cls(
            tr.label,
            float(tr.score),
            tr.box,
            track_id=tr.track_id,
        )

    def update(self, detections, flicker_map=None, frame_shape=None, allow_coast=True):
        """Associate detections to persistent track IDs and return tracked Detection objects."""
        if not detections:
            results = []
            for tr in self._tracks:
                tr.lost += 1
                if allow_coast:
                    coasted = self._coast_track(tr, frame_shape=frame_shape)
                    if coasted is not None:
                        results.append(coasted)
            self._tracks = [tr for tr in self._tracks if tr.lost <= self.max_lost]
            return results

        det_cls = type(detections[0])
        self._det_cls = det_cls

        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        # Stage 1: match high-confidence detections to all tracks
        matched_hi, unmatched_t_idx, unmatched_hi_idx = self._associate(
            self._tracks, high_dets, self.match_iou
        )

        updated_ids = set()
        output = []

        for ti, di in matched_hi:
            tr = self._tracks[ti]
            det = high_dets[di]
            fl = flicker_map.get(det.box) if flicker_map else None
            tr.update(det.box, det.score, alpha=self.alpha, flicker=fl)
            updated_ids.add(tr.track_id)
            output.append((tr, det))

        # Stage 2: rescue unmatched active tracks with low-confidence detections (ByteTrack core)
        rem_tracks = [self._tracks[i] for i in unmatched_t_idx]
        matched_lo, rem_unmatched_local, _ = self._associate(
            rem_tracks, low_dets, self.low_iou
        )
        for local_ti, di in matched_lo:
            tr = rem_tracks[local_ti]
            det = low_dets[di]
            fl = flicker_map.get(det.box) if flicker_map else None
            tr.update(det.box, det.score, alpha=self.alpha, flicker=fl)
            updated_ids.add(tr.track_id)
            output.append((tr, det))

        # Spawn new tracks for unmatched high-confidence detections
        for di in unmatched_hi_idx:
            det = high_dets[di]
            tr = _Track(
                track_id=self._next_id,
                label=det.label,
                box=det.box,
                score=det.score,
                flicker_ema=float(flicker_map.get(det.box, 1.0)) if flicker_map else 1.0,
            )
            self._next_id += 1
            self._tracks.append(tr)
            updated_ids.add(tr.track_id)
            output.append((tr, det))

        # Increment lost counter on still-unmatched tracks and hold confirmed ones briefly
        coasted_results = []
        for local_ti in rem_unmatched_local:
            tr = rem_tracks[local_ti]
            tr.lost += 1
            if allow_coast:
                if any(
                    otr.label == tr.label and box_iou(otr.box, tr.box) >= 0.35
                    for otr, _ in output
                ):
                    continue
                coasted = self._coast_track(tr, frame_shape=frame_shape)
                if coasted is not None:
                    coasted_results.append(coasted)

        # Prune stale tracks
        self._tracks = [tr for tr in self._tracks if tr.lost <= self.max_lost]

        # Build Detection objects preserving original Detection class
        results = []
        for tr, _ in output:
            results.append(
                det_cls(
                    tr.label,
                    float(tr.score),
                    tuple(int(v) for v in tr.box),
                    track_id=tr.track_id,
                )
            )
        results.extend(coasted_results)
        return results

    def get_track(self, track_id):
        for tr in self._tracks:
            if tr.track_id == track_id:
                return tr
        return None


class TemporalAnalyzer:
    """Computes camera-compensated temporal flicker and smoke billowing motion."""

    def __init__(self):
        self.prev_gray = None
        self.prev_shape = None
        self.frame_diff = None
        self.global_motion = 0.0

    def reset(self):
        self.prev_gray = None
        self.prev_shape = None
        self.frame_diff = None
        self.global_motion = 0.0

    def push(self, gray):
        """Update temporal state with current grayscale frame and return absdiff or None."""
        if gray is None or gray.size == 0:
            self.reset()
            return None
        if self.prev_gray is None or self.prev_shape != gray.shape:
            self.prev_gray = gray.copy()
            self.prev_shape = gray.shape
            self.frame_diff = None
            self.global_motion = 0.0
            return None
        diff = cv2.absdiff(gray, self.prev_gray)
        self.frame_diff = diff
        self.global_motion = float(np.median(diff))
        self.prev_gray = gray.copy()
        return diff

    def box_flicker_excess(self, box, pad=18):
        """Return camera-compensated local flicker excess inside box vs surrounding ring.

        Returns None on the very first frame (no temporal history yet).
        """
        if self.frame_diff is None:
            return None
        h, w = self.frame_diff.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            return None
        roi_diff = self.frame_diff[y1:y2, x1:x2]
        inside_p85 = float(np.percentile(roi_diff, 85))

        px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
        px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
        patch = self.frame_diff[py1:py2, px1:px2]
        ring = np.ones((py2 - py1, px2 - px1), dtype=bool)
        ring[y1 - py1 : y2 - py1, x1 - px1 : x2 - px1] = False
        bg_val = float(np.median(patch[ring])) if np.any(ring) else self.global_motion
        return max(0.0, inside_p85 - bg_val)

    def motion_mask(self, min_delta=5.0):
        """Return uint8 binary mask of pixels moving above global camera motion."""
        if self.frame_diff is None:
            return None
        thresh = max(float(min_delta), self.global_motion * 1.6 + 3.0)
        return (self.frame_diff.astype(np.float32) >= thresh).astype(np.uint8) * 255
