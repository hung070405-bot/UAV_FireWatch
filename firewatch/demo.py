"""Procedural synthetic video; not real UAV evidence or accuracy data."""
import math
import cv2
import numpy as np


def demo_frame(t):
    frame = np.full((540, 960, 3), (35, 53, 40), dtype=np.uint8)
    rng = np.random.default_rng(12)
    for _ in range(120):
        x, y = rng.integers([0, 0], [960, 540])
        cv2.circle(frame, (int(x), int(y)), int(rng.integers(12, 38)), (42, 72, 49), -1)
    cv2.line(frame, (0, 430), (960, 110), (88, 97, 101), 35)
    cv2.rectangle(frame, (650, 110), (790, 210), (116, 123, 129), -1)
    phase = t % 18
    if 5 <= phase < 12:
        cx, cy = 410, 340
        flicker = int(12 * math.sin(t * 12))
        points = np.array([[cx-44, cy+30], [cx-36, cy-25], [cx-12, cy-3],
                           [cx+flicker, cy-100], [cx+25, cy-20], [cx+40, cy-47],
                           [cx+50, cy+30]], np.int32)
        cv2.fillPoly(frame, [points], (15, 120, 255))
        cv2.ellipse(frame, (cx+5, cy+3), (20, 31), 0, 0, 360, (10, 220, 255), -1)
    cv2.putText(frame, 'SYNTHETIC DEMO / NOT UAV FOOTAGE', (24, 38),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (221, 237, 225), 1, cv2.LINE_AA)
    cv2.putText(frame, f'T+{t:05.1f}s   Cycle 18s', (24, 511),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (221, 237, 225), 1, cv2.LINE_AA)
    return frame
