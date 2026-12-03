"""Prepare a refined fire/smoke + hard-negative YOLO dataset in data/train_refined/."""
import argparse
import io
import math
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "train_refined"
CLASS_MAP = {"smoke": 0, "fire": 1}

HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=Hajorda/flameye-wildfire-detection&config=default&split={split}&offset={offset}&length={length}"
)
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def _ensure_dirs():
    import shutil

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        p = OUT_DIR / sub
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)
    for cache in OUT_DIR.glob("labels/*.cache"):
        cache.unlink(missing_ok=True)


def _save_sample(split: str, stem: str, img_bytes_or_bgr, labels: list[str]):
    img_path = OUT_DIR / "images" / split / f"{stem}.jpg"
    lbl_path = OUT_DIR / "labels" / split / f"{stem}.txt"
    if isinstance(img_bytes_or_bgr, (bytes, bytearray)):
        img_path.write_bytes(bytes(img_bytes_or_bgr))
    else:
        cv2.imwrite(str(img_path), img_bytes_or_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    lbl_path.write_text("\n".join(labels), encoding="utf-8")


def _get_json_retry(session: requests.Session, url: str, retries: int = 5):
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=20)
            if resp.status_code == 200 and resp.text.strip():
                return resp.json()
        except Exception:
            pass
        time.sleep(2.0 * (attempt + 1))
    return None


def _fetch_hf_split(hf_split: str, out_split: str, target_count: int, seed: int):
    session = requests.Session()
    info = _get_json_retry(session, HF_ROWS_URL.format(split=hf_split, offset=0, length=1))
    if not info:
        raise RuntimeError(f"Không lấy được dữ liệu HF split={hf_split}")
    total = int(info.get("num_rows_total", 0))
    if total <= 0:
        raise RuntimeError(f"Không lấy được dữ liệu HF split={hf_split}")

    # Sample offsets evenly across the whole dataset so we mix fire, smoke, and backgrounds
    step = max(100, (total // max(1, (target_count // 35))) // 100 * 100)
    offsets = list(range(0, total, max(100, step)))[: max(1, math.ceil(target_count / 35))]
    candidates = []
    for off in offsets:
        payload = _get_json_retry(session, HF_ROWS_URL.format(split=hf_split, offset=off, length=100))
        if not payload:
            continue
        for item in payload.get("rows", []):
            row = item.get("row", {})
            src = (row.get("image") or {}).get("src")
            anns = row.get("annotations") or []
            if not src:
                continue
            yolo_lines = []
            for ann in anns:
                cname = str(ann.get("class_name", "")).strip().lower()
                if cname not in CLASS_MAP:
                    continue
                cid = CLASS_MAP[cname]
                xc = float(np.clip(ann.get("x_center", 0.5), 0.001, 0.999))
                yc = float(np.clip(ann.get("y_center", 0.5), 0.001, 0.999))
                bw = float(np.clip(ann.get("width", 0.0), 0.002, 1.0))
                bh = float(np.clip(ann.get("height", 0.0), 0.002, 1.0))
                yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            if not yolo_lines:
                continue
            candidates.append((item.get("row_idx", off), src, yolo_lines))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:target_count]

    def _dl(idx_src_lbl):
        ridx, url, lines = idx_src_lbl
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200 and len(r.content) > 2000:
                _save_sample(out_split, f"hf_{out_split}_{ridx:06d}", r.content, lines)
                return 1
        except Exception:
            pass
        return 0

    saved = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_dl, c) for c in selected]
        for f in as_completed(futs):
            saved += f.result()
    print(f"[HF {hf_split} -> {out_split}] Saved {saved} images")
    return saved


def _add_coco128_hard_negatives(rng: random.Random):
    resp = requests.get(COCO128_URL, timeout=30)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    img_names = sorted(n for n in zf.namelist() if n.lower().endswith(".jpg") and "/images/" in n)
    rng.shuffle(img_names)
    train_n, val_n = 0, 0
    for idx, name in enumerate(img_names):
        data = zf.read(name)
        split = "val" if idx % 6 == 0 else "train"
        _save_sample(split, f"neg_coco_{idx:04d}", data, [])
        if split == "val":
            val_n += 1
        else:
            train_n += 1
    print(f"[COCO128 negatives] train={train_n}, val={val_n}")
    return train_n + val_n


def _add_synthetic_hard_negatives(n_helipad=200, n_skin=100, seed=42):
    rng = np.random.default_rng(seed)
    train_n, val_n = 0, 0

    # 1. Helipad H markings on forest/grass/dirt/concrete under varied lighting & angles
    for i in range(n_helipad):
        h, w = 480, 640
        bg_tone = rng.uniform(0.35, 1.15)
        frame = np.full((h, w, 3), (int(38 * bg_tone), int(64 * bg_tone), int(38 * bg_tone)), dtype=np.uint8)
        for _ in range(35):
            tx, ty = int(rng.integers(0, w)), int(rng.integers(0, h))
            tr = int(rng.integers(12, 34))
            cv2.circle(frame, (tx, ty), tr, (int(28 * bg_tone), int(54 * bg_tone), int(30 * bg_tone)), -1)
        # Dirt trail
        cv2.line(frame, (0, int(rng.integers(60, 420))), (w, int(rng.integers(60, 420))),
                 (int(48 * bg_tone), int(72 * bg_tone), int(94 * bg_tone)), int(rng.integers(18, 42)))

        # Helipad disk + crisp white ring + H rotated
        cx, cy = int(rng.integers(110, w - 110)), int(rng.integers(100, h - 100))
        rad = int(rng.integers(32, 85))
        pad_g = int(rng.integers(68, 128) * bg_tone)
        cv2.circle(frame, (cx, cy), rad, (pad_g, pad_g + 2, pad_g + 4), -1)
        white_v = int(np.clip(rng.integers(185, 245) * max(0.65, bg_tone), 120, 250))
        ring_col = (white_v, white_v, white_v)
        cv2.circle(frame, (cx, cy), int(rad * 0.78), ring_col, max(2, rad // 14))

        angle = float(rng.uniform(0, 180))
        overlay = frame.copy()
        hw, hh, bar = max(6, rad // 4), max(10, int(rad * 0.44)), max(3, rad // 8)
        cv2.rectangle(overlay, (cx - hw - bar, cy - hh), (cx - hw, cy + hh), ring_col, -1)
        cv2.rectangle(overlay, (cx + hw, cy - hh), (cx + hw + bar, cy + hh), ring_col, -1)
        cv2.rectangle(overlay, (cx - hw, cy - bar // 2), (cx + hw, cy + bar // 2), ring_col, -1)
        mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rot = cv2.warpAffine(overlay, mat, (w, h))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), int(rad * 0.72), 255, -1)
        frame[mask > 0] = rot[mask > 0]

        if i % 3 == 0:
            # Also add pale gray overcast sky strip at top to teach sky != smoke
            sky_h = int(rng.integers(40, 110))
            sv = int(rng.integers(170, 225))
            frame[:sky_h, :] = (sv + 12, sv, sv - 10)

        split = "val" if i % 6 == 0 else "train"
        _save_sample(split, f"neg_helipad_{i:04d}", frame, [])
        if split == "val":
            val_n += 1
        else:
            train_n += 1

    # 2. Human figures / skin tones / bright shirts / orange roofs / vehicles (no fire)
    for i in range(n_skin):
        h, w = 480, 640
        bg_c = (int(rng.integers(45, 95)), int(rng.integers(60, 115)), int(rng.integers(50, 95)))
        frame = np.full((h, w, 3), bg_c, dtype=np.uint8)
        for _ in range(int(rng.integers(1, 4))):
            px = int(rng.integers(90, w - 90))
            py = int(rng.integers(110, h - 140))
            sc = float(rng.uniform(0.7, 1.5))
            skin_bgr = (int(rng.integers(95, 138)), int(rng.integers(125, 165)), int(rng.integers(170, 212)))
            shirt_bgr = (
                (int(rng.integers(215, 248)), int(rng.integers(215, 248)), int(rng.integers(215, 248)))
                if i % 2 == 0
                else (int(rng.integers(75, 115)), int(rng.integers(110, 148)), int(rng.integers(155, 192)))
            )
            cv2.circle(frame, (px, py), int(22 * sc), skin_bgr, -1)
            cv2.rectangle(frame, (px - int(28 * sc), py + int(22 * sc)), (px + int(28 * sc), py + int(105 * sc)), shirt_bgr, -1)
        # Optional sunlit tan roof
        if i % 3 == 0:
            cv2.rectangle(frame, (30, 30), (190, 120), (88, 126, 176), -1)
        split = "val" if i % 6 == 0 else "train"
        _save_sample(split, f"neg_person_{i:04d}", frame, [])
        if split == "val":
            val_n += 1
        else:
            train_n += 1

    # 3. Clean forest background crops from local upload videos
    upload_dir = ROOT / "data" / "uploads"
    up_count = 0
    if upload_dir.is_dir():
        for vp in sorted(upload_dir.glob("*.mp4"))[:2]:
            cap = cv2.VideoCapture(str(vp))
            ok, fr = cap.read()
            cap.release()
            if ok and fr is not None and fr.shape[1] >= 800:
                fh, fw = fr.shape[:2]
                right_crop = cv2.resize(fr[:, int(fw * 0.58) :], (640, 480))
                _save_sample("train", f"neg_forest_{vp.stem[:8]}", right_crop, [])
                train_n += 1
                up_count += 1

    print(f"[Synthetic + forest negatives] train={train_n}, val={val_n}, upload_crops={up_count}")
    return train_n + val_n


def main():
    parser = argparse.ArgumentParser(description="Chuẩn bị tập dữ liệu train/val kèm hard-negative.")
    parser.add_argument("--hf-train", type=int, default=1400)
    parser.add_argument("--hf-val", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _ensure_dirs()
    rng = random.Random(args.seed)
    _fetch_hf_split("train", "train", args.hf_train, args.seed)
    _fetch_hf_split("validation", "val", args.hf_val, args.seed + 1)
    _add_coco128_hard_negatives(rng)
    _add_synthetic_hard_negatives(n_helipad=200, n_skin=100, seed=args.seed)

    yaml_path = OUT_DIR / "dataset.yaml"
    yaml_path.write_text(
        f"path: {OUT_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: smoke\n"
        f"  1: fire\n",
        encoding="utf-8",
    )
    print(f"[OK] Dataset ready -> {yaml_path}")


if __name__ == "__main__":
    main()
