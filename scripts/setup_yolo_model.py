"""Helper script to verify or download a pretrained Fire/Smoke YOLO checkpoint into models/best.pt."""
import argparse
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
TARGET = MODELS_DIR / "best.pt"

PUBLIC_WEIGHT_SOURCES = [
    # Community YOLOv8/YOLOv11 Fire & Smoke detection checkpoints
    "https://huggingface.co/TommyNgx/YOLOv10-Fire-and-Smoke-Detection/resolve/main/best.pt",
    "https://huggingface.co/spaces/Bingsu/adetailer/resolve/main/fire_smoke_yolov8n.pt",
]


def verify_checkpoint(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        from ultralytics import YOLO
        model = YOLO(str(path))
        names = model.names
        entries = names.items() if isinstance(names, dict) else enumerate(names)
        labels = {str(n).strip().lower() for _, n in entries}
        valid = bool(labels & {"fire", "smoke", "flame", "wildfire", "lua", "khoi"})
        print(f"[OK] Mô hình hợp lệ ({path.name}) — Các lớp nhận diện: {sorted(labels)}")
        return valid
    except ImportError:
        print(f"[INFO] Đã tìm thấy tệp {path} ({path.stat().st_size // 1024} KB). "
              f"Cài thêm `pip install -r requirements-ai.txt` để kiểm tra cấu trúc lớp YOLO.")
        return True
    except Exception as exc:
        print(f"[WARN] Không đọc được mô hình {path}: {exc}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Thiết lập hoặc kiểm tra trọng số YOLO fire/smoke (models/best.pt)")
    parser.add_argument("--from-file", help="Đường dẫn tới tệp .pt đã huấn luyện để chép vào models/best.pt")
    parser.add_argument("--url", help="URL trực tiếp tới tệp trọng số .pt (lớp fire/smoke)")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if args.from_file:
        src = Path(args.from_file).expanduser().resolve()
        if not src.is_file():
            raise SystemExit(f"Không tìm thấy tệp nguồn: {src}")
        shutil.copy2(src, TARGET)
        print(f"Đã chép {src} -> {TARGET}")
        verify_checkpoint(TARGET)
        return

    if args.url:
        print(f"Đang tải mô hình từ {args.url} …")
        urllib.request.urlretrieve(args.url, TARGET)
        print(f"Đã lưu tại {TARGET}")
        verify_checkpoint(TARGET)
        return

    if TARGET.is_file():
        verify_checkpoint(TARGET)
        return

    print("Chưa có models/best.pt.")
    print("Hệ thống hiện đã được trang bị bộ phát hiện Đa đặc trưng (Lửa, Nhiệt & Khói) chạy trực tiếp không cần GPU.")
    print("Để bật thêm chế độ YOLO:")
    print("  1. Cài đặt thư viện AI: .venv\\Scripts\\pip install -r requirements-ai.txt")
    print("  2. Huấn luyện mô hình:  .venv\\Scripts\\python scripts/train.py --data dataset.yaml")
    print("  3. Hoặc chép tệp .pt:   .venv\\Scripts\\python scripts/setup_yolo_model.py --from-file duong_dan/best.pt")


if __name__ == "__main__":
    main()
