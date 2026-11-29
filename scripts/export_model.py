"""Export models/best.pt to OpenVINO IR and/or ONNX for real-time UAV inference."""
import argparse
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "best.pt"


def export_formats(weights: Path, imgsz: int = 640, formats=("openvino", "onnx"), half: bool = False):
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy trọng số: {weights}")

    model = YOLO(str(weights))
    outputs = {}
    for fmt in formats:
        print(f"[EXPORT] Đang xuất {weights.name} -> {fmt} (imgsz={imgsz}, half={half})...")
        t0 = time.perf_counter()
        kwargs = {"format": fmt, "imgsz": imgsz}
        if fmt == "onnx":
            kwargs["simplify"] = False
        if half:
            kwargs["half"] = True
        out_path = model.export(**kwargs)
        elapsed = time.perf_counter() - t0
        outputs[fmt] = Path(str(out_path))
        print(f"[OK] {fmt} -> {out_path} ({elapsed:.1f}s)")
    return outputs


def benchmark_model(model_path: Path, imgsz: int = 640, runs: int = 20):
    from ultralytics import YOLO

    model = YOLO(str(model_path), task="detect")
    sample = np.full((540, 960, 3), 90, dtype=np.uint8)
    # Warmup
    for _ in range(3):
        model.predict(sample, imgsz=imgsz, conf=0.25, verbose=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(sample, imgsz=imgsz, conf=0.25, verbose=False)
    dt = (time.perf_counter() - t0) / runs
    fps = 1.0 / max(1e-6, dt)
    print(f"[BENCH] {model_path.name:28s} | {dt * 1000:6.1f} ms/frame | {fps:5.1f} FPS")
    return fps


def main():
    parser = argparse.ArgumentParser(description="Xuất models/best.pt sang OpenVINO / ONNX tối ưu tốc độ.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--formats", nargs="+", default=["openvino", "onnx"], choices=["openvino", "onnx"])
    parser.add_argument("--half", action="store_true", help="Xuất FP16 (OpenVINO FP16)")
    parser.add_argument("--bench", action="store_true", help="Đo tốc độ FPS sau khi xuất")
    args = parser.parse_args()

    outputs = export_formats(args.weights, imgsz=args.imgsz, formats=args.formats, half=args.half)
    if args.bench:
        print("\n--- KẾT QUẢ ĐO TỐC ĐỘ ---")
        benchmark_model(args.weights, imgsz=args.imgsz)
        for p in outputs.values():
            benchmark_model(p, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
