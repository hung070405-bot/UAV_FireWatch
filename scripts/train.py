"""Fine-tune or train FireWatch YOLO detector on a user-prepared dataset."""
import argparse
from pathlib import Path

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Dataset YAML đã chuẩn bị')
    parser.add_argument('--model', default='models/best.pt')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr0', type=float, default=0.00025)
    parser.add_argument('--freeze', type=int, default=10)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='0')
    parser.add_argument('--name', default='train')
    args = parser.parse_args()
    if not Path(args.data).is_file():
        parser.error('Không tìm thấy dataset YAML.')
    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        optimizer='SGD',
        lr0=args.lr0,
        lrf=0.05,
        freeze=args.freeze,
        cos_lr=True,
        patience=8,
        workers=args.workers,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        mosaic=0.4,
        mixup=0.0,
        close_mosaic=3,
        device=args.device,
        project='runs/firewatch',
        name=args.name,
        seed=42,
    )
    print('Kiểm tra checkpoint và validation trước khi chép best.pt vào models/.')
