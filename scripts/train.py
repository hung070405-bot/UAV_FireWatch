"""Train only on a user-prepared dataset; never silently claim trained weights."""
import argparse
from pathlib import Path

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True,help='Dataset YAML đã chuẩn bị')
    parser.add_argument('--model',default='yolo11n.pt')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if not Path(args.data).is_file():
        parser.error('Không tìm thấy dataset YAML.')
    from ultralytics import YOLO
    model=YOLO(args.model)
    model.train(data=args.data,epochs=args.epochs,imgsz=640,batch=8,
                device=args.device,project='runs/firewatch',name='train',seed=42)
    print('Kiểm tra checkpoint và validation trước khi chép best.pt vào models/.')
