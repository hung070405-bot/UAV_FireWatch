import argparse
from pathlib import Path

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--weights',default='models/best.pt')
    args=parser.parse_args()
    if not Path(args.weights).is_file():
        parser.error('Không tìm thấy trọng số đã huấn luyện.')
    from ultralytics import YOLO
    model=YOLO(args.weights)
    metrics=model.val(data=args.data,split='test',imgsz=640,project='runs/firewatch',name='test')
    print(metrics.results_dict)
