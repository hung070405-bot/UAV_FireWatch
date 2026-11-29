"""Create a reproducible synthetic AVI for the upload workflow."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
from firewatch.demo import demo_frame

if __name__ == '__main__':
    output=Path(__file__).resolve().parents[1]/'data'/'demo_synthetic.avi'
    output.parent.mkdir(exist_ok=True)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'MJPG'),15,(960,540))
    if not writer.isOpened():
        raise RuntimeError('Không tạo được AVI MJPEG trên máy này.')
    for i in range(270):
        writer.write(demo_frame(i/15))
    writer.release()
    print(output)
