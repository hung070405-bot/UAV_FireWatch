# Kế hoạch huấn luyện và đánh giá AI

## Tình trạng

Bản bàn giao chưa chứa trọng số nhận diện cháy, chưa train YOLO, chưa có kết quả precision/recall/mAP trên dữ liệu thực. Chế độ màu chỉ dùng cho prototype. `train.py` và `evaluate.py` là đường tích hợp để nhóm hoàn thiện bản AI.

## Dữ liệu

Có thể khảo sát D-Fire tại https://github.com/gaia-solutions-on-demand/DFireDataset. Đây là nguồn lửa/khói để tham khảo; cần kiểm tra giấy phép, nhãn, cách chia dữ liệu và mức phù hợp góc nhìn UAV. Không coi ảnh thông thường là bằng chứng mô hình hoạt động tốt trên UAV.

Ưu tiên thu thập có phép các video từ trên cao. Không tự tạo đám cháy nguy hiểm để lấy dữ liệu. Có cảnh dương tính, cảnh không cháy và cảnh dễ nhầm: mái đỏ, mặt trời, đất đỏ, sương, bụi, mây, vật màu cam. Gán bounding box cho `fire` và `smoke` theo một hướng dẫn thống nhất; có người thứ hai kiểm tra một phần nhãn.

Chia train/val/test theo **video gốc, địa điểm hoặc ngày quay**, không chia ngẫu nhiên các frame gần nhau. Đề xuất 70/15/15 nếu phù hợp số lượng, giữ test riêng đến đánh giá cuối. Không tự ý trộn test chính thức của nguồn vào training. Khi dùng nhiều nguồn, ghi rõ quy tắc hợp nhất và loại trùng.

## Định dạng YOLO

Ví dụ một ảnh `images/train/a.jpg` tương ứng `labels/train/a.txt`. Mỗi dòng:

```text
class_id center_x center_y width height
```

Bốn tọa độ chuẩn hóa về [0,1]. Ảnh negative có tệp nhãn rỗng. **Thứ tự class phải đúng nhãn dữ liệu**, không đổi tên lớp rồi giữ nguyên số ID.

Ví dụ dataset YAML tự xây dựng, không phải khẳng định thứ tự lớp của D-Fire:

```yaml
path: C:/datasets/uav_fire
train: images/train
val: images/val
test: images/test
names:
  0: fire
  1: smoke
```

## Huấn luyện

Khuyến nghị tạo môi trường AI riêng và cài theo hướng dẫn PyTorch phù hợp CPU/GPU. Ultralytics có thể kéo thêm bản `opencv-python`; tránh cài chồng nhiều biến thể OpenCV trong môi trường cần ổn định.

```powershell
py -3.11 -m venv .venv-ai
.venv-ai\Scripts\python.exe -m pip install -r requirements-ai.txt
.venv-ai\Scripts\python.exe scripts\train.py --data C:/datasets/uav_fire/data.yaml --epochs 50 --device cpu
```

`yolo11n.pt` là điểm khởi đầu transfer learning, **không phải mô hình cháy có sẵn**. Lần đầu có thể tải trọng số nền từ nhà cung cấp. Máy GPU đã cấu hình có thể thay `--device cpu` bằng `--device 0`. 50 epochs, ảnh 640 và batch 8 chỉ là cấu hình bắt đầu, không bảo đảm chất lượng hoặc vừa bộ nhớ mọi máy.

Sau training, đọc kết quả validation, kiểm tra ảnh dự đoán và chọn checkpoint. Đường dẫn nằm dưới thư mục run mà Ultralytics tạo. Chép checkpoint đã kiểm chứng vào `models/best.pt`; không đoán tên thư mục nếu nhiều lần train.

## Đánh giá độc lập

```powershell
.venv-ai\Scripts\python.exe scripts\evaluate.py --data C:/datasets/uav_fire/data.yaml --weights models/best.pt
.venv-ai\Scripts\python.exe app.py
```

| Chỉ số | Ý nghĩa | Ghi vào báo cáo |
|---|---|---|
| Precision | TP/(TP+FP) | Mức đáng tin của phát hiện |
| Recall | TP/(TP+FN) | Tỷ lệ đối tượng cháy/khói tìm được |
| mAP50, mAP50-95 | Đánh giá detection theo ngưỡng IoU | Kèm phiên bản và cấu hình đánh giá |
| FP/giờ | Số cảnh báo sai / giờ video âm tính | Cần test chuỗi video, không suy từ mAP |
| Độ trễ cảnh báo | Từ khi dấu hiệu thật xuất hiện đến sự kiện | Bao gồm truyền hình + suy luận + T |
| FPS và phần cứng | Thông lượng thực tế | CPU/GPU, độ phân giải, batch |

TP/FP/FN cần quy tắc ghép nhãn-dự đoán, ngưỡng IoU và confidence thống nhất. Chỉ thay threshold bằng tập validation; không điều chỉnh nhiều lần trên test rồi báo như test độc lập.

Mục tiêu nhóm có thể đề xuất, chờ thầy duyệt: recall lửa/khói >= 0,85 trên tập test đại diện, <= 2 báo nhầm/giờ video negative, >= 10 FPS trên máy trình diễn. **Đây là mục tiêu, chưa phải số đo đã đạt.** Không áp dụng các con số này như ngưỡng an toàn vận hành thực tế.

## Model card cần điền

- Tên và phiên bản mô hình, commit code, ngày huấn luyện.
- Nguồn dữ liệu, quyền sử dụng, số ảnh/video theo lớp và từng split.
- Quy tắc loại trùng, tránh rò rỉ giữa video, chất lượng nhãn.
- Thứ tự class ID và tên; loại camera; góc nhìn, độ cao nếu có.
- Base model, seed, epochs, image size, augmentation, phần cứng.
- Bảng metrics, FP/FN điển hình, ảnh thành công/thất bại.
- Giới hạn theo ánh sáng, thời tiết, khoảng cách và kích thước mục tiêu.
- Ai kiểm tra kết quả, ngưỡng triển khai được chọn từ đâu.

Tài liệu: https://docs.ultralytics.com/modes/train/ và https://docs.ultralytics.com/tasks/detect/.
