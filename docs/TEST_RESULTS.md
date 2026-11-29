# Kết quả kiểm thử bản bàn giao

Thực hiện ngày 03/10/2026. Dữ liệu dùng cho kiểm thử là cảnh tổng hợp do chương trình tạo; không phải bằng chứng độ chính xác phát hiện cháy ngoài hiện trường.

## Kiểm thử tự động

Lệnh: `python -m pytest -q`

Kết quả thực tế: **20 passed in 3.82s**.

Môi trường: Linux, Python 3.12, Flask 3.1.3, OpenCV 4.14.0, NumPy 2.5.3, pytest 9.1.1. Phiên bản thư viện runtime nằm trong `requirements-tested.txt`.

Các nhóm đã qua: lọc màu trên cảnh tổng hợp; cảnh báo đủ thời gian; reset khi gián đoạn; chống trùng và tạo đợt mới; SQLite lưu bền và review; trang chủ và JPEG; 9 trường hợp cấu hình không hợp lệ; bảo vệ request cục bộ; upload giả; export CSV; thiếu trọng số AI; upload/video/ảnh minh chứng/EOF; start-stop.

## Kiểm thử trình duyệt

Chromium 134 với Playwright 1.51.0, viewport desktop 1440×1080 và mobile 390×844.

| Luồng | Kết quả |
|---|---|
| Bắt đầu demo, đợi ALERT, xuất hiện sự kiện | Qua |
| Hiển thị hộp cảnh báo và ảnh minh chứng | Qua |
| Nhập ghi chú và xác nhận đúng | Qua |
| Tải CSV qua liên kết giao diện | Qua |
| Dừng giám sát | Qua |
| Upload AVI mẫu, bắt đầu và dừng video | Qua |
| Không tràn ngang ở viewport mobile | Qua |
| JavaScript page errors trong phiên kiểm thử | 0 |

Ảnh `images/dashboard.png` và `images/mobile.png` được chụp từ ứng dụng thật trong phiên kiểm thử. Sự kiện trong ảnh là sự kiện tổng hợp; database kiểm thử không nằm trong ZIP phát hành.

## Chưa kiểm thử và giới hạn kết luận

- Chưa chạy trên máy Windows của người dùng; launcher Windows cần xác minh tại máy đích.
- Chưa có webcam, UAV, thiết bị capture hoặc RTSP thật để thử kết nối/mất tín hiệu.
- Chưa có `best.pt` nên chưa thực hiện train, inference YOLO hay đánh giá AI.
- Chưa kiểm tra âm thanh phát ra loa thật, GPU/CUDA, hiệu năng tải dài hạn hoặc video rất lớn.
- Chưa có metrics precision, recall, mAP, false alarms/hour trên video thực.

Kết luận: bản MVP đã qua các kiểm thử phần mềm nêu trên và có thể dùng làm nền phát triển. Không kết luận đã đủ tiêu chí nghiệm thu AI/UAV thật hoặc đủ điều kiện vận hành báo cháy thực tế.
