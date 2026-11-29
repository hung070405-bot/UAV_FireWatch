# Kế hoạch kiểm thử

## Ma trận kiểm thử

| TC | Yêu cầu | Thao tác | Kỳ vọng |
|---|---|---|---|
| 01 | FR01,03 | Mở trang | Có giao diện, ảnh chờ, IDLE |
| 02 | FR01,02 | Bắt đầu demo | MONITORING, FPS cập nhật |
| 03 | FR05 | Dấu hiệu ít hơn T | Không tạo sự kiện |
| 04 | FR05 | Dấu hiệu liên tục đủ T | ALERT và một sự kiện |
| 05 | FR06 | Giữ dấu hiệu nhiều khung | Không tạo trùng |
| 06 | FR06 | Mất dấu hiệu đủ C rồi xuất hiện đủ T | Sự kiện mới |
| 07 | FR08 | Xác nhận và ghi chú | SQLite lưu review, note |
| 08 | FR09 | Xuất CSV, ghi chú bắt đầu bằng = | CSV UTF-8, ghi chú không biến thành công thức |
| 09 | FR01 | Upload AVI hợp lệ và phát hết | Có khung hình, ENDED |
| 10 | FR01 | Upload nội dung giả .mp4 | HTTP 400, không giữ tệp lỗi |
| 11 | FR04 | Nhập NaN, số ngoài khoảng, nguồn sai | HTTP 400 |
| 12 | FR12 | Chọn YOLO khi không có best.pt | ERROR, không tự dùng baseline |
| 13 | FR02 | Dừng trong lúc chạy | STOPPED, worker ngừng |
| 14 | NFR06 | Mở lại store | Sự kiện và review còn tồn tại |
| 15 | NFR05 | POST thiếu header hoặc Origin ngoài | HTTP 403 |
| 16 | FR01,10 | Rút webcam / ngắt RTSP | ERROR; cần thử với thiết bị thực |
| 17 | FR12 | Model có lớp fire/smoke, test video thật | Đánh giá detection; chưa có checkpoint để thử |
| 18 | FR11 | Bật âm thanh rồi có sự kiện mới | Âm báo ở browser; kiểm tra loa máy thật |

Kiểm thử tự động chạy trên dữ liệu tổng hợp xác nhận tính đúng của phần mềm; không xác nhận độ chính xác AI hoặc khả năng bảo vệ hiện trường. Phân biệt rõ kết quả test tự động, test trình duyệt, test phần cứng và test mô hình.

## Nghiệm thu đề xuất

- Tất cả FR mức MVP có kịch bản chạy được và lỗi rõ ràng.
- Thử đủ luồng demo, video, lưu ảnh, xác nhận, restart và CSV.
- Không có số liệu precision/recall giả; model card bắt buộc nếu trình bày AI.
- Thành viên giải thích được sự khác nhau giữa detection, alert và review.
- Xác minh riêng camera/RTSP, FPS và độ trễ trên máy nộp bài.
