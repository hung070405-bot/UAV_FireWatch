# Kịch bản demo và giải thích

## Trình bày khoảng 5 phút

**0:00–0:40 — Bài toán:** “Nhóm xây dựng phần mềm nhận video từ camera UAV để hỗ trợ người vận hành phát hiện dấu hiệu cháy, xem minh chứng và xác nhận cảnh báo. Phần xử lý hiện chạy trên laptop.”

**0:40–1:10 — Kiến trúc:** “Video đi qua bộ phát hiện và bộ xác nhận theo thời gian. Khi dấu hiệu kéo dài đủ ngưỡng, hệ thống lưu ảnh và sự kiện vào SQLite. Trình duyệt hiển thị trạng thái và lịch sử.”

**1:10–2:10 — Chạy demo:** Chọn nguồn tổng hợp, màu sắc, T=1,5, C=3. Bật âm báo nếu muốn. Bắt đầu; chỉ rõ nhãn synthetic demo. Từ giây 5 có vùng màu, khoảng 6,5 giây đạt cảnh báo. “Bản này đang dùng lọc màu để kiểm tra quy trình, chưa phải AI xác định cháy.”

**2:10–3:00 — Xử lý sự kiện:** Mở ảnh, nhập “Đã kiểm tra trong cảnh demo”, xác nhận đúng. Thử báo nhầm với sự kiện khác. Giải thích đây là kết luận của người vận hành, không làm mất ảnh hoặc dừng engine.

**3:00–3:40 — Dữ liệu:** Xuất CSV, chỉ thời gian UTC, mốc video, mode, score và review. Dừng, chạy lại server để chứng minh dữ liệu còn tồn tại nếu thời gian cho phép.

**3:40–4:20 — Video và lỗi:** Tải `data/demo_synthetic.avi`, bắt đầu và dừng. Nếu cần minh họa lỗi: chọn YOLO khi chưa có trọng số, chỉ thông báo thiếu best.pt.

**4:20–5:00 — Hướng phát triển:** “Bước tiếp theo là huấn luyện fire/smoke, đánh giá trên video UAV chưa dùng train và tích hợp đường truyền thiết bị thật. Nhóm chưa công bố độ chính xác khi chưa có phép đo.”

## Giải thích code dễ nhớ

1. `app.py`: nhận yêu cầu từ giao diện, kiểm tra đầu vào và gọi engine.
2. `engine.py`: giống vòng lặp đọc cảm biến: lấy ảnh → xử lý → cập nhật trạng thái → lưu nếu có sự kiện mới.
3. `detector.py`: nhận ảnh, trả danh sách nhãn + điểm + khung tọa độ. ColorDetector và YoloDetector dùng cùng dạng đầu ra.
4. `AlarmGate`: tương tự bộ chống nhiễu theo thời gian; một khung nghi vấn chưa đủ tạo cảnh báo.
5. `storage.py`: ghi/đọc SQLite, tách khỏi xử lý ảnh.
6. `app.js`: cập nhật giao diện và gửi nút bấm về API.

## Câu hỏi thầy có thể hỏi

**Vì sao dùng UAV?** Góc quan sát từ trên cao hỗ trợ khảo sát khu vực khó tiếp cận. Hiệu quả phụ thuộc thiết bị, tầm nhìn và đường truyền; phần mềm không tự bay.

**Vì sao không xử lý trên UAV?** Prototype xử lý trên laptop giúp triển khai và debug dễ hơn. Xử lý onboard cần máy tính nhúng, giới hạn điện năng và thiết kế triển khai khác.

**Có phải thấy màu đỏ là có cháy?** Không. Lọc màu chỉ là baseline, có nhiều vật gây nhầm. Bản AI cần học từ dữ liệu, đánh giá độc lập và vẫn có thể sai.

**Tại sao cần thời gian xác nhận?** Hạn chế cảnh báo do dấu hiệu thoáng qua. Tăng T giảm một số báo nhầm nhưng làm cảnh báo chậm hơn và có thể bỏ sót dấu hiệu ngắn.

**Đã phát hiện khói chưa?** Baseline không phát hiện khói. Adapter YOLO hỗ trợ lớp smoke nếu có mô hình đã huấn luyện; bản giao chưa kèm mô hình đó.

**Tại sao không báo “an toàn”?** Không phát hiện không có nghĩa là không cháy; có thể bị che, thiếu sáng hoặc mất nguồn. UI dùng “Đang giám sát” và báo lỗi khi nguồn hỏng.

**Score là gì?** Ở baseline là tỷ lệ diện tích, ở YOLO là điểm mô hình. Không gọi score là xác suất hiện trường đang cháy.

**Đã đủ để nộp chưa?** Có bộ khung và bản chạy thử phục vụ phát triển. Muốn kết luận đủ phải đối chiếu yêu cầu thầy; nếu bắt buộc AI/UAV thật thì cần hoàn thiện và kiểm thử hai phần đó.
