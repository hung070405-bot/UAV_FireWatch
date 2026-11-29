# Định hướng dự án

## Mục tiêu và cách tiếp cận

Tên theo phân công: **Phần mềm phát hiện báo cháy dùng camera UAV**.

Xây dựng hệ thống hỗ trợ người vận hành giám sát video từ UAV, phát hiện dấu hiệu lửa hoặc khói, kiểm tra cảnh báo và tra cứu lịch sử. Giai đoạn đầu xử lý trên laptop để giảm độ phức tạp phần cứng. Không giả định đã có UAV hoặc dữ liệu huấn luyện vì người dùng chưa cung cấp.

Đối với môn Công nghệ phần mềm, sản phẩm cần thể hiện đầy đủ chu trình: khảo sát yêu cầu → đặc tả → thiết kế → lập trình → kiểm thử → quản lý phiên bản → trình diễn. AI là một thành phần của hệ thống; không thay thế việc xây dựng nghiệp vụ và kiểm thử phần mềm.

## Người sử dụng

- Người vận hành: chọn nguồn, giám sát, kiểm tra ảnh và xác nhận cảnh báo.
- Người phụ trách kỹ thuật: cấu hình ngưỡng, chuẩn bị mô hình, kiểm tra thiết bị và dữ liệu.
- Giảng viên: kiểm tra yêu cầu, bản thiết kế, cách nhóm phân chia và bằng chứng kiểm thử.

Hai vai trò đầu là vai trò nghiệp vụ; MVP chưa có tài khoản hay phân quyền kỹ thuật.

## Công nghệ được chọn

| Thành phần | Công nghệ | Lý do |
|---|---|---|
| Xử lý ảnh | Python + OpenCV | Đọc video, xử lý màu, vẽ khung |
| AI tùy chọn | Ultralytics YOLO | Có giao diện train/predict cho bộ dữ liệu tùy chỉnh |
| Dịch vụ cục bộ | Flask | Ít lớp, dễ giải thích và kiểm thử |
| Giao diện | HTML/CSS/JavaScript | Không cần build frontend hoặc Node.js để chạy |
| Dữ liệu | SQLite và tệp JPEG | Dễ triển khai trên một laptop |
| Kiểm thử | pytest, trình duyệt | Kiểm tra logic và thao tác người dùng |

Đây là kiến trúc monolith có chia mô-đun, phù hợp nhóm sinh viên. Chưa cần microservices, cloud hoặc ứng dụng mobile.

## Các mức hoàn thành

**Mức 1 — bản mẫu đã xây dựng:** demo/video → vùng nghi vấn → cảnh báo → ảnh minh chứng → xác nhận → lịch sử/CSV. Có bộ lọc màu để kiểm thử đường đi dữ liệu.

**Mức 2 — mục tiêu bản nộp có AI:** nhóm chuẩn bị dữ liệu lửa/khói, huấn luyện, đưa best.pt vào ứng dụng, đánh giá trên video chưa dùng huấn luyện và ghi rõ false positives/false negatives. Mô hình chưa được huấn luyện trong gói bàn giao này.

**Mức 3 — tích hợp UAV thật:** xác minh đường truyền hình, thử mất kết nối và đo độ trễ đầu-cuối. Chỉ làm khi thầy yêu cầu và có phần cứng.

**Mở rộng sau:** object tracking, nhiều UAV, tài khoản, phân quyền, bản đồ, lịch sử chỉnh sửa, âm báo lặp, thông báo ngoài hệ thống, camera nhiệt. GPS cần thiết kế định vị riêng.

## Kế hoạch 6 tuần gợi ý

| Tuần | Kết quả cần bàn giao | Điều kiện hoàn thành |
|---|---|---|
| 1 | Khảo sát, SRS, phạm vi, use case | Thầy/nhóm xác nhận video hay UAV thật, có yêu cầu AI không |
| 2 | Thiết kế UI, mô-đun, DB, prototype | Chạy demo và tạo sự kiện được |
| 3 | Upload, video, xác nhận, export, kiểm thử | Các luồng chính và lỗi đầu vào hoạt động |
| 4 | Dữ liệu, train và validation AI | Có checkpoint và model card với nguồn dữ liệu |
| 5 | Test độc lập, UAV/capture nếu có | Có bảng precision/recall và thử mất nguồn |
| 6 | Sửa lỗi, báo cáo, slide, video demo | Mỗi thành viên giải thích được phần mình làm |

Nếu chỉ có 3–4 tuần: gộp tuần 1–2, tuần 3–4; ưu tiên một nguồn video và một mô hình được đánh giá thay vì nhiều tính năng phụ.

## Phân công mẫu cho 4 thành viên

| Người | Trách nhiệm chính | Sản phẩm |
|---|---|---|
| A | Phân tích yêu cầu, use case, quản lý tiến độ | SRS, sơ đồ, backlog, báo cáo |
| B | Video, detector, chuẩn bị/đánh giá AI | Engine, best.pt, model card, số liệu |
| C | Giao diện, API, trạng thái và xác nhận | Dashboard, form, luồng sử dụng |
| D | SQLite, export, kiểm thử và đóng gói | DB, test suite, test report, hướng dẫn |

Review chéo theo cặp A–C và B–D. Tất cả thành viên chạy demo và biết mô tả các giới hạn. Nếu nhóm ít người, gộp A với C, B với D.

## Backlog ưu tiên

| ID | Công việc | Ưu tiên | Tình trạng trong bản này |
|---|---|---|---|
| B01 | Demo và nguồn video | P0 | Đã có |
| B02 | Cảnh báo có thời gian xác nhận | P0 | Đã có |
| B03 | Ảnh, lịch sử, người dùng xác nhận | P0 | Đã có |
| B04 | Kiểm thử, hướng dẫn, báo lỗi nguồn | P0 | Đã có, xem kết quả |
| B05 | Thu thập và gán nhãn dữ liệu UAV | P0 cho bản AI | Chưa có dữ liệu thực |
| B06 | Train, đánh giá độc lập và model card | P0 cho bản AI | Có script, chưa chạy train |
| B07 | Thử camera/RTSP trên thiết bị thật | P1 | Có adapter, chưa thử |
| B08 | Gán vị trí mục tiêu lên bản đồ | P2 | Chưa triển khai |

## Rủi ro và cách xử lý

| Rủi ro | Tác động | Hành động |
|---|---|---|
| Không có UAV | Không demo luồng thật | Xin thầy cho phép video quay sẵn |
| Dataset không giống góc nhìn từ trên cao | AI kém khi chuyển sang UAV | Bổ sung video UAV và test độc lập |
| Ánh sáng, hoàng hôn, áo cam | Báo nhầm | Dữ liệu negative, đánh giá FP/giờ, người xác nhận |
| Đám cháy nhỏ, bị che, khói mỏng | Bỏ sót | Test theo kích thước, khoảng cách; thử độ phân giải |
| Máy không có GPU | Train chậm | Train trên tài nguyên được cấp; chạy suy luận CPU nếu đạt yêu cầu |
| Mất video | Không giám sát được | Trạng thái ERROR, người vận hành kết nối lại |
| Thay đổi yêu cầu muộn | Không kịp nghiệm thu | Chốt tiêu chí và quản lý change request |

## Các câu cần hỏi thầy sớm

1. Bắt buộc có UAV thật hay cho phép mô phỏng bằng video?
2. Bắt buộc AI phát hiện cả lửa và khói hay chỉ yêu cầu chức năng phần mềm?
3. Hồ sơ cần SRS, UML, ERD, test report, slide ở định dạng nào?
4. Thời hạn, số thành viên và tiêu chí chấm điểm cụ thể?

Chưa có thông tin này nên kế hoạch trên là đề xuất, không khẳng định đã đủ mọi yêu cầu của giảng viên.
