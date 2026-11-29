# Đặc tả yêu cầu và thiết kế hệ thống

Phiên bản 1.0, ngày 03/10/2026. Phạm vi: một người vận hành trên laptop, một nguồn video tại một thời điểm. Các chức năng tương lai không được tính là đã triển khai.

## Yêu cầu chức năng

| ID | Yêu cầu | Điều kiện nghiệm thu |
|---|---|---|
| FR01 | Chọn nguồn demo/video/camera/stream | Chọn đúng nguồn; video không hợp lệ bị từ chối |
| FR02 | Bắt đầu và dừng xử lý | Trạng thái thay đổi, không tạo hai worker chạy song song |
| FR03 | Hiển thị khung hình, vùng nghi vấn, FPS | Khung cập nhật; nhãn đúng chế độ |
| FR04 | Cấu hình ngưỡng | Giá trị ngoài khoảng, NaN, nguồn sai bị từ chối |
| FR05 | Xác nhận theo thời gian | Chỉ tạo cảnh báo khi dấu hiệu liên tục đủ T giây |
| FR06 | Chống trùng theo đợt | Không tạo liên tiếp nhiều sự kiện khi dấu hiệu còn tồn tại |
| FR07 | Lưu minh chứng | Sự kiện có ảnh, thời gian UTC, mốc video, nguồn, mode, score |
| FR08 | Xác nhận đúng hoặc báo nhầm | Trạng thái và ghi chú lưu được sau khởi động lại |
| FR09 | Xem lịch sử và xuất CSV | Danh sách mới nhất, CSV có UTF-8 BOM để mở bằng Excel |
| FR10 | Báo lỗi mất nguồn/mô hình | ERROR rõ ràng, không hiển thị trạng thái an toàn giả |
| FR11 | Âm báo tùy chọn | Browser phát âm khi có sự kiện mới và người dùng đã bật |
| FR12 | Adapter mô hình AI | Chỉ nhận model detection có lớp fire/smoke; thiếu model phải báo lỗi |

## Yêu cầu phi chức năng

| ID | Yêu cầu | Cách đánh giá |
|---|---|---|
| NFR01 | Dễ cài trên laptop | README, launcher Windows, không cần Node.js |
| NFR02 | Dễ hiểu và bảo trì | Phân mô-đun source/detector/gate/store/UI |
| NFR03 | Tái lập | Có synthetic demo và test tự động |
| NFR04 | Hiệu năng đo được | Hiển thị FPS; đo lại trên máy thật, chưa cam kết FPS AI |
| NFR05 | Bảo vệ ứng dụng cục bộ | Bind loopback, kiểm tra Host/Origin, không mở CORS |
| NFR06 | Bảo toàn dữ liệu | SQLite transaction; sự kiện và review tồn tại trên đĩa |
| NFR07 | Không đánh đồng demo và AI | Mode ghi ở UI, DB, tài liệu và ảnh demo |

Ảnh và bản ghi DB chưa nằm trong một transaction chung: sự cố giữa hai thao tác có thể để lại ảnh mồ côi; bản nâng cấp cần quy trình dọn ảnh và kiểm tra toàn vẹn. MVP chưa có tài khoản, phân quyền, audit trail hay retention tự động.

## Use case

| UC | Tác nhân | Luồng chính | Ngoại lệ |
|---|---|---|---|
| UC01 Giám sát | Người vận hành | Chọn nguồn → cấu hình → bắt đầu → theo dõi | Video hỏng, mất camera, thiếu model |
| UC02 Xử lý cảnh báo | Người vận hành | Nhận cảnh báo → mở ảnh → ghi chú → xác nhận | ID không tồn tại |
| UC03 Tra cứu | Người vận hành | Xem sự kiện gần nhất → mở ảnh / tải CSV | Chưa có dữ liệu |
| UC04 Cấu hình AI | Người kỹ thuật | Chuẩn bị best.pt → chọn YOLO → bắt đầu | Sai task, không có lớp fire/smoke |

UC01 tiền điều kiện: server đã chạy; với video, upload thành công; với YOLO, có mô hình đã huấn luyện. Hậu điều kiện: chỉ một worker xử lý nguồn hoặc trạng thái ERROR kèm lý do.

UC02 tiền điều kiện: có sự kiện. Hậu điều kiện: lưu review, note, reviewed_at. Xác nhận không dừng giám sát và không xóa ảnh. Bản ghi có thể được xác nhận lại; chỉ lưu kết quả cuối, chưa lưu lịch sử thay đổi.

## Kiến trúc

```mermaid
flowchart TD
  S["Nguồn video hoặc camera"] --> E["Engine đọc khung hình"]
  E --> D["Detector màu hoặc YOLO"]
  D --> G["AlarmGate xác nhận thời gian"]
  G --> DB["SQLite và ảnh minh chứng"]
  E --> API["Flask API cục bộ"]
  DB --> API
  API --> UI["Dashboard trình duyệt"]
  UI -->|"Cấu hình và review"| API
```

UI gọi `/api/status` khoảng 800 ms và lấy JPEG khoảng 160 ms sau lần tải trước. Worker vẫn xử lý khi người dùng không mở tab; âm báo chỉ phát khi có tab đang hoạt động.

## Luồng tạo và xác nhận cảnh báo

```mermaid
sequenceDiagram
  actor O as Người vận hành
  participant A as API
  participant E as Engine
  participant D as Detector và Gate
  participant S as Kho sự kiện
  O->>A: Chọn nguồn và bắt đầu
  A->>E: Tạo một worker
  loop Mỗi khung hình
    E->>D: Ảnh và mốc thời gian
    D-->>E: Vùng nghi vấn và trạng thái
    alt Đợt mới đã đủ thời gian
      E->>S: Lưu ảnh và sự kiện
    end
  end
  O->>A: Lấy trạng thái và lịch sử
  A->>S: Đọc sự kiện mới nhất
  S-->>O: Ảnh và nội dung cảnh báo
  O->>A: Xác nhận hoặc báo nhầm
  A->>S: Lưu kết quả và ghi chú
```

## Máy trạng thái

```mermaid
stateDiagram-v2
  [*] --> IDLE
  IDLE --> CONNECTING: Bắt đầu
  CONNECTING --> MONITORING: Đọc được nguồn
  CONNECTING --> ERROR: Không mở được nguồn
  MONITORING --> SUSPECT: Có vùng nghi vấn
  SUSPECT --> MONITORING: Dấu hiệu gián đoạn
  SUSPECT --> ALERT: Liên tục đủ T giây
  ALERT --> MONITORING: Không còn dấu hiệu đủ C giây
  MONITORING --> STOPPED: Người dùng dừng
  SUSPECT --> STOPPED: Người dùng dừng
  ALERT --> STOPPED: Người dùng dừng
  MONITORING --> ENDED: Hết tệp
  SUSPECT --> ENDED: Hết tệp
  ALERT --> ENDED: Hết tệp
  MONITORING --> ERROR: Mất nguồn hoặc lỗi xử lý
  SUSPECT --> ERROR: Mất nguồn hoặc lỗi xử lý
  ALERT --> ERROR: Mất nguồn hoặc lỗi xử lý
  STOPPED --> CONNECTING: Bắt đầu lại
  ENDED --> CONNECTING: Chọn nguồn và bắt đầu
  ERROR --> CONNECTING: Kết nối lại
```

Đây là trạng thái phiên xử lý. `MONITORING` chỉ có nghĩa chưa đủ điều kiện cảnh báo, không khẳng định hiện trường an toàn. Trạng thái sự kiện `new/confirmed/false_alarm` là khái niệm độc lập. Hệ thống có thể dừng trong khi lịch sử vẫn còn sự kiện chưa xác nhận. Người dùng cũng có thể khởi động lại nguồn từ bất kỳ trạng thái nào; engine dừng worker cũ trước.

## Logic cảnh báo

- Tham số mặc định: T = 1,5 giây xác nhận, C = 3 giây hết dấu hiệu.
- Khung có ít nhất một detection: bắt đầu/tiếp tục bộ đếm T.
- Một khung không có detection trước khi đủ T: reset bộ đếm.
- Đủ T: chuyển ALERT và lưu đúng một sự kiện của đợt.
- Khi ALERT, chỉ rời trạng thái nếu không thấy dấu hiệu liên tục đủ C.
- Đợt sau khi đã trở lại MONITORING có thể tạo sự kiện mới.
- Bản này xét “có detection trong toàn ảnh”, không theo một đối tượng cụ thể. Hai đối tượng xuất hiện luân phiên vẫn có thể duy trì bộ đếm; muốn ràng buộc cùng vị trí cần tracking/IoU.

## Dữ liệu thực tế trong MVP

Chỉ có **một bảng `events`**. Không vẽ thêm bảng chưa được triển khai để tránh sai khác giữa tài liệu và code.

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| id | INTEGER PK | Mã tăng tự động |
| created_at | TEXT | Thời gian tạo trên máy chủ, UTC ISO 8601 |
| source | TEXT | Nhãn nguồn; không lưu URL có mật khẩu |
| mode | TEXT | baseline hoặc yolo |
| labels | TEXT | Các nhãn trong khung xác nhận |
| score | REAL | Baseline: tỷ lệ diện tích lớn nhất; YOLO: score lớn nhất |
| media_seconds | REAL | Mốc trên video hoặc thời gian phiên camera |
| snapshot | TEXT | Tên ảnh JPEG ngẫu nhiên |
| review | TEXT | new, confirmed, false_alarm |
| note | TEXT | Ghi chú, tối đa 1000 ký tự |
| reviewed_at | TEXT nullable | Mốc cập nhật review |

`created_at` và `media_seconds` khác nhau: video quay hôm trước vẫn có thời gian xử lý hôm nay. Giao diện đổi created_at sang múi giờ trình duyệt; CSV giữ UTC.

## API

| Method | Endpoint | Nội dung |
|---|---|---|
| GET | `/` | Giao diện |
| GET | `/api/status` | Trạng thái engine |
| GET | `/api/frame` | JPEG mới nhất, no-store |
| POST | `/api/upload` | multipart video → file_id |
| POST | `/api/start` | kind, mode, source và ngưỡng |
| POST | `/api/stop` | Dừng worker |
| GET | `/api/events` | Tối đa 200 bản ghi |
| POST | `/api/events/<id>/review` | review và note |
| GET | `/snapshots/<name>` | Ảnh minh chứng |
| GET | `/api/export` | CSV |

POST yêu cầu header `X-Requested-With: FireWatch`. Đây là biện pháp giảm request từ trang ngoài, không phải cơ chế đăng nhập.

## Mở rộng thiết kế sau MVP

Khi có yêu cầu nhiều nguồn, bổ sung bảng `sources`, `monitoring_sessions`, `detections`, `event_reviews`, `users`; thêm foreign key, migration và role. Tách dịch vụ suy luận khi khối lượng thực sự cần. Không cần đưa các bảng này vào bản đầu chỉ để làm sơ đồ phức tạp.
