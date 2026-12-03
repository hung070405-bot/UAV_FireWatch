# Kết quả kiểm thử hệ thống FireWatch UAV

Cập nhật ngày 03/12/2026 trên phiên bản mới nhất gồm AI YOLO+ONNX DirectML, hợp nhất ảnh nhiệt RGB+Thermal, bản đồ GIS + điều phối UAV cận cảnh, mô phỏng Gazebo Harmonic qua `gz-transport`, và giao diện Web **Inset Cockpit HUD**.

## 1. Kiểm thử tự động (`pytest`)

- **Lệnh thực thi:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Kết quả:** **47 passed in 29.50s** (0 failed, 0 skipped)
- **Môi trường:** Windows 11, Python 3.14.3, `pytest 9.2.0`, `models/best.onnx` + ONNX Runtime (`DmlExecutionProvider`).

Các nhóm chức năng đã vượt qua 100% ca kiểm thử trong [`tests/test_system.py`](../tests/test_system.py):
- **Web, API, SQLite & Bảo mật:** trang chủ/khung hình, start/stop, 9 đầu vào cấu hình sai (`HTTP 400`), upload tệp giả (`HTTP 400`), phát hiện & kết thúc video (`ENDED`), bảo vệ `localhost`/`Origin`/`X-Requested-With` (`HTTP 403`), SQLite lưu bền + xuất CSV thoát công thức (`=2+2` -> `'=2+2`).
- **AI phát hiện & chống báo nhầm:** `ColorDetector`, `YoloDetector` (ONNX + SAHI 2×2), gộp box lửa lồng nhau, `ByteTracker` giữ ID và khói qua khung hình mất dấu, `TemporalAnalyzer` lọc vật thể tĩnh, lọc nền trời, từ chối chữ `H` bãi đáp, da người và áo trắng.
- **Hợp nhất ảnh nhiệt (`firewatch/thermal.py`):** veto vật thể lạnh (`strict_veto=True`), giữ lửa RGB tự tin và chặn box ma `381C` lệch pha trên tán cây xanh ban ngày (`strict_veto=False`), vẫn cứu hộ hotspot qua khói đặc ban ngày và ban đêm, cùng 4 chế độ xem (`/api/view-mode`).
- **GIS & Điều phối UAV:** chiếu tia WGS84 + đa giác FOV, phân tầng rủi ro 3 cấp, lưu ghim tọa độ vào `/api/map` & CSV, tính điểm dừng an toàn `compute_inspection_standoff` + giới hạn `120 m`, luồng `/api/uav/inspect` & `/api/uav/resume`, và `BridgeState` trên cầu nối UAV.

## 2. Đo hiệu năng & Mô phỏng WSL2 Gazebo Harmonic

- **Tốc độ `YoloDetector.detect()` trên Windows (ONNX DirectML — RTX 3050 Laptop GPU):**
  - Chuẩn khung hình Gazebo mới `768x432`: trung bình **23.83 ms/frame (42.0 FPS)**.
  - Khung hình `896x512`: trung bình **25.49 ms/frame (39.2 FPS)**.
- **Luồng `gz-transport` trong WSL2 Gazebo Harmonic (`forest_fire.sdf`):**
  - Đã thay thế H.264 `GstCameraPlugin` bằng đọc trực tiếp `gz-transport13` để đồng bộ RGB và ảnh nhiệt: xác nhận đồng thời `/firewatch/rgb/image` (`768x432`, `RGB_INT8`) và `/firewatch/thermal/image` (`128x72`, `L_INT16`) phát frame ổn định, không có lỗi plugin.

## 3. Kiểm thử giao diện Web (`Inset Cockpit HUD`)

- Kiểm tra tải trực tiếp các route `/`, `/static/style.css`, `/static/app.js` đều trả `HTTP 200`.
- Kiểm tra hiển thị trên trình duyệt ở kích thước desktop `1440x900` với chế độ **DEMO**: khởi động/dừng từ nút trên thanh HUD, thanh telemetry nổi, các nút `RGB / Ảnh nhiệt / Hợp nhất / Chia đôi`, bản đồ GIS PiP (lớp vệ tinh Esri + FOV UAV + ghim lửa), thẻ duyệt nhanh, và ngăn trượt Thiết lập/Nhật ký đóng mở bằng phím `Escape` hoạt động ổn định, không phát sinh lỗi console hay request thất bại.

## 4. Giới hạn & phần cần kiểm tra thêm ngoài thực địa

- Các chỉ số AI và định vị GPS trên tập test tự động chạy trên cảnh tổng hợp và thế giới mô phỏng Gazebo 3D; chưa thay thế việc đo `mAP` / tỷ lệ báo nhầm trên video bay thực tế ngoài rừng.
- Các thiết bị phần cứng thật (webcam USB ngoài trời, drone ArduPilot thực tế, radio telemetry và loa cảnh báo trên trình duyệt thật) cần kiểm tra thực nghiệm trực tiếp khi tích hợp bay thật.
