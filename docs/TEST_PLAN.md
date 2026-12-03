# Kế hoạch kiểm thử hệ thống FireWatch UAV

Tài liệu này mô tả ma trận kiểm thử tương ứng với **47 ca kiểm thử tự động** trong [`tests/test_system.py`](../tests/test_system.py) cùng kiểm thử trình duyệt và mô phỏng Gazebo Harmonic.

## 1. Nhóm Web, API, Lưu trữ SQLite & Bảo mật cục bộ

| TC | Nhóm chức năng | Thao tác / Kịch bản | Kỳ vọng | Ca `pytest` tương ứng |
|---|---|---|---|---|
| TC01 | Giao diện & Khung hình | `GET /`, `GET /api/frame`, `GET /api/status` | HTTP 200, JPEG hợp lệ, trạng thái `IDLE` | `test_http_home_and_frame` |
| TC02 | Vòng đời chạy / dừng | `POST /api/start`, đợi chạy rồi `POST /api/stop` | `running=True`, sau đó `state=STOPPED` | `test_start_stop` |
| TC03 | Cổng cảnh báo `AlarmGate` | Giả lập tia lửa chớp ngắn dưới ngưỡng thời gian `T` | Không tạo sự kiện (`MONITORING`/`SUSPECT`) | `test_short_flash_does_not_trigger` |
| TC04 | Khử trùng lặp & tái kích hoạt | Duy trì đủ `T`, giữ liên tục nhiều khung, rồi ngắt đủ `C` | Tạo 1 sự kiện mỗi đợt, hết `C` mới cho phép đợt mới | `test_gate_persistence_and_rearm` |
| TC05 | Upload video & kết thúc luồng | Upload AVI hợp lệ, chạy mode `file` đến EOF | Ghi nhận sự kiện, lưu snapshot, kết thúc ở `ENDED` | `test_uploaded_video_event_and_eof` |
| TC06 | Từ chối upload giả mạo | Gửi file rác mang đuôi `.mp4` | HTTP 400, không lưu tệp lỗi | `test_bad_upload` |
| TC07 | Xác thực cấu hình (9 biến thể) | Truyền `kind`/`mode`/`confirm`/`min_area` sai, traversal | HTTP 400 cho cả 9 đầu vào không hợp lệ | `test_invalid_config[data0..8]` |
| TC08 | Thiếu trọng số YOLO | Bắt đầu `mode=yolo` khi thư mục tạm chưa có `best.pt`/`onnx` | Báo `state=ERROR`, không tự rơi im lặng về `baseline` | `test_missing_ai_weights_reports_error` |
| TC09 | SQLite & Duyệt sự kiện | Ghi sự kiện, review `confirmed`/`false_alarm`, ghi chú | Dữ liệu bền vững qua lần mở store mới, 404 nếu sai ID | `test_store_persistence_and_review` |
| TC10 | Xuất CSV & Chống Formula Injection | Ghi chú bắt đầu bằng `=2+2` rồi gọi `GET /api/export` | CSV UTF-8 BOM thoát an toàn thành `'=2+2` | `test_csv_and_review` |
| TC11 | Bảo mật localhost & CSRF | Gửi `POST` thiếu header `X-Requested-With` hoặc sai Host/Origin | HTTP 403 trên tất cả truy cập ngoài cục bộ | `test_local_request_guard` |

## 2. Nhóm AI Phát hiện Lửa/Khói, Tracker & Giảm Báo Nhầm

| TC | Nhóm chức năng | Thao tác / Kịch bản | Kỳ vọng | Ca `pytest` tương ứng |
|---|---|---|---|---|
| TC12 | Bộ lọc màu nền (`baseline`) | Chạy `ColorDetector` trên ảnh tổng hợp có và không có lửa | Chỉ phát hiện khi vùng lửa đạt ngưỡng diện tích | `test_color_baseline` |
| TC13 | YOLO + ONNX DirectML + SAHI | Chạy `YoloDetector` (`best.onnx` + SAHI 2x2) trên các kịch bản tổng hợp | Phát hiện chuẩn, fallback an toàn khi cần | `test_yolo_hybrid_detector_comprehensive`, `test_yolo_sahi_and_onnx_backend_integration` |
| TC14 | Gộp box lửa lồng nhau | Hai box lửa lồng/gối nhau theo hai chiều | Gộp sạch thành 1 box đại diện | `test_dedup_fire_boxes_merges_nested_bidirectionally` |
| TC15 | Chặn xe/haze & bắt cháy điểm | Mồi vật thể xám/cam mờ vs ngọn lửa sáng cô lập (`spot_fire`) | Loại bỏ sương/xe mờ, bắt đúng điểm cháy cô lập | `test_yolo_emissive_roi_rejects_muted_vehicle_haze`, `test_yolo_strong_isolated_flame_catches_spot_fire_rejects_muted_haze` |
| TC16 | Theo dõi `ByteTracker` | Theo dõi mục tiêu qua các khung liên tiếp và mất khung ngắn | Giữ nguyên `track_id`, cứu ngưỡng thấp ổn định | `test_bytetracker_persistent_ids_and_low_conf_rescue`, `test_smoke_track_persistence_across_missed_frames` |
| TC17 | Phân tích nhấp nháy thời gian | So sánh vùng tĩnh với vùng lửa dao động trong `TemporalAnalyzer` | Phân biệt rõ độ lệch nhấp nháy cục bộ | `test_temporal_flicker_analyzer_distinguishes_static_vs_flicker` |
| TC18 | Khói độc lập & Bù cột khói | Khói cuồn cuộn không có lửa & cột khói phía trên đám cháy | Bắt được khói thực, lọc sạch nền trời trên cao | `test_independent_smoke_detection_without_fire`, `test_sky_region_filter_rejects_sky_keeps_billowing_smoke`, `test_plume_smoke_supplement_captures_column_without_sky` |
| TC19 | Chống báo nhầm thực địa | Chữ `H` vàng bãi đáp, cạnh lửa, màu da người và áo trắng | Không nhận nhầm bãi đáp `H`, người hoặc áo sáng là lửa/khói | `test_color_detector_rejects_yellow_helipad_marking`, `test_helipad_h_next_to_fire_not_detected_as_smoke`, `test_skin_tone_and_white_shirt_rejected_as_fire` |

## 3. Nhóm Camera Ảnh Nhiệt, Bản đồ GIS & Điều Phối UAV

| TC | Nhóm chức năng | Thao tác / Kịch bản | Kỳ vọng | Ca `pytest` tương ứng |
|---|---|---|---|---|
| TC20 | Hợp nhất RGB + Ảnh nhiệt | Kiểm tra nguồn nguội (`37°C`) vs điểm nóng `340°C` ban đêm | Loại vật thể nguội, cứu điểm nóng ban đêm | `test_thermal_fusion_veto_and_night_hotspot_rescue` |
| TC21 | Chống box ma lệch pha trên rừng xanh | Điểm nóng `381°C` lệch pha rơi vào tán cây xanh ban ngày (`strict_veto=False`) | Giữ lửa RGB có ID, không tạo box ma trên cây xanh, vẫn cứu qua khói/đêm | `test_live_stream_thermal_fusion_preserves_rgb_fire_no_misaligned_ghost` |
| TC22 | Đa chế độ xem camera | Chuyển `POST /api/view-mode` qua `rgb`/`thermal`/`fusion`/`split` | Trạng thái cập nhật, khung nhiệt DEMO báo đỉnh nhiệt độ | `test_view_mode_endpoint_and_demo_thermal` |
| TC23 | Chiếu tọa độ WGS84 & FOV | Tính toán chiếu tia mặt đất từ tọa độ UAV, độ cao và góc gimbal | Trả về `lat/lon`, khoảng cách và đa giác FOV hợp lệ | `test_geo_projection_fov_and_demo_telemetry` |
| TC24 | Phân tầng rủi ro 3 cấp | Đánh giá diện tích/số lượng vùng cháy qua `classify_fire_risk` | Trả về đúng Cấp 1 (`LOW`), Cấp 2 (`MEDIUM`), Cấp 3 (`HIGH`) | `test_classify_fire_risk_tiers` |
| TC25 | Lưu vết bản đồ GIS & Telemetry DEMO | Chạy DEMO xác nhận sinh `fire_pins`, kiểm tra `/api/map` & `/api/telemetry` | Ghim cháy lưu SQLite/CSV, `/api/telemetry` báo `simulated=True` khi chạy DEMO | `test_map_endpoints_geotagged_storage_and_csv` |
| TC26 | Hình học tiếp cận cận cảnh | Gọi `compute_inspection_standoff` với khoảng cách hợp lệ & quá giới hạn `>120 m` | Tính đúng điểm standoff, góc hướng về lửa; chặn nếu vượt `120 m` | `test_inspection_standoff_geometry_and_guardrails` |
| TC27 | Điều UAV soi cận cảnh & quay lại tuần tra | Gọi `POST /api/uav/inspect` rồi `POST /api/uav/resume` trong DEMO | UAV chuyển sang chế độ `INSPECT` rồi quay lại `PATROL` | `test_uav_inspect_and_resume_endpoints_and_demo_flight` |
| TC28 | Cầu nối MAVLink & Ảnh nhiệt lazy | Gửi lệnh `inspect`/`resume`/trạng thái và nạp `temp_c` vào `BridgeState` | Chuyển `PATROL` -> `ENROUTE` -> `INSPECTING`, dựng JPEG nhiệt hợp lệ | `test_uav_bridge_command_state` |

## 4. Nhóm Mô phỏng Gazebo 3D, Luồng Video & Giao diện HUD

| TC | Nhóm chức năng | Thao tác / Kịch bản | Kỳ vọng | Ca `pytest` tương ứng |
|---|---|---|---|---|
| TC29 | Luồng MJPEG & Đọc frame mới nhất | Đọc stream `/api/stream` và kiểm thử `_HttpMjpegGrabber` | Luôn lấy khung mới nhất, không dồn hàng đợi trễ | `test_mjpeg_stream_endpoint`, `test_http_mjpeg_grabber_reads_latest_frame` |
| TC30 | World 3D Gazebo & Gimbal | Kiểm tra 3 file SDF (`day`/`sunset`/`night`), mesh cây/núi và sensor nhiệt `L16` | Đầy đủ `gz-sim-thermal-system`, `gz-sim-thermal-sensor-system`, `/firewatch/thermal/image` | `test_gazebo_presets_and_procedural_meshes` |
| TC31 | Giao diện Inset Cockpit HUD | Kiểm tra thủ công/trình duyệt `1440x900` với bản đồ PiP và ngăn trượt Cài đặt/Nhật ký | Bố cục cách viền gọn trong `100vh`, không lỗi JS console/HTTP | Xác minh trực tiếp trên trình duyệt |

## Lưu ý phạm vi kết luận

- Kiểm thử tự động chạy trên dữ liệu tổng hợp và mô phỏng 3D giúp xác nhận **đúng logic phần mềm, độ ổn định API, khả năng bám vết và chống báo nhầm đã thiết kế**.
- Để đánh giá nghiệm thu khi triển khai trên UAV/camera nhiệt vật lý thực tế ngoài rừng, cần đo kiểm riêng trên phần cứng thật (FPS, độ trễ liên kết vô tuyến, sai số GPS/gimbal và mAP trên tập video thực địa).
