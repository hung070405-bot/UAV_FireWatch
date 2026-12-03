# FireWatch UAV — Hệ thống Giám sát & Phát hiện Cháy rừng từ UAV

Hệ thống phần mềm phát hiện cháy rừng và khói theo thời gian thực từ camera UAV, kết hợp **AI Hybrid YOLOv8/v11 (ONNX DirectML/CUDA/OpenVINO/CPU) + Đa đặc trưng CV**, theo dõi đa mục tiêu **ByteTrack**, chiếu tọa độ địa lý **WGS84** lên bản đồ tác chiến **Leaflet GIS**, lưu nhật ký **SQLite** kèm ảnh minh chứng và hỗ trợ mô phỏng 3D **Gazebo Harmonic + ArduPilot SITL**.

<p align="center">
  <img src="docs/images/high_level_system_overview.png" alt="Tổng quan hệ thống FireWatch UAV" width="90%">
</p>

<p align="center">
  <img src="docs/images/dashboard.png" alt="Giao diện bảng điều khiển tác chiến FireWatch UAV" width="90%">
</p>

---

## Mục lục

- [Tính năng chính](#tính-năng-chính)
- [Kiến trúc & Cấu trúc thư mục](#kiến-trúc--cấu-trúc-thư-mục)
- [Sơ đồ UML thiết kế hệ thống](#sơ-đồ-uml-thiết-kế-hệ-thống)
- [Yêu cầu hệ thống & Cài đặt](#yêu-cầu-hệ-thống--cài-đặt)
- [Chạy ứng dụng Web Console](#chạy-ứng-dụng-web-console)
- [Mô phỏng 3D Gazebo Harmonic + ArduPilot SITL](#mô-phỏng-3d-gazebo-harmonic--ardupilot-sitl)
- [REST API & Cơ sở dữ liệu](#rest-api--cơ-sở-dữ-liệu)
- [Kiểm thử tự động](#kiểm-thử-tự-động)
- [Bảo mật, Giới hạn & Tài liệu liên quan](#bảo-mật-giới-hạn--tài-liệu-liên-quan)

---

## Tính năng chính

| Nhóm chức năng | Mô tả chi tiết |
|---|---|
| **Nhận diện AI Hybrid (YOLO + CV)** | Suy luận `models/best.onnx` qua ONNX Runtime (`GPU DirectML`, `GPU CUDA`, `OpenVINO`, `ONNX CPU`) hoặc fallback `.pt` (Ultralytics), đã fine-tune thêm tập hard-negative chống báo nhầm bãi đáp `H`, người/áo sáng. Hỗ trợ **SAHI 2×2**, bù đốm lửa nhiệt, cột khói và lọc bề mặt nhân tạo (`_is_structured_hard_surface`, `_is_skin_or_muted_warm`). |
| **Camera Ảnh nhiệt (RGB + Thermal Fusion)** | Kết hợp cảm biến ảnh nhiệt `L16` trên Gazebo (`firewatch/thermal.py`): loại báo cháy giả nguồn nguội (**Thermal Veto** `< 65°C`), cứu điểm nóng xuyên khói/ban đêm (`>= 165°C`), gắn nhiệt độ đỉnh (`°C`) và chuyển trực tiếp 4 chế độ xem **RGB · Ảnh nhiệt · Hợp nhất · Chia đôi**. |
| **Bộ phát hiện Đa đặc trưng CPU** | `ColorDetector` kết hợp không gian màu `HSV` + `YCrCb`, tương phản nhiệt cục bộ, ngưỡng trễ (Hysteresis), lọc nhiễu tĩnh bằng nhấp nháy ngọn lửa (`TemporalAnalyzer`) và nhận diện cột khói xám không cần GPU. |
| **Theo dõi đa mục tiêu ByteTrack** | Gán ID bền vững (`FIRE #id`, `SMOKE #id`), giải cứu ngưỡng thấp Stage-2, bù chuyển động camera toàn cục và giữ nhịp dấu vết ngắn hạn khi khói/lửa chập chờn qua vài khung hình (`coast_frames`, `smoke_coast_frames`). |
| **Cổng cảnh báo & Phân tầng rủi ro** | `AlarmGate` lọc nhiễu tức thời theo thời gian xác nhận (`MONITORING` → `SUSPECT` → `ALERT`), phân tầng rủi ro `LOW` / `MEDIUM` / `HIGH` và phát âm báo trên trình duyệt khi bật tùy chọn. |
| **Bản đồ tác chiến GIS & Điều phối UAV** | Chiếu tia camera pinhole xuống mặt đất (`firewatch/geo.py`), hiển thị vị trí UAV, vùng phủ FOV và ghim cháy trên Leaflet; cho phép bấm trực tiếp vào ghim cháy để **Điều UAV tới kiểm tra cận cảnh** (tính điểm đứng ngắm standoff, xoay mũi & chúc gimbal, bảo vệ geofence `120 m`, trần cao `12–35 m`) hoặc **Quay lại tuần tra**. |
| **Nhật ký SQLite & Xuất báo cáo** | Lưu sự kiện vào `data/events.db`, chụp ảnh bằng chứng vào `data/snapshots/`, hỗ trợ điều phối viên xác nhận **Đúng** / **Báo nhầm**, ghi chú tối đa 1000 ký tự và xuất file CSV an toàn công thức Excel. |
| **Đa nguồn video đầu vào** | Hỗ trợ **Cảnh tổng hợp DEMO**, **Tải video** (`MP4`, `AVI`, `MOV`, `MKV` tối đa 300 MB), **Camera USB** và **Luồng RTSP / HTTP(S) MJPEG** từ UAV thật hoặc Gazebo bridge. |
| **Mô phỏng 3D Gazebo Harmonic** | Sinh địa hình đồi núi Tây Nguyên (`14.160000, 108.000000`), lưới 3D hữu cơ & texture PBR (`day` / `sunset` / `night`), plugin OGRE2 `FireWatchParticleFix` khử lỗi cắt chiều sâu hạt khói, kết hợp ArduPilot SITL bay tuần tra tự động. |

---

## Kiến trúc & Cấu trúc thư mục

```text
UAV_FireWatch/
├── app.py                        # Flask server cục bộ (127.0.0.1:5000), REST API & luồng MJPEG
├── start_windows.bat             # Script khởi chạy nhanh trên Windows (tạo .venv & chạy app.py)
├── requirements.txt              # Thư viện lõi (Flask, NumPy, OpenCV headless)
├── requirements-ai.txt           # Thư viện AI tùy chọn (Ultralytics, ONNX, ONNX Runtime)
├── firewatch/
│   ├── detector.py               # ColorDetector, YoloDetector (ONNX/SAHI/Plume), lọc da người & bề mặt H, AlarmGate
│   ├── thermal.py                # Hợp nhất RGB + Thermal IR (Veto/Boost/Hotspot Rescue) & dựng 4 chế độ xem
│   ├── tracker.py                # ByteTracker (ID bền vững + giữ nhịp khói) & TemporalAnalyzer
│   ├── engine.py                 # Vòng lặp xử lý khung hình, snapshot, điều phối bay kiểm tra & map
│   ├── geo.py                    # Phép chiếu WGS84, tính điểm đứng ngắm standoff + geofence & phân cấp rủi ro
│   ├── storage.py                # Tầng lưu trữ SQLite (data/events.db)
│   └── demo.py                   # Bộ sinh cảnh & bản đồ nhiệt tổng hợp phục vụ demo không cần phần cứng
├── sim/
│   ├── generate_forest_world.py  # Sinh mesh 3D, texture PBR, thermal cores & 3 world SDF (day/sunset/night)
│   ├── run_sim.sh                # Khởi chạy Gazebo Harmonic + uav_bridge + ArduPilot SITL + tuần tra
│   ├── uav_bridge.py             # Cầu nối GStreamer RGB + Gazebo Thermal (/thermal.mjpg, /thermal_raw.png), Telemetry & hàng đợi lệnh (:8765)
│   ├── patrol_mission.py         # Tuần tra tự động & ngắt tuyến bay kiểm tra cận cảnh qua MAVLink
│   ├── plugins/
│   │   └── FireWatchParticleFix.cc  # Plugin C++ OGRE2 tắt depth_write trên particle emitter
│   ├── models/                   # Mô hình 3D gimbal tích hợp cả camera RGB + cảm biến ảnh nhiệt L16
│   └── worlds/                   # World SDF (forest_fire*.sdf), meshes/ và textures/
├── models/                       # Trọng số AI (best.onnx, best.pt, best_openvino_model/)
├── scripts/                      # Tiện ích prepare_hard_neg_dataset, train, evaluate, export ONNX, check UI
├── templates/ & static/          # Giao diện Inset Cockpit HUD (Leaflet GIS PiP, ngăn trượt, fonts)
├── docs/                         # Tài liệu SRS, kế hoạch kiểm thử, kịch bản demo & sơ đồ UML (docs/uml/)
└── tests/
    └── test_system.py            # Bộ kiểm thử đơn vị và tích hợp (47 ca kiểm thử pytest)
```

---

## Sơ đồ UML thiết kế hệ thống

Bộ 10 sơ đồ UML 2.5 đối chiếu trực tiếp với mã nguồn hiện tại — tệp nguồn chỉnh sửa tại [`docs/uml/UAV_FireWatch_UML_good.drawio`](docs/uml/UAV_FireWatch_UML_good.drawio).

### 1. Biểu đồ Ca sử dụng (Use Case)

<p align="center">
  <img src="docs/uml/01_UC1.png" alt="UC1 · Vận hành phiên giám sát & Bản đồ tác chiến" width="92%">
</p>
<p align="center">
  <img src="docs/uml/02_UC2.png" alt="UC2 · Khai thác nhật ký cảnh báo & Hậu kiểm sự kiện" width="92%">
</p>

### 2. Biểu đồ Hoạt động (Activity)

<p align="center">
  <img src="docs/uml/03_AD1.png" alt="AD1 · Quy trình tiếp nhận & kiểm tra tệp video (POST /api/upload)" width="92%">
</p>
<p align="center">
  <img src="docs/uml/04_AD2.png" alt="AD2 · Luồng xử lý một khung hình trong Engine._run()" width="92%">
</p>

### 3. Biểu đồ Tuần tự (Sequence)

<p align="center">
  <img src="docs/uml/05_SQ1.png" alt="SQ1 · Tuần tự tạo cảnh báo & lưu sự kiện mới" width="92%">
</p>
<p align="center">
  <img src="docs/uml/06_SQ2.png" alt="SQ2 · Lưu kết quả đánh giá sự kiện & làm mới nhật ký" width="92%">
</p>

### 4. Biểu đồ Lớp (Class)

<p align="center">
  <img src="docs/uml/07_CL1.png" alt="CL1 · Biểu đồ lớp điều phối phiên giám sát & lưu trữ" width="92%">
</p>
<p align="center">
  <img src="docs/uml/08_CL2.png" alt="CL2 · Biểu đồ lớp nhận diện & theo dõi vùng nghi vấn đa khung" width="92%">
</p>

### 5. Biểu đồ Máy trạng thái (State Machine)

<p align="center">
  <img src="docs/uml/09_ST1.png" alt="ST1 · Máy trạng thái cổng cảnh báo AlarmGate" width="92%">
</p>
<p align="center">
  <img src="docs/uml/10_ST2.png" alt="ST2 · Máy trạng thái đánh giá một sự kiện trong SQLite" width="92%">
</p>

---

## Yêu cầu hệ thống & Cài đặt

- **Hệ điều hành:** Windows 10/11 (hỗ trợ GPU DirectML) hoặc Ubuntu/WSL2 22.04+ (hỗ trợ chạy mô phỏng Gazebo Harmonic + ArduPilot SITL).
- **Python:** Python 3.11+ (bản 64-bit).

### 1. Cài đặt nhanh trên Windows (chế độ cơ bản CPU)

Nhấp đúp `start_windows.bat` hoặc chạy PowerShell tại thư mục `UAV_FireWatch`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Cài đặt tăng tốc AI YOLO + ONNX (Khuyên dùng)

Cài đặt thêm các gói AI từ `requirements-ai.txt` và chọn runtime phù hợp phần cứng:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt

# Chọn 1 trong các backend tăng tốc sau:
# - Windows có GPU rời / RTX (DirectX 12):
.\.venv\Scripts\python.exe -m pip install onnxruntime-directml
# - Linux có GPU NVIDIA CUDA:
# .venv\Scripts\python.exe -m pip install onnxruntime-gpu
# - Chỉ dùng CPU:
# .venv\Scripts\python.exe -m pip install onnxruntime
```

> **Lưu ý trọng số mô hình:** Kho lưu trữ có sẵn trọng số ONNX `models/best.onnx`. Nếu cần huấn luyện lại hoặc xuất lại mô hình `.pt` → `.onnx`, sử dụng `scripts/setup_yolo_model.py`, `scripts/train.py`, `scripts/export_model.py` và tham khảo thêm tại [`docs/AI_TRAINING.md`](docs/AI_TRAINING.md).

---

## Chạy ứng dụng Web Console

### Windows
```powershell
.\.venv\Scripts\python.exe app.py
```

### Linux / macOS
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Truy cập giao diện điều hành tại **`http://127.0.0.1:5000`**.

1. Chọn nguồn đầu vào: **Cảnh tổng hợp**, **Tải video từ máy**, **Camera USB**, hoặc **Luồng camera UAV** (`http://127.0.0.1:8765/uav.mjpg` khi chạy Gazebo).
2. Chọn bộ phát hiện: **YOLO + Đa đặc trưng** (kèm tùy chọn **SAHI** cho góc nhìn bay cao) hoặc **Đa đặc trưng** (chạy thuần CPU).
3. Bấm **Bắt đầu giám sát** để quan sát khung phát hiện trực tiếp, FPS xử lý, bản đồ GIS, bảng sự kiện và xuất báo cáo CSV.

---

## Mô phỏng 3D Gazebo Harmonic + ArduPilot SITL

Chức năng mô phỏng 3D chạy trong môi trường **Ubuntu 22.04 / WSL2** đã cài sẵn Gazebo Harmonic (`gz-sim8`), ArduPilot SITL (`sim_vehicle.py`), `ardupilot_gazebo`, GStreamer và `g++`.

### 1. Sinh lại địa hình, lưới 3D & world presets (nếu cần tùy chỉnh)

```powershell
.\.venv\Scripts\python.exe sim\generate_forest_world.py
```

Lệnh này tạo 6 mesh thủ tục, bộ texture PBR và 3 kịch bản thời tiết/ánh sáng:
- `sim/worlds/forest_fire.sdf` (`day`)
- `sim/worlds/forest_fire_sunset.sdf` (`sunset`)
- `sim/worlds/forest_fire_night.sdf` (`night`)

### 2. Khởi chạy mô phỏng 3D trong WSL2 / Ubuntu

```bash
cd /mnt/d/download/UAV_FireWatch_Project_v1/UAV_FireWatch

# Mặc định (ban ngày, mở cửa sổ Gazebo GUI):
./sim/run_sim.sh

# Chạy kịch bản hoàng hôn hoặc ban đêm:
./sim/run_sim.sh --preset sunset
./sim/run_sim.sh --preset night

# Chạy chế độ headless (không mở Gazebo GUI để tối ưu FPS web):
./sim/run_sim.sh --headless --preset day
```

Khi chạy `sim/run_sim.sh`, hệ thống tự động:
1. Kiểm tra và biên dịch `sim/plugins/libFireWatchParticleFix.so` từ `sim/plugins/FireWatchParticleFix.cc` nếu chưa tồn tại.
2. Cấu hình `GALLIUM_DRIVER=d3d12` và `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` nếu chạy trên WSL2 có GPU NVIDIA (`/dev/dxg`).
3. Khởi động Gazebo Harmonic, ArduPilot SITL (tọa độ gốc `14.160000, 108.000000, 650`), nhiệm vụ bay tuần tra `sim/patrol_mission.py` và cầu nối `sim/uav_bridge.py`:
   - Luồng camera RGB MJPEG: `http://127.0.0.1:8765/uav.mjpg`
   - Luồng ảnh nhiệt false-color MJPEG: `http://127.0.0.1:8765/thermal.mjpg` (và raw PNG `/thermal_raw.png`)
   - API Telemetry & Lệnh điều phối MAVLink: `http://127.0.0.1:8765/telemetry`, `/command`

---

## REST API & Cơ sở dữ liệu

### Các endpoint chính (`app.py`)

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| `GET` | `/` | Trả về giao diện điều hành tiếng Việt |
| `GET` | `/api/status` | Trạng thái hệ thống, FPS, cấu hình, cảnh báo hiện tại |
| `GET` | `/api/stream` | Luồng video MJPEG trực tiếp kèm khung nhận diện (`?once=1` lấy 1 khung) |
| `GET` | `/api/frame` | Ảnh JPEG mới nhất (`Cache-Control: no-store`) |
| `POST` | `/api/start` | Bắt đầu phiên giám sát với nguồn, bộ phát hiện, chế độ xem và thermal fusion |
| `POST` | `/api/stop` | Dừng phiên giám sát hiện tại |
| `POST` | `/api/view-mode` | Chuyển chế độ hiển thị trực tiếp (`rgb`, `thermal`, `fusion`, `split`) |
| `POST` | `/api/upload` | Tải video MP4/AVI/MOV/MKV lên `data/uploads/` (giới hạn 300 MB) |
| `GET` | `/api/telemetry` | Lấy telemetry UAV từ `127.0.0.1:8765/telemetry` hoặc telemetry mô phỏng DEMO |
| `GET` | `/api/map` | Dữ liệu vị trí UAV, vùng phủ FOV camera, ghim cháy và trạng thái kiểm tra cận cảnh |
| `POST` | `/api/map/clear-pins` | Xóa các ghim đám cháy đang hiển thị trên bản đồ |
| `POST` | `/api/uav/inspect` | Điều UAV bay tới điểm đứng ngắm kiểm tra cận cảnh điểm cháy (`lat`, `lon`, `alt_m`) trong geofence `120 m` |
| `POST` | `/api/uav/resume` | Hủy kiểm tra cận cảnh và đưa UAV quay lại tuyến tuần tra tự động |
| `GET` | `/api/events` | Danh sách sự kiện mới nhất từ SQLite (tối đa 200 bản ghi trên UI) |
| `POST` | `/api/events/<id>/review` | Cập nhật trạng thái xác nhận (`confirmed` / `false_alarm` / `new`) và ghi chú |
| `GET` | `/api/export` | Tải xuống báo cáo CSV UTF-8 (tối đa 1.000.000 bản ghi, chống CSV injection) |
| `GET` | `/snapshots/<name>` | Truy xuất ảnh minh chứng từ `data/snapshots/` |

### Cơ sở dữ liệu SQLite (`data/events.db`)

Bảng `events` được quản lý tại `firewatch/storage.py` với các cột:
`id`, `created_at`, `source`, `mode`, `labels`, `score`, `media_seconds`, `snapshot`, `review`, `note`, `reviewed_at`, `risk_level`, `lat`, `lon`, `uav_lat`, `uav_lon`, `uav_alt`, `area_pct`.

---

## Kiểm thử tự động

Chạy toàn bộ 47 ca kiểm thử đơn vị và tích hợp tại thư mục `UAV_FireWatch`:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

Phạm vi kiểm thử trong `tests/test_system.py` bao gồm:
- Bộ phát hiện màu, lọc vùng trời, từ chối da người / áo trắng không cháy và loại trừ vật thể tĩnh giả lập lửa (xe tải, mái tôn, bãi đáp chữ H).
- Bộ phát hiện hybrid YOLO + ONNX Runtime + SAHI 2×2, giữ dấu vết khói qua khung hình mất tín hiệu (`ByteTracker`) và bổ sung cột khói gắn với đám cháy.
- Hợp nhất RGB + Thermal IR (`firewatch/thermal.py`: Thermal Veto nguồn nguội, chống box ma lệch pha trên tán cây xanh ban ngày, cứu điểm nóng ban đêm/khói đặc, 4 chế độ xem `/api/view-mode`).
- Phép chiếu tọa độ WGS84 (`geo.py`), tính điểm đứng ngắm standoff + geofence `120 m`, điều khiển kiểm tra cận cảnh (`/api/uav/inspect`, `/api/uav/resume`, `BridgeState`), phân tầng rủi ro, SQLite và `AlarmGate`.
- Bảo vệ truy cập cục bộ trên API Flask, upload video, stream MJPEG, xuất CSV và xác thực 3 file world SDF + gimbal cảm biến ảnh nhiệt Gazebo.

---

## Bảo mật, Giới hạn & Tài liệu liên quan

### Bảo mật & Giới hạn vận hành
- Flask bind cứng tại `127.0.0.1:5000` (`debug=False`) và chặn các request không đến từ `127.0.0.1` / `localhost`.
- Các yêu cầu `POST` bắt buộc header `X-Requested-With: FireWatch` và kiểm tra `Origin` để chống CSRF cục bộ.
- Chỉ chạy một nguồn video và một cấu hình AI tại một thời điểm trên tiến trình server; chế độ luồng mạng chưa tự kết nối lại nếu đứt RTSP/HTTP kéo dài.
- Dự án phục vụ nghiên cứu, thử nghiệm và mô phỏng học tập; không thay thế thiết bị báo cháy chuyên dụng ngoài thực địa nếu chưa hiệu chỉnh phần cứng camera thực.

### Tài liệu chuyên sâu trong kho lưu trữ
- [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) — Kế hoạch đề tài, phạm vi và phân công
- [`docs/SRS_DESIGN.md`](docs/SRS_DESIGN.md) — Đặc tả yêu cầu, use case và kiến trúc hệ thống
- [`docs/AI_TRAINING.md`](docs/AI_TRAINING.md) — Hướng dẫn dữ liệu, huấn luyện và đánh giá mô hình YOLO
- [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md) & [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md) — Kế hoạch và kết quả kiểm thử
- [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) — Kịch bản trình diễn hệ thống

### Tham chiếu & Giấy phép bên thứ ba
- Ultralytics YOLOv8/v11 (`ultralytics`), ONNX Runtime (`onnxruntime`), OpenCV (`opencv-python-headless`), Flask, Leaflet và Gazebo Harmonic (`gz-sim8`). Kiểm tra điều khoản giấy phép riêng của từng thư viện (đặc biệt AGPL/Enterprise của Ultralytics) nếu phát hành thương mại.
