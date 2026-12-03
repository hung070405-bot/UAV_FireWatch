#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GZ_VERSION=harmonic
export GZ_SIM_SYSTEM_PLUGIN_PATH="$SCRIPT_DIR/plugins:$HOME/ardupilot_gazebo/build:${GZ_SIM_SYSTEM_PLUGIN_PATH}"
export GZ_SIM_RESOURCE_PATH="$SCRIPT_DIR/models:$SCRIPT_DIR/worlds:$HOME/ardupilot_gazebo/models:$HOME/ardupilot_gazebo/worlds:${GZ_SIM_RESOURCE_PATH}"

if [ ! -f "$SCRIPT_DIR/plugins/libFireWatchParticleFix.so" ] && [ -f "$SCRIPT_DIR/plugins/FireWatchParticleFix.cc" ] && command -v g++ >/dev/null 2>&1 && command -v pkg-config >/dev/null 2>&1; then
  echo "[SIM] Building FireWatchParticleFix particle blending plugin..."
  g++ -O2 -shared -fPIC "$SCRIPT_DIR/plugins/FireWatchParticleFix.cc" \
    -o "$SCRIPT_DIR/plugins/libFireWatchParticleFix.so" \
    $(pkg-config --cflags --libs gz-sim8 gz-rendering8) || true
fi

if [ -e /dev/dxg ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  export GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}"
  export MESA_D3D12_DEFAULT_ADAPTER_NAME="${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}"
fi

PRESET="${PRESET:-day}"
HEADLESS_FLAG="${HEADLESS:-0}"
while [ $# -gt 0 ]; do
  case "$1" in
    --headless)
      HEADLESS_FLAG="1"
      shift
      ;;
    --preset)
      PRESET="${2:-day}"
      shift 2
      ;;
    --preset=*)
      PRESET="${1#*=}"
      shift
      ;;
    --day|--sunset|--night)
      PRESET="${1#--}"
      shift
      ;;
    *)
      echo "[SIM] Tham so khong hop le: $1 — dung: --headless --preset day|sunset|night"
      exit 1
      ;;
  esac
done

case "$PRESET" in
  day)
    WORLD_NAME="forest_fire"
    ;;
  sunset)
    WORLD_NAME="forest_fire_sunset"
    ;;
  night)
    WORLD_NAME="forest_fire_night"
    ;;
  *)
    echo "[SIM] Khong ho tro preset '$PRESET' — chi nhan: day, sunset hoac night"
    exit 1
    ;;
esac

echo "============================================================"
echo "  FireWatch UAV 3D Forest Fire Simulation · Gazebo + SITL"
echo "============================================================"
echo "  Preset Scene:             ${PRESET} · ${WORLD_NAME}.sdf"
if [ -n "${MESA_D3D12_DEFAULT_ADAPTER_NAME:-}" ]; then
  echo "  GPU Render:               ${MESA_D3D12_DEFAULT_ADAPTER_NAME} · ${GALLIUM_DRIVER:-d3d12}"
fi
echo "  Stream URL for FireWatch: http://127.0.0.1:8765/uav.mjpg"
echo "  Thermal Stream:           http://127.0.0.1:8765/thermal.mjpg"
echo "  Telemetry API:            http://127.0.0.1:8765/telemetry"
echo "============================================================"

# Clean up child processes on exit
cleanup() {
  echo "[SIM] Stopping simulation processes..."
  kill $BRIDGE_PID $PATROL_PID $SITL_PID $GZ_PID 2>/dev/null || true
  pkill -f "gst-launch-1.0.*5600" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

GZ_ARGS="-v1 -r"
if [ "$HEADLESS_FLAG" = "1" ]; then
  GZ_ARGS="-s -v1 -r"
  echo "  Mode: Headless Gazebo Server · Max Web FPS"
fi

# 1. Launch Gazebo 3D Forest Wildfire World
gz sim $GZ_ARGS "$SCRIPT_DIR/worlds/${WORLD_NAME}.sdf" &
GZ_PID=$!
sleep 4

# 2. Launch Camera & MAVLink Telemetry Bridge -> http://127.0.0.1:8765/uav.mjpg
python3 "$SCRIPT_DIR/uav_bridge.py" --world "$WORLD_NAME" --port 8765 --udp-port 5600 --mavlink udpin:0.0.0.0:14551 &
BRIDGE_PID=$!

# 3. Launch ArduPilot SITL with custom Vietnamese forest GPS home & dual MAVLink outputs
cd "$HOME/ardupilot"
"$HOME/ardupilot/Tools/autotest/sim_vehicle.py" -v ArduCopter -f gazebo-iris --model JSON \
  -l 14.160000,108.000000,650,0 \
  --out=127.0.0.1:14551 --out=127.0.0.1:14552 \
  --mavproxy-args="--daemon" &
SITL_PID=$!
sleep 8

# 4. Launch Autonomous Patrol Mission
python3 "$SCRIPT_DIR/patrol_mission.py" --connect udpin:0.0.0.0:14552 --alt 22 --world "$WORLD_NAME" --bridge http://127.0.0.1:8765 &
PATROL_PID=$!

wait $GZ_PID
