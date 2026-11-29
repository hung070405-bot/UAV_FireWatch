"""Autonomous ArduPilot SITL forest wildfire patrol mission (connects via MAVLink UDP 14552)."""
import argparse
import math
import subprocess
import time
from pymavlink import mavutil


def offset_latlon(lat, lon, north_m, east_m):
    """Convert local (north, east) meter offsets to WGS84 (lat, lon)."""
    dlat = north_m / 111320.0
    dlon = east_m / (111320.0 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def pitch_gimbal_down(pitch_deg=50.0, world_name="forest_fire"):
    """Tilt Gazebo iris_with_gimbal camera pitch downward (+rad = look down in gimbal_small_3d)."""
    rad = math.radians(pitch_deg)
    for topic in ("/gimbal/cmd_pitch", f"/world/{world_name}/model/iris_with_gimbal/model/gimbal/cmd_pitch"):
        try:
            subprocess.run(
                ["gz", "topic", "-t", topic, "-m", "gz.msgs.Double", "-p", f"data: {rad:.4f}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
        except Exception:
            pass


def send_goto(master, lat, lon, alt_m):
    master.mav.set_position_target_global_int_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        0b0000111111111000,  # Position only
        int(lat * 1e7),
        int(lon * 1e7),
        float(alt_m),
        0, 0, 0,
        0, 0, 0,
        0, 0,
    )


def ensure_guided_and_armed(master, timeout_s=45.0):
    """Retry GUIDED mode switch and motor arming until EKF finishes initializing and ArduCopter accepts."""
    guided_id = master.mode_mapping()["GUIDED"]
    deadline = time.time() + timeout_s
    last_cmd = 0.0
    while time.time() < deadline:
        now = time.time()
        hb = master.recv_match(type="HEARTBEAT", blocking=True, timeout=0.5)
        mode_ok = False
        armed_ok = False
        if hb is not None:
            mode_ok = mavutil.mode_string_v10(hb) == "GUIDED"
            armed_ok = bool(hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if mode_ok and armed_ok:
                return True
        if now - last_cmd >= 1.5:
            last_cmd = now
            if not mode_ok:
                master.mav.set_mode_send(
                    master.target_system,
                    mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                    guided_id,
                )
            elif not armed_ok:
                master.mav.command_long_send(
                    master.target_system,
                    master.target_component,
                    mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                    0,
                    1, 21196, 0, 0, 0, 0, 0,
                )
    return False


def ensure_takeoff(master, alt_m, timeout_s=60.0):
    """Send NAV_TAKEOFF and retry if ArduCopter EKF rejects initial commands."""
    deadline = time.time() + timeout_s
    last_takeoff = 0.0
    target_climbed = max(2.0, alt_m * 0.85)
    while time.time() < deadline:
        ensure_guided_and_armed(master, timeout_s=6.0)
        now = time.time()
        if now - last_takeoff >= 4.0:
            last_takeoff = now
            master.mav.command_long_send(
                master.target_system,
                master.target_component,
                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                0,
                0, 0, 0, 0, 0, 0, float(alt_m),
            )
        msg = master.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=1.0)
        if msg and (msg.relative_alt / 1000.0) >= target_climbed:
            return True
    return False


def wait_reached(master, target_lat, target_lon, radius_m=3.5, timeout_s=45.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        msg = master.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=1.0)
        if msg is None:
            continue
        cur_lat = msg.lat / 1e7
        cur_lon = msg.lon / 1e7
        dn = (target_lat - cur_lat) * 111320.0
        de = (target_lon - cur_lon) * 111320.0 * math.cos(math.radians(cur_lat))
        if math.hypot(dn, de) <= radius_m:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Autonomous UAV forest fire patrol over Gazebo world.")
    parser.add_argument("--connect", default="udpin:0.0.0.0:14552")
    parser.add_argument("--alt", type=float, default=22.0)
    parser.add_argument("--world", default="forest_fire")
    args = parser.parse_args()

    print(f"[PATROL] Connecting to ArduPilot SITL on {args.connect} ...")
    master = mavutil.mavlink_connection(args.connect)
    master.wait_heartbeat()
    print(f"[PATROL] Heartbeat received (sys={master.target_system}, comp={master.target_component})")

    # Wait for valid GPS origin
    home_lat, home_lon = 14.160000, 108.000000
    for _ in range(30):
        msg = master.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=1.0)
        if msg and abs(msg.lat) > 1000:
            home_lat, home_lon = msg.lat / 1e7, msg.lon / 1e7
            break
    print(f"[PATROL] Home GPS: {home_lat:.6f}, {home_lon:.6f}")

    print("[PATROL] Waiting for EKF/GUIDED mode and arming...")
    if ensure_guided_and_armed(master, timeout_s=45.0):
        print("[PATROL] Armed in GUIDED mode.")
    else:
        print("[PATROL] Warning: still retrying GUIDED/ARM during takeoff...")

    print(f"[PATROL] Taking off to {args.alt:.0f}m ...")
    ensure_takeoff(master, args.alt, timeout_s=60.0)

    # Tilt gimbal camera downward (+50 deg in gimbal_small_3d) to view wide forest terrain & fire fronts
    pitch_gimbal_down(50.0, world_name=args.world)

    # Patrol loop waypoints (north_m, east_m, dwell_s, desc) covering long fire fronts + spot fires
    # In Gazebo ENU -> ArduPilot NED: Gazebo +Y is North, Gazebo +X is East
    waypoints = [
        (12.0, 10.0, 2.0, "Approaching East Wildfire Front (wildfire_alpha)"),
        (25.0, 20.0, 5.0, "Sweeping East Wildfire Front"),
        (39.0, 20.0, 4.0, "Scanning Spot Fire #3"),
        (33.0, 3.0, 4.0, "Scanning Spot Fire #1"),
        (28.0, -14.0, 5.0, "Sweeping West Wildfire Front"),
        (14.0, -4.0, 4.0, "Scanning Roadside Spot Fire #2"),
    ]

    cycle = 1
    while True:
        print(f"[PATROL] === Patrol Cycle #{cycle} ===")
        for north_m, east_m, dwell, desc in waypoints:
            tlat, tlon = offset_latlon(home_lat, home_lon, north_m, east_m)
            print(f"[PATROL] -> {desc} ({tlat:.6f}, {tlon:.6f}, {args.alt:.0f}m)")
            send_goto(master, tlat, tlon, args.alt)
            wait_reached(master, tlat, tlon, radius_m=4.0, timeout_s=40.0)
            pitch_gimbal_down(50.0, world_name=args.world)
            time.sleep(dwell)
        cycle += 1


if __name__ == "__main__":
    main()
