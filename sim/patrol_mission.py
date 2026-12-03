"""Autonomous ArduPilot SITL forest wildfire patrol mission (connects via MAVLink UDP 14552)."""
import argparse
import json
import math
import subprocess
import time
import urllib.request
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


def send_yaw(master, yaw_deg):
    """Point UAV nose toward yaw_deg (absolute clockwise from North)."""
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW,
        0,
        float(yaw_deg) % 360.0,
        25.0,
        0.0,
        0.0,
        0.0, 0.0, 0.0,
    )


def fetch_bridge_command(bridge_url):
    try:
        with urllib.request.urlopen(f"{bridge_url}/command", timeout=0.35) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def report_bridge_state(bridge_url, mission_state, gimbal_pitch=None, target=None):
    payload = {"mission_state": mission_state}
    if gimbal_pitch is not None:
        payload["gimbal_pitch"] = float(gimbal_pitch)
    if target is not None:
        payload["target"] = target
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{bridge_url}/command/state",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=0.35):
            pass
    except Exception:
        pass


def notify_bridge_resume(bridge_url):
    req = urllib.request.Request(
        f"{bridge_url}/command/resume",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=0.35):
            pass
    except Exception:
        pass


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


def wait_reached(master, target_lat, target_lon, radius_m=3.5, timeout_s=45.0, poll_cmd_fn=None):
    deadline = time.time() + timeout_s
    last_poll = 0.0
    while time.time() < deadline:
        now = time.time()
        if poll_cmd_fn is not None and (now - last_poll) >= 0.4:
            last_poll = now
            new_cmd = poll_cmd_fn()
            if new_cmd is not None:
                return ("preempt", new_cmd)
        msg = master.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=0.4)
        if msg is None:
            continue
        cur_lat = msg.lat / 1e7
        cur_lon = msg.lon / 1e7
        dn = (target_lat - cur_lat) * 111320.0
        de = (target_lon - cur_lon) * 111320.0 * math.cos(math.radians(cur_lat))
        if math.hypot(dn, de) <= radius_m:
            return ("reached", None)
    return ("timeout", None)


def dwell_interruptible(seconds, poll_cmd_fn=None):
    deadline = time.time() + max(0.0, float(seconds))
    while time.time() < deadline:
        if poll_cmd_fn is not None:
            new_cmd = poll_cmd_fn()
            if new_cmd is not None:
                return new_cmd
        time.sleep(min(0.35, max(0.0, deadline - time.time())))
    return None


def execute_inspection(master, cmd, default_alt, world_name, bridge_url, state_tracker):
    """Preempt patrol to fly to standoff point, lock yaw/gimbal on fire, then return to patrol."""
    cur_cmd = cmd
    while cur_cmd and cur_cmd.get("action") == "inspect":
        slat = float(cur_cmd["standoff_lat"])
        slon = float(cur_cmd["standoff_lon"])
        tlat = float(cur_cmd["target_lat"])
        tlon = float(cur_cmd["target_lon"])
        alt_m = float(cur_cmd.get("alt_m", 15.0))
        yaw_deg = float(cur_cmd.get("yaw_deg", 0.0))
        gp_deg = float(cur_cmd.get("gimbal_pitch_deg", 54.0))
        dwell_s = float(cur_cmd.get("dwell_s", 18.0))
        target_info = {
            "lat": tlat,
            "lon": tlon,
            "standoff_lat": slat,
            "standoff_lon": slon,
            "alt_m": alt_m,
        }

        def _poll_newer():
            fetched = fetch_bridge_command(bridge_url)
            if fetched and int(fetched.get("seq", 0)) > state_tracker["seq"]:
                state_tracker["seq"] = int(fetched["seq"])
                return fetched
            return None

        print(f"[INSPECT] Preempt -> standoff ({slat:.6f}, {slon:.6f}, {alt_m:.1f}m) -> fire ({tlat:.6f}, {tlon:.6f})")
        report_bridge_state(bridge_url, "ENROUTE", gimbal_pitch=gp_deg, target=target_info)
        send_goto(master, slat, slon, alt_m)
        pitch_gimbal_down(gp_deg, world_name=world_name)

        status, next_cmd = wait_reached(master, slat, slon, radius_m=3.0, timeout_s=35.0, poll_cmd_fn=_poll_newer)
        if status == "preempt":
            cur_cmd = next_cmd
            continue

        print(f"[INSPECT] Holding over standoff: yaw={yaw_deg:.1f} deg, gimbal=-{gp_deg:.1f} deg for {dwell_s:.0f}s")
        report_bridge_state(bridge_url, "INSPECTING", gimbal_pitch=gp_deg, target=target_info)
        send_yaw(master, yaw_deg)
        pitch_gimbal_down(gp_deg, world_name=world_name)

        interrupted = dwell_interruptible(dwell_s, poll_cmd_fn=_poll_newer)
        if interrupted is not None:
            cur_cmd = interrupted
            continue

        # Completed dwell naturally -> restore patrol state
        notify_bridge_resume(bridge_url)
        break

    print(f"[INSPECT] Resuming patrol at {default_alt:.0f}m ...")
    report_bridge_state(bridge_url, "PATROL", gimbal_pitch=50.0)
    pitch_gimbal_down(50.0, world_name=world_name)


def main():
    parser = argparse.ArgumentParser(description="Autonomous UAV forest fire patrol over Gazebo world.")
    parser.add_argument("--connect", default="udpin:0.0.0.0:14552")
    parser.add_argument("--alt", type=float, default=22.0)
    parser.add_argument("--world", default="forest_fire")
    parser.add_argument("--bridge", default="http://127.0.0.1:8765")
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

    state_tracker = {"seq": 0}
    init_cmd = fetch_bridge_command(args.bridge)
    if init_cmd and isinstance(init_cmd.get("seq"), int):
        state_tracker["seq"] = int(init_cmd["seq"])

    def _poll_new_cmd():
        fetched = fetch_bridge_command(args.bridge)
        if fetched and int(fetched.get("seq", 0)) > state_tracker["seq"]:
            state_tracker["seq"] = int(fetched["seq"])
            return fetched
        return None

    cycle = 1
    while True:
        print(f"[PATROL] === Patrol Cycle #{cycle} ===")
        for north_m, east_m, dwell, desc in waypoints:
            tlat, tlon = offset_latlon(home_lat, home_lon, north_m, east_m)
            print(f"[PATROL] -> {desc} ({tlat:.6f}, {tlon:.6f}, {args.alt:.0f}m)")
            send_goto(master, tlat, tlon, args.alt)
            status, next_cmd = wait_reached(master, tlat, tlon, radius_m=4.0, timeout_s=40.0, poll_cmd_fn=_poll_new_cmd)
            if status == "preempt" and next_cmd and next_cmd.get("action") == "inspect":
                execute_inspection(master, next_cmd, args.alt, args.world, args.bridge, state_tracker)
                send_goto(master, tlat, tlon, args.alt)
                wait_reached(master, tlat, tlon, radius_m=4.0, timeout_s=35.0, poll_cmd_fn=None)
            pitch_gimbal_down(50.0, world_name=args.world)
            interrupted = dwell_interruptible(dwell, poll_cmd_fn=_poll_new_cmd)
            if interrupted and interrupted.get("action") == "inspect":
                execute_inspection(master, interrupted, args.alt, args.world, args.bridge, state_tracker)
        cycle += 1


if __name__ == "__main__":
    main()
