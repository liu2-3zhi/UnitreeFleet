"""Generate EXPLICITLY SIMULATED inputs for the offline Go2 site-review tool."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def terrain_document():
    bind = dict(robot_id="virtual-go2", connection_epoch=1, odom_session="synthetic-hall",
                calibration_id="SYNTHETIC-NOT-A-GO2-CALIBRATION", clock_id="synthetic-monotonic")
    identity = [[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
    # Sensor is rotated ninety degrees relative to the body. Here the synthetic
    # level ground is Z=-0.30m from the body centre, not from the sensor mount.
    sensor_to_body = [[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
    mount = dict(binding=bind,sensor_frame="virtual-lidar",rotation_sensor_to_body=sensor_to_body,
                 translation_sensor_in_body_m=[.10,0.,.15],verified=True)
    calibration = dict(calibration_id=bind["calibration_id"],body_length_m=.60,body_width_m=.30,
        foot_front_m=.34,foot_back_m=.32,foot_left_m=.20,foot_right_m=.22,position_margin_m=.015,
        coverage_cell_m=.10,max_scan_age_s=.22,max_sync_skew_s=.025,stop_latency_s=.13,
        min_brake_mps2=.60,min_yaw_brake_radps2=1.4,max_speed_mps=.65,max_yaw_rate_radps=1.8,
        ground_tolerance_m=.015,max_drop_m=.095,max_rise_m=.085,max_grade=.18)

    def record(time, drop=False, elapsed=.06):
        points = [[(iy+.5)*.025,.10-(ix+.5)*.025,-.45] for iy in range(-32,32)
                   for ix in range(-32,40)]
        if drop:
            points.append([.02,-.48,-.66])  # maps to +0.58 m forward and a lower return
        scan = dict(binding=bind,sensor_frame=mount["sensor_frame"],captured_at=time,
                    received_at=time+.02,points=points,self_mask=[False]*len(points),
                    source_kind="single_sensor_scan",clock_verified=True,self_filter_verified=True)
        body = dict(binding=bind,attitude_at=time,body_to_gravity=identity,ground_at=time,
                    ground_plane_body=(0.,0.,-.30),motion_at=time,linear_velocity_body=(.45,0.,0.),
                    angular_velocity_body=(0.,0.,0.),command_at=time,requested_level=(.45,0.,0.),
                    clock_verified=True,attitude_verified=True,ground_verified=True,envelope_verified=True)
        return {"scan":scan,"body":body,"replay_now":time+elapsed}

    return dict(schema="unitree.go2-terrain-shadow",version=1,evidence_kind="simulation",
                expected=bind,calibration=calibration,sensor_mount=mount,
                frames=[record(10.),record(11.,drop=True),record(12.,elapsed=.40)])


def terrain_raw_clock_document(*, origin=0):
    """Generate synthetic bracketing anchors and raw five-source timestamps."""
    N = 1_000_000_000
    roles = ("capture", "attitude", "ground", "motion", "command")
    doc = terrain_document()
    doc["version"] = 2
    ref = doc["expected"]["clock_id"]
    doc["clock_mappings"] = {}
    for i, name in enumerate(roles, start=1):
        offset = (3 + i)*N
        doc["clock_mappings"][name] = {
            "source_clock_id": f"sim-{name}-boot-1", "reference_clock_id": ref,
            "max_drift_ppm": 100,
            "anchors": [
                {"tick_ns": t*N + offset, "reference_min_ns": origin + t*N-900_000,
                 "reference_max_ns": origin + t*N+900_000}
                for t in (9, 13)
            ]
        }
    for frame in doc["frames"]:
        scan, body = frame["scan"], frame["body"]
        timing = {
            "replay_ns": origin + round(frame.pop("replay_now")*N),
            "received_ns": origin + round(scan.pop("received_at")*N),
        }
        for i, name in enumerate(roles, start=1):
            values = scan if name == "capture" else body
            raw = values.pop("captured_at" if name == "capture" else name+"_at")
            timing[name] = {
                "clock_id": doc["clock_mappings"][name]["source_clock_id"],
                "tick_ns": round(raw*N) + (3+i)*N, "uncertainty_ns": 400_000,
            }
        scan.pop("clock_verified")
        body.pop("clock_verified")
        frame["timing"] = timing
    return doc


def stop_document():
    ids = dict(robot_id="virtual-go2", session_id="synthetic-link",clock_id="synthetic-monotonic")
    config = dict(ids,evidence_kind="simulation",linear_stop_mps=.025,angular_stop_radps=.05,
                  stable_s=.24,max_sample_gap_s=.12,streams={
                      "external":{"kind":"external","frame_id":"test-room"},
                  })

    def event(kind, time, **fields):
        return dict(ids,type=kind,time_s=time,**fields)

    events = [event("connection",.80,connected=True),
              event("observation",.90,sample_time_s=.90,source="external",frame_id="test-room",
                    x_m=-.02,y_m=0.,yaw_rad=0.,vx_mps=.2,vy_mps=0.,wz_radps=0.),
              event("stop_request",1.00,request_id="manual-1",reason="manual"),
              event("stop_tx",1.01,request_id="manual-1",result="acknowledged")]
    for t,x,v in [(1.02,.001,.18),(1.12,.018,.10),(1.22,.026,.035),(1.32,.027,0.),
                  (1.42,.027,0.),(1.52,.027,0.),(1.62,.027,0.)]:
        events.append(event("observation",t,sample_time_s=t,source="external",frame_id="test-room",
                            x_m=x,y_m=0.,yaw_rad=0.,vx_mps=v,vy_mps=0.,wz_radps=0.))
    # This is a second movement episode, not a loss during the first stop.
    events.extend([event("motion_command",1.90,vx_mps=.2,vy_mps=0.,wz_radps=0.),
                   event("connection",2.00,connected=False),
                   event("stop_request",2.01,request_id="loss-2",reason="link_loss"),
                   event("stop_tx",2.02,request_id="loss-2",result="failed"),
                   event("watchdog",2.10,fired=True)])
    return dict(schema="unitree.go2-stop-observations",version=1,config=config,events=events)


def stop_raw_clock_document(*, origin=0, wrong_boot=False):
    """The same simulated stops with separate sensor capture and host receive clocks."""
    ns = 1_000_000_000
    doc = stop_document()
    doc["version"] = 2
    reference = doc["config"]["clock_id"]
    mappings = {}
    offsets = {}
    for index, stream in enumerate(doc["config"]["streams"], start=1):
        offset = (3 + index) * ns
        offsets[stream] = offset
        mappings[stream] = {
            "source_clock_id": f"sim-{stream}-boot-1",
            "reference_clock_id": reference,
            "max_drift_ppm": 100,
            "anchors": [
                {"tick_ns": tick + offset, "reference_min_ns": origin + tick - 900_000,
                 "reference_max_ns": origin + tick + 900_000}
                for tick in (700_000_000, 2_300_000_000)
            ],
        }
    doc["clock_mappings"] = mappings
    for event in doc["events"]:
        event["received_ns"] = origin + round(event.pop("time_s") * ns)
        if event["type"] == "observation":
            stream = event["source"]
            event["sample_clock"] = {
                "clock_id": mappings[stream]["source_clock_id"],
                "tick_ns": round(event.pop("sample_time_s") * ns) + offsets[stream],
                "uncertainty_ns": 400_000,
            }
            # Simulate transport latency; do not equate receipt with capture.
            # Even the latest time allowed by the anchors precedes receipt.
            event["received_ns"] += 5_000_000
    if wrong_boot:
        # One field only: the final rest sample belongs to another sensor boot.
        # Without it the remaining post-motion rest does not cover stable_s.
        last = next(e for e in reversed(doc["events"]) if e["type"] == "observation")
        last["sample_clock"]["clock_id"] += "-other-boot"
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path, help="Must not already exist")
    args=parser.parse_args()
    documents = {
        "terrain.simulated.json": terrain_document(),
        "terrain.raw-clock.simulated.json": terrain_raw_clock_document(),
        "stop.simulated.json": stop_document(),
        "stop.raw-clock.simulated.json": stop_raw_clock_document(),
        "stop.raw-clock.wrong-boot.simulated.json": stop_raw_clock_document(wrong_boot=True),
    }
    args.new_directory.mkdir()
    for name,doc in documents.items():
        with (args.new_directory/name).open("x",encoding="utf-8") as out:
            json.dump(doc,out,ensure_ascii=False,separators=(",",":"),allow_nan=False)
            out.write("\n")
    print("SIMULATED inputs, not field evidence:", args.new_directory.resolve())


if __name__ == "__main__":
    main()
