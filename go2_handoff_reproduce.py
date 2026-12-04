"""Entry point shipped as reproduce.py. Run from a trusted offline handoff, not a downloaded script.

Checks what the supplied *synthetic* cases do with the supplied source. Verifying
a directory is a byte-integrity check, not authentication; independently compare
the ZIP digest against a trusted digest before extracting or executing anything.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from math import dist
from pathlib import Path
import sys


_MEMBERS = {"A", "B"}
_ZERO = (0., 0., 0.)


def _need(ok, description):
    if not ok:
        raise ValueError("reproduction mismatch: " + description)


def _project_module(name):
    return (name.startswith(("go2_", "offline_nav")) or
            name in {"lidar_mapping", "lidar_relief", "motion_authority"})


class _SourceOnly:
    """Never let a missing packaged project module silently fall back to PYTHONPATH."""
    def __init__(self, source):
        self.source = source

    def find_spec(self, fullname, path=None, target=None):
        if not _project_module(fullname):
            return None
        filename = self.source / (fullname + ".py")
        if not filename.is_file():
            raise ImportError("missing project source in verified handoff: " + fullname)
        return importlib.util.spec_from_file_location(fullname, filename)


def _offline_guard(event, args):
    # The CLI is a single-purpose offline process, not a sandbox for untrusted
    # Python. Neither children nor remote/device transports belong in this flow.
    if (event.startswith("socket.") or event.startswith("subprocess.") or
            event in {"os.system", "os.fork", "os.forkpty", "os.posix_spawn", "os.exec", "os.spawn"}):
        raise RuntimeError("offline runner blocked " + event)
    if event == "import":
        root = str(args[0]).split(".")[0]
        if root in {"backend","main_window","MultiRobotApp","unitree_sdk2py","unitree_webrtc_connect",
                    "aiortc","PyQt5","PyQt6"}:
            raise ImportError("offline runner does not load device or GUI module: " + root)


def _verified(root):
    # Explicit sibling also works with Python -I -S (no cwd or site packages).
    path = root/"go2_handoff_integrity.py"
    spec = importlib.util.spec_from_file_location("_handoff_local_integrity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    info = module.verify_directory(root)
    man = info["manifest"]
    _need(man["motion_authorized"] is False and man["field_status"] == "not_verified" and
          man["human_signoff_verified"] is False, "manifest must not assert field approval")
    return {"file_count": info["file_count"], "build_revision": man["build_revision"],
            "compared_to_expected_sha256": info["compared_to_expected_sha256"]}


def _review(report):
    _need(report["evidence_kind"] == "simulation" and report["motion_authorized"] is False and
          report["source_authenticity_verified"] is False, "expected a simulation without authority")
    return report["review"]


def _dispatch(report, *, fault):
    run = _review(report)
    lab = run["dispatch_lab"]
    frames, batches = run["ticks"], lab["batches"]
    _need(lab["hardware_gate"] == "hard_disabled" and lab["device_rpc_calls"] == 0 and
          lab["physical_stop"] == "unconfirmed" and run["transport_calls"] == 0 and
          not lab["failures"], "offline dispatch boundary")
    kinds = [b["kind"] for b in batches]
    _need(len(frames) >= 3 and kinds == ["motion"]*(1 if fault else len(frames))+["neutral"],
          "all-member motion batches followed by one terminal neutral")
    for frame, batch in zip(frames, batches[:-1]):
        _need(frame["phase"] == "running" and frame["now_ns"] == batch["at_ns"] and
              set(batch["commands"]) == _MEMBERS and batch["commands"] == frame["shadow_intents"] and
              all(any(v) for v in batch["commands"].values()), "incomplete or foreign moving batch")
    stop = batches[-1]
    _need(set(stop["commands"]) == _MEMBERS and all(tuple(v) == _ZERO for v in stop["commands"].values()),
          "stop must record zero for A and B")
    if fault:
        _need(frames[1]["robot"] == "B" and frames[1]["reason"] == "feedback:clock_domain_mismatch" and
              stop["at_ns"] == frames[1]["now_ns"] and frames[2]["observations"]["B"]["reason"] is None,
              "wrong-boot and subsequent fresh input")
        _need(all(f["phase"] != "running" and set(f["shadow_intents"]) == _MEMBERS and
                  all(tuple(v) == _ZERO for v in f["shadow_intents"].values()) for f in frames[1:]),
              "automatic restart after fault")
    return {"batch_kinds": kinds, "members": sorted(stop["commands"]),
            "motion_batches": len(kinds)-1, "neutral_at_ns":stop["at_ns"],
            "device_rpc_calls": lab["device_rpc_calls"], "physical_stop":lab["physical_stop"]}


def _replay(root):
    from go2_site_replay import load_fleet_archive, review_dispatch_lab, review_file
    from offline_navigation import plan_formation

    fleet = root/"cases"/"fleet"
    good = fleet/"fleet.good.simulated.json"
    loaded, grid = load_fleet_archive(good)
    scene = _review(loaded)
    _need(grid.map_id == "procedural-test-room" and "dispatch_lab" not in scene and
          scene["transport_calls"] == 0, "procedurally generated map, preview only")
    leader, poses = scene["leader"], scene["start_poses"]
    positions = {rid: p[:2] for rid, p in poses.items()}
    _need(leader == "A" and set(positions) == _MEMBERS and
          dist(positions["A"], (0.,0.)) < .05 and dist(positions["B"], (0.,2.)) < .05,
          "independent map poses disagreed with fixture ground truth")
    goal = scene["targets"][leader][:2]
    valid = plan_formation(grid, positions, leader, goal)
    outside = plan_formation(grid, positions, leader, (grid.origin[0]-grid.resolution, grid.origin[1]))
    cell = grid.world_to_cell(*goal)
    barred = plan_formation(grid.with_forbidden(*cell), positions, leader, goal)
    _need(valid.ok and set(valid.paths) == _MEMBERS and not outside.ok and not outside.paths and
          outside.reason == "goal_outside" and not barred.ok and not barred.paths and
          barred.reason == "goal_blocked" and barred.cell_kind == "X", "point-goal planning checks")

    dispatched = _dispatch(review_dispatch_lab(good), fault=False)
    fault = _dispatch(review_dispatch_lab(fleet/"fleet.wrong-boot.simulated.json"), fault=True)
    terrain = _review(review_file(root/"cases/site/terrain.raw-clock.simulated.json"))
    _need(terrain["timing_mode"] == "bounded_raw_clocks" and
          terrain["totals"] == {"supported":1,"hazard":1,"unknown":1} and
          terrain["records"][1]["terrain"]["reason"] == "drop", "terrain drop or stale sensor")
    stop = _review(review_file(root/"cases/site/stop.raw-clock.simulated.json"))
    trials = {t["request_id"]: t for t in stop["trials"]}
    manual, loss = trials["manual-1"], trials["loss-2"]
    _need(stop["timing_mode"] == "bounded_raw_clocks" and
          manual["measurement_result"] == "stable_in_recording" and
          loss["delivery"] == "failed" and loss["watchdog_fired"] is True and
          loss["measurement_result"] == "unconfirmed" and
          all(t["physical_stop"] == "unconfirmed" for t in trials.values()), "stop evidence/physical distinction")

    commissioning = {}
    for name, expected in (("complete", {"simulated_covered":39}),
                           ("incomplete", {"simulated_covered":37, "missing":2}),
                           ("wrong-scope", {"simulated_covered":38, "rejected":1})):
        c = _review(review_file(root/"cases/commissioning"/f"commissioning.{name}.simulated.json"))
        _need(c["counts"] == expected and c["coverage_complete"] is (name == "complete") and
              c["field_result"] == "not_verified" and c["motion_authorized"] is False and
              c["human_signoff_verified"] is False, "commissioning scope " + name)
        exceptions = [{k:row[k] for k in ("case","robot_id","channel","direction","status","reason")}
                      for row in c["checks"] if row["status"] != "simulated_covered"]
        if name == "wrong-scope":
            _need(exceptions[0]["reason"] == "observation_scope_mismatch", "foreign trial not rejected")
        commissioning[name] = {"counts":c["counts"], "exceptions":exceptions}
    return {
        "coverage": {
            "M1": {"scope":"software control ownership and stop records, no SDK",
                   "motion_then_neutral":dispatched, "recorded_manual":manual["measurement_result"],
                   "link_loss_with_watchdog":loss["measurement_result"]},
            "M2": {"scope":"two synthetic scans localized independently to one bundled map; no moving calibration",
                   "map_key":scene["map_key"], "start_poses":poses, "map_pcd_sha256":scene["map_source_sha256"]},
            "M3": {"scope":"offline planner only, not GUI clicks", "goal":goal,"valid":valid.reason,
                   "outside":outside.reason,"forbidden":barred.reason},
            "M4": {"scope":"recorded terrain and stop supervision; no single-robot field drive",
                   "terrain":terrain["totals"], "hazard_reason":"drop", "physical_stop":"unconfirmed"},
            "M5": {"scope":"two-member simulated navigation; B wrong boot, group remains stopped after recovery",
                   "wrong_boot":fault},
        },
        "commissioning": commissioning,
        "full_regression_run": False,
        "device_rpc_calls": 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="check directory bytes only; no NumPy required")
    parser.add_argument("--output", type=Path, help="new JSON file outside this tree (default: stdout)")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    # Even if the caller omits -B, do not create unmanifested bytecode in the tree.
    sys.dont_write_bytecode = True
    try:
        output = args.output
        if output is not None:
            if output.is_symlink() or output.resolve().is_relative_to(root):
                raise ValueError("report must be a new file outside the verified handoff")
            output = output.resolve()
            if output.exists():
                raise ValueError("refusing to overwrite an existing report")
        integrity = _verified(root)
        data = {"mode":"verified_directory_only" if args.verify_only else "offline_reproduction",
                "integrity":integrity, "motion_authorized":False, "field_status":"not_verified",
                "human_signoff_verified":False}
        if not args.verify_only:
            # Fresh-process CLI; a pre-imported developer checkout would defeat reproduction.
            if any(_project_module(name) and name not in {"go2_handoff_reproduce","go2_handoff_integrity"}
                   for name in sys.modules):
                raise ValueError("start reproduce.py in a fresh interpreter")
            finder = _SourceOnly(root/"source")
            sys.meta_path.insert(0, finder)
            try:
                data.update(_replay(root))
            finally:
                sys.meta_path.remove(finder)
        out = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if output is None:
            sys.stdout.write(out)
        else:
            with output.open("x", encoding="utf-8") as handle:
                handle.write(out)
        return 0
    except (OSError, ImportError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        print(f"reproduce: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.addaudithook(_offline_guard)
    raise SystemExit(main())
