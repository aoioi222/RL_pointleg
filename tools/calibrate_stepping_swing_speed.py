"""Measure fixed-checkpoint swing speeds with the actual CPU Sim2Sim pipeline."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim2sim_all_work import pointleg_sim2sim as replay
from sim2sim_all_work.stepping_stones_replay import STEPPING_TRACE_FIELDS

SPEED_FIELDS = ("hip_abduction_radps", "hip_pitch_radps", "knee_radps", "foot_speed_mps")


def completed_swings(rows, leg, dt):
    """Collect contact-free peaks followed by 40 ms of legal forward support."""
    prefix = f"swing_{leg}_"
    origin = -1
    landing = -1
    support_time = 0.0
    airborne = []
    for row in rows:
        if row["failed"] or row["finished"] or row["settling"] or row["startup_hold_active"]:
            origin, landing, support_time = -1, -1, 0.0
            airborne.clear()
            continue
        surface = row[prefix + "support_surface"] if row[prefix + "effective_support"] else -1
        if surface >= 0:
            if surface != landing:
                support_time = 0.0
                landing = surface
            support_time += dt
            if support_time + 1e-8 >= 0.04:
                if origin >= 0 and surface > origin and len(airborne) * dt >= 0.020 - 1e-8:
                    values = np.asarray(airborne)
                    if np.isfinite(values).all():
                        yield {"source": int(origin), "destination": int(surface),
                               "duration_s": len(values) * dt,
                               "peaks": np.abs(values).max(axis=0).tolist()}
                origin = surface
                airborne.clear()
        else:
            # A failed landing confirmation invalidates the previous flight.
            if landing >= 0 and 0.0 < support_time < 0.04 - 1e-8:
                airborne.clear()
            landing, support_time = -1, 0.0
            if origin >= 0 and not row[prefix + "contact_found"]:
                airborne.append([row[prefix + field] for field in SPEED_FIELDS])
            elif row[prefix + "contact_found"]:
                airborne.clear()


def front_reference(samples):
    """Take the larger per-side 95th percentile for each of the four speed channels."""
    if any(len(samples[leg]) < 10 for leg in ("fl", "fr")):
        raise ValueError("Need at least ten completed swings per front leg")
    result = np.maximum(*(np.percentile([s["peaks"] for s in samples[leg]], 95, axis=0)
                          for leg in ("fl", "fr")))
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("Invalid front speed reference")
    return result.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=replay.POLICY_DIRECTORY / "model_48299.pt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    all_rows = []
    sim = replay.PointLegSimulation("PointLeg-Flat-v0", ROOT / "sim2sim_all_work/terrain/scene_terrain.xml",
                                    stepping_trace=lambda row: rows.append(dict(zip(STEPPING_TRACE_FIELDS, row, strict=True))))
    sim.spawn_slot = replay.STEPPING_ENTRY_SLOT
    sim.reset()
    sim.switch_task(replay.STEPPING_TASK)
    if sim.stepping.count != 6:
        raise ValueError("Calibration requires six stones")
    policy = replay.load_policy(args.checkpoint, replay.STEPPING_TASK, replay.STEPPING_OBS_DIM)
    sim.configure_stepping_policy(policy)
    samples = {leg: [] for leg in replay.LEG_NAMES}
    episodes = []
    dt = sim.model.opt.timestep
    for requested in (0.35, 0.40, 0.45, 0.375, 0.425, 0.36, 0.44, 0.39, 0.41):
        rows.clear()
        sim.reset()
        for _ in range(round(30.0 / sim.control_dt)):
            sim.command[0] = torch.tensor((sim.stepping.command(requested), 0., 0.))
            with torch.inference_mode():
                action = policy(sim.observe())
            sim.step(action)
            if sim.stepping.failed or sim.stepping.finished:
                break
        counts = {}
        all_rows.extend({"requested_speed_mps": requested, **row} for row in rows)
        for leg in samples:
            new = list(completed_swings(rows, leg, dt))
            for swing in new:
                swing["command_mps"] = requested
            samples[leg].extend(new)
            counts[leg] = len(new)
        episodes.append({"command_mps": requested, "time_s": sim.mj_data.time,
                         "finished": bool(sim.stepping.finished), "failure": sim.stepping.failure_reason or ("settle_timeout" if sim.stepping.settle_timed_out else ""),
                         "covered": int(sim.stepping.visited[:6].sum()), "counts": counts})
        print(episodes[-1], "total:", {leg: len(items) for leg, items in samples.items()}, flush=True)
        if len(episodes) >= 3 and min(len(samples[leg]) for leg in ("fl", "fr")) >= 10:
            break
    refs = front_reference(samples)
    report = {"checkpoint": args.checkpoint.name, "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "dt_s": dt, "fields": SPEED_FIELDS, "joint_reference_radps": refs[:3],
              "foot_reference_mps": refs[3], "episodes": episodes, "samples": samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("requested_speed_mps", *STEPPING_TRACE_FIELDS))
        writer.writeheader()
        writer.writerows(all_rows)
    print("REFERENCE:", refs, flush=True)


if __name__ == "__main__":
    main()
