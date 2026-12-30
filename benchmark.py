"""Measure path quality and generation time on predefined course arenas."""

import argparse
import csv
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.interpolate import CubicSpline

from main import DEFAULT_SEED, GOAL, START, make_environment
from path_planner import COURSE_CLEARANCE, CylinderField, grid_path, length, visible_path
from trajectory_generator import certificate, generate_trajectory

SEEDS = (7, 11, 19, 29, 42, 73, 101, 137, 203, 317)
LAYOUTS = ("grid4", "grid8", "visibility16")
REPEATS = 7


def timed(call, repeats):
    call()
    durations = []
    for _ in range(repeats):
        t0 = perf_counter_ns()
        item = call()
        durations.append((perf_counter_ns() - t0) * 1e-6)
    return item, float(np.median(durations)), durations


def cubic_baseline(path, times, field):
    cubic = CubicSpline(times, path, bc_type="natural", axis=0)
    velocities = cubic(times, 1)
    dt = np.diff(times)[:, None]
    control = np.stack((path[:-1], path[:-1] + dt * velocities[:-1] / 3,
                        path[1:] - dt * velocities[1:] / 3, path[1:]), axis=1)
    certified = all(certificate(segment, field) for segment in control)
    dense = cubic(np.linspace(times[0], times[-1], 4097))
    return certified, float(field.point_clearance(dense).min()), bool(
        np.any(dense < -1e-10) or np.any(dense > field.size + 1e-10)
    )


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except FileNotFoundError:
        pass
    return platform.processor()


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    tests = []
    skipped = []
    timing_samples = {}
    direct = float(np.linalg.norm(np.array(GOAL) - START))
    for seed in SEEDS:
        env = make_environment(seed)
        field = CylinderField(env)
        trials = {
            "grid4": lambda: grid_path(env, START, GOAL, neighbors_count=4),
            "grid8": lambda: grid_path(env, START, GOAL, neighbors_count=8),
            "visibility16": lambda: visible_path(env, START, GOAL, sides=16),
        }
        if any(env.is_collide(p, epsilon=0.23) for p in (START, GOAL)):
            skipped.append(seed)
            continue
        for name, plan_fn in trials.items():
            planned, median_ms, raw = timed(plan_fn, REPEATS)
            assert np.array_equal(planned.points[[0, -1]], np.array([START, GOAL]))
            clearance = field.path_clearance(planned.points)
            assert clearance > COURSE_CLEARANCE
            row = {
                "seed": seed, "method": name, "path_m": length(planned.points),
                "clearance_m": clearance, "waypoints": len(planned.points),
                "expanded": planned.expanded, "tests": planned.visibility_tests, "path_ms": median_ms,
                "candidate_points": planned.candidate_points,
                "trajectory_ms": "", "trajectory_m": "", "trajectory_time_s": "",
                "trajectory_sampled_clearance_m": "", "tangent_scale": "",
                "cubic_certified": "", "cubic_sampled_clearance_m": "", "cubic_outside_sampled": "",
            }
            timing_samples[f"{seed}:{name}"] = raw
            if name == "visibility16":
                curve, trajectory_ms, raw_trajectory = timed(
                    lambda: generate_trajectory(planned.points, env), REPEATS
                )
                t, pos, vel, acc = curve.samples()
                assert np.allclose(pos[np.searchsorted(t, curve.knot_times-1e-9)], planned.points, atol=1e-8)
                assert max(curve.continuity_errors()) < 1e-10
                assert curve.speed_bound <= 2.0 + 1e-10 and curve.acceleration_bound <= 2.5 + 1e-10
                assert all(not env.is_outside(p) and not env.is_collide(p) for p in pos[::3])
                cubic_pass, cubic_clearance, cubic_outside = cubic_baseline(planned.points, curve.knot_times, field)
                row.update(trajectory_ms=trajectory_ms, trajectory_m=length(pos),
                           trajectory_time_s=float(t[-1]),
                           trajectory_sampled_clearance_m=float(field.point_clearance(pos).min()),
                           tangent_scale=curve.tangent_scale, cubic_certified=cubic_pass,
                           cubic_sampled_clearance_m=cubic_clearance, cubic_outside_sampled=cubic_outside)
                timing_samples[f"{seed}:trajectory"] = raw_trajectory
            tests.append(row)
        print(f"Seed {seed} validated.", flush=True)

    # Use the same map and a different number of contour vertices.
    env = make_environment(DEFAULT_SEED)
    sensitivity = []
    for sides in (8, 12, 16, 24, 32):
        solution, ms, raw = timed(lambda: visible_path(env, START, GOAL, sides=sides), REPEATS)
        sensitivity.append({
            "sides": sides, "path_m": length(solution.points), "waypoints": len(solution.points),
            "path_ms": ms, "expanded": solution.expanded, "candidate_points": solution.candidate_points,
            "clearance_m": CylinderField(env).path_clearance(solution.points),
        })
        timing_samples[f"{DEFAULT_SEED}:sides{sides}"] = raw

    with (out / "benchmark.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tests[0]))
        writer.writeheader()
        writer.writerows(tests)
    summaries = {}
    for method in LAYOUTS:
        rows = [r for r in tests if r["method"] == method]
        summaries[method] = {
            "n": len(rows),
            "mean_path_m": float(np.mean([r["path_m"] for r in rows])),
            "median_ms": float(np.median([r["path_ms"] for r in rows])),
            "median_expanded": float(np.median([r["expanded"] for r in rows])),
            "worst_relative_to_straight_pct": 100 * (max(r["path_m"] for r in rows) / direct - 1),
            "clearance_min_m": min(r["clearance_m"] for r in rows),
        }
    result = {
        "repeats": REPEATS, "candidate_seeds": SEEDS, "invalid_endpoint_seeds": skipped,
        "cpu": cpu_name(), "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "straight_3d_lower_bound_m": direct, "summaries": summaries,
        "default_rows": [r for r in tests if r["seed"] == DEFAULT_SEED],
        "sensitivity_default_seed": sensitivity, "raw_timing_ms": timing_samples,
        "cubic_certified": sum(r["cubic_certified"] is True for r in tests),
        "cubic_definite_sample_collision": sum(
            r["method"] == "visibility16" and (r["cubic_sampled_clearance_m"] <= COURSE_CLEARANCE or r["cubic_outside_sampled"])
            for r in tests
        ),
    }
    (out / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"methods": summaries, "invalid_endpoint_seeds": skipped}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    run(parser.parse_args().output)
