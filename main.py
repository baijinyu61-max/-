"""Run the two figures required by the course on a reproducible 50-cylinder map."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import matplotlib.pyplot as plt
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import CylinderField, length, visible_path
from trajectory_generator import generate_trajectory

START = (1.0, 2.0, 0.0)
GOAL = (18.0, 18.0, 3.0)
DEFAULT_SEED = 42


def make_environment(seed=DEFAULT_SEED, obstacles=50):
    np.random.seed(seed)
    return FlightEnvironment(obstacles)


def trajectory_plot(path, curve, samples):
    t, xyz, _, _ = samples
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, layout="constrained")
    for j, axis in enumerate(axes):
        axis.plot(t, xyz[:, j], color="#236882", linewidth=2.1, label="Quintic trajectory")
        axis.scatter(curve.knot_times, path[:, j], color="#ac382c", s=30, zorder=3, label="Waypoints")
        axis.set_ylabel(f"{'xyz'[j]} (m)")
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper left", ncol=2)
    axes[-1].set_xlabel("Time (s)")
    return fig


def run(seed, out, show):
    env = make_environment(seed)
    t0 = perf_counter_ns()
    plan = visible_path(env, START, GOAL)
    t1 = perf_counter_ns()
    curve = generate_trajectory(plan.points, env)
    t2 = perf_counter_ns()
    values = curve.samples()
    times, xyz, velocity, accel = values
    field = CylinderField(env)
    metrics = {
        "seed": seed, "cylinders": len(env.cylinders), "start": START, "goal": GOAL,
        "waypoints": len(plan.points), "path_length_m": length(plan.points),
        "path_min_clearance_m": field.path_clearance(plan.points),
        "trajectory_length_sampled_m": length(xyz),
        "trajectory_min_clearance_sampled_m": float(field.point_clearance(xyz).min()),
        "duration_s": float(times[-1]), "max_speed_sampled_mps": float(np.linalg.norm(velocity, axis=1).max()),
        "max_accel_sampled_mps2": float(np.linalg.norm(accel, axis=1).max()),
        "max_speed_bound_mps": curve.speed_bound, "max_accel_bound_mps2": curve.acceleration_bound,
        "tangent_scale": curve.tangent_scale, "c2_join_errors": curve.continuity_errors(),
        "expanded": plan.expanded, "visibility_tests": plan.visibility_tests,
        "path_ms": (t1 - t0) / 1e6, "trajectory_ms": (t2 - t1) / 1e6,
    }
    path_figure, _ = env.plot_cylinders(plan.points, show=False)
    time_figure = trajectory_plot(plan.points, curve, values)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        path_figure.savefig(out / "01_path.png", dpi=215)
        time_figure.savefig(out / "02_trajectory.png", dpi=215)
        np.savetxt(out / "path_points.csv", np.column_stack((curve.knot_times, plan.points)),
                   delimiter=",", header="time_s,x_m,y_m,z_m", comments="")
        np.savetxt(out / "trajectory.csv", np.column_stack((times, xyz, velocity, accel)),
                   delimiter=",", header="time_s,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps,ax_mps2,ay_mps2,az_mps2", comments="")
        np.savetxt(out / "cylinders.csv", env.cylinders, delimiter=",",
                   header="cx_m,cy_m,height_m,radius_m", comments="")
        (out / "main_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if show:
        plt.show()
    plt.close(path_figure)
    plt.close(time_figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    run(args.seed, args.output, not args.no_show)
