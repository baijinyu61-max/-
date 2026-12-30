"""Waypoint-interpolating quintic segments with conservative curve checks."""

from dataclasses import dataclass
from math import comb
import numpy as np

from path_planner import COURSE_CLEARANCE, CylinderField, TOL


@dataclass(frozen=True)
class Trajectory:
    control: np.ndarray
    durations: np.ndarray
    tangent_scale: float
    speed_bound: float
    acceleration_bound: float

    @property
    def knot_times(self):
        return np.r_[0.0, np.cumsum(self.durations)]

    def samples(self, dt=0.02):
        times, states, speeds, accelerations = [], [], [], []
        for j, (p, duration) in enumerate(zip(self.control, self.durations, strict=True)):
            n = max(2, int(np.ceil(duration / dt)) + 1)
            u = np.linspace(0, 1, n)[int(j > 0):]
            dp = 5 * np.diff(p, axis=0) / duration
            ddp = 4 * np.diff(dp, axis=0) / duration
            times.extend(self.knot_times[j] + duration * u)
            states.extend(bezier(p, u))
            speeds.extend(bezier(dp, u))
            accelerations.extend(bezier(ddp, u))
        return tuple(np.asarray(x) for x in (times, states, speeds, accelerations))

    def continuity_errors(self):
        p, dt = self.control, self.durations[:, None]
        if len(p) < 2:
            return (0.0, 0.0, 0.0)
        velocity = 5 * np.diff(p, axis=1) / dt[:, None]
        acceleration = 4 * np.diff(velocity, axis=1) / dt[:, None]
        return tuple(float(np.linalg.norm(a[1:, 0] - a[:-1, -1], axis=1).max())
                     for a in (p, velocity, acceleration))


def bezier(control, u):
    p = np.asarray(control)
    t = np.asarray(u).reshape(-1, 1)
    degree = len(p) - 1
    k = np.arange(degree + 1)[None]
    coefficients = np.array([comb(degree, i) for i in range(degree + 1)])
    weights = coefficients * np.power(t, k) * np.power(1 - t, degree - k)
    return weights @ p


def _divide(control):
    steps = [control]
    while len(steps[-1]) > 1:
        steps.append((steps[-1][1:] + steps[-1][:-1]) / 2)
    return np.array([s[0] for s in steps]), np.array([s[-1] for s in steps[::-1]])


def certificate(control, field, clearance=COURSE_CLEARANCE, max_depth=16):
    """Use Bézier control hull boxes to certify the entire continuous curve."""
    if np.any(control.min(axis=0) < -TOL) or np.any(control.max(axis=0) > field.size + TOL):
        return False
    r = field.radii + clearance
    stack = [(control, 0)]
    while stack:
        p, depth = stack.pop()
        low, high = p.min(axis=0)[:2], p.max(axis=0)[:2]
        offset = np.maximum(low - field.centers, np.maximum(field.centers - high, 0.0))
        if np.all(np.sum(offset**2, axis=1) > r**2 + TOL):
            continue
        if depth == max_depth:
            return False
        left, right = _divide(p)
        if field.point_clearance(left[-1:, :])[0] <= clearance:
            return False
        stack.extend(((left, depth + 1), (right, depth + 1)))
    return True


def _controls(waypoints, durations, velocity):
    first, last = waypoints[:-1], waypoints[1:]
    dt = durations[:, None]
    vp, vn = dt * velocity[:-1] / 5, dt * velocity[1:] / 5
    return np.stack((first, first + vp, first + 2 * vp, last - 2 * vn, last - vn, last), axis=1)


def _derivative_bound(controls, subdivisions=3):
    subcurves = list(controls)
    for _ in range(subdivisions):
        subcurves = [branch for part in subcurves for branch in _divide(part)]
    return float(np.linalg.norm(np.asarray(subcurves), axis=2).max())


def generate_trajectory(path, env, *, max_speed=2.0, max_acceleration=2.5):
    """Pass exactly through each knot, preserving C² and continuous clearance."""
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("Trajectory generation expects at least two distinct 3D points")
    if max_speed <= 0 or max_acceleration <= 0:
        raise ValueError("Kinematic limits must be positive")
    displacement = np.diff(points, axis=0)
    arc = np.linalg.norm(displacement, axis=1)
    if np.any(arc <= TOL):
        raise ValueError("Repeated consecutive waypoints have no traversal duration")
    field = CylinderField(env)
    if field.path_clearance(points) <= COURSE_CLEARANCE:
        raise ValueError("A waypoint segment violates the required clearance")

    durations = np.maximum.reduce((
        1.85 * arc / max_speed, np.sqrt(6.0 * arc / max_acceleration), np.full(len(arc), .25)
    ))
    progress_rate = arc / durations
    unit = displacement / arc[:, None]
    velocity = np.zeros_like(points)
    for i in range(1, len(points) - 1):
        tangent = unit[i - 1] + unit[i]
        norm = np.linalg.norm(tangent)
        if norm > TOL:
            speed = min(.8 * max_speed, 1.2 * min(progress_rate[i - 1], progress_rate[i]))
            velocity[i] = speed * tangent / norm

    for alpha in (1.0, 0.5, 0.25, 0.125, 0.0):
        controls = _controls(points, durations, velocity * alpha)
        if all(certificate(c, field) for c in controls):
            break
    else:
        raise ValueError("Unable to certify a continuous collision-free curve")

    speed = 5 * np.diff(controls, axis=1) / durations[:, None, None]
    acceleration = 4 * np.diff(speed, axis=1) / durations[:, None, None]
    upper_speed = _derivative_bound(speed)
    upper_accel = _derivative_bound(acceleration)
    factor = max(1.0, upper_speed / max_speed, np.sqrt(upper_accel / max_acceleration))
    return Trajectory(controls, durations * factor, alpha, upper_speed / factor,
                      upper_accel / factor**2)
