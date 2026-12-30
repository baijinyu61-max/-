"""A* over visible points around the course's full-height cylindrical obstacles."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

COURSE_CLEARANCE = 0.20
PLANNING_CLEARANCE = 0.23
DEFAULT_SIDES = 16
TOL = 1e-10


@dataclass(frozen=True)
class Plan:
    points: np.ndarray
    expanded: int
    visibility_tests: int
    candidate_points: int


class CylinderField:
    """A horizontal collision model for cylinders spanning the full box height."""

    def __init__(self, environment):
        self.size = np.array(environment.space_size, dtype=float)
        cylinders = np.asarray(environment.cylinders, dtype=float).reshape(-1, 4)
        if np.any(cylinders[:, 2] < self.size[2] - TOL):
            raise ValueError("This planner uses the course arena's full-height cylinders")
        self.centers = cylinders[:, :2]
        self.radii = cylinders[:, 3]

    def valid(self, xy, clearance):
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        inside = np.all((0 <= xy) & (xy <= self.size[:2]), axis=1)
        from_axis = xy[:, None] - self.centers[None]
        free = np.all(np.sum(from_axis**2, axis=-1) > (self.radii + clearance)**2 + TOL, axis=1)
        return inside & free

    def segment_clearance(self, a, targets):
        """Minimum physical disk clearance on a set of complete segments."""
        a = np.asarray(a, dtype=float)[:2]
        targets = np.atleast_2d(np.asarray(targets, dtype=float))[:, :2]
        if not len(self.centers):
            return np.full(len(targets), np.inf)
        u = targets - a
        c = self.centers - a
        size = np.sum(u**2, axis=1)
        t = np.divide(u @ c.T, size[:, None], out=np.zeros((len(u), len(c))), where=size[:, None] > TOL)
        diff = u[:, None] * np.clip(t, 0, 1)[:, :, None] - c[None]
        return np.min(np.linalg.norm(diff, axis=2) - self.radii[None], axis=1)

    def path_clearance(self, points):
        points = np.asarray(points)
        if len(points) == 1:
            return float(self.segment_clearance(points[0], points)[0])
        return min(float(self.segment_clearance(a, b)[0]) for a, b in zip(points, points[1:]))

    def point_clearance(self, points):
        p = np.asarray(points)[:, :2]
        if not len(self.centers):
            return np.full(len(p), np.inf)
        return np.min(np.linalg.norm(p[:, None] - self.centers[None], axis=2) - self.radii[None], axis=1)


def _checked_endpoints(environment, start, goal, margin):
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    for name, p in (("start", start), ("goal", goal)):
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"Invalid {name} coordinates")
        if environment.is_outside(p) or environment.is_collide(p, epsilon=margin):
            raise ValueError(f"The {name} lies outside the box or within {margin:g} m of a cylinder")
    return start, goal


def _astar(points, source, target, neighbors):
    """A* with Euclidean edge weights and a consistent straight-line heuristic."""
    distance = np.full(len(points), np.inf)
    previous = np.full(len(points), -1, dtype=int)
    closed = np.zeros(len(points), dtype=bool)
    h = np.linalg.norm(points - points[target], axis=1)
    distance[source] = 0.0
    front = [(h[source], 0.0, source)]
    expanded, tested = 0, 0
    while front:
        _, cost, vertex = heappop(front)
        if closed[vertex]:
            continue
        closed[vertex] = True
        expanded += 1
        if vertex == target:
            result = [vertex]
            while vertex != source:
                vertex = int(previous[vertex])
                result.append(vertex)
            return points[result[::-1]], expanded, tested
        connected, n_tests = neighbors(vertex, closed)
        tested += n_tests
        for nxt in connected:
            nxt = int(nxt)
            new_cost = cost + float(np.linalg.norm(points[nxt] - points[vertex]))
            if new_cost < distance[nxt] - TOL:
                distance[nxt] = new_cost
                previous[nxt] = vertex
                heappush(front, (new_cost + h[nxt], new_cost, nxt))
    raise ValueError("The collision-free search graph connects no route between the endpoints")


def _lift(xy, start, goal):
    """Give every segment the same vertical change per horizontal meter."""
    if np.linalg.norm(start[:2] - goal[:2]) <= TOL and len(xy) <= 2:
        if abs(start[2] - goal[2]) <= TOL:
            return start.reshape(1, 3)
        return np.vstack((start, goal))
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    result = np.column_stack((xy, start[2] + (goal[2] - start[2]) * t / t[-1]))
    result[[0, -1]] = [start, goal]
    return result


def visible_path(environment, start, goal, *, sides=DEFAULT_SIDES, clearance=PLANNING_CLEARANCE):
    """Return a shortest route on the finite graph of mutually visible candidates."""
    if sides < 4 or clearance < COURSE_CLEARANCE:
        raise ValueError("Expected at least four polygon sides and the course clearance")
    field = CylinderField(environment)
    start, goal = _checked_endpoints(environment, start, goal, clearance)
    if field.segment_clearance(start, goal)[0] > clearance + TOL:
        return Plan(_lift(np.vstack((start[:2], goal[:2])), start, goal), 0, 1, 2)

    angles = np.arange(sides) * (2 * np.pi / sides)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    distances = (field.radii + clearance + 0.002) / np.cos(np.pi / sides)
    ring_nodes = field.centers[:, None] + distances[:, None, None] * directions[None]
    width, length = field.size[:2]
    box_nodes = np.array([[0, 0], [width, 0], [width, length], [0, length]])
    candidates = np.vstack((ring_nodes.reshape(-1, 2), box_nodes))
    candidates = np.unique(candidates[field.valid(candidates, clearance)], axis=0)
    points = np.vstack((start[:2], goal[:2], candidates))

    def neighbors(node, closed):
        idx = np.flatnonzero(~closed)
        safe = field.segment_clearance(points[node], points[idx]) > clearance + TOL
        return idx[safe], len(idx)

    xy, expanded, tests = _astar(points, 0, 1, neighbors)
    return Plan(_lift(xy, start, goal), expanded, tests + 1, len(points))


def plan_path(start, goal, env):
    """Course-facing path planning entry point returning an N-by-3 array."""
    return visible_path(env, start, goal).points


def grid_path(environment, start, goal, *, neighbors_count=8, step=0.25,
              clearance=PLANNING_CLEARANCE):
    """Reference A* on a bounded grid with exact segment collision checks."""
    if neighbors_count not in (4, 8) or step <= 0:
        raise ValueError("Expected a positive grid spacing and 4 or 8 neighbors")
    field = CylinderField(environment)
    start, goal = _checked_endpoints(environment, start, goal, clearance)
    if np.linalg.norm(start[:2] - goal[:2]) <= TOL:
        return Plan(_lift(np.vstack((start[:2], goal[:2])), start, goal), 0, 1, 2)

    axes = [
        np.unique(np.r_[np.arange(0, lim, step), lim, start[k], goal[k]])
        for k, lim in enumerate(field.size[:2])
    ]
    dims = tuple(len(axis) for axis in axes)
    points = np.column_stack([x.ravel() for x in np.meshgrid(*axes, indexing="ij")])
    free = field.valid(points, clearance)
    src = np.searchsorted(axes[0], start[0]) * dims[1] + np.searchsorted(axes[1], start[1])
    dst = np.searchsorted(axes[0], goal[0]) * dims[1] + np.searchsorted(axes[1], goal[1])
    offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
               if dx or dy if neighbors_count == 8 or abs(dx) + abs(dy) == 1]

    def neighbors(node, closed):
        ix, iy = divmod(node, dims[1])
        idx = []
        for dx, dy in offsets:
            x, y = ix + dx, iy + dy
            if 0 <= x < dims[0] and 0 <= y < dims[1]:
                j = x * dims[1] + y
                if free[j] and not closed[j]:
                    idx.append(j)
        idx = np.asarray(idx, dtype=int)
        safe = field.segment_clearance(points[node], points[idx]) > clearance + TOL
        return idx[safe], len(idx)

    xy, expanded, tests = _astar(points, src, dst, neighbors)
    return Plan(_lift(xy, start, goal), expanded, tests, int(free.sum()))


def length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
