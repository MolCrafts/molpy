"""Independent CPU replay of degree-one neighborhood harmonics at a pole.

The signed frame follows freud 3.6.1 LocalDescriptors::compute and
diagonalize33SymmetricMatrix. Only the recurrence and polar conversion
use single precision. No measured harmonic participates in either solve.
"""

import math
from dataclasses import dataclass

import numpy as np

C = math.sqrt(3 / (8 * math.pi))


@dataclass(frozen=True)
class PoleReplay:
    """Complex double values and real float32 predictions in m=-1,+1 order."""

    double: np.ndarray
    projection: np.ndarray
    angle: np.float32
    signed: np.ndarray
    bound: float


def _rounded_axes(vectors):
    """Tridiagonal reduction and shifted QR with observable Givens signs."""
    gram = vectors.T @ vectors
    tensor = np.eye(3) * (vectors * vectors).sum() - gram
    tensor = (tensor / tensor.max()).astype(np.float32)
    d = tensor.diagonal().copy()
    x, y, z = tensor[1, 0], tensor[2, 0], tensor[2, 1]
    rows = np.eye(3, dtype=np.float32)
    if y:
        length = np.sqrt(x * x + y * y)
        inv = 1 / length
        c, s = x * inv, y * inv
        h = 2 * c * z + s * (d[2] - d[1])
        d[1] += s * h
        d[2] -= s * h
        edges = np.array([length, z - c * h])
        rows[1:, 1:] = [[c, s], [s, -c]]
    else:
        edges = np.array([x, z])

    for _ in range(90):
        edges[abs(edges) <= 2**-22 * (abs(d[:2]) + abs(d[1:]))] = 0
        if not edges.any():
            return rows[np.argsort(d)]
        start = int(edges[0] == 0)
        end = 2 if edges[1] else 1
        delta = (d[end - 1] - d[end]) / 2
        edge = edges[end - 1]
        shift = d[end] - edge**2 / (delta + np.copysign(np.hypot(delta, edge), delta))
        x, z = d[start] - shift, edges[start]
        for k in range(start, end):
            swap = abs(z) >= abs(x)
            large, small = (z, x) if swap else (x, z)
            ratio = small / large
            c = np.copysign(1 / np.sqrt(1 + ratio * ratio), large)
            s = ratio * c
            if swap:
                c, s = s, c

            left, mid, right = d[k], edges[k], d[k + 1]
            d[k] = c * (c * left + s * mid) + s * (c * mid + s * right)
            d[k + 1] = -s * (c * mid - s * left) + c * (c * right - s * mid)
            edges[k] = c * (c * mid - s * left) + s * (c * right - s * mid)
            a, b = rows[k : k + 2]
            rows[k : k + 2] = c * a + s * b, c * b - s * a
            if k > start:
                edges[0] = c * x + s * z
            elif k == 0:
                x, z = edges[0], s * edges[1]
                edges[1] *= c
    raise ValueError("signed QR did not converge")


def _harmonics(x, y, radius):
    return C * np.array([x - 1j * y, -(x + 1j * y)]) / radius


def replay(vectors, index: int) -> PoleReplay:
    """Replay one negative pole with rounded azimuth zero in an ordered query.

    Accept only exact float32 displacements. Reject ambiguous polar axes,
    nonpolar bonds and projections outside the supported rounding geometry.
    """
    raw = np.asarray(vectors)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "fiu":
        raise ValueError("expected real (n, 3) vectors")
    if (
        not isinstance(index, (int, np.integer))
        or isinstance(index, bool)
        or not 0 <= index < len(raw)
    ):
        raise ValueError("invalid bond index")
    with np.errstate(over="ignore"):
        single = raw.astype(np.float32)
    if not np.isfinite(single).all() or not np.array_equal(raw, single):
        raise ValueError("expected finite float32 displacements")
    block = single.astype(float)
    bond = block[index]
    radius = np.linalg.norm(bond)
    if radius == 0:
        raise ValueError("zero bond distance")

    tensor = np.eye(3) * (block * block).sum() - block.T @ block
    values, basis = np.linalg.eigh(tensor)
    image = tensor @ bond
    if values[2] - values[1] < 1e-12 or np.any(np.cross(image, bond)):
        raise ValueError("expected an exact eigenvector with a unique polar axis")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        rows = _rounded_axes(single)
        projection = (rows @ single[index]) / np.linalg.norm(single[index])

    # Project into whole eigenspaces so LAPACK's arbitrary axis signs cancel.
    axes = []
    for value, row in zip(values, rows):
        space = basis[:, abs(values - value) < 1e-12]
        axis = space @ (space.T @ row)
        norm = np.linalg.norm(axis)
        if norm == 0:
            raise ValueError("unresolved axis sign")
        axes.append(axis / norm)
    x, y, z = (block @ np.array(axes).T)[index]
    double = _harmonics(x, y, radius)
    if z >= 0 or np.max(abs(double)) >= 1e-14:
        raise ValueError("expected a negative pole")

    delta = 1 + float(projection[2])
    limit = 2 * np.finfo(np.float32).eps
    if not (0 < projection[0] <= limit and projection[1] == 0 and 0 <= delta <= limit):
        raise ValueError("unsupported rounded polar projection")

    # sin(acos(-1+d)) = sqrt(d(2-d)). Sine is 1-Lipschitz in angle,
    # so each of the two float32 casts costs at most half an ulp.
    angle = np.float32(math.acos(float(projection[2])))
    coefficient = np.float32(C * math.sin(angle))
    bound = C * (math.sqrt(delta * (2 - delta)) + float(np.spacing(angle)) / 2)
    bound += abs(float(np.spacing(coefficient))) / 2
    return PoleReplay(
        double, projection, angle, np.array([coefficient, -coefficient]), bound
    )
