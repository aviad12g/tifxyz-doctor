"""Exact rational UV-chart injectivity instrument over triangle meshes.

Audits 2-D ``(V, 2)`` UV coordinates and ``(F, 3)`` triangle faces using
Shewchuk's floating-point orientation error bound backed by exact
``fractions.Fraction`` determinants and Sutherland-Hodgman polygon clipping.
Reports separate counts for orientation flips, degenerate triangles,
non-adjacent overlapping triangle pairs, adjacent fold-over pairs, and exact
overlap area fraction.

Ported from ``cut-and-rejoin/geometry_qa/uv_injectivity.py`` with a vectorized
TIFXYZ grid-to-triangulation helper.  Pure stdlib (``fractions``) + NumPy.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any

import numpy as np

__all__ = [
    "UVInjectivityError",
    "UVInjectivityResult",
    "triangulate_valid_cells",
    "triangulate_valid_grid",
    "uv_injectivity",
]

_EPS = 2.0**-53
_CCW_ERRBOUND = (3.0 + 16.0 * _EPS) * _EPS
_UNDERFLOW_FLOOR = 2.0**-900
_MAX_COORD = 2.0**500
_MAX_TOL = Fraction(float(np.finfo(np.float64).max))


class UVInjectivityError(ValueError):
    """Raised when ``uv_injectivity`` receives malformed or out-of-domain inputs."""


@dataclass(frozen=True)
class UVInjectivityResult:
    available: bool
    n_triangles: int | None
    n_flipped: int | None
    n_degenerate: int | None
    n_nonadjacent_overlapping_pairs: int | None
    overlap_area_fraction: float | None
    n_adjacent_overlapping_pairs: int | None
    total_uv_area: float | None
    overlap_area_total: float | None
    overlapping_pairs: tuple[tuple[int, int], ...] | None
    adjacent_overlapping_pairs: tuple[tuple[int, int], ...] | None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if (
                field.name in ("overlapping_pairs", "adjacent_overlapping_pairs")
                and value is not None
            ):
                value = [list(pair) for pair in value]
            out[field.name] = value
        return out


_UNAVAILABLE: dict[str, Any] = {
    "available": False,
    "n_triangles": None,
    "n_flipped": None,
    "n_degenerate": None,
    "n_nonadjacent_overlapping_pairs": None,
    "overlap_area_fraction": None,
    "n_adjacent_overlapping_pairs": None,
    "total_uv_area": None,
    "overlap_area_total": None,
    "overlapping_pairs": None,
    "adjacent_overlapping_pairs": None,
}


def _safe_float(value: Fraction, *, label: str) -> float:
    try:
        converted = float(value)
    except OverflowError as exc:
        raise UVInjectivityError(f"{label} overflows float64") from exc
    if not math.isfinite(converted):
        raise UVInjectivityError(f"{label} is non-finite in float64")
    return converted


def _exact_tolerance(area_tol: Any) -> Fraction:
    if isinstance(area_tol, numbers.Rational):
        tol = (
            Fraction(int(area_tol))
            if isinstance(area_tol, numbers.Integral)
            else Fraction(area_tol)
        )
    elif isinstance(area_tol, (float, np.floating)):
        if np.dtype(type(area_tol)).itemsize > 8:
            raise UVInjectivityError(
                f"area_tol of type {type(area_tol).__name__} is wider than float64"
            )
        value = float(area_tol)
        if not np.isfinite(value):
            raise UVInjectivityError(f"area_tol must be finite, got {value}")
        tol = Fraction(value)
    else:
        raise UVInjectivityError(
            f"area_tol of type {type(area_tol).__name__} is not supported"
        )
    if tol < 0:
        raise UVInjectivityError(f"area_tol must be >= 0, got {area_tol}")
    if tol > _MAX_TOL:
        raise UVInjectivityError("area_tol exceeds the float64 range")
    return tol


def _validate(
    faces: Any,
    uv: Any,
    area_tol: Any,
    max_listed_pairs: Any,
) -> tuple[np.ndarray, np.ndarray, Fraction, int]:
    faces_arr = np.asarray(faces)
    uv_arr = np.asarray(uv)
    if faces_arr.dtype.kind not in "iu":
        raise UVInjectivityError(
            f"faces must have an integer dtype, got {faces_arr.dtype}"
        )
    if faces_arr.ndim != 2 or faces_arr.shape[1] != 3:
        raise UVInjectivityError(
            f"faces must have shape (F, 3), got {faces_arr.shape}"
        )
    if uv_arr.ndim != 2 or uv_arr.shape[1] != 2:
        raise UVInjectivityError(f"uv must have shape (V, 2), got {uv_arr.shape}")
    if uv_arr.dtype.kind != "f":
        raise UVInjectivityError(
            f"uv must have a floating dtype, got {uv_arr.dtype}"
        )
    if uv_arr.dtype.itemsize > 8:
        raise UVInjectivityError(
            f"uv dtype {uv_arr.dtype} is wider than float64 (refused, not rounded)"
        )
    uv_f64 = uv_arr.astype(np.float64)
    if not np.all(np.isfinite(uv_f64)):
        raise UVInjectivityError("uv contains a non-finite value")
    if uv_f64.size and float(np.max(np.abs(uv_f64))) >= _MAX_COORD:
        raise UVInjectivityError(
            "uv coordinate magnitude >= 2**500 (an area could overflow float64)"
        )
    if faces_arr.size and (faces_arr.min() < 0 or faces_arr.max() >= len(uv_f64)):
        raise UVInjectivityError(f"faces index out of range [0, {len(uv_f64)})")
    if isinstance(area_tol, bool) or not isinstance(area_tol, numbers.Real):
        raise UVInjectivityError("area_tol must be a real number")
    area_tol_frac = _exact_tolerance(area_tol)
    if isinstance(max_listed_pairs, bool) or not isinstance(
        max_listed_pairs, numbers.Integral
    ):
        raise UVInjectivityError("max_listed_pairs must be an integer")
    if max_listed_pairs < 0:
        raise UVInjectivityError("max_listed_pairs must be >= 0")
    return faces_arr.astype(np.int64), uv_f64, area_tol_frac, int(max_listed_pairs)


def _fraction_cache(uv: np.ndarray):
    cache: dict[int, tuple[Fraction, Fraction]] = {}

    def fr(i: int) -> tuple[Fraction, Fraction]:
        idx = int(i)
        point = cache.get(idx)
        if point is None:
            point = (Fraction(float(uv[idx, 0])), Fraction(float(uv[idx, 1])))
            cache[idx] = point
        return point

    return fr


def _orient_signs(uv: np.ndarray, fr, ia, ib, ic) -> np.ndarray:
    a, b, c = uv[ia], uv[ib], uv[ic]
    detl = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
    detr = (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    det = detl - detr
    detsum = np.abs(detl) + np.abs(detr)
    with np.errstate(invalid="ignore", over="ignore"):
        certain = (
            np.isfinite(det)
            & (np.abs(det) > _CCW_ERRBOUND * detsum)
            & (detsum >= _UNDERFLOW_FLOOR)
        )
    sign = np.where(certain, np.sign(det), 0).astype(np.int8)
    same = (ic == ia) | (ic == ib) | (ia == ib)
    sign[same] = 0
    for k in np.nonzero(~certain & ~same)[0]:
        pa, pb, pc = fr(ia[k]), fr(ib[k]), fr(ic[k])
        exact = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (
            pc[0] - pa[0]
        )
        sign[k] = (exact > 0) - (exact < 0)
    return sign


def _prepare(faces: np.ndarray, uv: np.ndarray):
    fr = _fraction_cache(uv)
    tri_sign = _orient_signs(uv, fr, faces[:, 0], faces[:, 1], faces[:, 2])
    ccw = faces.copy()
    neg = tri_sign < 0
    ccw[neg, 1] = faces[neg, 2]
    ccw[neg, 2] = faces[neg, 1]
    return tri_sign, ccw, fr


def _strict_overlap(lo: np.ndarray, hi: np.ndarray, i, j) -> np.ndarray:
    return (
        (lo[i, 0] < hi[j, 0])
        & (lo[j, 0] < hi[i, 0])
        & (lo[i, 1] < hi[j, 1])
        & (lo[j, 1] < hi[i, 1])
    )


def _candidate_pairs(faces, uv, *, broad_phase: str) -> np.ndarray:
    if broad_phase not in ("grid", "brute"):
        raise ValueError(f"unknown broad_phase {broad_phase!r}")
    faces_arr = np.asarray(faces, dtype=np.int64)
    uv_arr = np.asarray(uv, dtype=np.float64)
    tri_sign, _, _ = _prepare(faces_arr, uv_arr)
    return _candidates(faces_arr, uv_arr, tri_sign != 0, broad_phase)


def _candidates(
    faces: np.ndarray,
    uv: np.ndarray,
    live: np.ndarray,
    broad_phase: str,
) -> np.ndarray:
    ids = np.nonzero(live)[0]
    if len(ids) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    pts = uv[faces]
    lo, hi = pts.min(axis=1), pts.max(axis=1)
    if broad_phase == "brute":
        ii, jj = np.triu_indices(len(ids), k=1)
        i, j = ids[ii], ids[jj]
    else:
        i, j = _grid_pairs(ids, lo[ids], hi[ids])
    keep = _strict_overlap(lo, hi, i, j)
    return np.stack([i[keep], j[keep]], axis=1)


def _grid_pairs(ids: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    n = len(ids)
    origin = lo.min(axis=0)
    extent = float(np.max(hi.max(axis=0) - origin))
    cell = max(
        float(np.median(np.max(hi - lo, axis=1))),
        extent / 2.0**20,
        np.finfo(np.float64).tiny,
    )
    while True:
        i0 = np.floor((lo - origin) / cell).astype(np.int64)
        i1 = np.floor((hi - origin) / cell).astype(np.int64)
        nx = i1[:, 0] - i0[:, 0] + 1
        counts = nx * (i1[:, 1] - i0[:, 1] + 1)
        total = int(counts.sum())
        if total <= 16 * n + 64:
            break
        cell *= 2.0
    owner = np.repeat(np.arange(n), counts)
    local = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    cx = i0[owner, 0] + local % nx[owner]
    cy = i0[owner, 1] + local // nx[owner]
    key = cx * (int(i1[:, 1].max()) + 1) + cy
    order = np.argsort(key, kind="stable")
    key, owner = key[order], owner[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(key)) + 1])
    ends = np.append(starts[1:], total)
    group_end = np.repeat(ends, ends - starts)
    per = group_end - np.arange(total) - 1
    a = np.repeat(np.arange(total), per)
    b = a + 1 + (np.arange(len(a)) - np.repeat(np.cumsum(per) - per, per))
    p, q = owner[a], owner[b]
    code = np.unique(np.minimum(p, q) * n + np.maximum(p, q))
    return ids[code // n], ids[code % n]


def _separated(uv: np.ndarray, fr, ccw: np.ndarray, i, j) -> np.ndarray:
    sep = np.zeros(len(i), dtype=bool)
    for s, t in ((i, j), (j, i)):
        for k in range(3):
            pa, pb = ccw[s, k], ccw[s, (k + 1) % 3]
            allout = np.ones(len(i), dtype=bool)
            for m in range(3):
                allout &= _orient_signs(uv, fr, pa, pb, ccw[t, m]) <= 0
            sep |= allout
    return sep


def _orient_exact(
    a: tuple[Fraction, Fraction],
    b: tuple[Fraction, Fraction],
    c: tuple[Fraction, Fraction],
) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _clip_area(fr, tri_a, tri_b) -> Fraction:
    poly = [fr(v) for v in tri_a]
    clip = [fr(v) for v in tri_b]
    for k in range(3):
        a, b = clip[k], clip[(k + 1) % 3]
        out = []
        for m in range(len(poly)):
            s, e = poly[m - 1], poly[m]
            os_, oe = _orient_exact(a, b, s), _orient_exact(a, b, e)
            if oe >= 0:
                if os_ < 0:
                    t = os_ / (os_ - oe)
                    out.append(
                        (s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1]))
                    )
                out.append(e)
            elif os_ >= 0:
                t = os_ / (os_ - oe)
                out.append(
                    (s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1]))
                )
        poly = out
        if len(poly) < 3:
            return Fraction(0)
    twice = sum(
        poly[m - 1][0] * poly[m][1] - poly[m][0] * poly[m - 1][1]
        for m in range(len(poly))
    )
    return abs(twice) / 2


def triangulate_valid_cells(
    valid_cells: np.ndarray,
    *,
    diagonal: str = "official",
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate selected 2-D grid cells into compact faces and ``(row, col)`` vertices.

    ``valid_cells`` has shape ``(height - 1, width - 1)``.  Returns
    ``(faces, vertex_rc)`` with ``faces`` shaped ``(2 * n_cells, 3)`` and
    ``vertex_rc`` shaped ``(V, 2)`` in deterministic row-major order.

    ``diagonal="official"`` uses the ``(r+1, c)-(r, c+1)`` split matching
    ``vc_tifxyz2obj`` and ``audit_mesh``: ``(v00, v01, v10)`` and
    ``(v01, v11, v10)``.  ``diagonal="alternate"`` uses the ``(r, c)-(r+1, c+1)``
    split: ``(v00, v01, v11)`` and ``(v00, v11, v10)``.
    """
    cells = np.asarray(valid_cells, dtype=bool)
    if cells.ndim != 2:
        raise UVInjectivityError(f"valid_cells must be 2-D, got shape {cells.shape}")
    if diagonal not in ("official", "alternate"):
        raise UVInjectivityError(
            f"diagonal must be 'official' or 'alternate', got {diagonal!r}"
        )
    cell_r, cell_c = np.nonzero(cells)
    if cell_r.size == 0:
        return (
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0, 2), dtype=np.int64),
        )
    height = cells.shape[0] + 1
    width = cells.shape[1] + 1
    incident = np.zeros((height, width), dtype=bool)
    incident[:-1, :-1] |= cells
    incident[:-1, 1:] |= cells
    incident[1:, :-1] |= cells
    incident[1:, 1:] |= cells
    vertex_r, vertex_c = np.nonzero(incident)
    vertex_rc = np.stack([vertex_r, vertex_c], axis=1).astype(np.int64)
    index_map = np.full((height, width), -1, dtype=np.int64)
    index_map[vertex_r, vertex_c] = np.arange(vertex_r.size, dtype=np.int64)

    v00 = index_map[cell_r, cell_c]
    v01 = index_map[cell_r, cell_c + 1]
    v10 = index_map[cell_r + 1, cell_c]
    v11 = index_map[cell_r + 1, cell_c + 1]
    if diagonal == "official":
        tri_a = np.stack([v00, v01, v10], axis=1)
        tri_b = np.stack([v01, v11, v10], axis=1)
    else:
        tri_a = np.stack([v00, v01, v11], axis=1)
        tri_b = np.stack([v00, v11, v10], axis=1)
    faces = np.empty((cell_r.size * 2, 3), dtype=np.int64)
    faces[0::2] = tri_a
    faces[1::2] = tri_b
    return faces, vertex_rc


def triangulate_valid_grid(
    valid: np.ndarray,
    *,
    diagonal: str = "official",
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate all 2x2 cells with four valid corner vertices."""
    mask = np.asarray(valid, dtype=bool)
    if mask.ndim != 2:
        raise UVInjectivityError(f"valid mask must be 2-D, got shape {mask.shape}")
    if diagonal not in ("official", "alternate"):
        raise UVInjectivityError(
            f"diagonal must be 'official' or 'alternate', got {diagonal!r}"
        )
    if mask.shape[0] < 2 or mask.shape[1] < 2:
        return (
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0, 2), dtype=np.int64),
        )
    cells = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    return triangulate_valid_cells(cells, diagonal=diagonal)


def uv_injectivity(
    faces: Any,
    uv: Any,
    *,
    area_tol: Any = 0.0,
    max_listed_pairs: int = 64,
) -> UVInjectivityResult:
    """Audit orientation flips, degeneracies, and exact pairwise UV overlaps."""
    faces_arr, uv_arr, tol_frac, cap = _validate(
        faces, uv, area_tol, max_listed_pairs
    )
    return _analyse(faces_arr, uv_arr, tol_frac, cap)


def _analyse(
    faces: np.ndarray,
    uv: np.ndarray,
    area_tol: Fraction,
    cap: int,
) -> UVInjectivityResult:
    n_tri = len(faces)
    if n_tri == 0:
        return UVInjectivityResult(**_UNAVAILABLE)
    tri_sign, ccw, fr = _prepare(faces, uv)
    degenerate = tri_sign == 0
    n_flipped = int(np.count_nonzero(tri_sign < 0))
    n_degenerate = int(np.count_nonzero(degenerate))

    total_exact = Fraction(0)
    for k in np.nonzero(~degenerate)[0].tolist():
        points = [fr(v) for v in ccw[k]]
        total_exact += _orient_exact(*points)
    total_exact /= 2

    cand = _candidates(faces, uv, ~degenerate, "grid")
    i, j = cand[:, 0], cand[:, 1]
    hit = ~_separated(uv, fr, ccw, i, j)
    non: list[tuple[int, int]] = []
    adj: list[tuple[int, int]] = []
    overlap_sum = Fraction(0)
    for a, b in zip(i[hit].tolist(), j[hit].tolist()):
        area = _clip_area(fr, ccw[a], ccw[b])
        if area > area_tol:
            if set(faces[a].tolist()) & set(faces[b].tolist()):
                adj.append((a, b))
            else:
                non.append((a, b))
                overlap_sum += area
    non.sort()
    adj.sort()
    total_float = _safe_float(total_exact, label="total_uv_area")
    overlap_float = _safe_float(overlap_sum, label="overlap_area_total")
    overlap_fraction = (
        None
        if total_exact == 0
        else _safe_float(overlap_sum / total_exact, label="overlap_area_fraction")
    )
    return UVInjectivityResult(
        available=True,
        n_triangles=n_tri,
        n_flipped=n_flipped,
        n_degenerate=n_degenerate,
        n_nonadjacent_overlapping_pairs=len(non),
        overlap_area_fraction=overlap_fraction,
        n_adjacent_overlapping_pairs=len(adj),
        total_uv_area=total_float,
        overlap_area_total=overlap_float,
        overlapping_pairs=tuple(non[:cap]),
        adjacent_overlapping_pairs=tuple(adj[:cap]),
    )
