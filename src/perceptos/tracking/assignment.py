"""Exact, deterministic assignment on a small gated cost matrix."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

    FloatMatrix: TypeAlias = npt.NDArray[np.float64]
    IntArray: TypeAlias = npt.NDArray[np.int64]
    BoolArray: TypeAlias = npt.NDArray[np.bool_]
else:
    FloatMatrix = IntArray = BoolArray = Any

#: Costs are compared as integers, in units of 1/COST_SCALE.
COST_SCALE = 1_000_000
#: Cost of a forbidden pair, and the solver's infinity. Never part of a solution.
_FORBIDDEN = 10**12
_INFINITY = 10**15


def assign(cost: FloatMatrix, gate: float, allowed: BoolArray | None = None) -> list[tuple[int, int]]:
    """Match rows to columns at the lowest total cost.

    A pair may match if it is `allowed` and costs at most `gate`. Leaving a row
    unmatched costs `gate`. Costs are first rounded to millionths, so equal totals
    are really equal; among those, the result is the one that gives row 0 the lowest
    column, then row 1, and so on, with "unmatched" after every column.

    Returns:
        ``(row, column)`` pairs in row order.
    """
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return []
    units = np.floor(cost * COST_SCALE + 0.5).astype(np.int64)
    gate_units = int(np.floor(gate * COST_SCALE + 0.5))
    usable = units <= gate_units
    if allowed is not None:
        usable &= allowed
    if not usable.any():
        return []
    # One extra column per row stands for "row i is unmatched".
    table = np.full((rows, cols + rows), _FORBIDDEN, dtype=np.int64)
    table[:, :cols] = np.where(usable, units, _FORBIDDEN)
    table[np.arange(rows), cols + np.arange(rows)] = gate_units

    col_of, u, v = _shortest_augmenting_paths(table)
    _make_lexicographic(table, col_of, u, v)
    return [(row, int(col)) for row, col in enumerate(col_of) if col < cols]


def _shortest_augmenting_paths(table: IntArray) -> tuple[IntArray, IntArray, IntArray]:
    """Solve the assignment of every row; return each row's column and the dual values."""
    rows, cols = table.shape
    u = np.zeros(rows, dtype=np.int64)
    v = np.zeros(cols, dtype=np.int64)
    col_of = np.full(rows, -1, dtype=np.int64)
    row_of = np.full(cols, -1, dtype=np.int64)
    for start in range(rows):
        distance = np.full(cols, _INFINITY, dtype=np.int64)
        previous = np.full(cols, -1, dtype=np.int64)
        done = np.zeros(cols, dtype=np.bool_)
        visited: list[int] = []
        row, reached = start, 0
        while True:
            visited.append(row)
            through = reached + table[row] - u[row] - v
            better = ~done & (through < distance)
            distance[better] = through[better]
            previous[better] = row
            sink = int(np.argmin(np.where(done, _INFINITY, distance)))
            reached = int(distance[sink])
            done[sink] = True
            if row_of[sink] < 0:
                break
            row = int(row_of[sink])
        u[start] += reached
        for row in visited[1:]:
            u[row] += reached - distance[col_of[row]]
        v[done] -= reached - distance[done]
        col = sink
        while True:
            row = int(previous[col])
            row_of[col] = row
            col, col_of[row] = int(col_of[row]), col
            if row == start:
                break
    return col_of, u, v


def _make_lexicographic(table: IntArray, col_of: IntArray, u: IntArray, v: IntArray) -> None:
    """Change an optimal `col_of` in place into the lexicographically smallest optimal one.

    With optimal dual values, the optimal solutions are exactly those that use only
    pairs with zero reduced cost and leave only columns with ``v == 0`` unused. Unused
    columns get a virtual row each, so moving a row to another column is always a cycle.
    """
    rows, cols = table.shape
    tight = table == u[:, None] + v[None, :]
    owner = np.full(cols, -1, dtype=np.int64)
    owner[col_of] = np.arange(rows)
    unused = np.flatnonzero(owner < 0)
    owner[unused] = rows + np.arange(len(unused))
    held = np.concatenate([col_of, unused])
    free = v == 0
    fixed = np.zeros(cols, dtype=np.bool_)
    for row in range(rows):
        current = int(held[row])
        for col in np.flatnonzero(tight[row, :current] & ~fixed[:current]):
            path = _reroute(int(owner[col]), current, row, rows, tight, free, held, owner)
            if path is None:
                continue
            for moved, target in [*path, (row, int(col))]:
                held[moved] = target
                owner[target] = moved
            break
        fixed[held[row]] = True
    col_of[:] = held[:rows]


def _reroute(
    start: int,
    target: int,
    last_fixed: int,
    rows: int,
    tight: BoolArray,
    free: BoolArray,
    held: IntArray,
    owner: IntArray,
) -> list[tuple[int, int]] | None:
    """Moves that take row `start` off its column and end with column `target` in use.

    Rows up to `last_fixed` keep their columns. Rows from `rows` on are virtual.
    """
    seen = {start}
    came_from: dict[int, int] = {}
    queue = [start]
    while queue:
        row = queue.pop(0)
        options = tight[row] if row < rows else free
        if options[target]:
            moves = [(row, target)]
            while row != start:
                parent = came_from[row]
                moves.append((parent, int(held[row])))
                row = parent
            return moves
        for col in np.flatnonzero(options):
            nxt = int(owner[col])
            if nxt > last_fixed and nxt not in seen:
                seen.add(nxt)
                came_from[nxt] = row
                queue.append(nxt)
    return None
