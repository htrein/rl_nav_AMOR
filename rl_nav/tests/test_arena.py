import importlib.util
import pathlib

import numpy as np

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "tools" / "build_hetero_arena.py"
spec = importlib.util.spec_from_file_location("build_hetero_arena", SCRIPT)
arena = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arena)


def _free_run(column: np.ndarray) -> int:
    longest = current = 0
    for occupied in column[1:-1]:
        current = 0 if occupied else current + 1
        longest = max(longest, current)
    return longest


def test_arena_zones_have_single_passage_of_barn_bottleneck_width():
    grid = arena.build_arena_grid()
    assert grid[0].all() and grid[-1].all()
    assert not grid[1:-1, :10].any()
    narrow_columns = list(arena.CORRIDOR_COLUMNS) + [c for cols, _ in arena.GATES for c in cols]
    for col in narrow_columns:
        assert _free_run(grid[:, col]) == arena.PASSAGE_CELLS
        assert grid[1:-1, col].sum() == grid.shape[0] - 2 - arena.PASSAGE_CELLS


def test_arena_reference_path_keeps_one_cell_from_cylinders():
    grid = arena.build_arena_grid()
    path = arena.shortest_path_cells(grid)
    assert path[0][1] == 0 and path[-1][1] == grid.shape[1] - 1
    for r, c in path:
        assert not grid[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2].any()


def test_mirrored_arena_swaps_passage_sides():
    grid = arena.build_arena_grid()
    mirrored = grid[::-1]
    (gate_cols, gate_rows), _ = arena.GATES
    col = gate_cols[0]
    free = [r for r in range(1, grid.shape[0] - 1) if not grid[r, col]]
    free_mirrored = [r for r in range(1, grid.shape[0] - 1) if not mirrored[r, col]]
    assert free == list(gate_rows)
    assert free_mirrored == sorted(grid.shape[0] - 1 - r for r in gate_rows)
