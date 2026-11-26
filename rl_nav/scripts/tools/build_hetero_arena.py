#!/usr/bin/env python3
"""Gera a arena heterogenea de avaliacao no formato do dataset BARN.

A arena tem tres zonas ao longo do percurso: area aberta, corredor estreito e zigue-zague com dois portoes.
Ela existe para testar se a HLP muda w conforme o contexto, o que o BARN, denso de forma uniforme, mostra
pouco. O desenho e contribuicao propria; a unica medida tirada de dados e a largura das passagens, 0,75 m,
o menor gargalo entre os mundos de teste do BARN (ver DIARIO_TREINOS, diagnostico de falhas por mundo).

Os mundos 0 e 1 do dataset gerado sao a arena e sua versao espelhada; os demais indices apontam para os
arquivos originais. Para avaliar: RL_NAV_BARN_DATASET_DIR=<saida> eval_barn.py --world_start 0 --world_end 2.
"""

import argparse
import heapq
import os

import numpy as np

from rl_nav.tasks.nav.barn_loader import BARN_GRID_SIZE, resolve_barn_dataset_dir

PASSAGE_CELLS = 5
CORRIDOR_COLUMNS = range(10, 20)
CORRIDOR_ROWS = range(12, 17)
GATES = ((range(22, 24), range(9, 14)), (range(27, 29), range(16, 21)))
ARENA_WORLDS = (0, 1)

# Zonas em y no frame local, usadas na analise: tudo antes do corredor e aberto.
ZONE_LIMITS_Y = {"aberta": (-10.0, 0.175), "corredor": (0.175, 1.675), "zigue-zague": (1.675, 3.1)}


def build_arena_grid() -> np.ndarray:
    grid = np.zeros((BARN_GRID_SIZE, BARN_GRID_SIZE), dtype=np.int64)
    grid[0, :] = 1
    grid[-1, :] = 1
    for col in CORRIDOR_COLUMNS:
        grid[1:-1, col] = 1
        grid[list(CORRIDOR_ROWS), col] = 0
    for cols, rows in GATES:
        for col in cols:
            grid[1:-1, col] = 1
            grid[list(rows), col] = 0
    return grid


def shortest_path_cells(grid: np.ndarray) -> list[tuple[int, int]]:
    """Dijkstra 8-conexo da coluna 0 a ultima, longe uma celula dos cilindros (folga de meia largura do Jackal)."""
    blocked = grid.astype(bool).copy()
    padded = np.pad(blocked, 1)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            blocked |= padded[1 + dr : 1 + dr + grid.shape[0], 1 + dc : 1 + dc + grid.shape[1]]
    center = grid.shape[0] // 2
    start, goal_col = (center, 0), grid.shape[1] - 1
    dist = {start: 0.0}
    parent = {}
    heap = [(0.0, start)]
    while heap:
        d, cell = heapq.heappop(heap)
        if cell[1] == goal_col:
            path = [cell]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            return path[::-1]
        if d > dist[cell]:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nxt = (cell[0] + dr, cell[1] + dc)
                if (dr, dc) == (0, 0) or not (0 <= nxt[0] < grid.shape[0] and 0 <= nxt[1] < grid.shape[1]):
                    continue
                if blocked[nxt]:
                    continue
                nd = d + float(np.hypot(dr, dc))
                if nd < dist.get(nxt, float("inf")):
                    dist[nxt], parent[nxt] = nd, cell
                    heapq.heappush(heap, (nd, nxt))
    raise RuntimeError("A arena nao tem caminho livre da partida ao alvo.")


def to_path_file_coords(cells: list[tuple[int, int]]) -> np.ndarray:
    # O caminho do dataset usa o frame do run.py do BARN: linha da grade + 1 e coluna deslocada de 0,1 m.
    return np.asarray([(r + 1.0, c + 2.0 / 3.0) for r, c in cells], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="assets/data/barn/arena_heterogenea")
    args = parser.parse_args()

    source = resolve_barn_dataset_dir()
    arena = build_arena_grid()
    worlds = {ARENA_WORLDS[0]: arena, ARENA_WORLDS[1]: arena[::-1].copy()}
    replaced = {f"grid_{w}.npy" for w in worlds} | {f"path_{w}.npy" for w in worlds}

    for sub in ("grid_files", "path_files", "inflated_paths"):
        os.makedirs(os.path.join(args.output, sub), exist_ok=True)
        for name in os.listdir(os.path.join(source, sub)):
            dst = os.path.join(args.output, sub, name)
            if name in replaced or os.path.lexists(dst):
                continue
            os.symlink(os.path.abspath(os.path.join(source, sub, name)), dst)

    for world, grid in worlds.items():
        np.save(os.path.join(args.output, "grid_files", f"grid_{world}.npy"), grid)
        path_cells = to_path_file_coords(shortest_path_cells(grid))
        np.save(os.path.join(args.output, "path_files", f"path_{world}.npy"), path_cells)
    print(f"[INFO] Arena gerada em {args.output} (mundos {ARENA_WORLDS})")


if __name__ == "__main__":
    main()
