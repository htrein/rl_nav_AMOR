from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Carregador e rede neural congelada da politica de baixo nivel (LLP)
# condicionada pelo vetor de preferencias de Pareto w in Delta^(K-1).
#
# Referencias Oficiais:
# - Alegre et al., "AMOR", ACM TOG / SIGGRAPH 2025.
# - Xiao et al., "APPLR", IEEE RA-L / ICRA 2021.
# ==============================================================================

import glob
import math
import os
from collections.abc import Sequence

import torch
import torch.nn as nn


def assemble_llp_observation(
    obs: torch.Tensor,
    term_names: Sequence[str],
    term_dims: Sequence[tuple[int, ...]],
    last_llp_action: torch.Tensor,
    input_dim: int,
    overrides: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Monta a observacao da LLP a partir do grupo `policy` compartilhado com a HLP.

    A HLP reutiliza o mesmo grupo de observacoes da LLP, mas o termo `last_action`
    carrega a acao de 3-D da HLP. Para um checkpoint congelado da LLP, esse termo e
    substituido pela ultima acao de 2-D da LLP. Se o LiDAR atual tiver mais raios do
    que o checkpoint espera, os raios excedentes do fim sao descartados (o padrao e
    simetrico e o ultimo raio de 360 graus duplica o primeiro).
    """
    names = list(term_names)
    if "last_action" not in names or "lidar" not in names:
        raise ValueError(f"Grupo de observacao sem 'last_action' ou 'lidar': {names}")

    dims = [math.prod(dim) for dim in term_dims]
    last_action_idx = names.index("last_action")
    lidar_idx = names.index("lidar")

    llp_action_dim = last_llp_action.shape[-1]
    hlp_only_terms = {"path_horizon"}
    expected = sum(d for n, d in zip(names, dims) if n not in hlp_only_terms) - dims[last_action_idx] + llp_action_dim
    excess = expected - input_dim
    if excess < 0:
        raise ValueError(
            f"Checkpoint da LLP espera {input_dim} entradas, mas a observacao disponivel tem {expected}."
        )
    lidar_keep = dims[lidar_idx] - excess
    if lidar_keep <= 0:
        raise ValueError(f"Checkpoint da LLP espera {input_dim} entradas, mas o LiDAR tem {dims[lidar_idx]} raios.")

    overrides = overrides or {}
    parts = []
    offset = 0
    for name, dim in zip(names, dims):
        if name in hlp_only_terms:
            offset += dim
            continue
        if name == "last_action":
            parts.append(last_llp_action)
        elif name == "lidar":
            parts.append(obs[:, offset : offset + lidar_keep])
        elif name in overrides:
            parts.append(overrides[name])
        else:
            parts.append(obs[:, offset : offset + dim])
        offset += dim

    assembled = torch.cat(parts, dim=-1)
    if assembled.shape[-1] != input_dim:
        raise ValueError(f"Observacao montada com {assembled.shape[-1]} entradas; esperado {input_dim}.")
    return assembled


class LowLevelPolicy(nn.Module):
    """Rede neural congelada da politica de baixo nivel (LLP) treinada com MOPPO."""

    def __init__(self, checkpoint_path: str):
        super().__init__()
        resolved_path = self._resolve_path(checkpoint_path)
        ckpt = torch.load(resolved_path, map_location="cpu", weights_only=False)
        sd = ckpt["actor_state_dict"]

        self.register_buffer("mean", sd["obs_normalizer._mean"])
        self.register_buffer("std", sd["obs_normalizer._std"])
        self.input_dim = int(sd["mlp.0.weight"].shape[1])

        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 2),
        )
        self.mlp[0].weight.data.copy_(sd["mlp.0.weight"])
        self.mlp[0].bias.data.copy_(sd["mlp.0.bias"])
        self.mlp[2].weight.data.copy_(sd["mlp.2.weight"])
        self.mlp[2].bias.data.copy_(sd["mlp.2.bias"])
        self.mlp[4].weight.data.copy_(sd["mlp.4.weight"])
        self.mlp[4].bias.data.copy_(sd["mlp.4.bias"])
        self.mlp[6].weight.data.copy_(sd["mlp.6.weight"])
        self.mlp[6].bias.data.copy_(sd["mlp.6.bias"])

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def _resolve_path(self, path: str) -> str:
        if path.lower() == "latest":
            pattern = os.path.abspath("logs/rsl_rl/jackal_barn_moppo/*/model_*.pt")
            found = sorted(glob.glob(pattern), key=os.path.getmtime)
            if found:
                return found[-1]
            raise FileNotFoundError("Nenhum checkpoint da LLP encontrado para 'latest'.")
        if os.path.isabs(path) and os.path.exists(path):
            return path
        candidates = [
            path,
            os.path.join(os.getcwd(), path),
            os.path.join(os.path.dirname(__file__), "../../../..", path),
            os.path.abspath(path),
        ]
        for c in candidates:
            if os.path.exists(c):
                return os.path.abspath(c)
        pattern = os.path.abspath("logs/rsl_rl/jackal_barn_moppo/*/model_*.pt")
        found = sorted(glob.glob(pattern), key=os.path.getmtime)
        if found:
            return found[-1]
        raise FileNotFoundError(f"Checkpoint da LLP nao encontrado: {path}")

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs_norm = (obs - self.mean) / (self.std + 1e-8)
        return self.mlp(obs_norm)
