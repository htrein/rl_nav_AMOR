from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Eventos de reset para amostragem de preferencias de Pareto e posicionamento BARN.

Referencias:
- Alegre, L. N. et al., "AMOR", ACM TOG / SIGGRAPH 2025.
- Yang, R., Sun, X., & Narasimhan, K., NeurIPS 2019.
"""

import math

import torch
from typing import TYPE_CHECKING

from rl_nav.tasks.nav.barn_loader import (
    MAX_BARN_CYLINDERS,
    NUM_BARN_WORLDS,
    load_barn_dataset_tensors,
    resolve_barn_shape_indices,
)

from rl_nav.utils.morl_metrics import generate_corner_weights

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def sample_preference_vector(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    alpha: tuple[float, ...] = (1.0, 1.0, 1.0),
    sampling_mode: str = "dirichlet",
    corner_weights: list[list[float]] | None = None,
) -> None:
    """Amostra vetores de preferencia de Pareto w in Delta^(K-1) para os ambientes indicados.

    Modos de amostragem suportados:
    - 'dirichlet': Amostragem estocastica continua w ~ Dir(alpha) (Alegre et al., SIGGRAPH 2025).
    - 'corner_weights': Amostragem uniforme sobre um conjunto fixo de pontos do simplex
      (vertices, pontos medios e baricentro; ver generate_corner_weights).
    - 'extreme_weights': Amostragem estrita apenas nos vertices puros canonicos (e_1, ..., e_K).
    """
    if env_ids is None:
        env_ids = slice(None)

    num_objectives = len(alpha)

    if not hasattr(env, "preference_vector"):
        env.preference_vector = torch.full(
            (env.num_envs, num_objectives),
            1.0 / num_objectives,
            device=env.device,
            dtype=torch.float32,
        )

    if getattr(env, "fixed_preference_vector", None) is not None:
        fixed_pref = env.fixed_preference_vector
        if isinstance(env_ids, slice):
            env.preference_vector[env_ids] = fixed_pref
        elif len(env_ids) > 0:
            if fixed_pref.ndim == 2 and fixed_pref.shape[0] == env.num_envs:
                env.preference_vector[env_ids] = fixed_pref[env_ids]
            else:
                env.preference_vector[env_ids] = fixed_pref
        return

    n_samples = env.num_envs if isinstance(env_ids, slice) else len(env_ids)
    if n_samples <= 0:
        return

    if sampling_mode == "corner_weights" or sampling_mode == "extreme_weights":
        if corner_weights is not None:
            pool = torch.tensor(corner_weights, device=env.device, dtype=torch.float32)
        else:
            include_midpoints = sampling_mode == "corner_weights"
            pool = generate_corner_weights(
                num_objectives=num_objectives,
                include_edge_midpoints=include_midpoints,
                device=env.device,
            )
        sampled_indices = torch.randint(0, pool.shape[0], (n_samples,), device=env.device)
        sampled_weights = pool[sampled_indices]
    else:
        alpha_tensor = torch.tensor(alpha, device=env.device, dtype=torch.float32)
        dist = torch.distributions.dirichlet.Dirichlet(alpha_tensor)
        sampled_weights = dist.sample((n_samples,))

    if isinstance(env_ids, slice):
        env.preference_vector[:] = sampled_weights
    else:
        env.preference_vector[env_ids] = sampled_weights


def curriculum_pool_size(num_worlds: int, step: int, curriculum_steps: int, start_fraction: float) -> int:
    """Quantos dos mundos mais faceis estao liberados no passo ``step`` do currículo."""
    if curriculum_steps <= 0:
        return num_worlds
    progress = min(1.0, step / curriculum_steps)
    fraction = start_fraction + (1.0 - start_fraction) * progress
    return max(1, math.ceil(fraction * num_worlds))


def reset_barn_world(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    world_ids: tuple[int, ...] = tuple(range(NUM_BARN_WORLDS)),
    curriculum_steps: int = 0,
    curriculum_start_fraction: float = 1.0 / 3.0,
) -> None:
    """Reposiciona em lote os cilindros estaticos do dataset BARN para os ambientes indicados.

    Atualiza diretamente o buffer GPU shape_transform do Newton (zero DOFs extras na matriz
    de massa do MuJoCo) e notifica o solucionador MJWarp e o BVH do sensor RayCaster.

    Com ``curriculum_steps > 0``, os mundos sao sorteados apenas entre os mais faceis de
    ``world_ids`` (indices menores; no BARN a dificuldade cresce com o indice como tendencia). A fracao
    disponivel cresce linearmente de ``curriculum_start_fraction`` ate 1 ao longo de
    ``curriculum_steps`` passos do ambiente (Bengio et al., ICML 2009; sugerido como trabalho
    futuro pelo APPLR, Xu et al., ICRA 2021, Sec. V).
    """
    if env_ids is None or isinstance(env_ids, slice):
        resolved_env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        resolved_env_ids = env_ids.to(device=env.device, dtype=torch.long)

    if len(resolved_env_ids) == 0:
        return

    dataset = load_barn_dataset_tensors(device=env.device)

    if hasattr(env, "_barn_costmap_occupancy") and isinstance(env._barn_costmap_occupancy, torch.Tensor):
        env._barn_costmap_occupancy[resolved_env_ids] = False
    if isinstance(getattr(env, "_barn_costmap_stale", None), torch.Tensor):
        env._barn_costmap_stale[resolved_env_ids] = True

    # O cache do objetivo local e unico para todos os ambientes; invalidar forca o recalculo
    # no primeiro reward do novo episodio, antes de a proxima observacao ser computada.
    if hasattr(env, "_barn_cached_local_goal"):
        env._barn_cached_local_goal = None

    if not isinstance(getattr(env, "barn_world_ids", None), torch.Tensor):
        env.barn_world_ids = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    fixed_ids = getattr(env, "fixed_barn_world_ids", None)
    if isinstance(fixed_ids, torch.Tensor):
        env.barn_world_ids[resolved_env_ids] = fixed_ids[resolved_env_ids].to(device=env.device, dtype=torch.long)
    else:
        pool = torch.tensor(sorted(world_ids), device=env.device, dtype=torch.long)
        pool = pool[: curriculum_pool_size(len(pool), env.common_step_counter, curriculum_steps, curriculum_start_fraction)]
        sampled = pool[torch.randint(0, len(pool), (len(resolved_env_ids),), device=env.device)]
        env.barn_world_ids[resolved_env_ids] = sampled

    world_ids = env.barn_world_ids[resolved_env_ids]
    local_positions = dataset.cylinder_positions_local[world_ids]
    world_positions = local_positions + env.scene.env_origins[resolved_env_ids].unsqueeze(1)


    if isinstance(getattr(env, "_barn_shape_transform", None), torch.Tensor):
        shape_tf = env._barn_shape_transform
        shape_indices = env._barn_shape_indices
        shape_tf[shape_indices[resolved_env_ids], :3] = world_positions
        return

    import warp as wp
    from isaaclab_newton.physics import NewtonManager
    from newton import ModelFlags

    model = NewtonManager.get_model()
    if not isinstance(getattr(env, "_barn_shape_indices", None), torch.Tensor):
        env._barn_shape_indices = resolve_barn_shape_indices(
            model.shape_label,
            num_envs=env.num_envs,
            device=env.device,
        )

    shape_tf = wp.to_torch(model.shape_transform)
    shape_tf[env._barn_shape_indices[resolved_env_ids], :3] = world_positions
    NewtonManager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
    NewtonManager._mark_sensor_state_dirty()

    if not NewtonManager._clone_physics_only:
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import Gf

        stage = get_current_stage()
        rt_stage = NewtonManager._usdrt_stage
        if stage is not None:
            local_np = local_positions.detach().cpu().numpy()
            for idx_in_batch, env_idx in enumerate(resolved_env_ids.tolist()):
                for cyl_idx in range(MAX_BARN_CYLINDERS):
                    prim_path = f"/World/envs/env_{env_idx}/BarnCyl_{cyl_idx}"
                    prim = stage.GetPrimAtPath(prim_path)
                    if prim.IsValid():
                        attr = prim.GetAttribute("xformOp:translate")
                        if attr.IsValid():
                            x, y, z = local_np[idx_in_batch, cyl_idx]
                            attr.Set(Gf.Vec3d(float(x), float(y), float(z)))
                        if rt_stage is not None:
                            import usdrt

                            rt_prim = rt_stage.GetPrimAtPath(prim_path)
                            if rt_prim.IsValid():
                                usdrt.Rt.Xformable(rt_prim).SetWorldXformFromUsd()



