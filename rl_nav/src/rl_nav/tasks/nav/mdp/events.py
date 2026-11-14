from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Procedimento de amostragem de vetor de preferencias w in Delta^K via distribuicao
# de Dirichlet w ~ Dir(alpha) para cobertura da Fronteira de Pareto.
#
# Referencia:
# - Alegre, L. N. et al., "AMOR: Adapting Multi-Objective Reinforcement Learning
#   for Character Animation and Locomotion", ACM Transactions on Graphics (TOG),
#   Proceedings of ACM SIGGRAPH 2025, Secao 4 ("Algorithmic Extensions - MOPPO").
# - Yang, R., Sun, X., & Narasimhan, K., "A Generalized Algorithm for Multi-Objective
#   Reinforcement Learning and Policy Adaptation", NeurIPS 2019.
# ==============================================================================

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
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
    - 'corner_weights': Amostragem uniforme sobre vertices e corner weights do simplex de Pareto
      para maximizar a reducao da perda de utilidade (Alegre et al., JAAMAS 2026, Teorema 1).
    - 'extreme_weights': Amostragem estrita apenas nos vertices puros canonicos (e_1, ..., e_K).

    Args:
        env: Instancia do ambiente ManagerBasedRLEnv.
        env_ids: Indices dos ambientes a serem reamostrados no reset. Se None, aplica a todos.
        alpha: Parametros de concentracao da distribuicao de Dirichlet (K dimensoes).
        sampling_mode: Modo de amostragem ('dirichlet', 'corner_weights', 'extreme_weights').
        corner_weights: Lista opcional de vetores de peso de suporte customizados.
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
            include_midpoints = (sampling_mode == "corner_weights")
            pool = generate_corner_weights(
                num_objectives=num_objectives,
                include_edge_midpoints=include_midpoints,
                device=env.device,
            )
        sampled_indices = torch.randint(0, pool.shape[0], (n_samples,), device=env.device)
        sampled_weights = pool[sampled_indices]
    else:
        # Modo padrao 'dirichlet'
        alpha_tensor = torch.tensor(alpha, device=env.device, dtype=torch.float32)
        dist = torch.distributions.dirichlet.Dirichlet(alpha_tensor)
        sampled_weights = dist.sample((n_samples,))

    if isinstance(env_ids, slice):
        env.preference_vector[:] = sampled_weights
    else:
        env.preference_vector[env_ids] = sampled_weights


def reset_barn_world(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    world_range: tuple[int, int] = (0, NUM_BARN_WORLDS - 1),
) -> None:
    """Reposiciona em lote os cilindros estaticos do dataset BARN para os ambientes indicados.

    Atualiza diretamente o buffer GPU shape_transform do Newton (zero DOFs extras na matriz
    de massa do MuJoCo) e notifica o solucionador MJWarp e o BVH do sensor RayCaster.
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
        low = max(0, int(world_range[0]))
        high = min(NUM_BARN_WORLDS - 1, int(world_range[1]))
        sampled = torch.randint(
            low,
            high + 1,
            (len(resolved_env_ids),),
            device=env.device,
            dtype=torch.long,
        )
        env.barn_world_ids[resolved_env_ids] = sampled

    world_ids = env.barn_world_ids[resolved_env_ids]
    local_positions = dataset.cylinder_positions_local[world_ids]
    world_positions = local_positions + env.scene.env_origins[resolved_env_ids].unsqueeze(1)

    if hasattr(env, "_active_global_paths") and isinstance(env._active_global_paths, torch.Tensor):
        env._active_global_paths[resolved_env_ids] = dataset.reference_paths_local[world_ids]
    if hasattr(env, "_barn_stall_duration_s") and isinstance(env._barn_stall_duration_s, torch.Tensor):
        env._barn_stall_duration_s[resolved_env_ids] = 0.0
    if hasattr(env, "_barn_replan_timer_s") and isinstance(env._barn_replan_timer_s, torch.Tensor):
        env._barn_replan_timer_s[resolved_env_ids] = 0.0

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



