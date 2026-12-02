"""Regularizacao temporal da politica condicionada a preferencia de suavidade.

Referencia:
- Mysore, S. et al., "Regularizing Action Policies for Smooth Control with Reinforcement Learning", ICRA 2021
  (CAPS, Eq. 1 e 2): J = J_pi - lambda_T * L_T, com L_T = ||pi(s_t) - pi(s_{t+1})||_2.

Contribuicao propria: cada par e ponderado pelo w_suav do episodio, para que a suavidade da acao dependa da
preferencia, e o termo espacial L_S do CAPS nao e usado.
"""

from __future__ import annotations

import torch


class PreferenceWeightedCAPS:
    """Perda temporal do CAPS sobre a acao media, ligada ao PPO pelo gancho de perda auxiliar do RSL-RL.

    O PPO do RSL-RL soma ``mirror_loss_coeff * compute_loss(...)`` a perda de cada mini-batch quando
    ``use_mirror_loss`` e verdadeiro; e o mesmo gancho da extensao de simetria, sem aumento de dados.
    """

    use_data_augmentation = False
    use_mirror_loss = True

    def __init__(self, storage, coef: float, smoothness_index: int = 2) -> None:
        self.storage = storage
        self.mirror_loss_coeff = coef
        self.smoothness_index = smoothness_index

    def augment_batch(self, batch, original_batch_size: int) -> None:
        pass

    def compute_loss(self, actor, batch, original_batch_size: int) -> torch.Tensor:
        st = self.storage
        num_steps, num_envs = st.num_transitions_per_env, st.num_envs
        device = st.dones.device
        t = torch.randint(0, num_steps - 1, (original_batch_size,), device=device)
        env = torch.randint(0, num_envs, (original_batch_size,), device=device)
        # Pares que cruzam o fim de um episodio nao sao transicoes da mesma trajetoria.
        same_episode = (st.dones[t, env, 0] == 0).float()
        mean_t = actor(st.observations[t, env])
        mean_next = actor(st.observations[t + 1, env])
        w_smooth = st.preferences[t, env, self.smoothness_index]
        distance = torch.norm(mean_t - mean_next, dim=-1)
        return (w_smooth * same_episode * distance).sum() / same_episode.sum().clamp(min=1.0)
