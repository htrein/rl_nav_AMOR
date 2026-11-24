from __future__ import annotations

# Metricas de suavidade e seguranca por episodio para a avaliacao no BARN.
#
# Referencias:
# - Flash, T. & Hogan, N., "The coordination of arm movements: an experimentally
#   confirmed mathematical model", J. Neuroscience, 1985 (jerk como medida de suavidade;
#   aqui reportado como valor RMS do jerk ao longo do episodio).
# - Proposta AMOR-Nav (docs/PLANO_DE_PESQUISA.md, Sec. 7.2): indice de jerk e taxa de
#   infracoes de seguranca (tempo com folga abaixo de um limiar).

import torch

LOW_CLEARANCE_M = 0.10


class MotionStats:
    """Acumula, por ambiente, jerk RMS linear/angular e fracao do tempo com folga baixa.

    O jerk e obtido por diferencas finitas de segunda ordem das velocidades medidas da base
    (v_x, omega_z), amostradas a cada passo de controle ``dt_s``.
    """

    def __init__(self, num_envs: int, dt_s: float, device: str | torch.device):
        self.dt_s = dt_s
        self.prev_vel = torch.zeros(num_envs, 2, device=device)
        self.prev_acc = torch.zeros(num_envs, 2, device=device)
        self.samples = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.jerk_sq_sum = torch.zeros(num_envs, 2, device=device)
        self.jerk_count = torch.zeros(num_envs, device=device)
        self.low_clearance_steps = torch.zeros(num_envs, device=device)
        self.steps = torch.zeros(num_envs, device=device)

    def update(self, vel: torch.Tensor, clearance_m: torch.Tensor, mask: torch.Tensor) -> None:
        """Registra uma amostra (vel: (N, 2) = [v_x, omega_z]) apenas para os ambientes em ``mask``."""
        acc = (vel - self.prev_vel) / self.dt_s
        jerk = (acc - self.prev_acc) / self.dt_s
        has_jerk = mask & (self.samples >= 2)
        self.jerk_sq_sum += torch.where(has_jerk.unsqueeze(-1), jerk.square(), torch.zeros_like(jerk))
        self.jerk_count += has_jerk.float()
        self.low_clearance_steps += (mask & (clearance_m < LOW_CLEARANCE_M)).float()
        self.steps += mask.float()

        keep = mask.unsqueeze(-1)
        self.prev_acc = torch.where(keep & (self.samples >= 1).unsqueeze(-1), acc, self.prev_acc)
        self.prev_vel = torch.where(keep, vel, self.prev_vel)
        self.samples += mask.long()

    def rms_jerk(self) -> torch.Tensor:
        """Jerk RMS (N, 2): [m/s^3, rad/s^3]. Zero para episodios curtos demais."""
        return torch.sqrt(self.jerk_sq_sum / self.jerk_count.clamp(min=1.0).unsqueeze(-1))

    def low_clearance_fraction(self) -> torch.Tensor:
        return self.low_clearance_steps / self.steps.clamp(min=1.0)
