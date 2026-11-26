from __future__ import annotations

# Analises das avaliacoes no BARN a partir dos CSVs gerados por scripts/tools/eval_barn.py.
#
# - Dificuldade: as metricas de Perille et al. (SSRR 2020) pioram com o indice do mundo so como
#   tendencia (Spearman entre -0,58 e -0,60), entao os tercis de indice dao faixas aproximadas
#   facil/medio/dificil, no espirito da Tab. III do APPLR (Xu et al., ICRA 2021).
# - Interpretabilidade da HLP: correlacao de Spearman entre o peso de seguranca w1 e a folga
#   ao chassi, e pesos medios por tercil de folga observada (sem limiares escolhidos a mao).

import pandas as pd
from scipy.stats import spearmanr

PREFERENCE_COLUMNS = ["w0", "w1", "w2"]


def difficulty_label(world_idx: int) -> str:
    return ("facil", "medio", "dificil")[min(int(world_idx) // 100, 2)]


def success_by_difficulty(trials: pd.DataFrame) -> pd.Series:
    """Taxa de sucesso por faixa de dificuldade (colunas world_idx e success)."""
    labels = trials["world_idx"].map(difficulty_label)
    return trials.groupby(labels)["success"].mean().reindex(["facil", "medio", "dificil"])


def preference_by_clearance(steps: pd.DataFrame) -> pd.DataFrame:
    """Pesos medios da HLP nos tercis de folga: estreito, medio e aberto."""
    tercile = pd.qcut(steps["clearance_m"], 3, labels=["estreito", "medio", "aberto"])
    return steps.groupby(tercile, observed=True)[PREFERENCE_COLUMNS].mean()


def safety_clearance_correlation(steps: pd.DataFrame) -> tuple[float, float]:
    """(rho, p) de Spearman entre w1 (seguranca) e a folga; rho < 0 = mais seguranca onde e estreito."""
    result = spearmanr(steps["w1"], steps["clearance_m"])
    return float(result.statistic), float(result.pvalue)
