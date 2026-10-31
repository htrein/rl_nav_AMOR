# rl_nav: Navegação Autônoma com Clearpath Husky no Isaac Lab

Pacote de ambiente de Aprendizado por Reforço (RL) para tarefas de navegação robótica móvel utilizando o robô Clearpath Husky A200 (quatro rodas skid-steer) e o framework NVIDIA Isaac Lab.

---

## 1. Decisões de Arquitetura e Engenharia

1. **Plataforma Robótica: Clearpath Husky A200**:
   * O robô possui tração nas quatro rodas (*skid-steer*), proporcionando estabilidade de contato e tração consistente em simulação acelerada em GPU.

2. **Relação com a Literatura da ETH Zurich (RSL / Nav-Suite)**:
   * **Componentes baseados na ETH Zurich**:
     * Biblioteca de treinamento (`rsl-rl-lib` / RSL-RL).
     * Formulação analítica de recompensas de navegação (progresso vetorial, penalidade de desalinhamento angular e penalidade de rotação pura).
   * **Adaptações e Contribuições Próprias**:
     * Plataforma física UGV de quatro rodas (Clearpath Husky A200).
     * Módulo de cinemática inversa diferencial skid-steer (`DifferentialDriveVelocityAction`).
     * Ambiente com sensor LiDAR 2D em 360 graus via `RayCaster`.
     * Formulação conceitual voltada para navegação contextual multiobjetivo.

3. **Ciclo de Vida do Omniverse e Módulo USD**:
   * O código respeita a ordem de inicialização do Omniverse: nenhuma biblioteca USD (`pxr`) é importada antes da instanciação de `SimulationApp`, evitando falhas de segmentação.

---

## 2. Comandos Principais

Execução a partir do diretório do pacote:

```bash
cd rl_nav
```

### 1. Listar Ambientes
```bash
uv run isaaclab list_envs | grep RLNav
```

### 2. Treinamento da Política (RSL-RL PPO)
```bash
uv run isaaclab train --task RLNav-Husky-v0 --num_envs 128 --headless
```

### 3. Visualização com Interface Gráfica
```bash
uv run isaaclab play --task RLNav-Husky-v0 --num_envs 2 --experiment_name husky_nav --viz kit
```

### 4. Benchmark BARN com Clearpath Jackal (300 Mundos em GPU)
```bash
# Treinamento nos 250 mundos de treino (128 ambientes paralelos)
uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128

# Avaliação oficial nos 50 mundos de teste não vistos (APPLR Split)
uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-MOPPO-v0 --checkpoint latest --split test
```

### 5. Monitoramento em Tempo Real
```bash
# TensorBoard local (http://localhost:6006)
uv run tensorboard --logdir logs/rsl_rl/jackal_barn_moppo --port 6006

# Ou via Weights & Biases durante o treino
uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128 --logger wandb
```


---

## 3. Mapeamento de Configurações

| Componente | Arquivo | Seção / Classe |
| :--- | :--- | :--- |
| **Recompensas e Penalidades** | `src/rl_nav/tasks/nav/config/husky/env_cfg.py` | `RewardsCfg` |
| **Observações e Sensores** | `src/rl_nav/tasks/nav/config/husky/env_cfg.py` | `ObservationsCfg` |
| **Cinemática das Rodas** | `src/rl_nav/tasks/nav/config/husky/env_cfg.py` | `ActionsCfg` (`DifferentialDriveVelocityActionCfg`) |
| **Condições Iniciais** | `src/rl_nav/tasks/nav/config/husky/env_cfg.py` | `EventCfg` |
| **Critérios de Término** | `src/rl_nav/tasks/nav/config/husky/env_cfg.py` | `TerminationsCfg` |
| **Parâmetros Físicos do Husky** | `src/rl_nav/tasks/nav/config/husky/husky_cfg.py` | `HUSKY_CFG` |
| **Hiperparâmetros do PPO** | `src/rl_nav/tasks/nav/config/husky/agents/rsl_rl_ppo_cfg.py` | `PPORunnerCfg` |

---

## 4. Documentação Relacionada

* [Tutorial Técnico Isaac Lab](../docs/TUTORIAL_ISAACLAB.md): Pipeline de conversão URDF para USD, controle diferencial e troubleshooting.
* [Plano de Pesquisa](../docs/PLANO_DE_PESQUISA.md): Proposta teórica de navegação contextual.
* [Atribuição e Origem](../docs/ATRIBUICAO_E_ORIGEM.md): Rastreabilidade do código e fontes bibliográficas.
