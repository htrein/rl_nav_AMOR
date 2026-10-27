# Rastreabilidade de Código e Atribuição de Autoria

Este documento registra a proveniência dos módulos, formulações analíticas e modelos presentes neste repositório, diferenciando os componentes obtidos da literatura ou projetos abertos daqueles implementados internamente.

---

## 1. Matriz Geral de Rastreabilidade

| Componente | Origem / Fonte Oficial | Tipo de Licença | Implementação / Autoria |
| :--- | :--- | :--- | :--- |
| **Engine Gráfica e Física** | **NVIDIA Isaac Sim / Omniverse** | NVIDIA Developer EULA | API de simulação e kernel PhysX/Newton |
| **Framework de RL em GPU** | **NVIDIA Isaac Lab** | BSD-3-Clause | Extensão via classes de configuração `ManagerBasedRLEnvCfg` |
| **Algoritmo de RL (PPO)** | **RSL-RL (`rsl-rl-lib`)** — ETH Zurich | BSD-3-Clause | Biblioteca de treino vetorizado com PPO |
| **Formulação de Recompensas (MDP)** | **ETH Zurich (RSL Nav-Suite)** | Literatura Aberta (Science Robotics) | Re-implementação analítica em tensores PyTorch |
| **Modelo Cinemático Skid-Steer** | **Desenvolvimento Próprio** | BSD-3-Clause | Módulo `DifferentialDriveVelocityAction` |
| **Modelo 3D do Robô Husky A200** | **Clearpath Robotics Inc.** | BSD-3-Clause | Conversão de URDF para USD e ajustes no Isaac Lab |
| **Módulos de Observação e Sensores** | **Desenvolvimento Próprio** | BSD-3-Clause | Transformações de quaternion e feixes de LiDAR 2D |
| **Algoritmo Multiobjetivo (MOPPO)** | **Disney Research (AMOR) / Yang et al.** | Literatura (SIGGRAPH 2025 / NeurIPS 2019) | Implementação em `rl_nav/src/rl_nav/algorithms/moppo/` |
| **Amostragem no Simplex de Pareto** | **Alegre et al. (`morl-baselines`)** | Literatura (JAIR 2023) | Amostragem estocástica de Dirichlet $\mathbf{w} \sim \text{Dir}(\boldsymbol{\alpha})$ |

---

## 2. Detalhamento dos Componentes

### A. Algoritmo PPO e Biblioteca de Treino
* **Origem**: Robotic Systems Lab (RSL) — ETH Zurich (repositório: `leggedrobotics/rsl_rl`).
* **Pacote**: `rsl-rl-lib==5.5.1`.
* **Arquivo de Configuração**: `rl_nav/src/rl_nav/tasks/nav/config/husky/agents/rsl_rl_ppo_cfg.py`.
* **Escopo**: A biblioteca de otimização de políticas e gradientes pertence à ETH Zurich. A parametrização de hiperparâmetros (taxa de aprendizado, arquitetura MLP de duas camadas ocultas de 128 neurônios e coeficientes de entropia) foi definida para a dinâmica do Husky A200.

---

### B. Termos Analíticos de Recompensa (MDP)
* **Arquivo**: `rl_nav/src/rl_nav/tasks/nav/mdp/rewards.py`.
* **Origem Teórica**: Literatura do Robotic Systems Lab (ETH Zurich) sobre locomoção e navegação autônoma em robôs móveis (Miki et al., *Science Robotics*, 2022).
* **Componentes Adaptados da ETH Zurich**:
  1. `progress_toward_target`: Projeção vetorial da velocidade na direção do alvo relativo.
  2. `heading_alignment_penalty`: Penalidade de desalinhamento angular relativo ($1 - \cos\theta$).
  3. `angular_velocity_penalty`: Penalidade de velocidade angular no eixo de guinada ($\omega_z^2$).
  4. `obstacle_safety_penalty`: Função de penalidade por aproximação de obstáculos detectados via LiDAR.
  5. `speed_near_obstacle_penalty`: Penalidade analítica de velocidade frontal excessiva em proximidade a obstáculos (baseada nos princípios de frenagem segura do *Dynamic Window Approach* - Fox et al., IEEE RA 1997, e diretrizes industriais ISO 3691-4).
* **Implementação**: Código implementado em tensores PyTorch sob os gerentes do Isaac Lab (`RewardTermCfg`).

---

### C. Ação Cinemática Diferencial Skid-Steer
* **Arquivo**: `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py`.
* **Origem**: Desenvolvimento Próprio.
* **Descrição**: A classe `DifferentialDriveVelocityAction` herda de `ActionTerm` do Isaac Lab e implementa a cinemática inversa do modelo diferencial, distribuindo as velocidades angulares calculadas simultaneamente para os eixos dianteiros e traseiros (`front_left`, `rear_left`, `front_right`, `rear_right`).

---

### D. Modelo 3D e Dinâmico do Clearpath Husky A200
* **Arquivos**:
  * URDF: `rl_nav/ext/husky/husky.urdf`.
  * USD: `rl_nav/ext/husky/husky_asset/husky/husky.usda`.
* **Origem da Descrição Mecânica**: Clearpath Robotics (pacote ROS `husky`).
* **Ajustes Realizados**:
  * Simplificação de links para compatibilidade com o cloner do Isaac Lab.
  * Conversão para USD com `--make_instanceable=False` para exposição dos corpos rígidos ao solucionador de física.
  * Configuração de amortecimento e limites de esforço dos atuadores em `husky_cfg.py`.

---

### E. Módulo de Observações e Transformações Cinemáticas
* **Arquivo**: `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py`.
* **Origem**: Desenvolvimento Próprio.
* **Descrição**:
  * `target_position_in_robot_frame`: Projeção da posição da meta no referencial local do robô via rotação inversa de quaternion (`quat_apply_inverse`).
  * `target_distance_and_heading`: Extração da distância euclidiana e do ângulo relativo polar via `torch.atan2`.
  * `lidar_distances`: Tratamento, tratamento de infinitos e normalização dos feixes de distância do sensor `RayCaster`.

---

### F. Scripts de Automação e Avaliação
* **Arquivos**:
  * `setup.sh`: Script de automação do ambiente, clone do Isaac Lab e sincronização com `uv`.
  * `rl_nav/scripts/tools/plot_trajectory.py`: Avaliação autônoma da política em modo headless e renderização de trajetórias 2D.
* **Origem**: Desenvolvimento Próprio.

---

### G. Sinalizador Visual de Orientação Frontal
* **Arquivos**:
  * `rl_nav/ext/husky/husky.urdf` (`front_indicator_link`).
  * `rl_nav/ext/husky/husky_asset/husky/payloads/base.usda` e `materials.usda` (`yellow_indicator`).
* **Origem**: Desenvolvimento Próprio.
* **Descrição**: Marcador visual geométrico posicionado na parte dianteira superior do chassi ($x = +0.24\text{ m}, z = 0.22\text{ m}$) para identificação visual da orientação do robô em simulação e no RViz 2.

---

### H. Ponte ROS 2 Humble e Perfil RViz 2
* **Arquivos**:
  * `rl_nav/scripts/tools/play_ros2.py`: Nó de inferência e transmissão de telemetria.
  * `rl_nav/scripts/tools/ros2_relay.py`: Nó relay executado em Python 3.10 nativo para ROS 2 Humble.
  * `rl_nav/scripts/tools/husky_view.rviz`: Arquivo de configuração de visualização para o RViz 2.
* **Origem**: Desenvolvimento Próprio.
* **Descrição**: Arquitetura desacoplada via socket UDP local para interoperabilidade entre o runtime Python 3.12 (Isaac Lab) e os nós do ROS 2 Humble (Python 3.10), publicando tópicos de odometria, velocidade, laser scan, trajetória e transformações TF.

---

### I. Algoritmo Multiobjetivo MOPPO (Multi-Objective PPO)
* **Arquivos**:
  * Pacote do algoritmo: `rl_nav/src/rl_nav/algorithms/moppo/`
    * `moppo.py`: Subclasse de `rsl_rl.algorithms.PPO` com cálculo de GAE vetorial e escalarização de vantagens de Pareto ($A^{\mathbf{w}} = \mathbf{w} \cdot \mathbf{A}$). Reutiliza o loop de otimização, normalizadores e clipping do PPO nativo.
    * `rollout_storage.py`: Subclasse de `rsl_rl.storage.RolloutStorage` para tensores multiobjetivo em GPU.
  * Extensão do MDP e Configurações:
    * `rl_nav/src/rl_nav/tasks/nav/mdp/events.py` (`sample_preference_vector`).
    * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py` (`preference_vector`).
    * `rl_nav/src/rl_nav/tasks/nav/config/husky/agents/moppo_cfg.py` (`HuskyMOPPORunnerCfg`).
    * `rl_nav/src/rl_nav/tasks/nav/config/husky/env_cfg.py` (`HuskyNavMOPPOEnvCfg`).
  * Execução:
    * Integração nativa com a CLI oficial do Isaac Lab (`isaaclab train --task RLNav-Husky-MOPPO-v0`).
* **Fundamentação Teórica e Literatura Científica**:
  1. **Disney Research / SIGGRAPH 2025**:
     * Referência: Alegre, L. N., et al., "AMOR: Adapting Multi-Objective Reinforcement Learning for Character Animation and Locomotion", *ACM Transactions on Graphics (TOG)*, Proceedings of ACM SIGGRAPH 2025.
     * Equações e Formulação: Seção 4 ("Algorithmic Extensions - MOPPO"), Equações (4) e (5):
       * Política condicionada à preferência: $\pi(a_t \mid s_t, \mathbf{w})$.
       * Crítico vetorial multi-cabeça: $\mathbf{V}^\pi(s, \mathbf{w}) = \mathbb{E}_\pi \left[ \sum_{t \ge 0} \gamma^t \mathbf{r}_t \right] \in \mathbb{R}^K$.
       * Vantagem Generalizada (GAE) vetorial calculada por objetivo $k$:
         $$\delta_t^{(k)} = r_t^{(k)} + \gamma V_k(s_{t+1}, \mathbf{w}) (1 - d_t) - V_k(s_t, \mathbf{w})$$
         $$A_t^{(k)} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^{(k)}$$
       * Escalarização de vantagens no espaço tangente de Pareto:
         $$A_t^{\mathbf{w}} = \mathbf{w}^T \mathbf{A}_t = \sum_{k=1}^K w_k A_t^{(k)}$$
       * Amostragem de preferências no simplex $\Delta^{K-1}$: $\mathbf{w} \sim \text{Dirichlet}(\boldsymbol{\alpha})$ com $\boldsymbol{\alpha} = [1, 1, 1]$ para garantia de cobertura uniforme da fronteira.
  2. **Convergência de Crítico Vetorial Contínuo (NeurIPS 2019)**:
     * Referência: Yang, R., Sun, X., & Narasimhan, K., "A Generalized Algorithm for Multi-Objective Reinforcement Learning and Policy Adaptation", *Advances in Neural Information Processing Systems (NeurIPS 2019)*, Vol. 32.
     * Teorema: Regressão simultânea do erro quadrático médio multiobjetivo $\mathcal{L}_{\text{critic}} = \frac{1}{K} \sum_{k=1}^K (V_k(s, \mathbf{w}) - R_k)^2$ converge para a superfície de valor ótima sobre a variedade contínua de preferências $\mathbf{w}$.
  3. **Benchmark e Protocolo MORL (JAIR 2023)**:
     * Referência: Alegre, L. N., Felten, F., Bazzan, A. L., & Silva, F. L., "MORL-Baselines: Procedural Multi-Objective Reinforcement Learning Baselines", *Journal of Artificial Intelligence Research (JAIR)*, 2023.
     * Diretriz: Padronização de buffers de transições multiobjetivo e registro separado de retornos episódicos por objetivo.
  4. **Fundamentação em GPI, Incerteza Epistêmica e MOTD3 (JAAMAS 2026)**:
     * Referência: Alegre, L. N., Bazzan, A. L. C., Roijers, D. M., Nowé, A., & Silva, B. C., "Generalized policy improvement for efficient and robust multi-objective reinforcement learning", *Autonomous Agents and Multi-Agent Systems*, 40(12), 2026. https://doi.org/10.1007/s10458-026-09736-w
     * Fundamentação: Teoria de *corner weights* para priorização ativa de preferências de Pareto, formulação de uGPI via *Lower Confidence Bound* (LCB) para atenuação de oscilações por incerteza epistêmica e o algoritmo MOTD3 como baseline off-policy contínuo.
* **Decomposição Canônica dos $K=3$ Objetivos no AMOR-Nav**:
  * **Objetivo 1 ($R_{\text{progress}}$ — Progresso e Navegação)**:
    Soma ponderada dos termos `progress_toward_target`, `forward_velocity_reward`, `target_reached_bonus` e `is_alive`.
  * **Objetivo 2 ($R_{\text{safety}}$ — Segurança e Alinhamento)**:
    Soma ponderada dos termos `obstacle_safety_penalty`, `speed_near_obstacle_penalty` (DWA / ISO 3691-4), `collision_penalty`, `heading_alignment_penalty` e `angular_velocity_penalty`.
  * **Objetivo 3 ($R_{\text{smooth}}$ — Suavidade de Controle)**:
    Termo de penalidade por variação de ação `action_rate_l2` ($\|\mathbf{a}_t - \mathbf{a}_{t-1}\|^2$).

---

### J. Cenário de Navegação Realista: Corredor Confinado com Gargalo e Praça Aberta
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/config/husky/env_cfg.py` (`NavSceneCfg`, `EventCfg`, `HuskyNavEnvCfg`).
* **Origem**: Desenvolvimento Próprio, com embasamento nas normas de segurança para AGVs (ISO 3691-4:2023) e benchmarks de navegação em robótica móvel (Arena-Bench / DWA Fox et al., 1997).
* **Descrição**:
  * Ambiente composto por corredor delimitado por paredes físicas colidíveis de $2.6\text{ m}$ de largura livre e área aberta adjacente para dispersão.
  * 4 obstáculos cilíndricos com propriedades cinemáticas USD, randomizados proceduralmente em cada reinicialização (`reset_obstacle_1` a `reset_obstacle_4`), formando um gargalo duplo no meio do corredor e dispersão na saída.
  * O cenário foi concebido especificamente para prover a diversidade contextual necessária ao treinamento da Política de Alto Nível (HLP) hierárquica, que alternará dinamicamente as preferências de Pareto $w_t \in \Delta^2$ entre regimes de alta cautela e regimes de alta velocidade.
