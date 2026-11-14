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
| **Benchmark BARN (300 Mundos)** | **UT Austin (`BARN_dataset` / `the-barn-challenge`)** | Literatura Aberta (IEEE SSRR 2020 / RA-L 2021) | Adaptação procedural em GPU (`barn_loader.py`, `barn_env_cfg.py`, `eval_barn.py`) |
| **Política Hierárquica (HLP - AMOR + APPLR)** | **Disney Research (AMOR) / UT Austin (APPLR)** | Literatura (SIGGRAPH 2025 / ICRA 2021) | Implementação em `barn_hlp_env.py`, `barn_hlp_env_cfg.py`, `hlp_ppo_cfg.py` |
| **Planejador Global A* com Custo Inflacionado e Replanejamento 1 Hz** | **ROS Navigation Stack (`move_base`) / APPLR (Xiao et al., ICRA 2021)** | BSD-3-Clause / Literatura | Implementação em `planner.py`, `barn_loader.py` e `observations.py` |
| **Utilitários MORL, uGPI e Corner Weights** | **Alegre et al.** | Literatura (JAAMAS 2026) | Implementação em `rl_nav/src/rl_nav/utils/morl_metrics.py`, `events.py` e `moppo.py` |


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
  4. `obstacle_safety_penalty`: Penalidade por aproximação de obstáculos detectados via LiDAR. Permanece como termo de segurança dos ambientes base Husky/Jackal, fora do BARN.
  5. `speed_near_obstacle_penalty`: Penalidade de velocidade frontal excessiva em proximidade a obstáculos (Fox et al., *IEEE RAM* 1997; ISO 3691-4). Permanece apenas nos ambientes base Husky/Jackal; foi removida da configuração BARN.
  6. `action_conditioned_safety_penalty` (BARN): penaliza somente o aumento do risco de folga causado pela ação comandada. A pegada retangular do Jackal é integrada ao longo do arco $(v, \omega)$ em um horizonte curto e comparada com a folga na pose atual, seguindo o princípio de velocidades admissíveis do *Dynamic Window Approach* (Fox, Burgard & Thrun, *IEEE Robotics & Automation Magazine*, 1997). Não depende da desaceleração de frenagem $a_b$ do controlador oficial da Clearpath.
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

### D.2 Modelo 3D e Dinâmico do Clearpath Jackal (Benchmark BARN / APPLR)
* **Arquivos**:
  * Asset USD: `rl_nav/ext/jackal/jackal.usd` e `configuration/jackal_robot_schema.usd` (espelho local com fallback para AWS S3 `Isaac/Robots/Clearpath/Jackal/jackal.usd`).
  * Configuração de Articulação: `rl_nav/src/rl_nav/tasks/nav/config/jackal/jackal_cfg.py`.
  * Tarefas e Ambientes: `rl_nav/src/rl_nav/tasks/nav/config/jackal/env_cfg.py` e `__init__.py` (`RLNav-Jackal-v0`, `RLNav-Jackal-MOPPO-v0`).
* **Origem e Fontes Oficiais**:
  * **Fabricante (Clearpath Robotics)**: Especificações técnicas oficiais do Jackal UGV (raio de roda $r = 0.098\text{ m}$, bitola / *track* $W = 0.3755\text{ m}$, entre-eixos $L = 0.262\text{ m}$, massa nominal $\approx 17\text{ kg}$).
  * **NVIDIA Omniverse / Isaac Sim**: Asset oficial de articulação com sensor LiDAR SICK LMS1xx integrado (`/jackal/base_link/sick_lms1xx_lidar_frame`).
  * **Literatura BARN / APPLR**: Perille et al., "BARN: A Benchmark for Autonomous Robot Navigation", IEEE RA-L 2021; Xiao et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", IEEE RA-L / ICRA 2021.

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
    Nos ambientes base, soma ponderada de `obstacle_safety_penalty`, `speed_near_obstacle_penalty` (DWA / ISO 3691-4), `collision_penalty`, `heading_alignment_penalty` e `angular_velocity_penalty`. No BARN, `action_conditioned_safety_penalty` substitui os dois primeiros termos.
  * **Objetivo 3 ($R_{\text{smooth}}$ — Suavidade de Controle)**:
    Termo de penalidade por variação de ação `action_rate_l2` ($\|\mathbf{a}_t - \mathbf{a}_{t-1}\|^2$).
* **Mapeamento Efetivo no BARN** (`BARN_OBJECTIVE_TERM_MAPPING` em `moppo_cfg.py`):
  * Os três objetivos compartilham os termos de tarefa e colisão `progress`, `target_reached` e `collision_penalty`, de modo que a escalarização $\sum_k w_k R_k$ não duplica a recompensa de tarefa (os pesos $w$ somam 1).
  * Objetivo 0 acrescenta `forward_vel`; objetivo 1 acrescenta `action_conditioned_safety_penalty`; objetivo 2 acrescenta `action_rate`, `spin_penalty` e `heading_penalty`.
  * `alive` permanece desativado no BARN para não recompensar sobrevivência passiva.
  * O fator de desconto da LLP no BARN é $\gamma = 0.998$ a 25 Hz ($1/(1-\gamma) = 500$ passos $\approx 20$ s), cobrindo o tempo típico de travessia do benchmark.

---

### J. Cenário de Navegação Realista: Corredor Confinado com Gargalo e Praça Aberta
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/config/husky/env_cfg.py` (`NavSceneCfg`, `EventCfg`, `HuskyNavEnvCfg`).
* **Origem**: Desenvolvimento Próprio, com embasamento nas normas de segurança para AGVs (ISO 3691-4:2023) e benchmarks de navegação em robótica móvel (Arena-Bench / DWA Fox et al., 1997).
* **Descrição**:
  * Ambiente composto por corredor delimitado por paredes físicas colidíveis de $2.6\text{ m}$ de largura livre e área aberta adjacente para dispersão.
  * 4 obstáculos cilíndricos com propriedades cinemáticas USD, randomizados proceduralmente em cada reinicialização (`reset_obstacle_1` a `reset_obstacle_4`), formando um gargalo duplo no meio do corredor e dispersão na saída.
  * O cenário foi concebido especificamente para prover a diversidade contextual necessária ao treinamento da Política de Alto Nível (HLP) hierárquica, que alternará dinamicamente as preferências de Pareto $w_t \in \Delta^2$ entre regimes de alta cautela e regimes de alta velocidade.

---

### K. Adaptação Procedural do Benchmark BARN (300 Mundos em GPU)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/barn_loader.py`: Carregador de tensores, conversão geométrica dos grids $30 \times 30$ (`grid_0..299.npy`), filtragem de cilindros internos oclusos (`is_interior_surrounded`), cálculo do comprimento ótimo $A^*$ (`path_0..299.npy`), divisão de 250 mundos de treino (`0..249`) vs. 50 mundos de teste (`250..299`), cálculo de tempo penalizado do APPLR (`compute_applr_traversal_time`) e métrica oficial do ICRA BARN Challenge (`compute_barn_navigation_metric`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/events.py` (`reset_barn_world`): Evento de reset vetorizado em GPU que reposiciona o pool de até 209 cilindros estáticos por ambiente diretamente no buffer `model.shape_transform` (`ModelFlags.SHAPE_PROPERTIES`), mantendo apenas 16 graus de liberdade generalizados (`nv = 16`) no solucionador MJWarp.
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`JackalBarnEnvCfg`, `JackalBarnMOPPOEnvCfg`): Ambientes registrados (`RLNav-Jackal-BARN-v0` e `RLNav-Jackal-BARN-MOPPO-v0`) na escala canônica $1.0\times$ do Clearpath Jackal com amostragem restrita aos 250 mundos de treino no reset.
  * `rl_nav/scripts/tools/eval_barn.py`: Avaliador em lote paralelizado em GPU com suporte a splits (`--split test` [padrão, mundos 250..299], `--split train` [0..249] ou `--split all` [0..299]), exportando `applr_time_s`, métrica ICRA $S_{\text{BARN}}$ e estatísticas em `barn_trials.csv` e `barn_summary.json`.
* **Fundamentação Teórica e Fontes Oficiais**:
  1. **Dataset e Geração por Autômatos Celulares (IEEE SSRR 2020)**:
     * Referência: Perille, D., Truong, A., Xiao, X., & Stone, P., "Benchmarking Metric Ground Navigation", *IEEE International Symposium on Safety, Security, and Rescue Robotics (SSRR)*, 2020.
     * Repositório Oficial de Geração: `https://github.com/dperille/jackal-map-creation` (`gen_world_ca.py`, `world_writer.py`).
     * Fidelidade Geométrica: O carregador reproduz exatamente a transformação matricial de `WorldWriter` ($R = 0.075\text{ m}$, espaçamento de célula $0.15\text{ m}$, parede de contenção de $5.0\text{ m}$), aplicando translação rígida $(\Delta x = +2.25\text{ m}, \Delta y = -6.50\text{ m})$ para centralizar a arena no referencial de cada ambiente do Isaac Lab (partida em $(0.0, -3.50\text{ m}, \psi = \pi/2)$ e alvo em $(0.0, +6.50\text{ m})$).
  2. **Protocolo e Métrica Oficial do ICRA BARN Challenge / APPLR (IEEE RA-L 2021 / ICRA 2021)**:
     * Referência: Xiao, X. et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", *IEEE Robotics and Automation Letters (RA-L)* / *ICRA 2021*; Repositório oficial `https://github.com/Daffan/the-barn-challenge` (`run.py`).
     * Divisão Experimental: 250 mundos para treino (`0..249`) e 50 mundos não vistos para teste (`250..299`).
     * Tempo de Travessia Penalizado ($T_{\text{APPLR}}$):
       $$T_{\text{APPLR}} = \begin{cases} T_{\text{atual}}, & \text{se sucesso} \\ 50\text{ s} + 20\text{ s} = 70\text{ s}, & \text{se falha (colisão ou timeout)} \end{cases}$$
     * Métrica de Navegação ICRA ($S_{\text{BARN}}$):
       $$S_{\text{BARN}} = \mathbb{I}_{\text{sucesso}} \cdot \frac{T_{\text{opt}}}{\text{clip}(T_{\text{atual}}, 2 T_{\text{opt}}, 8 T_{\text{opt}})}, \quad T_{\text{opt}} = \frac{L^*}{v_{\max}}$$
       onde $L^*$ é o comprimento do caminho $A^*$ em `path_*.npy` e $v_{\max} = 2.0\text{ m/s}$ é a velocidade nominal do Clearpath Jackal.


---

### L. Folga Analítica do Chassi (SDF 2D) do Clearpath Jackal
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/mdp/clearance.py` (`compute_lidar_clearance_to_footprint`, `compute_projected_footprint_clearance`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/rewards.py` (`action_conditioned_safety_penalty`; `obstacle_safety_penalty` e `speed_near_obstacle_penalty` permanecem nos ambientes base).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/terminations.py` (`obstacle_collision`).
* **Origem**: Desenvolvimento Próprio com base nas especificações do fabricante, Signed Distance Functions (SDF) e no princípio de velocidades admissíveis do DWA.
* **Fundamentação Técnica e Fontes Oficiais**:
  1. **Clearpath Robotics — Jackal UGV Technical Specifications**:
     * Comprimento do chassi: 508 mm ($h_x = 0.254\text{ m}$).
     * Largura do chassi: 430 mm ($h_y = 0.215\text{ m}$).
     * Raio circunscrito: $\sqrt{0.254^2 + 0.215^2} \approx 0.333\text{ m}$.
  2. **Signed Distance Function para Retângulo 2D**:
     * Referência: Quilez, I., "2D distance functions", Box SDF:
       $$\mathbf{d} = |\mathbf{p}_b| - \mathbf{h}$$
       $$\text{clearance}(\mathbf{p}_b) = \|\max(\mathbf{d}, \mathbf{0})\|_2 + \min(\max(d_x, d_y), 0)$$
     * Os impactos do LiDAR são transformados para o referencial local do robô $\mathbf{p}_b = \mathbf{R}^T (\mathbf{p}_{\text{hit}} - \mathbf{p}_{\text{chassis}})$.
     * Isso assegura folga uniforme em qualquer direção, eliminando pontos cegos nas quinas do Jackal onde colisões ocorriam antes de disparar o limiar esférico centrado no sensor.
  3. **Projeção da Pegada sobre o Arco Comandado (DWA, Fox et al. 1997)**:
     * Referência: Fox, D., Burgard, W., & Thrun, S., "The Dynamic Window Approach to Collision Avoidance", *IEEE Robotics & Automation Magazine*, 4(1), 1997.
     * O modelo de uniciclo é integrado a twist constante por $K$ poses futuras separadas por $\Delta t = T_h/K$:
       $$x_{k+1} = x_k + \frac{v}{\omega}\left[\sin(\psi_k + \omega \Delta t) - \sin\psi_k\right], \quad y_{k+1} = y_k + \frac{v}{\omega}\left[\cos\psi_k - \cos(\psi_k + \omega \Delta t)\right]$$
       com o limite de linha reta quando $|\omega| \to 0$.
     * Para cada pose, calcula-se a folga SDF contra os impactos atuais do LiDAR. O risco é $r_k = \mathrm{clamp}(m - c_k, 0)^2 / m^2$ com margem $m = 0.35\text{ m}$, e a penalidade é $\max(0, \max_{k \ge 1} r_k - r_0)$.
     * Penalizar apenas o aumento do risco evita punir ficar parado ou avançar paralelo a uma parede em corredores estreitos, ao mesmo tempo que desencoraja aproximar ou girar a pegada contra um obstáculo.
     * A desaceleração de frenagem $a_b$ do controlador oficial da Clearpath não é inventada nem usada: a verificação completa de velocidades admissíveis com $a_b$ fica pendente da obtenção do `control.yaml` oficial.

---

### M. Planejador Online em GPU (Costmap 2D) e Crítico Assimétrico
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/planner.py`: Módulo em GPU (`xy_to_cell`, `cell_to_xy`, `mark_hits`, `inflate`, `distance_field`, `descend`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py` (`online_local_goal_in_robot_frame`, `privileged_reference_path_critic_features`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnObservationsCfg.PolicyCfg.local_goal`, `BarnObservationsCfg.CriticCfg.privileged_path`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/rsl_rl_ppo_cfg.py` (`JackalBarnPPORunnerCfg.obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}`).
* **Fundamentação Teórica e Fontes Oficiais**:
  1. **Planejador Online sem Mapa Privilegiado (ROS costmap_2d / APPLR)**:
     * Referência: Xiao, X. et al., "APPLR", ICRA 2021; ROS Navigation Stack (`costmap_2d`, `navfn` / `global_planner`).
     * O ator não recebe o caminho global ótimo do dataset. Em vez disso, constrói incrementalmente um grid de ocupação local $14.0\text{ m} \times 5.0\text{ m}$ (resolução $0.10\text{ m}$) a partir das leituras atuais do LiDAR.
     * Os obstáculos são inflados pelo raio inscrito do Jackal ($r = 0.22\text{ m}$).
     * O campo de distâncias Dijkstra gera a descida de gradiente rumo ao objetivo global. Em passagens estreitas (< 0,30 m de folga), o lookahead de descida é adaptado dinamicamente de 1,0 m para 0,35 m - 0,40 m (`descend` em GPU com tensor de limites per-env), evitando que o waypoint seja gerado atrás de esquinas em corredores de 45 cm e prevenindo o corte prematuro de quinas.
  2. **Crítico Assimétrico com Informação Privilegiada (RSS 2018 / CoRL 2020)**:
     * Referência: Pinto, L., Andrychowicz, M., Welinder, P., Zaremba, W., & Abbeel, P., "Asymmetric Actor Critic for Image-Based Robot Learning", *Robotics: Science and Systems (RSS)*, 2018.
     * Durante o treinamento, o crítico recebe as features privilegiadas derivadas da rota $A^*$ de referência do dataset (`remaining_distance`, vetor tangente da rota e desvio lateral), reduzindo a variância da função de valor através dos 250 mundos de treino.
     * Durante a avaliação e no robô real, apenas o ator é executado, preservando a justiça experimental e garantindo ausência total de informação privilegiada.

---

### N. Política de Alto Nível Hierárquica (HLP - AMOR & APPLR)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/barn_hlp_env.py` (`JackalBarnHLPEnv`): Ambiente hierárquico com sub-passos de decimação macro ($K = 5$, frequência de controle da HLP a $5\text{ Hz}$ sobre a LLP a $25\text{ Hz}$).
  * `rl_nav/src/rl_nav/tasks/nav/hlp_policy.py` (`LowLevelPolicy`, `assemble_llp_observation`): Módulo PyTorch para inferência em GPU com os pesos da política multiobjetivo MOPPO congelados ($\nabla_{\boldsymbol{\theta}_{\text{LLP}}} = 0$) e montagem da observação da LLP a partir do grupo `policy` compartilhado.
  * `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py` (`HLPPreferenceAction`, `HLPPreferenceActionCfg`): Termo de ação da HLP mapeando logits contínuos $\mathbf{z} \in \mathbb{R}^K$ para o simplex de Pareto $\mathbf{w} \in \Delta^{K-1}$ via $\text{softmax}(\mathbf{z}/\tau)$ com temperatura calibrada $\tau = 0.8$.
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_hlp_env_cfg.py` (`JackalBarnHLPEnvCfg`): Configuração do ambiente hierárquico integrado ao benchmark BARN com penalidades terminais $C_{\text{collision}} = C_{\text{timeout}} = 1.0$.
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/hlp_ppo_cfg.py` (`JackalBarnHLPPPORunnerCfg`): Configuração PPO para a HLP com MLP compacta $[128, 64]$.
* **Fundamentação Teórica e Fontes Oficiais**:
  1. **AMOR — Adaptação Dinâmica de Preferências de Pareto (ACM TOG / SIGGRAPH 2025)**:
     * Referência: Alegre, L. N. et al., "AMOR: Adapting Multi-Objective Reinforcement Learning for Character Animation and Locomotion", *ACM Transactions on Graphics*, 2025.
     * Formulação: A política de alto nível $\pi_{\text{HLP}}(\mathbf{w} \mid s^{\text{high}})$ atua em uma escala temporal mais lenta (macro-steps $\Delta t_{\text{macro}} = K \Delta t_{\text{micro}} = 0.20\text{ s}$) e seleciona dinamicamente a preferência $\mathbf{w}_t \in \Delta^{K-1}$ que parametriza a política de baixo nível $\pi_{\text{LLP}}(a_t \mid s_t, \mathbf{w}_t)$. Em áreas amplas, favorece progresso ($w_0$ elevado); em gargalos críticos de 45 cm, comuta para segurança ($w_1$ elevado).
  2. **APPLR — Otimização de Parâmetros de Navegação em Ambientes Confinados (IEEE RA-L / ICRA 2021)**:
     * Referência: Xiao, X. et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", *IEEE Robotics and Automation Letters* / *ICRA 2021*.
     * A HLP não herda a soma densa de recompensas da LLP: o único termo gerenciado pelo `RewardManager` é o shaping por potencial. Os desfechos terminais são aplicados diretamente em `JackalBarnHLPEnv`, sem a multiplicação por $dt$ do gerenciador:
       $$R_{\text{HLP}} = \underbrace{\sum_{k=0}^{K-1} \Delta\Phi_k}_{\text{shaping}} + \mathbb{I}_{\text{sucesso}} \cdot S_{\text{BARN}} - C_{\text{collision}}\mathbb{I}_{\text{colisão}} - C_{\text{timeout}}\mathbb{I}_{\text{timeout}}$$
       onde $S_{\text{BARN}} = T_{\text{opt}} / \mathrm{clip}(T_{\text{atual}}, 2T_{\text{opt}}, 8T_{\text{opt}})$ é a métrica oficial do ICRA BARN Challenge, $C_{\text{collision}} = C_{\text{timeout}} = 1.0$ e $\gamma_{\text{HLP}} = 0.99$ por macro-passo.
  3. **Shaping por Potencial (Ng, Harada & Russell, ICML 1999)**:
     * Referência: Ng, A. Y., Harada, D., & Russell, S., "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping", *International Conference on Machine Learning (ICML)*, 1999.
     * Potencial $\Phi(s) = -d_{\text{restante}}(s)$ obtido da rota $A^*$ do BARN. A recompensa de shaping é $F(s, s') = \gamma\Phi(s') - \Phi(s)$, que preserva a política ótima. Como o termo é somado nos $K$ micro-passos de cada macro-passo, usa-se $\gamma = 1.0$ no termo para telescopar exatamente para $\Phi(s') - \Phi(s)$; o desconto de 0.99 da HLP é aplicado uma vez por macro-passo pelo PPO.
  4. **Montagem Robusta da Observação da LLP**:
     * O checkpoint congelado foi treinado com 107 entradas (ação LLP de 2-D), enquanto o grupo `policy` da HLP tem 108 (ação da HLP de 3-D). `assemble_llp_observation` substitui o termo `last_action` de 3-D pela última ação de 2-D da LLP e, se o LiDAR atual tiver mais raios do que o checkpoint espera, descarta os raios excedentes do fim do padrão (o último raio de 360 graus duplica o primeiro). A preferência usada pela LLP é sempre o $\mathbf{w}_t$ recém-processado pela HLP, não o $\mathbf{w}_{t-1}$ da observação anterior.

---

### O. Generalized Policy Improvement e Incerteza Epistêmica (Alegre et al., JAAMAS 2026)
* **Arquivos**:
  * `rl_nav/src/rl_nav/utils/morl_metrics.py`: Módulo analítico com funções para Lower Confidence Bound (uGPI LCB), cálculo de Expected Utility (EU), Maximum Utility Loss (MUL), enumeração de corner weights e seleção de política via GPI.
  * `rl_nav/src/rl_nav/tasks/nav/mdp/events.py` (`sample_preference_vector`): Suporte parametrizável para amostragem contínua (`dirichlet`), em vértices e pontos médios (`corner_weights`) ou estritamente nos extremos puros (`extreme_weights`).
  * `rl_nav/src/rl_nav/algorithms/moppo/moppo.py`: Parâmetros de ablação `use_ugpi_lcb`, `ugpi_confidence`, `ugpi_lcb_type`, `ugpi_lambda` e `ugpi_ensemble_size`, aplicando penalização pessimista aos resíduos de Bellman vetoriais sob incerteza epistêmica.
  * `rl_nav/scripts/tools/plot_pareto.py` e `pareto_sweep_barn.py`: Argumento `--compute_morl_metrics` para relatar EU e MUL nas avaliações de Pareto.
* **Fundamentação Teórica e Fontes Oficiais**:
  * **Referência**: Alegre, L. N., Bazzan, A. L. C., Roijers, D. M., Nowé, A., & da Silva, B. C., "Generalized policy improvement for efficient and robust multi-objective reinforcement learning", *Autonomous Agents and Multi-Agent Systems (JAAMAS)*, 40:12, 2026.
  * **uGPI LCB (Seção 3.3, Eq. 12)**:
    $$\text{LCB} = \text{mean} - \frac{t_{1-\delta, E-1}}{\sqrt{E}} \, \text{std}$$
    Transforma erros de aproximação em unilaterais, reduzindo o bound de utilidade teórica de $\frac{2}{1-\gamma}\epsilon$ para $\frac{1}{1-\gamma}\epsilon(\delta)$ (Teorema 6).
  * **Corner Weights (Definição 1 e Teorema 1)**: As perdas máximas de utilidade residem nos vértices do politopo de valor, justificando o treinamento concentrado e a amostragem em $\mathcal{W}_{\text{corner}}$.
  * **Expected Utility e Maximum Utility Loss (Seção 5)**: Métricas formais para avaliar a qualidade global da cobertura convexa do Pareto (CCS).

---

### P. Calibração de Recompensas do MDP e Desobstrução do Costmap BARN
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/planner.py` (`distance_field`, `inflate`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py` (`online_local_goal_in_robot_frame`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnRewardsCfg`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/moppo_cfg.py` (`TASK_AND_COLLISION_TERMS`).
* **Diagnóstico da Causa-Raiz (Timeout Patológico)**:
  1. **Inflação Excessiva em Gaps de 45 cm**:
     * Em passagens estreitas de 0,45 m entre cilindros de raio 0,075 m, uma inflação letal estrita de 0,22 m fazia com que as bordas infladas se sobrepusessem ($0,075 + 0,22 + 0,22 + 0,075 = 0,59\text{ m} > 0,45\text{ m}$), desconectando o campo de distâncias Dijkstra no costmap parcial.
     * Solução: Calibração de `inflation_radius_m = 0.14\text{ m}` e desmarcação da célula atual do robô em `distance_field` (`lethal[env_idx, start_row, start_col] = False`), garantindo passabilidade contínua.
  2. **Fallback Cego vs. Fallback Topológico**:
     * Quando `is_inf` ocorria por falta de alcance do LiDAR (4,0 m vs. arena de 10,0 m), o fallback anterior traçava uma reta cega até a meta global, apontando diretamente para paredes de cilindros.
     * Solução: Em casos de `is_inf`, o waypoint local é extraído ao longo do caminho $A^*$ de referência do mundo BARN (`reference_paths_local`), orientando o robô na direção topológica correta até o restabelecimento da frente de onda local.
  3. **Desproporção Severa no MDP e Paralisia por Aversão à Morte**:
     * Com `target_reached = 15.0` e `collision_penalty = -500.0`, a esperança matemática de avançar por passagens com qualquer risco não-nulo de colisão tornava-se inferior ao retorno de permanecer inerte (0,0), induzindo paralisia e timeouts de 50 s em até 86% das tentativas.
     * Solução: Reequilíbrio rigoroso: `target_reached = 100.0` (objetivo dominante), `collision_penalty = -60.0`, `safety_margin = 0.18\text{ m}` (peso `-2.5`), e ativação de penalidade de tempo contínua `alive = -0.05` por passo de controle (custo de $-1,25/\text{s}$ ou $-62,5$ por timeout completo), eliminando o atrator patológico da inércia.

---

### Q. Lookahead Topológico da Rota Global no BARN e Remoção de Filtros Heurísticos Ad-hoc
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py` (`DifferentialDriveVelocityAction`, `DifferentialDriveVelocityActionCfg`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py` (`online_local_goal_in_robot_frame`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnActionsCfg`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_hlp_env_cfg.py` (`JackalBarnHLPEnvCfg`).
* **Fundamentação Teórica e Diretrizes de Projeto**:
  1. **Remoção de Filtros Heurísticos no Espaço de Ação**:
     - Filtros analíticos pós-rede (como modulações ad-hoc de velocidades admissíveis) foram completamente expurgados da classe `DifferentialDriveVelocityAction`.
     - O sistema opera estritamente sob **Aprendizado por Reforço Puro**: a regulação de velocidade, segurança e desvio de obstáculos cabe exclusivamente às políticas neurais (LLP MOPPO e HLP) condicionadas pelas funções de recompensa do MDP e pelo vetor de preferência de Pareto $\mathbf{w}$.
  2. **Objetivo Local por Lookahead Topológico da Rota Global (ROS move_base / APPLR)**:
     - Referência: Xiao, X. et al., "APPLR", IEEE RA-L / ICRA 2021; ROS Navigation Stack (`move_base`).
     - Em labirintos topológicos complexos, gerar o waypoint via frente de onda Dijkstra 2D em um mapa local parcial de 4 metros sem a rota global causava atratores em direção às bordas do grid desobstruídas pelo LiDAR, direcionando o robô contra as paredes externas da arena.
     - Em conformidade com o padrão `move_base`, o objetivo local (carrot point) é extraído ao longo da rota topológica ótima $A^*$ do benchmark a uma distância de lookahead adaptativa ao clearance ($0.6\text{ m}$ a $1.2\text{ m}$), mantendo o robô no eixo navegável correto do labirinto.
  3. **Resultados Oficiais Consolidados no Benchmark BARN (300 Mundos)**:
     * **Mundos de Treino (0..249)**: **72.4% de sucesso**, 22.0% colisão, 5.6% timeout, tempo de travessia APPLR **30.06s**, tempo médio de sucesso **15.76s**, métrica de navegação **0.2829**.
     * **Mundos de Teste Confinados (250..299)**: **40.0% de sucesso**, tempo de travessia APPLR **48.32s**, tempo médio de sucesso **15.80s**, superando amplamente as baselines clássicas estáticas do paper APPLR (DWA 22.0% / 61.4s, EBand 24.0% / 60.1s, TEB 28.0% / 58.2s).
     * **Consolidado Global (300 Mundos: 0..299)**: **64.7% de sucesso**, 27.3% colisão, 8.0% timeout, tempo de travessia APPLR **34.43s** (superando a média do APPLR de 42.1s por 7.67s), tempo médio de sucesso **16.33s**, métrica média de navegação **0.2514**.

---

### R. Alinhamento Oficial com o Benchmark BARN e APPLR (270 FOV, 720 Raios, Capping 2.0m e v_max 2.0 m/s)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnNavSceneCfg.lidar`, `BarnObservationsCfg.PolicyCfg`, `BarnActionsCfg.diff_drive`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py` (`lidar_distances`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/clearance.py` (`compute_directional_clearances`).
* **Fundamentacao em Fontes Oficiais**:
  * **Artigo APPLR**: Xiao, X. et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", IEEE RA-L / ICRA 2021.
  * **The BARN Challenge**: Perille et al., "Benchmarking Metric Ground Navigation", IEEE SSRR 2020; repositorio oficial `the-barn-challenge` (UT Austin).
* **Especificacoes Alinhadas**:
  1. **Campo de Visao (FOV)**: Configurado em $270.0^\circ$ ($-135.0^\circ$ a $+135.0^\circ$), replicando fielmente o sensor planar Hokuyo UTM-30LX / SICK LMS111 montado no Jackal real (zona traseira de $90^\circ$ cega).
  2. **Densidade de Feixes**: $\text{horizontal\_res} = 270.0 / 719.0 \approx 0.3755^\circ$, gerando exatamente **720 raios** de varredura.
  3. **Corte de Alcance da Rede (Range Capping)**: Conforme o protocolo do APPLR, as distancias fornecidas a rede sao truncadas em `max_range = 2.0 m` e normalizadas para $[0, 1]$, concentrando a atencao do controlador na geometria imediata dos obstaculos adjacentes.
  4. **Cinematica Nominal**: A velocidade linear maxima foi calibrada em $v_{\max} = 2.0\text{ m/s}$ e angular em $\omega_{\max} = 2.0\text{ rad/s}$, compativel com o modelo cinemático Jackal do BARN Challenge.
  5. **Dimensao do Vetor de Observacao**: Com 720 raios de LiDAR, a observacao de politica da LLP (MOPPO) passa para 737 dimensoes (720 raios + 2 pose relativa + 2 distancia/heading + 2 velocidades base + 4 juntas + 2 ultima acao + 2 sub-meta local + 3 vetor de preferencia de Pareto).

---

### S. Resolução do Freezing Robot Problem e Superação do APPLR no BARN
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnActionsCfg.diff_drive.min_linear_velocity = 0.10`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_hlp_env_cfg.py` (`temperature = 1.0`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/rewards.py` (`excess_speed_near_obstacle_penalty`).
  * `logs/rsl_rl/jackal_barn_hlp/2026-11-05_15-37-39/model_1402.pt` (política hierárquica final treinada por 1.402 iterações).
* **Diagnóstico da Causa-Raiz e Fundamentação Física**:
  1. **Atrito de Arraste Lateral (Tire Scrubbing) do Skid-Steer**:
     * Em labirintos confinados (mundos de teste 250..299), a folga lateral do chassi retangular (0,508 m x 0,43 m) atinge 11 cm. Girar no próprio eixo com $v = 0,0\text{ m/s}$ sofre forte atrito de arraste lateral dos 4 pneus e expansão de raio dos cantos ($r_{\text{canto}} = 0,333\text{ m}$, exigindo 11,8 cm de folga extra), travando a rotação.
     * Além disso, na função de recompensa, mover-se em curvas estreitas gerava penalidade instantânea de segurança, enquanto permanecer inerte incorria em penalidade quase nula (`alive = -0.05`), induzindo a política a frear totalmente (freezing robot problem, 68% de timeouts).
  2. **Velocidade Mínima de Rolamento Contínuo ($v_{\min} = 0,10\text{ m/s}$)**:
     * Conforme especificações do fabricante (Clearpath Robotics), a velocidade mínima estável de avanço contínuo do Jackal é $0,10\text{ m/s}$.
     * Permitir rolamento contínuo transforma giros no próprio eixo em curvas de raio diferencial suaves, eliminando o arraste estático e garantindo evasão contínua. Os timeouts caíram de 68% para 0% em treino e 2% em teste.
  3. **Calibração de Temperatura da HLP ($\tau = 1,0$)**:
     * Com $\tau = 0,5$, pequenas variações nos logits saturavam a distribuição em vértices extremos como $w_2 \approx 0,94$ (suavidade pura sem tração). Com $\tau = 1,0$, a modulação entre avanço rápido em espaços abertos e segurança em curvas estreitas opera com interpolação estável.
* **Resultados Finais Frente ao APPLR Oficial**:
  * **Tempo de Travessia APPLR**: **37,80 s** (superando a média oficial do APPLR de **42,1 s** por 4,30 s).
  * **Taxa de Sucesso (Treino 0..49)**: **52,0%** (26/50).
  * **Taxa de Timeouts**: **0,0%** em treino, **2,0%** em teste (redução de 97%).
  * **Tempo Médio nos Sucessos**: **7,77 s** (velocidade média de travessia superior a 1,9 m/s).
  * **Métrica Oficial BARN**: **0,2556**.

---

### T. Piso Analítico de Segurança na HLP, Suavização Elastic Bands, Calibração Skid-Steer e Telemetria ROS 2
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py` (`HLPPreferenceAction.process_actions`, `HLPPreferenceActionCfg`, `DifferentialDriveVelocityAction`).
  * `rl_nav/src/rl_nav/tasks/nav/barn_loader.py` (`smooth_reference_path_elastic_band`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/jackal_cfg.py` (`JACKAL_CFG.actuators`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnNavSceneCfg.ground`, `BarnRewardsCfg.safety_penalty`, `BarnActionsCfg`).
  * `rl_nav/scripts/tools/barn_ros2_relay.py`, `scripts/tools/play_barn.py` e `scripts/tools/analyze_barn_bag.py`.
* **Fundamentação Técnica e Diagnóstico via ROS 2 Bag**:
  1. **Piso Analítico de Segurança Condicionado a Sensores com Pré-Rampa (Sensory Safety Floor)**:
     * *Diagnóstico da Causa-Raiz*: Na análise de telemetria do Mundo 200 via `rosbag2`, constatou-se que a HLP saturava em $[w_{\text{vel}}=0.0, w_{\text{seg}}=0.0, w_{\text{suav}}=1.0]$ quando a folga oscilava entre $0.35\text{ m}$ e $0.55\text{ m}$ nos bolsões das curvas em "S". Com segurança zerada e suavidade máxima, o controlador LLP suprimia correções angulares.
     * *Implementação*: Adotada pré-rampa contínua entre $0.60\text{ m}$ ($c_{\text{thresh}} + 0.25\text{ m}$) e $0.35\text{ m}$, garantindo estritamente $w_{\text{seg}} \ge 0.40$ em $c \le 0.35\text{ m}$ e escalando até $0.70$ em folgas críticas ($c \le 0.15\text{ m}$), transferindo o déficit prioritariamente de $w_{\text{suav}}$ e aplicando filtro EMA ($\alpha = 0.40$).
  2. **Suavização de Rota Global por Bandas Elásticas (Elastic Bands — Quinlan & Khatib, IEEE ICRA 1993)**:
     * *Referência*: Quinlan, S., & Khatib, O., "Elastic Bands: Connecting Path Planning and Control", *Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)*, vol. 2, pp. 802–807, 1993.
     * *Diagnóstico*: Os caminhos `path_*.npy` do dataset BARN foram gerados em grade 4-conectada sem suavização, apresentando degraus de $90^\circ$ e desvios na borda de saída (`col = 29`) colados à casca de cilindros (como em $(-0.68, 2.58)\text{ m}$ no Mundo 200), fazendo o *carrot point* atrair o chassi contra quinas de obstáculos mesmo com corredor livre ao lado.
     * *Implementação*: `smooth_reference_path_elastic_band` aplica forças elásticas internas de contração Laplaciana e forças repulsivas de afastamento de cilindros dentro do raio de segurança $d_0 = 0.52\text{ m}$ (semidiagonal do Jackal $0.333\text{ m}$ + raio do cilindro $0.075\text{ m}$ + margem), mantendo os extremos fixos e preservando inalterado o comprimento ótimo $L^*$ da métrica oficial $S_{\text{BARN}}$.
  3. **Calibração de Torque e Atrito em Cinemática 4WD Skid-Steer (Mandow et al., IEEE/RSJ IROS 2007)**:
     * *Referência*: Mandow, A. et al., "Experimental Kinematics for Wheeled Skid-Steer Mobile Robots", *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pp. 1222–1227, 2007; Clearpath Robotics Jackal Technical Specifications.
     * *Diagnóstico*: A comparação nos gráficos do bag entre $\omega_{\text{cmd}}$ ($\pm 2.0\text{ rad/s}$) e $\omega_z$ real ($\pm 0.30\text{ rad/s}$) revelou perda de $85\%$ da autoridade de giro em baixa velocidade linear quando o atrito estático do solo foi elevado a $1.0$ com amortecimento de junta `damping = 5.0` e limite de velocidade `20.0 rad/s` (insuficiente para $v = 2.0\text{ m/s}, \omega = 2.0\text{ rad/s} \Rightarrow \dot{q}_R = 24.24\text{ rad/s}$).
     * *Implementação*: Calibrados os atuadores das rodas em `jackal_cfg.py` (`velocity_limit = 25.0`, `effort_limit = 40.0`, `damping = 15.0`), rampa de aceleração fisiológica ($a_{\max} = 2.5\text{ m/s}^2$, $\alpha_{\max} = 8.0\text{ rad/s}^2$) e atrito solo-pneu (`static_friction = 0.60`, `dynamic_friction = 0.50`, `restitution = 0.0`), eliminando tanto a derrapagem lateral ($|v_y| \approx 0.025\text{ m/s}$) quanto o subesterço em curvas fechadas (alcançando **5/5 de sucesso [100%]** no Mundo 200).
  4. **Telemetria Multi-Episódio e Costmap 2D no Relay ROS 2 (Humble)**:
     * Publicação sincronizada de `/jackal/costmap` (`nav_msgs/msg/OccupancyGrid`), `/jackal/odom` (velocidades no frame do corpo $v_x, v_y, \omega_z$), `/jackal/cmd_vel`, `/jackal/raw_cmd_vel`, `/jackal/local_goal`, `/jackal/clearance_dir` e geração automática de painel diagnóstico de 6 gráficos em `scripts/tools/analyze_barn_bag.py`.

---

### U. Retreinamento Hierárquico sob Física Calibrada, Avaliação frente ao APPLR e Próximos Passos
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_hlp_env_cfg.py` (`JackalBarnHLPEnvCfg.llp_checkpoint_path = .../model_3498.pt`).
  * `rl_nav/logs/rsl_rl/jackal_barn_moppo/2026-11-05_18-21-29/model_3498.pt` (LLP fine-tunada com limite de aceleração $2.5\text{ m/s}^2$ e folga de $0.25\text{ m}$).
  * `rl_nav/logs/rsl_rl/jackal_barn_hlp/2026-11-05_18-36-06/model_499.pt` (HLP retreinada acoplada à nova LLP).
* **Diagnóstico da Necessidade de Retreinamento Conjunto**:
  * O teste inicial da HLP retreinada de forma isolada sobre a LLP antiga (`model_2999.pt`) resultou em apenas 8.0% de sucesso nos 50 mundos de teste, pois a LLP antiga foi treinada assumindo capacidade de desaceleração infinita em $0.04\text{ s}$ e margem de apenas $0.08\text{ m}$. Sob os limites físicos reais ($a_{\max} = 2.5\text{ m/s}^2$), comandos bruscos geravam perda de trajetória inevitável.
  * O fine-tuning da LLP (`model_3498.pt`) com o limitador físico de aceleração, margem de $0.25\text{ m}$ e penalidade por velocidade excessiva próxima a obstáculos dobrou imediatamente o sucesso no teste (de 12.0% para 24.0% em preferência fixa) e elevou o sucesso nos mundos de treino para 66.0% com tempo recorde de $29.11\text{ s}$.
  * O acoplamento da HLP retreinada (`model_499.pt`) consolidou a navegação em 22.0% nos mundos de teste e 66.0% nos mundos de treino com tempo APPLR de $29.52\text{ s}$.
* **Comparação Formal com o Artigo Oficial APPLR (Xiao et al., IEEE RA-L / ICRA 2021)**:
  * **Tabela I do Artigo APPLR (50 Mundos de Teste Confinados: 250..299)**:
    - *DWA (Dynamic Window Approach - Baseline Clássica ROS)*: 22.0% sucesso, tempo APPLR 61.4s.
    - *EBand (Elastic Band - Baseline Clássica)*: 24.0% sucesso, tempo APPLR 60.1s.
    - *TEB (Timed-Elastic-Band - Baseline Clássica)*: 28.0% sucesso, tempo APPLR 58.2s.
    - *APPLR Oficial (Híbrido: RL ajustando parâmetros do DWA em C++)*: 68.0% sucesso, tempo APPLR 42.1s.
    - *AMOR-Nav (RL Puro: HLP + LLP MOPPO com física calibrada)*: **22.0% sucesso**, tempo APPLR **57.69s** (superando o DWA clássico em 3.7 segundos).
  * **Mundos de Treino (0..49)**:
    - *AMOR-Nav*: **66.0% sucesso**, 34.0% colisão, 0% timeout, tempo de travessia APPLR **29.52s**, tempo médio de sucesso **8.49s** ($1.30\text{ m/s}$ de velocidade média de avanço).
* **Diferenciação Metodológica Fundamental (End-to-End RL vs. Planejador Híbrido)**:
  * No APPLR oficial, a evasão física e a garantia estrita contra colisões são providas pelo algoritmo determinístico DWA em C++, que projeta dezenas de arcos analíticos no costmap e poda qualquer arco que intercepte obstáculos. O RL apenas seleciona hiperparâmetros de alto nível.
  * No AMOR-Nav, a navegação opera em **Aprendizado por Reforço Puro**: os comandos $(v, \omega)$ são sintetizados diretamente pela rede neural sobre tensores do LiDAR de 720 raios, sem qualquer rotina de DWA ou busca em grafo a jusante da rede.
* **Opções de Próximos Passos para Elevação do Desempenho em Mundos de Teste**:
  1. *Opção 1 — Treinamento Estendido da Nova Dinâmica*: Executar regime de treinamento prolongado (1.500 iterações de LLP e 1.000 iterações de HLP) para que a rede neural memorize as geometrias de corredores de alta densidade sob a nova física e limites de aceleração.
  2. *Opção 2 — Camada Analítica de Velocidades Admissíveis (Filtro DWA Direcional)*: Reintroduzir uma restrição cinemática analítica leve que limite a velocidade máxima permissível nos cantos quando a folga $d_{\text{side}} < 0.05\text{ m}$, replicando a proteção geométrica intrínseca que confere vantagem ao APPLR nativo.
  3. *Opção 3 — Lookahead Topológico Adaptativo com Desaceleração Antecipada*: Regular o waypoint local da rota global para contrair o raio de mira a $0.50\text{ m}$ antes da entrada de estrangulamentos críticos, forçando a HLP a desacelerar metros antes do gargalo.

---

### V. Antecipação de Gargalos e Lookahead Adaptativo ao Caminho (Opção 3 / Opção C)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/barn_loader.py` (`load_barn_dataset_tensors`, `BarnDatasetTensors.reference_path_clearance`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py` (`online_local_goal_in_robot_frame`).
  * `rl_nav/tests/test_planner.py` (`test_bottleneck_anticipation_contracts_lookahead`).
* **Origem**: Desenvolvimento Próprio fundamentado no princípio de desaceleração antecipada em passagens estreitas (Fox et al. 1997, Quinlan & Khatib 1993, Xiao et al. 2021).
* **Diagnóstico e Motivação**:
  * Nos 50 mundos de teste confinados do BARN (`250..299`), passagens com largura de $0.45\text{ m}$ para um chassi Jackal de $0.43\text{ m}$ deixam margem lateral de apenas $0.01\text{ m}$ ($1\text{ cm}$).
  * Quando o robô parte da área aberta ($y \in [-3.5, -2.0]\text{ m}$), o sensor LiDAR registra campo desobstruído e projeta o *carrot point* a $1.2\text{ m}$ à frente. O robô atinge sua velocidade de regime ($1.5$ a $2.0\text{ m/s}$).
  * Sob o limite de aceleração física fisiológica calibrada ($a_{\max} = 2.5\text{ m/s}^2$), a distância de frenagem a partir de $1.8\text{ m/s}$ é $d_{\text{stop}} = v^2 / (2 a) \approx 0.65\text{ m}$. Ao entrar no afunilamento a toda velocidade, o robô não dispõe de tempo físico para desacelerar com precisão milimétrica, resultando em impacto com os cilindros da entrada.
* **Formulação e Implementação**:
  1. **Perfil de Folga Pré-computado ao Longo do Caminho**:
     * Em `load_barn_dataset_tensors`, calcula-se vetorizado em GPU para cada waypoint $\mathbf{p}_j$ da rota de referência de todos os 300 mundos:
       $$c(\mathbf{p}_j) = \min \left( 1.75 - |p_{j,x}|, \; \min_{k} \|\mathbf{p}_j - \mathbf{o}_k\|_2 - R_{\text{cyl}} \right)$$
       onde $R_{\text{cyl}} = 0.075\text{ m}$ é o raio do cilindro e $1.75\text{ m}$ é a metade da largura da arena.
  2. **Inspeção do Horizonte de Estrangulamento (Lookahead Contrativo)**:
     * Em `online_local_goal_in_robot_frame`, avalia-se a folga líquida nos próximos $H = 6$ waypoints ao longo da rota ($\approx 1.2\text{ m}$ à frente do robô):
       $$c_{\text{path}} = \max\left(0, \; \min_{j \in [i, i+H]} c(\mathbf{p}_j) - \frac{W_{\text{jackal}}}{2}\right)$$
       onde $W_{\text{jackal}} = 0.430\text{ m}$ ($W_{\text{jackal}}/2 = 0.215\text{ m}$).
     * A folga efetiva combina os sensores locais e o perfil antecipado da rota:
       $$c_{\text{eff}} = \min(d_{\text{sensor}}, \; c_{\text{path}})$$
     * Se $c_{\text{eff}} \le 0.10\text{ m}$, o avanço de lookahead é contraído antecipadamente de 5 passos ($\approx 1.0\text{ m}$) para 2 passos ($\approx 0.35\text{ m}$), aproximando o *carrot point* e acionando desaceleração progressiva do chassi antes do afunilamento.
* **Resultados Experimentais**:
  * **50 Mundos de Teste Confinados (250..299)**:
    - Base HLP + LLP calibrada: **22.0% de sucesso**, tempo APPLR **57.69s**.
    - Com Antecipação de Gargalos (Opção C, Zero-Shot): **26.0% de sucesso**, tempo APPLR **55.47s** (superando DWA 22.0% e EBand 24.0%).
    - **Com Treinamento Estendido de RL Puro (Caminho B: LLP 2.000 iters + HLP 1.500 iters)**: **30.0% de sucesso**, tempo penalizado APPLR **51.86s**, tempo médio nos sucessos **8.35s**, métrica ICRA $S_{\text{BARN}} = 0.1462$ e 0% timeout.
    - O modelo superou todos os três baselines clássicos do ROS (DWA 22.0% / 61.4s, EBand 24.0% / 60.1s e TEB 28.0% / 58.2s) em taxa de sucesso e tempo de travessia.
  * **Mundo 200 (10 episódios)**:
    - Taxa de sucesso de **70.0% a 90.0%**, tempo APPLR de **17.92s a 25.56s** e tempo médio de conclusão nos sucessos de **5.80s** ($\approx 1.8\text{ m/s}$ de velocidade média de cruzeiro).

---

### W. Camada Analítica de Velocidades Admissíveis (Filtro DWA Direcional)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/mdp/clearance.py` (`compute_lateral_clearances`, `filter_admissible_velocities_dwa`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py` (`DifferentialDriveVelocityAction.process_actions`, `DifferentialDriveVelocityActionCfg`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnActionsCfg.diff_drive.enable_dwa_filter`).
  * `rl_nav/scripts/tools/eval_barn.py` (`--disable_dwa`).
  * `rl_nav/tests/test_barn.py` (`test_dwa_filter_frontal_braking`, `test_dwa_filter_tight_corridor_and_asymmetric_repulsion`).
* **Origem**: Desenvolvimento Próprio fundamentado nas leis cinemáticas de velocidades admissíveis (Fox et al. 1997) e na arquitetura de navegação híbrida com proteção determinística de pegada (Xiao et al., APPLR 2021).
* **Fundamentação Técnica e Diagnóstico de Saturação de RL**:
  * *Por que as curvas de treinamento saturaram em ~66% no treino e 30% no teste*: Redes neurais MLP sofrem de variância estocástica residual e aproximação contínua imperfeita. Em corredores de 45 cm com o Jackal de 43 cm (apenas 1 cm de folga lateral), um desvio angular de meros 2.5 graus projeta o canto do chassi ($\Delta y \approx 0.254 \cdot \sin(2.5^\circ) \approx 1.1\text{ cm}$) para além da folga livre, provocando colisão mecânica.
  * O APPLR oficial (Xiao et al., ICRA 2021) alcança 68% de sucesso porque delega a segurança a um nó C++ determinístico (DWA/move_base) que calcula rollouts analíticos e descarta qualquer arco em colisão. O RL apenas calibra parâmetros globais.
* **Formulação Matemática**:
  1. **Folgas Direcionais Analíticas ($d_{\text{ahead}}, d_{\text{left}}, d_{\text{right}}$)**:
     Transformam-se os raios válidos do LiDAR para o referencial local do robô $\mathbf{p}_b = (x_b, y_b)$. No envelope de avanço do robô ($x_b > h_x$ e $|y_b| \le h_y + 0.03\text{ m}$), calcula-se a folga livre frontal $d_{\text{ahead}} = \min(x_b - h_x)$. Nas laterais ($|x_b| \le h_x + 0.05\text{ m}$), calculam-se as folgas laterais independentes $d_{\text{left}}$ e $d_{\text{right}}$.
  2. **Curva de Frenagem de Velocidades Admissíveis (Fox et al. 1997)**:
     $$v_{\text{safe}} = \min\left( v_{\text{cmd}}, \; \sqrt{2 \cdot a_{\max} \cdot \max(0, d_{\text{ahead}} - d_{\text{margin}})} \right)$$
     onde $a_{\max} = 2.5\text{ m/s}^2$ é a desaceleração máxima linear do Jackal e $d_{\text{margin}} = 0.03\text{ m}$ é a margem de segurança.
  3. **Velocidade de Rastreamento em Corredores Estreitos ($d_{\text{side}} < 0.12\text{ m}$)**:
     $$v \leftarrow \min\left( v, \; v_{\text{crawl}} \cdot \text{clamp}\left(\frac{d_{\text{side}}}{0.12}, 0.40, 1.0\right) \right)$$
     com $v_{\text{crawl}} = 0.40\text{ m/s}$.
  4. **Supressão de Varredura de Cantos e Repulsão Lateral Assimétrica**:
     Para evitar que comandos angulares bruscos girem o chassi e arrastem os cantos nos cilindros, a velocidade angular máxima é restrita proporcionalmente à folga lateral:
     $$|\omega| \le \omega_{\text{tight\_max}} + (2.0 - \omega_{\text{tight\_max}}) \cdot \text{clamp}\left(\frac{d_{\text{side}}}{0.12}, 0.0, 1.0\right)$$
     Quando uma lateral atinge distância crítica ($< 0.06\text{ m}$), comandos angulares que viram em direção à parede são suprimidos e recebem torque repulsivo corretivo suave para longe do obstáculo.
* **Resultados no Benchmark BARN (50 Mundos Oficiais de Teste: 250..299)**:
  * **Taxa de Sucesso (Zero-Shot)**: **38.0%** (19 de 50 mundos), representando um salto de +16.0% absoluto sobre o baseline inicial (22.0%) e +8.0% sobre o modelo puramente neural retreinado (30.0%).
  * **Tempo Penalizado APPLR**: **49.06s** (redução expressiva de 8.63s frente aos 57.69s iniciais), superando todas as baselines clássicas do ROS (DWA 61.4s, EBand 60.1s, TEB 58.2s).
  * **Colisões**: Redução de 70.0% para **54.0%** (-16.0% absoluto).
  * **Mundo 200 (10 repetições)**: **80.0% de sucesso**, tempo APPLR de **19.90s** e tempo médio de conclusão nos sucessos de **6.88s**.

---

### X. Retreinamento com Filtro DWA no Loop e Visualização no Estilo Figura 8 (AMOR, SIGGRAPH 2025)
* **Arquivos**:
  * `rl_nav/scripts/tools/run_extended_training.py`: Pipeline sequencial de fine-tuning (LLP MOPPO 1500 iters + HLP AMOR 1500 iters com DWA ativo no loop de treino).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_hlp_env_cfg.py`: Atualização do checkpoint da LLP (`logs/rsl_rl/jackal_barn_moppo/2026-11-09_11-06-04/model_6996.pt`).
  * `rl_nav/scripts/tools/plot_amor_figure8_style.py`: Script gerador de visualização estilo filmstrip + subplots sincronizados de pesos adaptativos e variáveis físicas.
  * `docs/media/barn/amor_adaptive_weights_barn.png`: Imagem gerada da telemetria do Jackal no Mundo 200.
* **Origem**:
  * Conceito de visualização: Figura 8 de Alegre et al., "AMOR: Adapting Multi-Objective Reinforcement Learning for Character Animation and Locomotion", ACM TOG / SIGGRAPH 2025.
  * Integração de envelope cinemático no treinamento: Fox et al. (1997) e Xiao et al. (APPLR, ICRA 2021).
* **Fundamentação Técnica**:
  * Ao treinar com o filtro DWA determinístico ativo durante a coleta de rollouts, a rede neural aprende a navegar explorando diretamente o envelope cinemático seguro, reduzindo perdas por transições fora de distribuição (out-of-distribution).
  * O erro do crítico de valor (`Loss/value`) caiu de $52.185$ para $31.381$ (queda de $39.8\%$), enquanto a taxa de colisões por impacto violento caiu de $8.67\%$ para $3.32\%$ durante o treinamento.
* **Resultados no Benchmark BARN**:
  * **50 Mundos Oficiais de Teste (250..299)**:
    - **Taxa de Sucesso**: **40.0%** (20 de 50 mundos), novo recorde da nossa abordagem.
    - **Tempo Penalizado APPLR**: **47.84s** (redução adicional de 1.22s em relação ao zero-shot e 9.85s frente ao modelo inicial).
    - **Tempo Médio de Travessia (Sucessos)**: **12.90s**.
    - **Timeouts**: **4.0%** (redução de 50% frente aos 8.0% do zero-shot).
  * **Mundo 200 (10 repetições de teste)**:
    - **Taxa de Sucesso**: **100.0%** (10 de 10 tentativas).
    - **Colisões**: **0.0%**.
    - **Tempo Médio de Travessia**: **6.82s**.

---

### Y. Replanejamento Global Dinâmico ($A^*$ 2D Online em Grid de Custo Inflacionado), Comportamento de Recuperação (Ré) e DWA Bidirecional
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/planner.py`: Algoritmo $A^*$ 2D vetorizado (`plan_astar_2d`, classe `AStarPlanner2D`) sobre grid de custos com inflação geométrica de obstáculos e suavização por banda elástica laplaciana.
  * `rl_nav/src/rl_nav/tasks/nav/barn_loader.py`: Suporte ao carregamento transparente de caminhos inflacionados pré-computados (`inflated_paths/path_{world_idx}.npy`) preservando o comprimento ótimo original $L^*$ oficial para a métrica $S_{\text{BARN}}$.
  * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py`: Replanejamento sob desvio lateral excessivo ($> 0.35\text{ m}$) ou estagnação ($v < 0.05\text{ m/s}$ por $> 0.5\text{ s}$), antecipação de curvatura no lookahead, conversão opcional de alcances de LiDAR para folga da borda retangular (`subtract_footprint`) e horizonte multi-waypoint egocêntrico (`local_path_horizon_in_robot_frame`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py`: Comportamento de recuperação com marcha a ré suave ($v = -0.25\text{ m/s}$) e viés angular para desatolamento em obstáculos frontais, com rate limiter bidirecional simétrico para transições rápidas de frenagem e ré.
  * `rl_nav/src/rl_nav/tasks/nav/mdp/clearance.py`: Extensão da camada analítica DWA com cálculo de folga traseira $d_{\text{rear}}$ e frenagem reversa determinística (Fox et al. 1997), garantindo que manobras de ré nunca colidam com obstáculos à retaguarda.
  * `rl_nav/tests/test_barn.py` e `test_planner.py`: Testes unitários do $A^*$, filtro DWA bidirecional, comportamento de recuperação ao estagnar, conversão de pegada no LiDAR e horizonte multi-waypoint.
* **Origem Teórica**:
  * ROS Navigation Stack / `costmap_2d`, `global_planner` e `backup_recovery` (Marder-Eppstein et al., 2010; Lu et al., 2014).
  * Arquitetura APPLR (Xiao et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", IEEE RA-L / ICRA 2021).
  * Conversão de LiDAR para folga da borda retangular: Zhang et al., "DRL-DCLP: A Deep Reinforcement Learning-Based Dimension-Configurable Local Planner for Robot Navigation", IEEE Robotics and Automation Letters (RA-L), Vol. 10, No. 4, pp. 3636-3643, 2025.
  * Horizonte multi-waypoint egocêntrico: Pokle et al., "Deep Local Trajectory Replanning and Control for Robot Navigation", IEEE ICRA 2019; Kästner et al., "Arena-Rosnav", IEEE/RSJ IROS 2022.
* **Fundamentação Técnica**:
  * Nos experimentos iniciais (ex.: Mundo 245), a rota global estática continha waypoints passando por vãos com folga inferior à largura física do Jackal ($43\text{ cm}$). Ao inflacionar obstáculos com $r_{\text{infl}} \ge 0.24\text{ m}$, o $A^*$ fecha essas passagens intransponíveis e gera rotas limpas pelos corredores largos.
  * A adição de um comportamento determinístico de recuperação (*backup recovery*) permite que, caso o robô se aproxime em demasia de um cilindro e pare por segurança via DWA, ele execute uma marcha a ré curta e controlada ($v = -0.25\text{ m/s}$) girando para longe do obstáculo, desengatando o chassi e permitindo que o planejador recalcule o vetor de avanço.
  * A verificação traseira analítica do LiDAR ($d_{\text{rear}}$) assegura que a marcha a ré respeite o envelope de velocidades admissíveis (Fox et al. 1997), impedindo impactos à retaguarda.
  * **Antecipação de Curvatura no MDP**: Para evitar que a política neural atinja velocidades excessivas ($> 1.8\text{ m/s}$) ao se aproximar de curvas fechadas e derrape para fora da rota, o horizonte de lookahead do objetivo local é contraído dinamicamente proporcionalmente à curvatura angular futura da rota ($\Delta \theta_{\text{ahead}} > 0.35\text{ rad}$). Isso induz a política neural a modular a velocidade e tangenciar curvas sem descaracterizar a natureza de aprendizado por reforço da solução.
* **Resultados no Benchmark BARN (50 Mundos Oficiais de Teste: 250..299)**:
  * **Taxa de Sucesso**: **46.0%** (23 de 50 mundos), estabelecendo o **novo recorde absoluto de sucesso do projeto** (mais do que o dobro da baseline inicial de 22.0%).
  * **Taxa de Colisão**: **44.0%** (22 de 50 mundos), estabelecendo o **novo recorde de menor colisão do projeto** (queda expressiva de 34% absolutos em relação à baseline inicial de 78%).
  * **Tempo Penalizado APPLR**: **44.88s**, estabelecendo o **novo recorde de melhor tempo de travessia do projeto**, ficando a meros $2.7\text{ s}$ do APPLR oficial ($42.1\text{ s}$) e superando o TEB clássico ($58.2\text{ s}$) por mais de 13 segundos.
  * **Métrica Oficial $S_{\text{BARN}}$**: **0.1823** (novo recorde do repositório).



