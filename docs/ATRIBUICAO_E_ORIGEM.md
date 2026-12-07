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
| **Modelo 3D do Robô Jackal** | **Clearpath Robotics Inc.** | BSD-3-Clause | Asset oficial Isaac Sim com sensor LiDAR integrado |
| **Módulos de Observação e Sensores** | **Desenvolvimento Próprio** | BSD-3-Clause | Transformações de quaternion e feixes de LiDAR 2D |
| **Algoritmo Multiobjetivo (MOPPO)** | **Disney Research (AMOR) / Yang et al.** | Literatura (SIGGRAPH 2025 / NeurIPS 2019) | Implementação em `rl_nav/src/rl_nav/algorithms/moppo/` |
| **Amostragem no Simplex de Pareto** | **Alegre et al. (AMOR)** | Literatura (SIGGRAPH 2025) | Amostragem estocástica de Dirichlet $\mathbf{w} \sim \text{Dir}(\boldsymbol{\alpha})$ |
| **Benchmark BARN (300 Mundos)** | **UT Austin (`BARN_dataset` / `the-barn-challenge`)** | Literatura Aberta (IEEE SSRR 2020; IEEE ICRA 2021) | Adaptação procedural em GPU (`barn_loader.py`, `barn_env_cfg.py`, `eval_barn.py`) |
| **Política Hierárquica (HLP - AMOR + APPLR)** | **Disney Research (AMOR) / UT Austin (APPLR)** | Literatura (SIGGRAPH 2025 / ICRA 2021) | Implementação em `barn_hlp_env.py`, `barn_hlp_env_cfg.py`, `hlp_ppo_cfg.py` |
| **Planejador Global Dijkstra com Custo Inflacionado e Replanejamento a 5 Hz** | **ROS Navigation Stack (`move_base`) / APPLR (Xu et al., ICRA 2021)** | BSD-3-Clause / Literatura | Implementação em `planner.py`, `barn_loader.py` e `observations.py` |
| **Métricas MORL (EU, MUL)** | **Alegre et al.** | Literatura (JAAMAS 2026) | `rl_nav/src/rl_nav/utils/morl_metrics.py` |
| **Amostragem discreta do simplex e penalidade LCB nas vantagens** | Inspirado em Alegre et al. (JAAMAS 2026) | Contribuição própria | `events.py` (`corner_weights`) e `moppo.py` (`use_ugpi_lcb`); divergências na Seção O |


---

## 2. Detalhamento dos Componentes

### A. Algoritmo PPO e Biblioteca de Treino
* **Origem**: Robotic Systems Lab (RSL) — ETH Zurich (repositório: `leggedrobotics/rsl_rl`).
* **Pacote**: `rsl-rl-lib==5.5.1`.
* **Arquivo de Configuração**: `rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/rsl_rl_ppo_cfg.py`.
* **Escopo**: A biblioteca de otimização de políticas e gradientes pertence à ETH Zurich. A parametrização de hiperparâmetros (taxa de aprendizado, arquitetura MLP de três camadas ocultas de 256, 256 e 128 neurônios e coeficientes de entropia) foi definida para a dinâmica do Clearpath Jackal.

---

### B. Termos Analíticos de Recompensa (MDP)
* **Arquivo**: `rl_nav/src/rl_nav/tasks/nav/mdp/rewards.py`.
* **Origem Teórica**: Formulação própria dos termos, seguindo o padrão de termos de recompensa do Isaac Lab / RSL (`RewTerm`).
* **Componentes**:
  1. `progress_toward_target`: Projeção vetorial da velocidade na direção do alvo relativo.
  2. `heading_alignment_penalty`: Penalidade de desalinhamento angular relativo ($1 - \cos\theta$).
  3. `angular_velocity_penalty`: Penalidade de velocidade angular no eixo de guinada ($\omega_z^2$).
  4. `obstacle_safety_penalty`: Penalidade por aproximação de obstáculos detectados via LiDAR.
  5. `speed_near_obstacle_penalty`: Penalidade de velocidade frontal excessiva em proximidade a obstáculos (formulação própria, inspirada nas velocidades admissíveis do DWA, Fox et al., *IEEE RAM* 1997).
  6. **Objetivos da LLP atual no BARN (rodada E2):**
     * Segurança: `action_conditioned_safety_penalty` e `excess_speed_near_obstacle_penalty`, os mesmos da v6 (itens 5 e 7).
     * `command_rate_l2` e `command_second_difference_l2` (suavidade): $\|u_t - u_{t-1}\|^2$ e $\|u_t - 2u_{t-1} + u_{t-2}\|^2$ sobre o comando aplicado normalizado, com os pesos relativos 1,5 e 0,45 de `r_smooth` do robô no AMOR (Alegre et al., SIGGRAPH CP'25, Tab. 1). A adaptação de ação de juntas para comando $(v, \omega)$ é própria. Substituem `spin_penalty` e `action_rate` da v6.
     * Observação `commanded_twist_history`: $u_{t-1}$ e $u_{t-2}$ (os dois últimos comandos aplicados), para que a recompensa de segunda diferença dependa só do estado observado (contribuição própria).
     * Baseline PPO (`JackalBarnPPOEnvCfg`): recompensa vetorial escalarizada com $w_i = 1/m$, como na comparação do AMOR (Sec. 7.2).
     * A segurança pela velocidade admissível do DWA (`dwa_admissible_speed_excess`, Fox et al. 1997, Eq. 14), testada nas rodadas v7, v7b e E1, foi descartada e removida do código: com $v_{\max} = 1{,}0$ m/s o termo quase nunca disparava (ver `DIARIO_TREINOS.md`).
  7. `action_conditioned_safety_penalty` (BARN): penaliza somente o aumento do risco de folga causado pela ação comandada. A pegada retangular do Jackal é integrada ao longo do arco $(v, \omega)$ em um horizonte curto e comparada com a folga na pose atual, seguindo o princípio de velocidades admissíveis do *Dynamic Window Approach* (Fox, Burgard & Thrun, *IEEE Robotics & Automation Magazine*, 1997). Não depende da desaceleração de frenagem $a_b$ do controlador oficial da Clearpath.
  8. **Robô preso como falha no treino (testado e revertido, 2026-11-29/30)**: uma terminação `stuck` baseada na detecção de oscilação do `move_base` (ROS navigation, `move_base/src/move_base.cpp`, ramo `noetic-devel`), com janela de 8 s e depois de 2 s (limiares próprios), foi removida do código. Com 2 s a política aprendeu a usar a parada como saída terminal barata, e o timeout no teste subiu (balanceado de 20,4% para 29,8%; ver `DIARIO_TREINOS.md`).
     * Permanece `failure_terminated` em `collision_penalty`: aplica a mesma regra de `episode_outcome` da avaliação, contando todos os termos de falha ativos (`collision`, `impact`, `root_height`, `bad_orientation`) e não contando o passo em que o alvo também foi alcançado (contribuição própria).
* **Implementação**: Código implementado em tensores PyTorch sob os gerentes do Isaac Lab (`RewardTermCfg`).

---

### C. Ação Cinemática Diferencial Skid-Steer
* **Arquivo**: `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py`.
* **Origem**: Desenvolvimento Próprio.
* **Descrição**: A classe `DifferentialDriveVelocityAction` herda de `ActionTerm` do Isaac Lab e implementa a cinemática inversa do modelo diferencial, distribuindo as velocidades angulares calculadas simultaneamente para os eixos dianteiros e traseiros (`front_left`, `rear_left`, `front_right`, `rear_right`).

---

### D. Modelo 3D e Dinâmico do Clearpath Jackal (Benchmark BARN / APPLR)
* **Arquivos**:
  * Asset USD: `rl_nav/ext/jackal/jackal.usd` e `configuration/jackal_robot_schema.usd` (espelho local com fallback para AWS S3 `Isaac/Robots/Clearpath/Jackal/jackal.usd`).
  * Configuração de Articulação: `rl_nav/src/rl_nav/tasks/nav/config/jackal/jackal_cfg.py`.
  * Tarefas e Ambientes: `rl_nav/src/rl_nav/tasks/nav/config/jackal/env_cfg.py`, `barn_env_cfg.py`, `barn_hlp_env_cfg.py` e `__init__.py` (`RLNav-Jackal-BARN-HLP-v0`, `RLNav-Jackal-BARN-MOPPO-v0`).
* **Origem e Fontes Oficiais**:
  * **Fabricante (Clearpath Robotics)**: Especificações técnicas oficiais do Jackal UGV (raio de roda $r = 0.098\text{ m}$, bitola / *track* $W = 0.3755\text{ m}$, truncamento do `track` = 0,37559 m do URDF `jackal_description`, entre-eixos $L = 0.262\text{ m}$, massa nominal $\approx 17\text{ kg}$).
  * **NVIDIA Omniverse / Isaac Sim**: Asset oficial de articulação com sensor LiDAR SICK LMS1xx integrado (`/jackal/base_link/sick_lms1xx_lidar_frame`).
  * **Literatura BARN / APPLR**: Perille et al., "Benchmarking Metric Ground Navigation", IEEE SSRR 2020; Xu et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", IEEE ICRA 2021.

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
  * `rl_nav/ext/jackal/jackal_asset/jackal/jackal.usd` (`yellow_indicator`).
* **Origem**: Desenvolvimento Próprio.
* **Descrição**: Marcador visual geométrico posicionado na parte dianteira superior do chassi do Jackal ($x = +0.18\text{ m}, z = 0.16\text{ m}$) para identificação visual da orientação do robô em simulação e no RViz 2.

---

### H. Ponte ROS 2 Humble e Perfil RViz 2
* **Arquivos**:
  * `rl_nav/scripts/tools/play_barn.py`: Nó de inferência e transmissão de telemetria no BARN.
  * `rl_nav/scripts/tools/barn_ros2_relay.py`: Nó relay executado em Python 3.10 nativo para ROS 2 Humble.
* **Origem**: Desenvolvimento Próprio.
* **Descrição**: Arquitetura desacoplada via socket UDP local para interoperabilidade entre o runtime Python 3.12 (Isaac Lab) e os nós do ROS 2 Humble (Python 3.10), publicando tópicos de odometria, velocidade, laser scan, trajetória e transformações TF.
* **Costmaps**: `/jackal/costmap` é desenhado pelo relay com as posições reais de todos os cilindros (referência do mundo). `/jackal/online_costmap` é o mapa do próprio robô: células atingidas pelo LiDAR no episódio (100) e inflação binária pelo raio inscrito (99), o mesmo cálculo do planejador (Seção M), a 5 Hz. Os valores seguem a conversão de custos do `costmap_2d` para `OccupancyGrid` (letal = 100, inscrito = 99; http://wiki.ros.org/costmap_2d). A grade não distingue célula livre de não observada.

---

### I. Algoritmo Multiobjetivo MOPPO (Multi-Objective PPO)
* **Arquivos**:
  * Pacote do algoritmo: `rl_nav/src/rl_nav/algorithms/moppo/`
    * `moppo.py`: Subclasse de `rsl_rl.algorithms.PPO` com cálculo de GAE vetorial e escalarização de vantagens de Pareto ($A^{\mathbf{w}} = \mathbf{w} \cdot \mathbf{A}$). Reutiliza o loop de otimização, normalizadores e clipping do PPO nativo.
    * `rollout_storage.py`: Subclasse de `rsl_rl.storage.RolloutStorage` para tensores multiobjetivo em GPU.
  * Extensão do MDP e Configurações:
    * `rl_nav/src/rl_nav/tasks/nav/mdp/events.py` (`sample_preference_vector`).
    * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py` (`preference_vector`).
    * `rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/moppo_cfg.py` (`JackalMOPPORunnerCfg`, `JackalBarnMOPPORunnerCfg`, `BARN_OBJECTIVE_TERM_MAPPING`).
    * `rl_nav/src/rl_nav/tasks/nav/config/jackal/env_cfg.py` (`JackalNavMOPPOEnvCfg`) e `barn_env_cfg.py` (`JackalBarnMOPPOEnvCfg`).
  * Execução:
    * Integração nativa com a CLI oficial do Isaac Lab (`isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0`).
* **Fundamentação Teórica e Literatura Científica**:
  1. **Disney Research / SIGGRAPH 2025**:
     * Referência: Alegre, L. N., Serifi, A., Grandia, R., Müller, D., Knoop, E., Bächer, M., "AMOR: Adaptive Character Control through Multi-Objective Reinforcement Learning", *SIGGRAPH Conference Papers '25*, 2025, doi:10.1145/3721238.3730656.
     * Equações e Formulação: Seção 4 ("Algorithmic Extensions - MOPPO"), Equações (4) e (5):
       * Política condicionada à preferência: $\pi(a_t \mid s_t, \mathbf{w})$.
       * Crítico vetorial multi-cabeça: $\mathbf{V}^\pi(s, \mathbf{w}) = \mathbb{E}_\pi \left[ \sum_{t \ge 0} \gamma^t \mathbf{r}_t \right] \in \mathbb{R}^K$.
       * Vantagem Generalizada (GAE) vetorial calculada por objetivo $k$:
         $$\delta_t^{(k)} = r_t^{(k)} + \gamma V_k(s_{t+1}, \mathbf{w}) (1 - d_t) - V_k(s_t, \mathbf{w})$$
         $$A_t^{(k)} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^{(k)}$$
       * Escalarização de vantagens no espaço tangente de Pareto:
         $$A_t^{\mathbf{w}} = \mathbf{w}^T \mathbf{A}_t = \sum_{k=1}^K w_k A_t^{(k)}$$
       * Amostragem de preferências no simplex $\Delta^{K-1}$: $\mathbf{w} \sim \text{Dirichlet}(\boldsymbol{\alpha})$ com $\boldsymbol{\alpha} = [1, 1, 1]$ para garantia de cobertura uniforme da fronteira.
  2. **Rede única condicionada à preferência (NeurIPS 2019)**:
     * Referência: Yang, R., Sun, X., & Narasimhan, K., "A Generalized Algorithm for Multi-Objective Reinforcement Learning and Policy Adaptation", *Advances in Neural Information Processing Systems (NeurIPS 2019)*, Vol. 32.
     * Ideia usada: uma única rede recebe o vetor de preferências e generaliza para $\mathbf{w}$ contínuo, em vez de treinar uma rede por preferência. O algoritmo do artigo (envelope Q-learning) não é usado; a perda do crítico é a do PPO aplicada às $K$ saídas.
  3. **Benchmark e Protocolo MORL (NeurIPS 2023)**:
     * Referência: Felten, F., Alegre, L. N., Nowé, A., Bazzan, A. L. C., Talbi, E.-G., Danoy, G., & da Silva, B. C., "A Toolkit for Reliable Benchmarking and Research in Multi-Objective Reinforcement Learning", *Advances in Neural Information Processing Systems (NeurIPS) 36*, 2023, pp. 23671-23700 (biblioteca `morl-baselines`).
     * Diretriz: Padronização de buffers de transições multiobjetivo e registro separado de retornos episódicos por objetivo.
  4. **Fundamentação em GPI, Incerteza Epistêmica e MOTD3 (JAAMAS 2026)**:
     * Referência: Alegre, L. N., Bazzan, A. L. C., Roijers, D. M., Nowé, A., & Silva, B. C., "Generalized policy improvement for efficient and robust multi-objective reinforcement learning", *Autonomous Agents and Multi-Agent Systems*, 40(12), 2026. https://doi.org/10.1007/s10458-026-09736-w
     * Fundamentação: métricas EU e MUL (Seção 5) e o algoritmo MOTD3 (Apêndice B.4) como baseline off-policy contínuo proposto (não implementado). A amostragem `corner_weights` e a penalidade LCB do MOPPO são apenas inspiradas no paper; ver Seção O.
* **Decomposição dos $K=3$ objetivos no BARN** (`BARN_OBJECTIVE_TERM_MAPPING` em `moppo_cfg.py`):
  * **Tarefa, comum aos três objetivos com escala 1** (`BARN_TASK_TERMS`): `progress`, `target_reached`, `heading_penalty`, `alive`, `collision_penalty` e `stagnation_penalty`. É o papel do bônus de sobrevivência comum a todos os objetivos no AMOR (Sec. 5); com objetivos disjuntos (rodada v2), parar maximizava segurança e suavidade.
  * **Velocidade:** tarefa + `forward_vel` × 9,5.
  * **Segurança:** tarefa + (`safety_penalty` + `speed_near_obstacle_penalty`) × 13,7.
  * **Suavidade:** tarefa + (`command_rate` + `command_second_difference`) × 23, os termos $\lVert\mathbf{u}_t-\mathbf{u}_{t-1}\rVert^2$ e $\lVert\mathbf{u}_t-2\mathbf{u}_{t-1}+\mathbf{u}_{t-2}\rVert^2$ de $r^{smooth}$ do AMOR (Tab. 1), com pesos relativos 1,5 e 0,45.
  * As escalas seguem a regra do AMOR (Sec. 5) aplicada como contribuição própria: magnitude média por episódio da tarefa dividida pela do termo, de modo que no vértice de cada objetivo o termo pese o mesmo que a tarefa. Velocidade e segurança foram medidas na LLP v1 e suavidade num treino curto da E2. Remedir na E2 treinada (segurança 24,8, suavidade 432) fez a LLP congelar em ablações de 300 iterações, então as escalas foram mantidas; a decisão é própria e foi tomada nos mundos de treino, sem olhar o teste (ver `DIARIO_TREINOS.md`).
  * O fator de desconto da LLP no BARN é $\gamma = 0{,}995$ a 25 Hz ($1/(1-\gamma) = 200$ passos, 8 s).
  * $\gamma = 0{,}999$ foi testado numa ablação de 300 iterações e descartado: o timeout nos mundos de treino passou de 64% (ver `DIARIO_TREINOS.md`).
* **Randomização da dinâmica no treino** (`wheel_friction` e `payload_mass` em `barn_env_cfg.py`): segue a randomização da dinâmica de Peng et al. ("Sim-to-Real Transfer of Robotic Control with Dynamics Randomization", IEEE ICRA 2018, Tab. I: massa dos elos, massa e atrito do objeto). A faixa de atrito [0,5; 1,25] é a `friction_range` do `legged_gym` (Rudin et al., CoRL 2021; `legged_robot_config.py`). A faixa de carga (0 a 5 kg) é própria, dentro da carga útil do Jackal. Até 2026-12-01 a citação era Tobin et al. (IROS 2017), que randomiza só propriedades visuais e não sustenta a randomização de atrito e massa.
* **Receita de treino comum à LLP e ao PPO** (`JackalBarnPPORunnerCfg` em `rsl_rl_ppo_cfg.py`, herdada por `JackalBarnMOPPORunnerCfg`): 3500 iterações num treino único, currículo até a iteração 1250, entropia 0,001, lr $10^{-3}$ adaptativo, $\gamma = 0{,}995$ e vantagem normalizada por mini-batch. Usar os mesmos hiperparâmetros no baseline é escolha própria, para a comparação ser justa: o AMOR (Sec. 7.2) só define que o PPO usa os pesos médios fixos $w_i = 1/m$, sem dizer se os hiperparâmetros são iguais. O número de iterações é escolha própria: uma LLP anterior de 2500 iterações ainda melhorava nas curvas de treino. São 3 seeds (1, 2 e 3).
* **Regularização temporal CAPS ponderada pela preferência** (`algorithms/moppo/caps.py`, `caps_temporal_coef`), **testada e desligada na configuração final** (`caps_temporal_coef = 0`): num treino de 2500 iterações reduziu o jerk à metade para todo $\mathbf{w}$, mas não o timeout nem a dependência do jerk em $w_{suav}$ (ver `DIARIO_TREINOS.md`).
  * Fonte: Mysore, S., Mabsout, B., Mancuso, R., Saenko, K., "Regularizing Action Policies for Smooth Control with Reinforcement Learning", *IEEE ICRA 2021*. Usamos a perda temporal $L_T = \lVert\pi(s_t) - \pi(s_{t+1})\rVert_2$ sobre a ação média, somada à perda do PPO com peso $\lambda_T$, como no artigo.
  * Contribuição própria: cada par $(s_t, s_{t+1})$ é ponderado pelo $w_{suav}$ do episódio, para que a suavidade dependa da preferência; pares que cruzam o fim de episódio são descartados; o termo espacial $L_S$ não é usado; o valor $\lambda_T = 0{,}5$ (o artigo não publica os seus) foi escolhido por ablação nos mundos de treino, contra 0,1. A integração usa o gancho de perda auxiliar do PPO do RSL-RL (o mesmo da extensão de simetria).
  * Motivo: com ruído de exploração muito maior que o limite de variação do comando, a recompensa de suavidade mede sobretudo o ruído, e a ação média não dependia de $w_{suav}$ (ver `DIARIO_TREINOS.md`).

---

### J. Cenário de Navegação Realista: Corredor Confinado com Gargalo e Praça Aberta
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/env_cfg.py` (`NavSceneCfg`, `EventCfg`, `JackalNavEnvCfg`, `JackalNavMOPPOEnvCfg`).
* **Origem**: Desenvolvimento próprio, inspirado nas velocidades admissíveis do DWA (Fox et al., 1997).
* **Descrição**:
  * Ambiente composto por corredor delimitado por paredes físicas colidíveis de $2.6\text{ m}$ de largura livre e área aberta adjacente para dispersão.
  * 4 obstáculos cilíndricos com propriedades cinemáticas USD, randomizados proceduralmente em cada reinicialização (`reset_obstacle_1` a `reset_obstacle_4`), formando um gargalo duplo no meio do corredor e dispersão na saída.
  * O cenário foi concebido especificamente para prover a diversidade contextual necessária ao treinamento da Política de Alto Nível (HLP) hierárquica, que alternará dinamicamente as preferências de Pareto $w_t \in \Delta^2$ entre regimes de alta cautela e regimes de alta velocidade.

---

### K. Adaptação Procedural do Benchmark BARN (300 Mundos em GPU)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/barn_loader.py`: Carregador de tensores, conversão geométrica dos grids $30 \times 30$ (`grid_0..299.npy`), filtragem de cilindros internos oclusos (`is_interior_surrounded`), cálculo do comprimento ótimo $A^*$ (`path_0..299.npy`), divisão de 250 mundos de treino e 50 de teste sorteados (`BARN_TEST_WORLDS`), cálculo de tempo penalizado do APPLR (`compute_applr_traversal_time`) e métrica oficial do ICRA BARN Challenge (`compute_barn_navigation_metric`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/events.py` (`reset_barn_world`): Evento de reset vetorizado em GPU que reposiciona o pool de até 209 cilindros estáticos por ambiente diretamente no buffer `model.shape_transform` (`ModelFlags.SHAPE_PROPERTIES`), mantendo apenas 16 graus de liberdade generalizados (`nv = 16`) no solucionador MJWarp.
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`JackalBarnEnvCfg`, `JackalBarnMOPPOEnvCfg`): Ambientes registrados (`RLNav-Jackal-BARN-v0` e `RLNav-Jackal-BARN-MOPPO-v0`) na escala canônica $1.0\times$ do Clearpath Jackal com amostragem restrita aos 250 mundos de treino no reset.
  * `rl_nav/scripts/tools/eval_barn.py`: Avaliador em lote paralelizado em GPU com suporte a splits (`--split test` [padrão, os 50 mundos de `BARN_TEST_WORLDS`], `--split train` [os outros 250] ou `--split all` [0..299]), exportando `applr_time_s`, métrica ICRA $S_{\text{BARN}}$ e estatísticas em `barn_trials.csv` e `barn_summary.json`.
* **Fundamentação Teórica e Fontes Oficiais**:
  1. **Dataset e Geração por Autômatos Celulares (IEEE SSRR 2020)**:
     * Referência: Perille, D., Truong, A., Xiao, X., & Stone, P., "Benchmarking Metric Ground Navigation", *IEEE International Symposium on Safety, Security, and Rescue Robotics (SSRR)*, 2020.
     * Repositório Oficial de Geração: `https://github.com/dperille/jackal-map-creation` (`gen_world_ca.py`, `world_writer.py`).
     * Fidelidade Geométrica: O carregador reproduz exatamente a transformação matricial de `WorldWriter` ($R = 0.075\text{ m}$, espaçamento de célula $0.15\text{ m}$, parede de contenção de $5.0\text{ m}$), aplicando translação rígida $(\Delta x = +2.25\text{ m}, \Delta y = -6.50\text{ m})$ para centralizar a arena no referencial de cada ambiente do Isaac Lab (partida em $(0.0, -3.50\text{ m}, \psi = \pi/2)$ e alvo em $(0.0, +6.50\text{ m})$).
  2. **Protocolo e Métrica Oficial do ICRA BARN Challenge / APPLR (IEEE ICRA 2021)**:
     * Referência: Xu, Z. et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", *IEEE ICRA 2021*, pp. 6086-6092; Repositório oficial `https://github.com/Daffan/the-barn-challenge` (`run.py`).
     * Divisão Experimental: 50 mundos de teste não vistos, sorteados como no APPLR com `numpy.random.default_rng(0).permutation(300)[:50]`, e os 250 restantes para treino.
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
     * Referência: Xu, Z. et al., "APPLR", ICRA 2021; ROS Navigation Stack (`costmap_2d`, `navfn` / `global_planner`).
     * O ator não recebe o caminho global ótimo do dataset. Em vez disso, constrói incrementalmente um grid de ocupação local $14.0\text{ m} \times 5.0\text{ m}$ (resolução $0.10\text{ m}$) a partir das leituras atuais do LiDAR.
     * Os obstáculos são inflados pelo raio inscrito oficial do Jackal ($r = 0{,}265\text{ m}$, `jackal_navigation`).
     * O campo de distâncias Dijkstra é descido em GPU (`descend`) a partir da célula do robô; o ator observa os waypoints a 5, 10 e 15 células (cerca de 0,5, 1,0 e 1,5 m), e as recompensas usam o de 1 m, como o objetivo local do APPLR. O caminho é replanejado periodicamente, como com o `planner_frequency` do `move_base`; a frequência de 5 Hz é escolha própria (a configuração da Clearpath, `jackal_navigation/params/move_base_params.yaml`, usa 20 Hz, igual à do controle).
  2. **Crítico Assimétrico com Informação Privilegiada (RSS 2018)**:
     * Referência: Pinto, L., Andrychowicz, M., Welinder, P., Zaremba, W., & Abbeel, P., "Asymmetric Actor Critic for Image-Based Robot Learning", *Robotics: Science and Systems (RSS)*, 2018.
     * Durante o treinamento, o crítico recebe as features privilegiadas derivadas da rota $A^*$ de referência do dataset (distância restante, vetor tangente da rota e desvio lateral; `privileged_reference_path_critic_features`), reduzindo a variância da função de valor através dos 250 mundos de treino.
     * Durante a avaliação e no robô real, apenas o ator é executado, preservando a justiça experimental e garantindo ausência total de informação privilegiada.

---

### N. Política de Alto Nível Hierárquica (HLP - AMOR & APPLR)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/barn_hlp_env.py` (`JackalBarnHLPEnv`): Ambiente hierárquico com sub-passos de decimação macro ($K = 5$, frequência de controle da HLP a $5\text{ Hz}$ sobre a LLP a $25\text{ Hz}$).
  * `rl_nav/src/rl_nav/tasks/nav/hlp_policy.py` (`LowLevelPolicy`, `assemble_llp_observation`): Módulo PyTorch para inferência em GPU com os pesos da política multiobjetivo MOPPO congelados ($\nabla_{\boldsymbol{\theta}_{\text{LLP}}} = 0$) e montagem da observação da LLP a partir do grupo `policy` compartilhado.
  * `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py` (`HLPPreferenceAction`, `HLPPreferenceActionCfg`): Termo de ação da HLP mapeando logits contínuos $\mathbf{z} \in \mathbb{R}^K$ para o simplex de Pareto $\mathbf{w} \in \Delta^{K-1}$ via $\text{softmax}(\mathbf{z}/\tau)$ com temperatura $\tau = 1.0$, aplicado sem suavização (`ema_alpha = 1.0`; o filtro EMA com $\alpha = 0{,}40$ não tinha fonte e foi removido, ver `DIARIO_TREINOS.md`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_hlp_env_cfg.py` (`JackalBarnHLPEnvCfg`): Configuração do ambiente hierárquico integrado ao benchmark BARN com penalidades terminais $C_{\text{collision}} = C_{\text{timeout}} = 2.0$.
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/hlp_ppo_cfg.py` (`JackalBarnHLPPPORunnerCfg`): Configuração PPO para a HLP com MLP $[256, 128]$.
* **Fundamentação Teórica e Fontes Oficiais**:
  1. **AMOR — Adaptação Dinâmica de Preferências de Pareto (ACM TOG / SIGGRAPH 2025)**:
     * Referência: Alegre, L. N. et al., "AMOR: Adaptive Character Control through Multi-Objective Reinforcement Learning", *SIGGRAPH Conference Papers '25*, 2025.
     * Formulação: A política de alto nível $\pi_{\text{HLP}}(\mathbf{w} \mid s^{\text{high}})$ atua em uma escala temporal mais lenta (macro-steps $\Delta t_{\text{macro}} = K \Delta t_{\text{micro}} = 0.20\text{ s}$) e seleciona dinamicamente a preferência $\mathbf{w}_t \in \Delta^{K-1}$ que parametriza a política de baixo nível $\pi_{\text{LLP}}(a_t \mid s_t, \mathbf{w}_t)$, sem pisos analíticos manuais sobre o simplex.
  2. **APPLR — Otimização de Parâmetros de Navegação em Ambientes Confinados (IEEE ICRA 2021)**:
     * Referência: Xu, Z. et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", *IEEE Robotics and Automation Letters* / *ICRA 2021*.
     * O shaping por potencial e os desfechos terminais são aplicados diretamente em `JackalBarnHLPEnv`, sem a multiplicação por $dt$ do gerenciador. O `RewardManager` da HLP contém apenas o custo de segurança $c_{\text{seg}}$ (item 5), integrado nos micro-passos:
       $$R_{\text{HLP}} = \underbrace{\sum_{k=0}^{K-1} \Delta\Phi_k}_{\text{shaping}} + \mathbb{I}_{\text{sucesso}} \cdot S_{\text{BARN}} - C_{\text{collision}}\mathbb{I}_{\text{colisão}} - C_{\text{timeout}}\mathbb{I}_{\text{timeout}} - \lambda \sum_{k=0}^{K-1} c_{\text{seg},k}\,\Delta t$$
       onde $S_{\text{BARN}} = T_{\text{opt}} / \mathrm{clip}(T_{\text{atual}}, 2T_{\text{opt}}, 8T_{\text{opt}})$ é a métrica do BARN Challenge na regra da 3ª edição (Xiao et al., *IEEE Robotics & Automation Magazine* 31(3):197-204, 2024; `run.py` oficial de `Daffan/the-barn-challenge`), $C_{\text{collision}} = C_{\text{timeout}} = 2.0$ e $\gamma_{\text{HLP}} = 0.99$ por macro-passo.
  3. **Shaping por Potencial (Ng, Harada & Russell, ICML 1999)**:
     * Referência: Ng, A. Y., Harada, D., & Russell, S., "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping", *International Conference on Machine Learning (ICML)*, 1999.
     * Potencial $\Phi(s) = -d_{\text{restante}}(s)$ obtido da rota $A^*$ do BARN (usada exclusivamente na função de recompensa e crítico durante o treinamento). A recompensa de shaping é $F(s, s') = \gamma\Phi(s') - \Phi(s)$, que preserva a política ótima.
  4. **Montagem Robusta da Observação da LLP**:
     * `assemble_llp_observation` substitui o termo `last_action` de 3-D da HLP pela última ação de 2-D da LLP e injeta o $\mathbf{w}_t$ recém-processado pela HLP. A dimensão montada (745) precisa ser exatamente a do checkpoint; uma LLP treinada com outras observações é rejeitada.
  5. **Utilidade da HLP com custo de segurança (2026-11-26)**:
     * Referência: Hayes, C. F. et al., "A practical guide to multi-objective reinforcement learning and planning", *Autonomous Agents and Multi-Agent Systems* 36:26, 2022 (DOI 10.1007/s10458-022-09552-y). Em MORL, a preferência do usuário é uma função de utilidade sobre o vetor de recompensas. Aqui, a HLP maximiza uma utilidade fixa do projetista (tarefa mais segurança) escolhendo w dependente do estado.
     * $c_{\text{seg}}$ reutiliza exatamente os termos `safety_penalty` e `speed_near_obstacle_penalty` do objetivo de segurança da LLP (mesmas funções, parâmetros e pesos, originalmente $-2{,}5$ e $-3{,}0$; com a recalibração da Seção U, `safety_penalty` passou a $-0{,}8$ mantendo $\lambda = 0{,}38$ sem remensuração). Nenhuma regra liga w à folga: o custo só existe perto de obstáculos e o treino decide quando vale subir $w_{\text{seg}}$.
     * $\lambda = 0{,}38$ (`HLP_SAFETY_COST_SCALE`) segue a regra de escala do AMOR (Alegre et al., SIGGRAPH 2025, Sec. 5) já usada na LLP: $|$tarefa$|$ / $|$segurança$|$ por episódio, $1{,}39 / 3{,}64$, medidos em 20 iterações com $\lambda = 1$ nos mundos de treino.
     * Contribuição própria: a combinação dessa utilidade com a HLP do AMOR e a escolha dos termos. A análise e os resultados estão em `DIARIO_TREINOS.md` (seção "HLP com custo de segurança").
  6. **Taxa de aprendizado fixa da HLP (2026-11-29)**:
     * Referência: Schulman, J. et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017, Tab. 3 (Adam com passo $3 \times 10^{-4}$ nos experimentos de controle contínuo).
     * Motivo: com `schedule="adaptive"` e `desired_kl = 0,01`, o lr da HLP `hlp_e2_seg` caiu de $5 \times 10^{-4}$ para cerca de $3 \times 10^{-5}$, o desvio-padrão da ação subiu e o sucesso de treino caiu de 52% para 49% em 300 iterações (`DIARIO_TREINOS.md`).

---

### O. Generalized Policy Improvement e Incerteza Epistêmica (Alegre et al., JAAMAS 2026)
* **Arquivos**:
  * `rl_nav/src/rl_nav/utils/morl_metrics.py`: Módulo analítico com funções para Lower Confidence Bound (uGPI LCB), cálculo de Expected Utility (EU), Maximum Utility Loss (MUL), enumeração de corner weights e seleção de política via GPI.
  * `rl_nav/src/rl_nav/tasks/nav/mdp/events.py` (`sample_preference_vector`): Suporte parametrizável para amostragem contínua (`dirichlet`), em vértices e pontos médios (`corner_weights`) ou estritamente nos extremos puros (`extreme_weights`).
  * `rl_nav/src/rl_nav/algorithms/moppo/moppo.py`: Parâmetros `use_ugpi_lcb`, `ugpi_confidence`, `ugpi_lcb_type`, `ugpi_lambda` e `ugpi_ensemble_size`, aplicando um desconto pessimista às vantagens vetoriais (ver divergências abaixo).
  * `rl_nav/scripts/tools/plot_pareto.py` e `pareto_sweep_barn.py`: Argumento `--compute_morl_metrics` para relatar EU e MUL nas avaliações de Pareto.
* **Fundamentação Teórica e Fontes Oficiais**:
  * **Referência**: Alegre, L. N., Bazzan, A. L. C., Roijers, D. M., Nowé, A., & da Silva, B. C., "Generalized policy improvement for efficient and robust multi-objective reinforcement learning", *Autonomous Agents and Multi-Agent Systems (JAAMAS)*, 40:12, 2026.
  * **Da literatura**: Expected Utility e Maximum Utility Loss (Seção 5); fórmula do LCB (Seção 3.3, Eq. 12):
    $$\text{LCB} = \text{mean} - \frac{t_{1-\delta, E-1}}{\sqrt{E}} \, \text{std}$$
  * **Contribuição própria (divergente do paper)**:
    * `corner_weights` em `sample_preference_vector` é um conjunto fixo de 7 pontos do simplex (vértices, pontos médios e baricentro). Os *corner weights* do paper (Definição 1) são vértices de um poliedro derivado dos vetores de valor de um conjunto de políticas, e o Teorema 1 vale para esse conjunto; não há GPI-LS no projeto.
    * `use_ugpi_lcb` no MOPPO aplica a fórmula do LCB às vantagens do PPO usando o desvio padrão entre ambientes do batch, sem ensemble de estimadores independentes e sem seleção de ação via GPI. O Teorema 6 não se aplica; trata-se de uma penalidade pessimista heurística, ainda sem ablação.

---

### P. Alinhamento com o Benchmark BARN e o APPLR (FOV de 270°, 720 raios e corte em 2 m)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnNavSceneCfg.lidar`, `BarnObservationsCfg.PolicyCfg`, `BarnActionsCfg.diff_drive`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/observations.py` (`lidar_distances`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/clearance.py` (`compute_directional_clearances`).
* **Fundamentacao em Fontes Oficiais**:
  * **Artigo APPLR**: Xu, Z. et al., "APPLR: Adaptive Planner Parameter Learning from Reinforcement", IEEE ICRA 2021.
  * **The BARN Challenge**: Perille et al., "Benchmarking Metric Ground Navigation", IEEE SSRR 2020; repositorio oficial `the-barn-challenge` (UT Austin).
  * **Conversao de LiDAR para Folga da Borda Retangular** (`subtract_footprint`): desenvolvimento próprio, geometria do retângulo do chassi.
* **Especificacoes Alinhadas**:
  1. **Campo de Visao (FOV)**: Configurado em $270.0^\circ$ ($-135.0^\circ$ a $+135.0^\circ$), replicando o sensor planar Hokuyo UTM-30LX / SICK LMS111 montado no Jackal real.
  2. **Densidade de Feixes**: $\text{horizontal\_res} = 270.0 / 719.0 \approx 0.3755^\circ$, gerando exatamente **720 raios** de varredura.
  3. **Corte de Alcance da Rede (Range Capping)**: As distancias fornecidas a rede sao truncadas em `max_range = 2.0 m` e normalizadas para $[0, 1]$.
  4. **Cinematica**: $v \in [0, 1{,}0]\text{ m/s}$ (sem ré, porque o LiDAR de 270° não vê atrás) e $\omega \in [-1{,}5, 1{,}5]\text{ rad/s}$. Os limites não têm fonte oficial; ver a Seção T.
  5. **Dimensão do vetor de observação**: 745 para a LLP = 720 raios + 2 posição do alvo + 2 distância e direção do alvo + 2 velocidades da base + 4 juntas + 2 última ação + 6 waypoints locais + 4 comandos $(v, \omega)$ em $t-1$ e $t-2$ + 3 preferências. A HLP observa 746: a mesma percepção, com os 3 logits da própria última ação no lugar da última ação da LLP.

---

### Q. Calibração Skid-Steer, Suavização Elastic Bands (Crítico) e Telemetria ROS 2
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/barn_loader.py` (`smooth_reference_path_elastic_band`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/jackal_cfg.py` (`JACKAL_CFG.actuators`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnNavSceneCfg.ground`, `BarnActionsCfg`).
  * `rl_nav/scripts/tools/barn_ros2_relay.py`, `scripts/tools/play_barn.py`, `scripts/tools/analyze_barn_bag.py` e `scripts/tools/plot_amor_figure8_style.py`.
* **Fundamentação Técnica**:
  1. **Suavização da Rota de Referência do Crítico por Bandas Elásticas (Quinlan & Khatib, IEEE ICRA 1993)**:
     * `smooth_reference_path_elastic_band` suaviza os caminhos `path_*.npy` usados pelo crítico assimétrico e pelo shaping de potencial durante o treinamento, mantendo inalterado o comprimento ótimo $L^*$ da métrica oficial $S_{\text{BARN}}$.
  2. **Calibração de Torque e Atrito em Cinemática 4WD Skid-Steer (Mandow et al., IEEE/RSJ IROS 2007)**:
     * Atuadores calibrados em `jackal_cfg.py` (`velocity_limit = 25.0`, `effort_limit = 40.0`, `damping = 15.0`), rampa de aceleração ($a_{\max} = 1{,}5\text{ m/s}^2$, $\alpha_{\max} = 2{,}5\text{ rad/s}^2$; ver a Seção T) e atrito solo-pneu (`static_friction = 0.60`, `dynamic_friction = 0.50`).
  3. **Visualização Estilo Figura 8 (AMOR, SIGGRAPH 2025) e Telemetria ROS 2**:
     * Publicação sincronizada de `/jackal/costmap`, `/jackal/odom`, `/jackal/cmd_vel`, `/jackal/local_goal`, `/jackal/clearance_dir` e geração de painéis diagnósticos em `scripts/tools/analyze_barn_bag.py` e `scripts/tools/plot_amor_figure8_style.py`.

---

### R. Ablação Híbrida Opcional (`--enable_dwa`): Filtro Cinemático DWA Bidirecional e Recuperação de Estagnação
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/mdp/clearance.py` (`compute_lateral_clearances`, `filter_admissible_velocities_dwa`).
  * `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py` (`DifferentialDriveVelocityAction.process_actions`, `DifferentialDriveVelocityActionCfg` com `enable_dwa_filter = False` e `enable_recovery = False` por padrão).
  * `rl_nav/scripts/tools/eval_barn.py` (`--enable_dwa`).
  * `rl_nav/tests/test_barn.py` (`test_dwa_filter_frontal_braking`, `test_dwa_filter_tight_corridor_and_asymmetric_repulsion`, `test_recovery_behavior_backup_on_stall`).
* **Origem e Papel Experimental**:
  * Fundamentado nas leis cinemáticas de velocidades admissíveis (Fox et al., 1997) e na arquitetura híbrida do APPLR (Xu et al., ICRA 2021).
  * Mantido estritamente **desativado por padrão** (`enable_dwa_filter = False`, `enable_recovery = False`) para que o repositório opere sob **Aprendizado por Reforço Puro** em todas as tarefas padrão, podendo ser ativado via `--enable_dwa` em `eval_barn.py` exclusivamente para estudos de ablação entre RL puro e filtragem cinemática híbrida. Nenhum resultado dessa ablação com a política atual foi registrado.

---


### T. Calibração Cinemática Realista e Frenagem Simétrica para RL Puro (Clearpath Jackal / BARN)
* **Arquivos**:
  * `rl_nav/src/rl_nav/tasks/nav/mdp/actions.py` (`DifferentialDriveVelocityAction.process_actions`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnActionsCfg`, `BarnRewardsCfg`).
  * `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_hlp_env_cfg.py` (`BarnHLPActionsCfg`).
  * `rl_nav/tests/test_barn.py` (`test_symmetric_linear_braking_rate_limiter`).
* **Fundamentação Técnica e Fontes Oficiais**:
  1. **Envelope Operacional em Corredores Confinados (Clearpath `jackal_navigation` / Perille et al., IEEE SSRR 2020 / Xu et al., IEEE ICRA 2021)**:
     * Referências: Clearpath Robotics `jackal_navigation` (`base_local_planner_params.yaml`); Perille et al., "Benchmarking Metric Ground Navigation", *IEEE SSRR*, 2020; Xu et al., "APPLR", *IEEE ICRA*, 2021.
     * **Correção (2026-11-26).** Esta linha atribuía ao `base_local_planner_params.yaml` um envelope de $v \le 1.00\text{ m/s}$, mas o arquivo oficial (`jackal/jackal`, branch `noetic-devel`) define outros valores:
       * `max_vel_x: 0.5`, `min_vel_x: 0.1`, `max_vel_theta: 1.57`, `acc_lim_x: 10.0` e `acc_lim_theta: 20.0` (`TrajectoryPlannerROS`);
       * no controlador (`jackal_control/config/control.yaml`), linear `max_velocity: 2.0` m/s, `max_acceleration: 20.0` m/s², angular `max_velocity: 4.0` rad/s e `max_acceleration: 25.0` rad/s².
     * A página do produto da Clearpath dá velocidade máxima de $2.0\text{ m/s}$.
     * Os limites usados no projeto não têm fonte própria e são escolhas do projeto: $v \le 1.00\text{ m/s}$ até a v6, $\omega \le 1.50\text{ rad/s}$, $|a_v| \le 1.50\text{ m/s}^2$ e $|a_\omega| \le 2.50\text{ rad/s}^2$. Ver `docs/DIARIO_TREINOS.md`, rodadas v7 e v7b.
  2. **Rampa Linear Simétrica e Estabilidade Longitudinal (Anti-*Stoppie*)**:
     * Com entre-eixos longitudinal $L_{\text{long}} \approx 0.262\text{ m}$ ($L_{\text{frente}} \approx 0.131\text{ m}$) e centro de massa com LiDAR em $h_{\text{CM}} \approx 0.17\text{ m}$, o limiar de tombamento longitudinal em frenagem é $a_{\text{tombo}} = g \cdot (L_{\text{frente}} / h_{\text{CM}}) \approx 7.5\text{ m/s}^2$.
     * A remoção do multiplicador assimétrico `3.0 * max_dv` ($7.5\text{ m/s}^2$) em favor da rampa simétrica $|v_t - v_{t-1}| \le a_{\max}\Delta t$ com $a_{\max} = 1.5\text{ m/s}^2$ ($0.15\,g \ll 0.76\,g$) elimina o levantamento das rodas traseiras e garante distância de frenagem total de $v_{\max}^2 / (2 a_{\max}) = 0.33\text{ m} < 0.45\text{ m}$ (`safety_margin` de `excess_speed_near_obstacle_penalty`).
  3. **Regime RL Puro e Penalidades de Suavidade**:
     * `enable_dwa_filter = False`, `enable_recovery = False` e `min_safety_floor = 0.0` desde o início do treinamento (LLP e HLP).
     * Pesos atuais em `BarnRewardsCfg`: `progress = 8.0`, `forward_vel = 1.5`, `heading_penalty = -1.5`, `target_reached = 150.0`, `alive = -0.15`, `collision_penalty = -120`, `safety_penalty = -0.8`, `speed_near_obstacle_penalty = -3.0`, `stagnation_penalty = -0.50` (Seção U), `command_rate = -1.5` e `command_second_difference = -0.45`, com `gamma = 0.995` e `entropy_coef = 0.001` na LLP MOPPO. A divisão em objetivos está na Seção I.

---

### U. Penalidade Contínua de Estagnação e Recalibração de Segurança Sem Ré (2026-12-06)
- **Arquivos**:
  - `rl_nav/src/rl_nav/tasks/nav/mdp/rewards.py` (`StagnationPenalty`).
  - `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` (`BarnRewardsCfg.safety_penalty`, `BarnRewardsCfg.stagnation_penalty`).
  - `rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/moppo_cfg.py` (`BARN_TASK_TERMS`).
  - `rl_nav/tests/test_moppo.py` (`test_stagnation_penalty_triggers_only_after_window_when_displacement_low`).
- **Origem**: **Própria** (escolhas empíricas do projeto a partir de ablações sem marcha-atrás no BARN, em contraste com a terminação `stuck` revertida na Seção B, item 8).
  - `StagnationPenalty`: mantém um *ring buffer* em GPU com as posições $(x, y)$ dos últimos `window_steps = 75` passos (3,0 s a 25 Hz) e aplica penalidade contínua por passo (`weight = -0,50`) enquanto o deslocamento líquido permanecer abaixo de `min_displacement = 0,12 m`, sem encerrar o episódio. Incluída em `BARN_TASK_TERMS` (presente nos 3 objetivos do MOPPO e no baseline PPO).
  - `safety_penalty.weight`: reduzido de `-2,5` para `-0,8` para evitar que o custo contínuo de proximidade (multiplicado por `SAFETY_SCALE = 13,7`) bloqueie a travessia de corredores estreitos do BARN sem ré.
