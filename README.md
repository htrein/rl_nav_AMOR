# AMOR-Nav: Autonomous Mobile Robot Navigation with Isaac Lab

Repositório de pesquisa em Aprendizado por Reforço (RL) para navegação robótica autônoma utilizando a plataforma Clearpath Husky A200 (quatro rodas skid-steer) e o framework NVIDIA Isaac Lab.

<p align="center">
  <img src="docs/media/husky_sim.gif" alt="Husky Sim Navigation" width="550"/>
  <br>
  <em>Navegação autônoma em tempo real no Isaac Sim (Kit GUI / RTX) com o Husky A200.</em>
</p>

<p align="center">
  <img src="docs/media/trajectory.gif" alt="Husky Nav Trajectory" width="450"/>
  <br>
  <em>Trajetória autônoma 2D avaliada e varredura LiDAR aprendidas via PPO no Isaac Lab.</em>
</p>

* **Pesquisa Teórica**: Proposta conceitual sobre navegação adaptativa multiobjetivo em [Plano de Pesquisa](docs/PLANO_DE_PESQUISA.md).
* **Guia Técnico**: Procedimentos de simulação, pipeline USD e resolução de problemas em [Tutorial Técnico Isaac Lab](docs/TUTORIAL_ISAACLAB.md).
* **Atribuição e Origem**: Rastreabilidade entre literatura (ETH Zurich, Clearpath) e desenvolvimento próprio em [Atribuição e Origem](docs/ATRIBUICAO_E_ORIGEM.md).

---

## 1. Visão Geral da Arquitetura

O projeto integra:
1. **NVIDIA Omniverse / Isaac Sim**: Simulação física (PhysX/Newton) e renderização RTX.
2. **Isaac Lab**: Framework de RL vetorizado em GPU (Manager-Based RL).
3. **RSL-RL (ETH Zurich)**: Biblioteca para treinamento on-policy com PPO.
4. **Clearpath Husky A200**: Plataforma móvel terrestre skid-steer com quatro rodas tracionadas.

### Papel na Stack Robótica Real (ROS 2 / Nav2)
A política neural MOPPO substitui o **Controlador de Trajetória / Planejador Local (*Local Planner*)** (equivalente ao `controller_server` no ROS 2 Nav2, substituindo nós como DWB, TEB ou MPPI). Ela recebe waypoints locais do planejador, processa o sensor LiDAR diretamente e emite comandos de velocidade contínuos a $25\text{ Hz}$, modulando agressividade, segurança ou conforto mecânico dinamicamente via o vetor de Pareto $\mathbf{w} \in \Delta^2$. Para a análise completa de arquitetura, consulte o [Tutorial Técnico](docs/TUTORIAL_ISAACLAB.md#81-posicionamento-da-política-na-stack-de-navegação-real-ros-2--nav2).

### Diagrama de Arquitetura e Dinâmica Operacional por Módulo

```mermaid
flowchart TB
    subgraph SIM["1. Simulacao Fisica, Ativos USD e Arenas BARN (100 Hz / dt = 0.01s)"]
        direction TB
        ASSETS["Ativos Robos 4WD Skid-Steer
        - rl_nav/ext/jackal/jackal.usda
        - rl_nav/ext/husky/husky_asset/husky/husky.usda
        - tasks/nav/config/jackal/jackal_cfg.py
        - tasks/nav/config/husky/husky_cfg.py"]
        BARN_LOAD["Carregador Procedural BARN (300 Mundos em GPU)
        - tasks/nav/barn_loader.py
        - tasks/nav/mdp/events.py"]
        SCENE_CFG["Configuracao de Cena, Sensores e Fisica (Newton MJWarp)
        - tasks/nav/config/jackal/barn_env_cfg.py
        - tasks/nav/config/jackal/env_cfg.py
        - tasks/nav/config/husky/env_cfg.py"]
        ASSETS --> SCENE_CFG
        BARN_LOAD --> SCENE_CFG
    end

    subgraph PERC["2. Percepcao, Costmap Online em GPU e MDP (25 Hz / dt = 0.04s)"]
        direction TB
        PLANNER["Costmap 2D Incremental via LiDAR e Campo Dijkstra
        - tasks/nav/planner.py
        (xy_to_cell, mark_hits, inflate, distance_field, descend)"]
        SDF["Geometria Analitica SDF 2D da Carcaca Retangular
        - tasks/nav/mdp/clearance.py"]
        OBS["Observacoes do Ator (737 dims) e Critico Assimetrico (+5 dims)
        - tasks/nav/mdp/observations.py"]
        REW_TERM["Recompensas Multiobjetivo e Condicoes de Termino
        - tasks/nav/mdp/rewards.py
        - tasks/nav/mdp/terminations.py
        - tasks/nav/mdp/__init__.py"]
        PLANNER --> OBS
        SDF --> OBS
        SDF --> REW_TERM
    end

    subgraph HRL["3. Arquitetura de Controle Hierarquico HRL (AMOR + APPLR)"]
        direction TB
        HLP_ENV["Loop Hierarquico Macro-Passo (5 Hz / 0.20s, K = 5)
        - tasks/nav/barn_hlp_env.py
        - tasks/nav/config/jackal/barn_hlp_env_cfg.py
        - tasks/nav/config/jackal/agents/hlp_ppo_cfg.py"]
        HLP_ACT["Acao de Preferencia de Pareto (Softmax + EMA: w_t in Delta^2)
        - tasks/nav/mdp/actions.py (HLPPreferenceAction)"]
        LLP_POL["Inferencia da Politica de Baixo Nivel Congelada (25 Hz / 0.04s)
        - tasks/nav/hlp_policy.py (LowLevelPolicy, assemble_llp_observation)"]
        DIFF_ACT["Cinematica Diferencial Skid-Steer (v, omega -> 4 rodas)
        - tasks/nav/mdp/actions.py (DifferentialDriveVelocityAction)"]
        HLP_ENV -->|"Logits z_t in R^3"| HLP_ACT
        HLP_ACT -->|"Pesos w_t = [w_prog, w_seg, w_suav]"| LLP_POL
        LLP_POL -->|"Comandos continuos (v, omega)"| DIFF_ACT
    end

    subgraph MORL["4. Solucionador Multiobjetivo e Metricas Teoricas"]
        direction TB
        MOPPO["Algoritmo MOPPO Vetorial (R^3 GAE + uGPI LCB)
        - algorithms/moppo/moppo.py
        - algorithms/moppo/rollout_storage.py
        - algorithms/moppo/__init__.py"]
        AGENTS_CFG["Configuracao dos Agentes PPO / MOPPO
        - tasks/nav/config/jackal/agents/moppo_cfg.py
        - tasks/nav/config/jackal/agents/rsl_rl_ppo_cfg.py
        - tasks/nav/config/husky/agents/moppo_cfg.py
        - tasks/nav/config/husky/agents/rsl_rl_ppo_cfg.py"]
        METRICS["Metricas Formais MORL (EU, MUL, Corner Weights, Student-t LCB)
        - utils/morl_metrics.py"]
        AGENTS_CFG --> MOPPO
        METRICS --> MOPPO
    end

    subgraph TOOLS["5. Avaliacao, Diagnostico, Plotagem e Ponte ROS 2 (Humble)"]
        direction TB
        EVAL["Avaliacao Oficial BARN e Varredura de Pareto
        - scripts/tools/eval_barn.py
        - scripts/tools/pareto_sweep_barn.py
        - scripts/tools/run_extended_training.py"]
        ROS2["Playback Interativo e Relay UDP -> ROS 2 Nativo
        - scripts/tools/play_barn.py
        - scripts/tools/barn_ros2_relay.py
        - scripts/tools/play_ros2.py
        - scripts/tools/ros2_relay.py"]
        PLOTS["Analise de Rosbag2 e Geracao de Figuras (AMOR Fig. 4 e Fig. 8)
        - scripts/tools/analyze_barn_bag.py
        - scripts/tools/plot_amor_figure8_style.py
        - scripts/tools/plot_pareto.py
        - scripts/tools/create_barn_gif.py
        - scripts/tools/plot_trajectory.py"]
        ROS2 -->|"Grava rosbag2"| PLOTS
    end

    subgraph TESTS["6. Suite de Verificacao Unitaria (52 testes)"]
        PYTEST["Testes Deterministicos (pytest)
        - tests/test_barn.py
        - tests/test_hlp.py
        - tests/test_moppo.py
        - tests/test_morl_metrics.py
        - tests/test_planner.py
        - tests/test_registration.py"]
    end

    SCENE_CFG -->|"720 feixes LiDAR + Odometria"| PERC
    OBS -->|"obs_policy (Ator)"| HLP_ENV
    OBS -->|"obs_policy + w_t"| LLP_POL
    DIFF_ACT -->|"Velocidades das 4 juntas (rad/s)"| SCENE_CFG
    REW_TERM -->|"Recompensas por termo + Terminacoes"| MORL
    REW_TERM -->|"Potencial + S_BARN terminal"| HLP_ENV
    MOPPO -->|"Checkpoint LLP congelado (.pt)"| LLP_POL
    HRL --> EVAL
    HRL --> ROS2
```

---

## 2. Estrutura do Repositório


```text
rl/
├── docs/                       # Documentação técnica, proposta teórica e mídias
│   ├── media/                  # Demonstrações visuais (GIFs, diagramas)
│   ├── PLANO_DE_PESQUISA.md    # Proposta teórica de navegação contextual
│   ├── TUTORIAL_ISAACLAB.md    # Manual do Isaac Lab e troubleshooting
│   └── ATRIBUICAO_E_ORIGEM.md  # Matriz de proveniência de código e citações
├── README.md                   # Guia principal de inicialização
├── CONTRIBUTING.md             # Padrões de commit e contribuição
├── LICENSE                     # Licença BSD-3-Clause
├── .gitignore                  # Regras de exclusão de artefatos locais
├── setup.sh                    # Script de instalação e configuração do ambiente
│
└── rl_nav/                     # Pacote de código do ambiente
    ├── ext/
    │   ├── husky/              # Descrições URDF e USD do Clearpath Husky A200
    │   └── jackal/             # Descrições URDF e USD do Clearpath Jackal
    ├── pyproject.toml          # Dependências do projeto (uv)
    ├── src/
    │   └── rl_nav/
    │       ├── algorithms/
    │       │   └── moppo/      # Algoritmo MOPPO (Actor-Critic Multiobjetivo Vetorial)
    │       ├── tasks/
    │       │   └── nav/
    │       │       ├── config/
    │       │       │   ├── husky/   # Configurações da cena, robô e MDP (Husky)
    │       │       │   └── jackal/  # Configurações da cena, BARN e HLP (Jackal)
    │       │       ├── mdp/         # Recompensas, observações, ações, eventos e folgas SDF
    │       │       ├── barn_hlp_env.py  # Ambiente hierárquico AMOR-Nav (HLP + LLP)
    │       │       ├── barn_loader.py   # Carregador procedural dos 300 mundos BARN
    │       │       ├── hlp_policy.py    # Inferência da política LLP congelada
    │       │       └── planner.py       # Costmap 2D incremental via LiDAR em GPU
    │       └── utils/
    │           └── morl_metrics.py      # Métricas formais MORL (EU, MUL, uGPI LCB)
    ├── scripts/
    │   └── tools/              # Scripts de avaliação, playback e ponte ROS 2
    └── tests/                  # Suíte de testes unitários (pytest)
```

---

## 3. Instalação e Configuração

### Instalação Automática
Para configurar o ambiente completo em uma máquina com drivers NVIDIA compatíveis:
```bash
git clone git@github.com:htrein/rl_nav_AMOR.git
cd rl_nav_AMOR
./setup.sh
```

### Instalação Manual (caso o Isaac Lab já esteja instalado)
```bash
cd rl_nav
uv sync
```

---

## 4. Execução do Projeto

Os comandos de execução devem ser executados a partir do diretório `rl_nav`:
```bash
cd rl_nav
```

### 1. Listar Ambientes Disponíveis
```bash
uv run isaaclab list_envs | grep RLNav
```
Tarefas disponíveis:
* `RLNav-Husky-v0`: Navegação mono-objetivo com PPO convencional (Clearpath Husky A200).
* `RLNav-Husky-MOPPO-v0`: Navegação multiobjetivo com MOPPO condicionada ao vetor de preferências $\mathbf{w} \in \Delta^3$ (Husky A200).
* `RLNav-Jackal-v0`: Navegação mono-objetivo com PPO convencional (Clearpath Jackal).
* `RLNav-Jackal-MOPPO-v0`: Navegação multiobjetivo com MOPPO (Clearpath Jackal).
* `RLNav-Jackal-BARN-v0`: Navegação mono-objetivo com PPO nos 300 mundos procedurais do benchmark BARN (Clearpath Jackal, escala $1.0\times$).
* `RLNav-Jackal-BARN-MOPPO-v0`: Navegação multiobjetivo com MOPPO nos 300 mundos procedurais do benchmark BARN (Clearpath Jackal, escala $1.0\times$).
* `RLNav-Jackal-BARN-HLP-v0`: Navegação hierárquica (HLP AMOR + APPLR) com adaptação dinâmica de preferências de Pareto $w_t \in \Delta^2$ sobre a política de baixo nível (LLP).

### 2. Treinamento da Política Multiobjetivo (MOPPO / AMOR-Nav)
Treinamento nativo com o solucionador MOPPO integrado ao `rsl_rl`:
```bash
uv run isaaclab train --task RLNav-Husky-MOPPO-v0 --num_envs 128
```
Modelos e logs são salvos em `logs/rsl_rl/husky_nav_moppo/`.

### 3. Visualização da Política Treinada (Interface Kit)
```bash
uv run isaaclab play --task RLNav-Husky-MOPPO-v0 --num_envs 2 --viz kit
```

### 4. Treinamento Convencional (PPO Mono-objetivo)
```bash
uv run isaaclab train --task RLNav-Husky-v0 --num_envs 128
```
Visualização Kit:
```bash
uv run isaaclab play --task RLNav-Husky-v0 --num_envs 2 --experiment_name husky_nav --viz kit
```

### 4. Execução com Integração ROS 2 e RViz
O projeto possui uma ponte de comunicação com o ROS 2 Humble através de um relay de baixa latência:

**Terminal 1 (Simulação com Kit GUI e Publicação ROS 2):**
```bash
cd rl_nav
uv run python scripts/tools/play_ros2.py --viz kit
```

**Terminal 2 (Visualização no RViz 2):**
```bash
source /opt/ros/humble/setup.bash
cd rl_nav
rviz2 -d scripts/tools/husky_view.rviz
```

Tópicos disponíveis:
```bash
ros2 topic echo /husky/cmd_vel   # Comandos de velocidade linear e angular
ros2 topic echo /husky/odom      # Odometria da base do robô
ros2 topic echo /husky/scan      # Varredura do sensor LiDAR 2D
ros2 topic echo /husky/path      # Trajetória percorrida
```

### 5. Avaliação em Modo Headless
Geração do gráfico de trajetória e varredura sem carregar interface gráfica:
```bash
uv run python scripts/tools/plot_trajectory.py --checkpoint latest
```

### 6. Monitoramento com TensorBoard
```bash
uv run tensorboard --logdir logs/rsl_rl/husky_nav
```

### 7. Treinamento e Avaliação no Benchmark BARN (300 Mundos em GPU)

O **BARN (Benchmark for Autonomous Robot Navigation)** (Perille et al., IEEE SSRR 2020; Xiao et al., IEEE RA-L / ICRA 2021) avalia navegação autônoma em ambientes densamente obstruídos (espaçamentos críticos de até 45 cm para um chassi Jackal de 43 cm de largura). O benchmark é executado de forma 100% paralela em GPU no NVIDIA Isaac Lab.

<p align="center">
  <img src="docs/media/barn/barn_world_200_navigation.gif" alt="Navegação Jackal no BARN Mundo 200" width="480"/>
  <br>
  <em>Navegação autônoma do Clearpath Jackal no Mundo 200 do BARN: contorno dinâmico de cilindros densos guiado pela política hierárquica AMOR-Nav.</em>
</p>

#### Arquitetura da Política Hierárquica (AMOR-Nav)

A política opera por padrão sob **Aprendizado por Reforço Puro**, sem acesso a coordenadas privilegiadas do mapa no ator e sem filtros pós-rede ativos por padrão:

1. **Aprendizado por Reforço Hierárquico (HRL — AMOR + APPLR)**:
   * **Política de Alto Nível (HLP — AMOR, Alegre et al., SIGGRAPH 2025)**: Executada a cada macro-passo ($0.20\text{ s}$, $5\text{ Hz}$), a rede neural da HLP processa o estado sensorial e emite diretamente o vetor de preferências de Pareto $w_t = [w_{\text{prog}}, w_{\text{seg}}, w_{\text{suav}}] \in \Delta^2$ via $\text{softmax}(z_t / \tau)$ com suavização EMA ($\alpha = 0.40$), sem qualquer intervenção heurística manual sobre os pesos.
   * **Política de Baixo Nível (LLP — MOPPO)**: Política multiobjetivo congelada executada em micro-passos ($0.04\text{ s}$, $25\text{ Hz}$), mapeando o estado local condicionado a $w_t$ diretamente em comandos cinemáticos contínuos $(v \in [-0.20, 2.0]\text{ m/s}, \omega \in [-2.0, 2.0]\text{ rad/s})$.
2. **Planejador Online via Costmap 2D Incremental de LiDAR e Crítico Assimétrico**:
   * **Ator (Sem Informação Privilegiada)**: Constrói incrementalmente em GPU um grid de ocupação local ($14.0\text{ m} \times 5.0\text{ m}$, resolução $0.10\text{ m}$) exclusivamente a partir dos impactos dos 720 feixes do LiDAR (`mark_hits`, `inflate`, `distance_field`, `descend`), adaptando o horizonte de lookahead ($0.40\text{ m}$ a $1.00\text{ m}$) com base nas folgas direcionais medidas pelo próprio LiDAR.
   * **Crítico Assimétrico (Apenas no Treinamento — Pinto et al., RSS 2018)**: Recebe características geométricas da rota de referência do dataset exclusivamente durante a atualização de valor do PPO/MOPPO, sendo descartado na inferência.
3. **Ablação Híbrida Opcional (`--enable_dwa` — Fox et al. 1997, Xiao et al. 2021)**:
   * Para comparação experimental entre RL puro e arquiteturas híbridas com envelope de segurança determinístico, o script de avaliação disponibiliza a flag opcional `--enable_dwa` (desativada por padrão), que habilita o filtro cinemático DWA bidirecional e a recuperação de estagnação.

Treinamento da política hierárquica (HLP):
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 64 --max_iterations 250
```
Avaliação oficial nos 50 mundos de teste confinados (250..299 — RL puro por padrão):
```bash
uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-HLP-v0 --checkpoint latest --split test --num_envs 50
```
Avaliação com ablação híbrida (filtro DWA analítico + recuperação ativos):
```bash
uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-HLP-v0 --checkpoint latest --split test --num_envs 50 --enable_dwa
```

#### Comparativo de Métricas no Benchmark BARN (50 Mundos Oficiais de Teste: 250..299)

A tabela abaixo compara o desempenho das variantes avaliadas no projeto (RL puro e ablações híbridas) contra as baselines clássicas do ROS e o baseline oficial APPLR (Tabela I de Xiao et al., IEEE RA-L / ICRA 2021):

| Método | Paradigma de Navegação | Sucesso (Mundos de Teste) | Tempo Travessia APPLR | Colisões | Timeouts |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **DWA (ROS Clássico)** | Baseline Estática | 22.0% | 61.4s | - | - |
| **EBand (ROS Clássico)** | Baseline Estática | 24.0% | 60.1s | - | - |
| **TEB (ROS Clássico)** | Baseline Estática | 28.0% | 58.2s | - | - |
| **AMOR-Nav (RL Base Inicial)** | RL Puro (Física Realista) | 22.0% | 57.69s | 78.0% | 0.0% |
| **AMOR-Nav + Lookahead Adaptativo** | RL Puro (Física Realista) | 26.0% | 55.47s | 74.0% | 0.0% |
| **AMOR-Nav + Treino Estendido** | **RL Puro (Padrão do Repositório)** | **30.0%** | **51.86s** | **70.0%** | **0.0%** |
| **AMOR-Nav + DWA Zero-Shot (`--enable_dwa`)** | Ablação Híbrida (RL + DWA) | 38.0% | 49.06s | 54.0% | 8.0% |
| **AMOR-Nav + Retreino DWA (`--enable_dwa`)** | Ablação Híbrida (RL + DWA) | 40.0% | 47.84s | 56.0% | 4.0% |
| **AMOR-Nav + DWA Bidirecional (`--enable_dwa`)** | Ablação Híbrida (RL + DWA + Ré) | 46.0% | 44.88s | 44.0% | 10.0% |
| *APPLR Oficial (Xiao et al., ICRA 2021)* | *Híbrido (RL tuning DWA em C++)* | *68.0%* | *42.1s* | *-* | *-* |

<p align="center">
  <img src="docs/media/barn/amor_adaptive_weights_barn.png" alt="Figura 8 Adaptada AMOR-Nav no BARN Mundo 200" width="850"/>
  <br>
  <em>Visualização no estilo da Figura 8 do artigo AMOR (Alegre et al., ACM TOG / SIGGRAPH 2025): Filmstrip com poses-chave do robô na arena BARN (topo) sincronizado com subplots empilhados dos pesos adaptativos de Pareto w_t, cinemática real e folgas analíticas 2D.</em>
</p>

<p align="center">
  <img src="docs/media/barn/barn_world_200_telemetry_diagnostics.png" alt="Telemetria ROS 2 Jackal no BARN Mundo 200" width="850"/>
  <br>
  <em>Diagnóstico completo de telemetria ROS 2 no BARN Mundo 200: costmap 2D, velocidades real/comandada com rampa, guinada, adaptação contínua dos pesos da HLP e folgas físicas frontal e lateral.</em>
</p>

### 8. Visualização 3D e Diagnóstico via ROS 2 Bag no BARN

```bash
# Visualizacao 3D interativa em tempo real (Mundo 200):
uv run python scripts/tools/play_barn.py --world 200

# Gravacao de ROS 2 Bag multi-episodio com telemetria completa (costmap, odom, cmd_vel, local_goal, hlp_preference, clearance):
uv run python scripts/tools/play_barn.py --world 200 --record-bag bags/barn_world_200_final --max-episodes 5 --pose-jitter

# Analise diagnostica automatica e geracao de graficos (PNG) do bag:
/usr/bin/python3 scripts/tools/analyze_barn_bag.py bags/barn_world_200_final --world 200 --plot-out logs/barn_world_200_final_diagnostics.png
```

---

## 5. Estrutura de Configuração do Ambiente

| Componente | Arquivo | Responsabilidade |
| :--- | :--- | :--- |
| **Ambiente BARN (Jackal)** | `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_env_cfg.py` | Cena paralela de 300 mundos BARN, LiDAR 720 raios e MDP |
| **Ambiente Hierárquico HLP** | `rl_nav/src/rl_nav/tasks/nav/config/jackal/barn_hlp_env_cfg.py` | Configuração da HLP (AMOR) acoplada à LLP congelada |
| **Ambiente Husky A200** | `rl_nav/src/rl_nav/tasks/nav/config/husky/env_cfg.py` | Cena de corredor confinado, observações e recompensas (Husky) |
| **Solucionador MOPPO** | `rl_nav/src/rl_nav/algorithms/moppo/moppo.py` | PPO multiobjetivo com crítico vetorial e uGPI LCB |
| **Planejador Costmap GPU** | `rl_nav/src/rl_nav/tasks/nav/planner.py` | Grade de ocupação incremental via LiDAR e descida de gradiente |
| **Folgas Analíticas SDF 2D** | `rl_nav/src/rl_nav/tasks/nav/mdp/clearance.py` | Cálculo de distância assinada à pegada retangular do Jackal |
| **Utilitários e Métricas MORL** | `rl_nav/src/rl_nav/utils/morl_metrics.py` | Métricas formais (EU, MUL) e ablação uGPI LCB / Corner Weights |

