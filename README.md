# AMOR-Nav: Autonomous Mobile Robot Navigation with Isaac Lab

Repositório de pesquisa em Aprendizado por Reforço (RL) para navegação robótica autônoma utilizando a plataforma Clearpath Jackal (quatro rodas skid-steer no benchmark BARN) e o framework NVIDIA Isaac Lab.

<p align="center">
  <img src="docs/media/barn/barn_world_200_navigation.gif" alt="Jackal BARN World 200 Navigation" width="650"/>
  <br>
  <em>Navegação autônoma em tempo real no Isaac Lab (Kit GUI / RTX) com o Clearpath Jackal no BARN Mundo 200.</em>
</p>

---

## 1. Visão Geral da Arquitetura

O projeto integra:
1. **NVIDIA Omniverse / Isaac Sim**: Simulação física (Newton com o solver MJWarp) e renderização RTX.
2. **Isaac Lab**: Framework de RL vetorizado em GPU (Manager-Based RL).
3. **RSL-RL (ETH Zurich)**: Biblioteca para treinamento on-policy com PPO / MOPPO.
4. **Clearpath Jackal**: Plataforma móvel terrestre skid-steer com quatro rodas tracionadas no benchmark BARN.

### Papel na Stack Robótica Real (ROS 2 / Nav2)
A política neural MOPPO substitui o **Controlador de Trajetória / Planejador Local (*Local Planner*)** (equivalente ao `controller_server` no ROS 2 Nav2, substituindo nós como DWB, TEB ou MPPI). Ela recebe waypoints locais do planejador, processa o sensor LiDAR diretamente e emite comandos de velocidade contínuos a $25\text{ Hz}$, modulando agressividade, segurança ou conforto mecânico dinamicamente via o vetor de Pareto $\mathbf{w} \in \Delta^2$.

### Diagrama de Arquitetura e Dinâmica Operacional por Módulo

```mermaid
flowchart TB
    subgraph SIM["1. Simulacao Fisica, Ativos USD e Arenas BARN (100 Hz / dt = 0.01s)"]
        direction TB
        ASSETS["Ativo Robô 4WD Skid-Steer (Clearpath Jackal)
        - rl_nav/ext/jackal/jackal.usda
        - tasks/nav/config/jackal/jackal_cfg.py"]
        BARN_LOAD["Carregador Procedural BARN (300 Mundos em GPU)
        - tasks/nav/barn_loader.py
        - tasks/nav/mdp/events.py"]
        SCENE_CFG["Configuracao de Cena, Sensores e Fisica (Newton MJWarp)
        - tasks/nav/config/jackal/barn_env_cfg.py
        - tasks/nav/config/jackal/env_cfg.py"]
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
        OBS["Observacoes do Ator (745 dims) e Critico Assimetrico (+5 dims)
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
        HLP_ACT["Acao de Preferencia de Pareto (Softmax: w_t in Delta^2)
        - tasks/nav/mdp/actions.py (HLPPreferenceAction)"]
        LLP_POL["Inferencia da Politica de Baixo Nivel Congelada (25 Hz / 0.04s)
        - tasks/nav/hlp_policy.py (LowLevelPolicy, assemble_llp_observation)"]
        DIFF_ACT["Cinematica Diferencial Skid-Steer (v, omega -> 4 rodas)
        - tasks/nav/mdp/actions.py (DifferentialDriveVelocityAction)"]
        HLP_ENV -->|"Logits z_t in R^3"| HLP_ACT
        HLP_ACT -->|"Pesos w_t = [w_vel, w_seg, w_suav]"| LLP_POL
        LLP_POL -->|"Comandos continuos (v, omega)"| DIFF_ACT
    end

    subgraph MORL["4. Solucionador Multiobjetivo e Metricas Teoricas"]
        direction TB
        MOPPO["Algoritmo MOPPO Vetorial (R^3 GAE; penalidade LCB opcional, desligada)
        - algorithms/moppo/moppo.py
        - algorithms/moppo/rollout_storage.py
        - algorithms/moppo/__init__.py"]
        AGENTS_CFG["Configuracao dos Agentes PPO / MOPPO
        - tasks/nav/config/jackal/agents/moppo_cfg.py
        - tasks/nav/config/jackal/agents/rsl_rl_ppo_cfg.py
        - tasks/nav/config/jackal/agents/hlp_ppo_cfg.py"]
        METRICS["Metricas Formais MORL (EU, MUL) e amostragem do simplex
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
        - scripts/tools/barn_ros2_relay.py"]
        PLOTS["Analise de Rosbag2 e Geracao de Figuras (AMOR Fig. 4 e Fig. 8)
        - scripts/tools/analyze_barn_bag.py
        - scripts/tools/plot_amor_figure8_style.py
        - scripts/tools/create_barn_gif.py"]
        ROS2 -->|"Grava rosbag2"| PLOTS
    end

    subgraph TESTS["6. Suite de Verificacao Unitaria (pytest)"]
        PYTEST["Testes Deterministicos
        - tests/test_barn.py, tests/test_barn_analysis.py
        - tests/test_hlp.py, tests/test_moppo.py, tests/test_objetivos.py
        - tests/test_morl_metrics.py, tests/test_motion_metrics.py
        - tests/test_planner.py, tests/test_registration.py, tests/test_arena.py"]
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
├── docs/                       # Mídias
│   └── media/                  # Demonstrações visuais (GIFs, diagramas)
├── README.md                   # Guia principal de inicialização
├── LICENSE                     # Licença BSD-3-Clause
├── .gitignore                  # Regras de exclusão de artefatos locais
├── setup.sh                    # Script de instalação e configuração do ambiente
│
└── rl_nav/                     # Pacote de código do ambiente
    ├── ext/
    │   └── jackal/             # Descrições URDF e USD do Clearpath Jackal
    ├── pyproject.toml          # Dependências do projeto (uv)
    ├── src/
    │   └── rl_nav/
    │       ├── algorithms/
    │       │   └── moppo/      # Algoritmo MOPPO (Actor-Critic Multiobjetivo Vetorial)
    │       ├── tasks/
    │       │   └── nav/
    │       │       ├── config/
    │       │       │   └── jackal/  # Configurações da cena, BARN e HLP (Jackal)
    │       │       ├── mdp/         # Recompensas, observações, ações, eventos e folgas SDF
    │       │       ├── barn_hlp_env.py  # Ambiente hierárquico AMOR-Nav (HLP + LLP)
    │       │       ├── barn_loader.py   # Carregador procedural dos 300 mundos BARN
    │       │       ├── hlp_policy.py    # Inferência da política LLP congelada
    │       │       └── planner.py       # Costmap 2D incremental via LiDAR em GPU
    │       └── utils/
    │           └── morl_metrics.py      # Métricas formais MORL (EU, MUL) e LCB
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
* `RLNav-Jackal-v0`: Navegação mono-objetivo com PPO convencional (Clearpath Jackal).
* `RLNav-Jackal-MOPPO-v0`: Navegação multiobjetivo com MOPPO (Clearpath Jackal).
* `RLNav-Jackal-BARN-v0`: Navegação mono-objetivo com PPO nos 300 mundos procedurais do benchmark BARN (Clearpath Jackal).
* `RLNav-Jackal-BARN-MOPPO-v0`: Navegação multiobjetivo com MOPPO (LLP) nos 300 mundos do BARN.
* `RLNav-Jackal-BARN-HLP-v0`: Navegação hierárquica (HLP AMOR-Nav) com modulação dinâmica de preferências de Pareto $\mathbf{w}_t \in \Delta^2$ sobre a LLP congelada.

Os comandos abaixo reproduzem a rodada final (ver a Seção 7), uma por seed (1, 2 e 3). Rode com `PYTHONPATH` vazio (`unset PYTHONPATH`) para não misturar pacotes de uma instalação ROS do sistema.

### 2. Treinamento da Política de Baixo Nível (LLP MOPPO)
Treinamento multiobjetivo da LLP nos 250 mundos de treino do BARN, com $\mathbf{w} \sim \mathrm{Dirichlet}(1,1,1)$ sorteado a cada episódio. Um treino único de 3500 iterações; o currículo de dificuldade libera todos os mundos até a iteração 1250:
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128 --max_iterations 3500 --seed 1 agent.run_name=fin_s1
```
Modelos e logs são salvos em `logs/rsl_rl/jackal_barn_moppo/<data>_fin_s1/`; o checkpoint usado é o último (`model_3499.pt`).

### 3. Treinamento da Política de Alto Nível (HLP AMOR-Nav)
Treinamento da HLP sobre a LLP congelada da mesma seed (o caminho da LLP é obrigatório):
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 64 --max_iterations 600 --seed 1 \
  env.llp_checkpoint_path=$(realpath logs/rsl_rl/jackal_barn_moppo/<data>_fin_s1/model_3499.pt) agent.run_name=fin_s1
```
Modelos e logs são salvos em `logs/rsl_rl/jackal_barn_hlp/<data>_fin_s1/`; o checkpoint usado é `model_599.pt`.

O baseline PPO mono-objetivo usa a recompensa vetorial do MOPPO escalarizada com pesos fixos $w_i = 1/3$ (`JackalBarnPPOEnvCfg`, como no AMOR, Sec. 7.2) e os mesmos hiperparâmetros e orçamento da LLP (`JackalBarnPPORunnerCfg`):
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-v0 --num_envs 128 --max_iterations 3500 --seed 1 agent.run_name=fin_s1
```

### 4. Visualização 3D e Diagnóstico via ROS 2 Bag no BARN
Execução interativa com interface gráfica (Kit GUI) e gravação de telemetria multi-episódio em ROS 2 bag:
```bash
# Visualizacao 3D interativa em tempo real (Mundo 200):
uv run python scripts/tools/play_barn.py --world 200

# Gravacao de ROS 2 Bag com telemetria completa (costmap, odom, cmd_vel, local_goal, preference, clearance):
uv run python scripts/tools/play_barn.py --world 200 --record-bag bags/barn_world_200_final --max-episodes 5 --pose-jitter

# Analise diagnostica automatica e geracao de graficos (PNG) do bag:
/usr/bin/python3 scripts/tools/analyze_barn_bag.py bags/barn_world_200_final --world 200 --plot-out logs/barn_world_200_final_diagnostics.png
```

### 5. Avaliação no Benchmark BARN (50 Mundos de Teste)
Protocolo usado em todos os resultados: 50 mundos de teste, política determinística, último checkpoint e seed de avaliação 1; 40 execuções por mundo (10 nos vértices do simplex).
```bash
# AMOR-Nav (LLP + HLP), com log por passo de w_t, velocidades e folga:
uv run python scripts/tools/eval_barn.py --split test --num_envs 100 --seed 1 --runs_per_world 40 \
  --task RLNav-Jackal-BARN-HLP-v0 --checkpoint <dir_hlp>/model_599.pt --llp_checkpoint <dir_llp>/model_3499.pt \
  --step_log --output_dir logs/barn_eval/final_s1/hlp

# LLP com w fixo (aqui o balanceado; os vertices usam --runs_per_world 10 e --preference 1 0 0, 0 1 0 ou 0 0 1):
uv run python scripts/tools/eval_barn.py --split test --num_envs 100 --seed 1 --runs_per_world 40 \
  --checkpoint <dir_llp>/model_3499.pt --preference 0.3333 0.3333 0.3334 --output_dir logs/barn_eval/final_s1/llp_balanceado_40

# PPO:
uv run python scripts/tools/eval_barn.py --split test --num_envs 100 --seed 1 --runs_per_world 40 \
  --task RLNav-Jackal-BARN-v0 --checkpoint <dir_ppo>/model_3499.pt --output_dir logs/barn_eval/final_s1/ppo

# Tabela agregada (média e desvio entre seeds, por tercil de dificuldade):
uv run python scripts/tools/aggregate_barn_results.py \
  logs/barn_eval/final_s{1,2,3}/{ppo,llp_balanceado_40,hlp,llp_velocidade,llp_seguranca,llp_suavidade} \
  --output logs/barn_results_final

# Fronteira de Pareto colisao x timeout (grade de passo 1/3 no simplex, logs/pipeline_logs/run_pareto.sh):
uv run python scripts/tools/plot_pareto_barn.py --output media/pareto_barn.pdf
```
Os scripts usados nas rodadas ficam em `logs/pipeline_logs/` (`run_final_seed.sh <seed>`), que não é versionado; seus passos são os comandos acima.

### 6. Monitoramento com TensorBoard
```bash
uv run tensorboard --logdir logs/rsl_rl/jackal_barn_moppo
```
