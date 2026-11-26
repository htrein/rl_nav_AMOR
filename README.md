# AMOR-Nav: Autonomous Mobile Robot Navigation with Isaac Lab

Repositório de pesquisa em Aprendizado por Reforço (RL) para navegação robótica autônoma utilizando a plataforma Clearpath Jackal (quatro rodas skid-steer no benchmark BARN) e o framework NVIDIA Isaac Lab.

<p align="center">
  <img src="docs/media/barn/barn_world_200_navigation.gif" alt="Jackal BARN World 200 Navigation" width="650"/>
  <br>
  <em>Navegação autônoma em tempo real no Isaac Lab (Kit GUI / RTX) com o Clearpath Jackal no BARN Mundo 200.</em>
</p>

* **Pesquisa Teórica**: Proposta conceitual sobre navegação adaptativa multiobjetivo em [Plano de Pesquisa](docs/PLANO_DE_PESQUISA.md).
* **Guia Técnico**: Procedimentos de simulação, pipeline USD e resolução de problemas em [Tutorial Técnico Isaac Lab](docs/TUTORIAL_ISAACLAB.md).
* **Atribuição e Origem**: Rastreabilidade entre literatura (ETH Zurich, Clearpath) e desenvolvimento próprio em [Atribuição e Origem](docs/ATRIBUICAO_E_ORIGEM.md).

---

## 1. Visão Geral da Arquitetura

O projeto integra:
1. **NVIDIA Omniverse / Isaac Sim**: Simulação física (Newton com o solver MJWarp) e renderização RTX.
2. **Isaac Lab**: Framework de RL vetorizado em GPU (Manager-Based RL).
3. **RSL-RL (ETH Zurich)**: Biblioteca para treinamento on-policy com PPO / MOPPO.
4. **Clearpath Jackal**: Plataforma móvel terrestre skid-steer com quatro rodas tracionadas no benchmark BARN.

### Papel na Stack Robótica Real (ROS 2 / Nav2)
A política neural MOPPO substitui o **Controlador de Trajetória / Planejador Local (*Local Planner*)** (equivalente ao `controller_server` no ROS 2 Nav2, substituindo nós como DWB, TEB ou MPPI). Ela recebe waypoints locais do planejador, processa o sensor LiDAR diretamente e emite comandos de velocidade contínuos a $25\text{ Hz}$, modulando agressividade, segurança ou conforto mecânico dinamicamente via o vetor de Pareto $\mathbf{w} \in \Delta^2$. Para a análise completa de arquitetura, consulte o [Tutorial Técnico](docs/TUTORIAL_ISAACLAB.md#81-posicionamento-da-política-na-stack-de-navegação-real-ros-2--nav2).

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

Os comandos abaixo reproduzem a política atual (LLP E2 + HLP com custo de segurança, seed 1; ver a Seção 7). Rode com `PYTHONPATH` vazio (`unset PYTHONPATH`) para não misturar pacotes de uma instalação ROS do sistema.

### 2. Treinamento da Política de Baixo Nível (LLP MOPPO)
Treinamento multiobjetivo da LLP nos 250 mundos de treino do BARN, com $\mathbf{w} \sim \mathrm{Dirichlet}(1,1,1)$ sorteado a cada episódio. A LLP atual foi treinada em duas etapas: 800 iterações com currículo de dificuldade e mais 1700 retomadas do checkpoint, sem currículo:
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128 --max_iterations 800 --seed 1 agent.run_name=abl_e2_s1
uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128 --max_iterations 1700 --seed 1 \
  --checkpoint $(realpath logs/rsl_rl/jackal_barn_moppo/<data>_abl_e2_s1/model_799.pt) agent.run_name=abl_e2_cont_s1 \
  env.events.reset_barn_obstacles.params.curriculum_steps=0
```
Modelos e logs são salvos em `logs/rsl_rl/jackal_barn_moppo/<data>_abl_e2_cont_s1/`; o checkpoint usado é o último (`model_2498.pt`).

### 3. Treinamento da Política de Alto Nível (HLP AMOR-Nav)
Treinamento da HLP sobre a LLP congelada (o caminho da LLP é obrigatório):
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 64 --max_iterations 300 --seed 1 \
  env.llp_checkpoint_path=$(realpath logs/rsl_rl/jackal_barn_moppo/<data>_abl_e2_cont_s1/model_2498.pt) agent.run_name=hlp_e2_seg
```
Modelos e logs são salvos em `logs/rsl_rl/jackal_barn_hlp/<data>_hlp_e2_seg/`; o checkpoint usado é `model_299.pt`.

O baseline PPO mono-objetivo (`--task RLNav-Jackal-BARN-v0`) usa a recompensa vetorial do MOPPO escalarizada com pesos fixos $w_i = 1/3$ (`JackalBarnPPOEnvCfg`, como no AMOR, Sec. 7.2). O PPO da tabela de resultados foi treinado antes dessa mudança, com a recompensa da v6.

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
Protocolo usado em todos os resultados: 50 mundos de teste, 40 execuções por mundo, política determinística e último checkpoint.
```bash
# AMOR-Nav (LLP + HLP), com log por passo de w_t, velocidades e folga:
uv run python scripts/tools/eval_barn.py --split test --num_envs 100 --seed 1 --runs_per_world 40 \
  --task RLNav-Jackal-BARN-HLP-v0 --checkpoint <dir_hlp>/model_299.pt --llp_checkpoint <dir_llp>/model_2498.pt \
  --step_log --output_dir logs/barn_eval/hlp_e2_seg/hlp

# LLP com w fixo (aqui o balanceado):
uv run python scripts/tools/eval_barn.py --split test --num_envs 100 --seed 1 --runs_per_world 40 \
  --task RLNav-Jackal-BARN-MOPPO-v0 --checkpoint <dir_llp>/model_2498.pt --preference 0.3333 0.3333 0.3334 \
  --output_dir logs/barn_eval/hlp_e2/moppo_balanceado

# Tabela agregada (média e desvio entre seeds, por tercil de dificuldade):
uv run python scripts/tools/aggregate_barn_results.py "logs/barn_eval/hlp_e2*/*" --output logs/barn_eval/e2_resultados
```
Os scripts usados nas rodadas ficam em `logs/pipeline_logs/`, que não é versionado; seus passos são os comandos acima.

### 6. Monitoramento com TensorBoard
```bash
uv run tensorboard --logdir logs/rsl_rl/jackal_barn_moppo
```

### 7. Treinamento e Avaliação no Benchmark BARN (300 Mundos em GPU)

O **BARN (Benchmark for Autonomous Robot Navigation)** (Perille et al., IEEE SSRR 2020; Xu et al., IEEE ICRA 2021) avalia navegação autônoma em ambientes densamente obstruídos (espaçamentos críticos de até 45 cm para um chassi Jackal de 43 cm de largura). O benchmark é executado de forma 100% paralela em GPU no NVIDIA Isaac Lab.

<p align="center">
  <img src="docs/media/barn/barn_world_200_navigation.gif" alt="Navegação Jackal no BARN Mundo 200" width="480"/>
  <br>
  <em>Navegação autônoma do Clearpath Jackal no Mundo 200 do BARN: contorno dinâmico de cilindros densos guiado pela política hierárquica AMOR-Nav.</em>
</p>

#### Arquitetura da Política Hierárquica (AMOR-Nav)

A política opera por padrão sob **Aprendizado por Reforço Puro**, sem acesso a coordenadas privilegiadas do mapa no ator e sem filtros pós-rede ativos por padrão:

1. **Aprendizado por Reforço Hierárquico (HRL — AMOR + APPLR)**:
   * **Política de Alto Nível (HLP — AMOR, Alegre et al., SIGGRAPH 2025)**: Executada a cada macro-passo ($0.20\text{ s}$, $5\text{ Hz}$), a rede neural da HLP processa o estado sensorial e emite o vetor de preferências $w_t = [w_{\text{vel}}, w_{\text{seg}}, w_{\text{suav}}] \in \Delta^2$ via $\text{softmax}(z_t / \tau)$, aplicado diretamente (`ema_alpha = 1.0`). A média móvel exponencial com $\alpha = 0{,}40$ usada até a HLP v6 não tinha fonte e foi removida (`docs/DIARIO_TREINOS.md`). A recompensa é a métrica do BARN no sucesso, $-2$ em colisão e em timeout, shaping por potencial e o custo de segurança da LLP com escala $0{,}38$.
   * **Política de Baixo Nível (LLP — MOPPO)**: Política multiobjetivo congelada executada em micro-passos ($0.04\text{ s}$, $25\text{ Hz}$), mapeando o estado local condicionado a $w_t$ em comandos contínuos $(v \in [0, 1{,}0]\text{ m/s}, \omega \in [-1{,}5, 1{,}5]\text{ rad/s})$, sem ré.
2. **Planejador Online via Costmap 2D Incremental de LiDAR e Crítico Assimétrico**:
   * **Ator (Sem Informação Privilegiada)**: Constrói em GPU um grid de ocupação local ($14.0\text{ m} \times 5.0\text{ m}$, resolução $0.10\text{ m}$) só a partir dos impactos do LiDAR (`mark_hits`, `inflate`, `distance_field`, `descend`), inflado pelo raio inscrito do footprint oficial do Jackal ($0{,}265\text{ m}$, `jackal_navigation/params/costmap_common_params.yaml`), e observa waypoints a cerca de $0{,}5$, $1{,}0$ e $1{,}5\text{ m}$ no caminho de Dijkstra, com o objetivo local a $1\text{ m}$ como no APPLR (Sec. IV-A).
   * **Crítico Assimétrico (Apenas no Treinamento — Pinto et al., RSS 2018)**: Recebe características geométricas da rota de referência do dataset exclusivamente durante a atualização de valor do PPO/MOPPO, sendo descartado na inferência.
3. **Ablação Híbrida Opcional (`--enable_dwa` — Fox et al. 1997, Xu et al. 2021)**:
   * Para comparação experimental entre RL puro e arquiteturas híbridas com envelope de segurança determinístico, o script de avaliação disponibiliza a flag opcional `--enable_dwa` (desativada por padrão), que habilita o filtro cinemático DWA bidirecional e a recuperação de estagnação.

#### Política atual: LLP E2 + HLP com custo de segurança, seed 1

**Código.** Branch `refactor/consistencia-resultados`. A LLP é a v6 com a suavidade do AMOR (diferenças de 1ª e 2ª ordem do comando aplicado) e o histórico do comando na observação (ablação E2). A HLP soma à recompensa da tarefa o custo de segurança da LLP. Os comandos de treino e avaliação estão nas subseções 2, 3 e 5 desta seção; a análise de cada decisão está em `docs/DIARIO_TREINOS.md`.

| Componente | Configuração |
| :--- | :--- |
| LLP (MOPPO) | 800 iterações com currículo + 1700 sem currículo, × 64 passos × 128 ambientes; $\gamma = 0{,}995$; entropia 0,001; MLP [256, 256, 128]; $\mathbf{w} \sim \mathrm{Dirichlet}(1,1,1)$ por episódio; `agents/moppo_cfg.py`, `barn_env_cfg.py` |
| HLP | 300 iterações × 32 macro-passos × 64 ambientes; $\gamma = 0{,}99$; MLP [256, 128]; `init_std` 0,6; macro-passo de 5 micro-passos; custo de segurança com escala 0,38 (`HLP_SAFETY_COST_SCALE`); `agents/hlp_ppo_cfg.py`, `barn_hlp_env_cfg.py` |
| PPO (baseline) | Mesmo ambiente, rede e orçamento de 2500 iterações; o da tabela usa a recompensa escalar da v6 |
| Mundos | 250 de treino e 50 de teste sorteados com `numpy.random.default_rng(0)` (`BARN_TEST_WORLDS` em `barn_loader.py`), como no APPLR |
| Física | Newton/MJWarp, $dt = 0{,}01\text{ s}$, controle a 25 Hz, atrito das rodas e carga randomizados no treino |

Os checkpoints ficam em `logs/` e não são versionados. Os da política anterior (v6) estão na release [`v6-s1-hlp-sem-ema`](https://github.com/htrein/rl_nav_AMOR/releases/tag/v6-s1-hlp-sem-ema).

#### Resultados no BARN (50 mundos de teste, seed 1)

| Política | Execuções | Sucesso | Colisão | Timeout | T_APPLR (s) | Jerk angular |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMOR-Nav (LLP E2 + HLP com custo de segurança)** | 2000 | 49,5% | 20,4% | 30,1% | 41,1 | 40,9 |
| AMOR-Nav sem custo de segurança | 2000 | 55,6% | 19,4% | 25,0% | 37,6 | 42,4 |
| LLP E2, $\mathbf{w}$ balanceado | 2000 | 57,3% | 22,3% | 20,4% | 36,7 | 43,2 |
| LLP E2, vértice velocidade | 500 | 57,6% | 29,0% | 13,4% | — | 44,4 |
| LLP E2, vértice segurança | 500 | 46,0% | 13,6% | 40,4% | — | 39,5 |
| LLP E2, vértice suavidade | 500 | 57,2% | 24,8% | 18,0% | — | 44,5 |
| PPO mono-objetivo (recompensa da v6) | 2000 | 10,4% | 49,4% | 40,3% | 64,1 | 14,0 |

Jerk angular: RMS da segunda diferença do comando $\omega$. O do PPO vem de uma reavaliação com o jerk do comando (`logs/barn_eval/ppo_v6_jerk_comando`, mesmo checkpoint e protocolo; sucesso 10,8%). Avaliações em `logs/barn_eval/hlp_e2_seg/hlp`, `hlp_e2/{hlp,moppo_balanceado}`, `e2_wfixo_steplog/*`, `v6_seed1/principal/ppo` e `ppo_v6_jerk_comando`.

**Leitura dos resultados.**
- **A LLP obedece a $\mathbf{w}$:** do vértice de velocidade ao de segurança, a colisão cai de 29,0% para 13,6% e a velocidade perto de obstáculos (folga < 0,3 m, nos sucessos) de 0,73 para 0,61 m/s. O vértice de suavidade quase não muda o comportamento.
- **A HLP escolhe $\mathbf{w}$ conforme o contexto quando a recompensa dela contém segurança:** nos sucessos, o peso de segurança é 0,44 nos trechos estreitos (folga < 0,3 m) e 0,27 no aberto (> 1,0 m), e o de velocidade 0,27 e 0,64. Sem o custo de segurança, o padrão se inverte (0,12 e 0,40), como prevê o AMOR, Sec. 6.
- **Custo:** a HLP com custo de segurança perde 7,8 pp de sucesso para o $\mathbf{w}$ balanceado, quase todos em timeout. Nos timeouts o robô para com espaço para girar no lugar: o objetivo de segurança da LLP age como freio.
- **Teto da HLP:** escolher o melhor vértice para cada mundo (validado em execuções separadas) ganha só 1,5 pp sobre o melhor $\mathbf{w}$ fixo.

Os resultados têm uma única seed. Resultados de rodadas anteriores a v6 foram removidos: não havia arquivo de avaliação correspondente e as configurações divergiam do código.

**Referência da literatura.** A Tabela I de Xu et al. (APPLR, ICRA 2021, Sec. IV-B) reporta só o tempo médio de travessia, com limite de 50 s, falhas contadas como 50 s + 20 s e 40 tentativas por mundo: nos 50 mundos de teste, APPLR obteve **23,69 s** e o DWA com parâmetros padrão **26,70 s**. O paper não reporta taxa de sucesso. A comparação não é direta, porque o APPLR usa Gazebo e outro sorteio dos 50 mundos de teste. A métrica S_BARN segue a regra da 3ª edição do BARN Challenge (Xiao et al., IEEE RAM 2024; `run.py` oficial): clip em [2 T_opt, 8 T_opt], máximo 0,5. O critério de sucesso também difere: o `run.py` oficial do BARN conta chegada a 1 m do alvo em até 100 s; aqui são 0,35 m (escolha própria) em até 50 s (APPLR).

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
| **Solucionador MOPPO** | `rl_nav/src/rl_nav/algorithms/moppo/moppo.py` | PPO multiobjetivo com crítico vetorial e penalidade LCB opcional nas vantagens |
| **Planejador Costmap GPU** | `rl_nav/src/rl_nav/tasks/nav/planner.py` | Grade de ocupação incremental via LiDAR e descida de gradiente |
| **Folgas Analíticas SDF 2D** | `rl_nav/src/rl_nav/tasks/nav/mdp/clearance.py` | Cálculo de distância assinada à pegada retangular do Jackal |
| **Utilitários e Métricas MORL** | `rl_nav/src/rl_nav/utils/morl_metrics.py` | Métricas formais (EU, MUL) de Alegre et al. (JAAMAS 2026); LCB e amostragem do simplex são adaptações próprias (ver `docs/ATRIBUICAO_E_ORIGEM.md`, Seção O) |

