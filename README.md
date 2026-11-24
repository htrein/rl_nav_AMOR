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
1. **NVIDIA Omniverse / Isaac Sim**: Simulação física (PhysX/Newton) e renderização RTX.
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
        MOPPO["Algoritmo MOPPO Vetorial (R^3 GAE + penalidade LCB opcional)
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

### 2. Treinamento da Política de Baixo Nível (LLP MOPPO)
Treinamento multiobjetivo da LLP aprendendo a fronteira contínua de Pareto nos 250 mundos de treino do BARN:
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128
```
Modelos e logs são salvos em `logs/rsl_rl/jackal_barn_moppo/`.

### 3. Treinamento da Política de Alto Nível (HLP AMOR-Nav)
Treinamento da política contextual moduladora sobre a LLP congelada:
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 64
```
Modelos e logs são salvos em `logs/rsl_rl/jackal_barn_hlp/`.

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

### 5. Avaliação Oficial no Benchmark BARN (50 Mundos de Teste)
```bash
uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-HLP-v0 --checkpoint checkpoints_baseline_30pct/hlp_amor_model_3497_baseline30.pt --split test --num_envs 50
```

### 6. Monitoramento com TensorBoard
```bash
uv run tensorboard --logdir logs/rsl_rl/jackal_barn_moppo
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

4. **Cinco Alavancas de Aprimoramento para Aprendizado por Reforço Puro (Sem DWA)**:
   Para elevar o desempenho de RL puro frente ao baseline APPLR sem filtros pós-rede analíticos, o projeto disponibiliza 5 mecanismos fundamentados na literatura:
   * **Orientação Tangente de Lookahead / Curvatura** (`online_local_goal_tangent_in_robot_frame`, `descend_with_tangent`): Permite ao ator antecipar a orientação do corredor antes de ingressar no afunilamento (Zhang et al., IEEE RA-L 2025; Pfeiffer et al., IEEE ICRA 2017).
   * **Amortecimento Angular em Gargalos** (`chokepoint_angular_damping_penalty`): Penaliza $\omega^2$ proporcionalmente ao confinamento quando a folga $d < 0.18\text{ m}$, prevenindo arraste lateral skid-steer contra as quinas (Tai et al., IEEE/RSJ IROS 2017; Zhang et al., IEEE RA-L 2025).
   * **Espaço de Ação em Curvatura $\kappa$** (`action_mode="curvature"` em `DifferentialDriveVelocityActionCfg`): Vincula $\omega = \text{clamp}(\kappa \cdot v, -\omega_{\max}, \omega_{\max})$ para desacelerar a rotação proporcionalmente a $v$, eliminando giros explosivos no próprio eixo dentro de frestas de 45 cm (Morales et al., IEEE Trans. Robotics 2009).
   * **Curriculum Learning por Dificuldade BARN** (`reset_barn_world_curriculum`): Treinamento progressivo em 3 fases (mundos 0..79, 0..159 e 0..249) baseado na contagem de passos (Bengio et al., ICML 2009; Perille et al., IEEE SSRR 2020).
   * **Memória Temporal / Frame-Stacking** (`history_length = 2` ou `3`): Captura aceleração efetiva e deslizamento inercial das quatro rodas sem recorrer a LSTMs pesadas em GPU (Rudin et al., Science Robotics 2022; Mnih et al., Nature 2015).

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

A tabela abaixo compara as variantes avaliadas no projeto (RL puro e ablações híbridas). Estes resultados usam a cinemática anterior ($v_{\max} = 2{,}0$ m/s, frenagem $3\times$ a aceleração).

| Método | Paradigma de Navegação | Sucesso (Mundos de Teste) | Tempo Travessia APPLR | Colisões | Timeouts |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AMOR-Nav (RL Base Inicial)** | RL Puro (Física Realista) | 22.0% | 57.69s | 78.0% | 0.0% |
| **AMOR-Nav + Lookahead Adaptativo** | RL Puro (Física Realista) | 26.0% | 55.47s | 74.0% | 0.0% |
| **AMOR-Nav + Treino Estendido** | **RL Puro (Padrão do Repositório)** | **30.0%** | **51.86s** | **70.0%** | **0.0%** |
| **AMOR-Nav + DWA Zero-Shot (`--enable_dwa`)** | Ablação Híbrida (RL + DWA) | 38.0% | 49.06s | 54.0% | 8.0% |
| **AMOR-Nav + Retreino DWA (`--enable_dwa`)** | Ablação Híbrida (RL + DWA) | 40.0% | 47.84s | 56.0% | 4.0% |
| **AMOR-Nav + DWA Bidirecional (`--enable_dwa`)** | Ablação Híbrida (RL + DWA + Ré) | 46.0% | 44.88s | 44.0% | 10.0% |

**Referência da literatura.** A Tabela I de Xu et al. (APPLR, ICRA 2021) reporta apenas o tempo médio de travessia, com falhas contadas como 50 s + 20 s de penalidade e 40 tentativas por mundo: nos 50 mundos de teste, APPLR obteve **23,69 s** e o DWA com parâmetros padrão **26,70 s**. O paper não reporta taxa de sucesso nem avalia EBand ou TEB. A comparação com a tabela acima não é direta, porque o APPLR sorteou os 50 mundos de teste aleatoriamente e este projeto usa os mundos 250..299.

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

