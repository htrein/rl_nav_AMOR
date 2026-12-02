# Tutorial Técnico: Isaac Lab, Isaac Sim e Arquitetura de Navegação

Este documento descreve a arquitetura técnica, as decisões de engenharia e os procedimentos de resolução de problemas desenvolvidos durante a implementação do ambiente de navegação robótica no Isaac Lab.

---

## Índice
1. [Visão Geral e Arquitetura (Isaac Sim vs Isaac Lab)](#1-visão-geral-e-arquitetura)
2. [Decisões de Engenharia e Pesquisa](#2-decisões-de-engenharia-e-pesquisa)
3. [Pipeline de Modelagem: de URDF para USD](#3-pipeline-de-modelagem-de-urdf-para-usd)
4. [Ordem de Importação de Bibliotecas USD (pxr e SimulationApp)](#4-ordem-de-importação-de-bibliotecas-usd-pxr-e-simulationapp)
5. [Ação de Tração Diferencial Skid-Steer](#5-ação-de-tração-diferencial-skid-steer)
6. [Visualização: Headless e Interface Kit](#6-visualização-headless-e-interface-kit)
7. [Guia de Comandos e Operação](#7-guia-de-comandos-e-operação)
8. [Integração com ROS 2 Humble e Visualização no RViz 2](#8-integração-com-ros-2-humble-e-visualização-no-rviz-2)
9. [Resolução de Problemas (Troubleshooting)](#9-resolução-de-problemas-troubleshooting)

---

## 1. Visão Geral e Arquitetura

O sistema é dividido em camadas:

* **NVIDIA Omniverse / Isaac Sim (Engine Base)**:
  * Motor de simulação 3D, física PhysX e renderizador RTX.
  * O padrão de descrição de cena é o USD (*Universal Scene Description*).
* **Isaac Lab (Framework de RL)**:
  * Camada sobre o simulador para aprendizado por reforço vetorizado em GPU.
  * Arquitetura baseada em gerentes modulares (Manager-Based RL):
    * `ObservationManager` (leituras de sensores e estados relativos).
    * `ActionManager` (processamento de ações e atuadores).
    * `RewardManager` (cálculo de termos de recompensa e penalidade).
    * `TerminationManager` (critérios de fim de episódio e timeout).
    * `EventManager` (procedimentos de reset e randomização de poses).
* **Newton (MJWarp Engine)**:
  * Solucionador de física acelerado via Warp com integração a tensores GPU.

---

## 2. Decisões de Engenharia e Pesquisa

### Seleção da Plataforma: Clearpath Jackal
* **Estabilidade de Contato**: Plataformas diferenciais com rodízio esférico (caster) podem apresentar inconsistências de atrito sob acelerações elevadas em GPU. O Jackal possui tração nas quatro rodas (*skid-steer*), proporcionando contato firme com o solo e dinâmica previsível.
* **Especificações do Fabricante**: Raio de roda $R = 0.098\text{ m}$ e bitola $L = 0.3755\text{ m}$ (truncamento do `track` = 0,37559 m do URDF `jackal_description`), com atuadores independentes para as rodas dianteiras e traseiras.

### Relação com a Literatura da ETH Zurich (RSL / Nav-Suite)

* **Componentes Derivados da ETH Zurich**:
  * Biblioteca de algoritmos `rsl-rl-lib` (implementação de PPO vetorizado em GPU).
  * Formulação analítica de termos de recompensa:
    1. Progresso projetado:
       $$\mathcal{R}_{\text{progress}} = \mathbf{v}_{\text{robot}} \cdot \frac{\mathbf{p}_{\text{target}} - \mathbf{p}_{\text{robot}}}{\|\mathbf{p}_{\text{target}} - \mathbf{p}_{\text{robot}}\|}$$
    2. Penalidade de desalinhamento angular:
       $$\mathcal{P}_{\text{heading}} = 1 - \cos(\theta_{\text{heading}})$$
    3. Penalidade de rotação pura:
       $$\mathcal{P}_{\text{spin}} = \omega_z^2$$

* **Adaptações e Contribuições Próprias**:
  * Modelagem e adequação da plataforma terrestre skid-steer de quatro rodas.
  * Desenvolvimento do módulo de cinemática inversa diferencial (`DifferentialDriveVelocityAction`).
  * Arena plana com varredura horizontal de 36 feixes via `RayCaster`.
  * Formulação para navegação contextual multiobjetivo (MOPPO/MOMDP).

---

## 3. Pipeline de Modelagem: de URDF para USD

A conversão do modelo do robô deve atender aos requisitos do cloner do Isaac Lab:

1. **Conversão com `convert_urdf.py`**:
   ```bash
   uv run python ~/IsaacLab/scripts/tools/convert_urdf.py \
       ext/jackal/jackal.urdf \
       ext/jackal/jackal_asset/jackal/jackal.usda \
       --merge_joints \
       --make_instanceable=False
   ```
2. **Parâmetros**:
   * `--make_instanceable=False`: Mantém os corpos rígidos acessíveis na hierarquia USD do cloner em `{ENV_REGEX_NS}/Robot`.
   * Nome do prim raiz: `<robot name="Robot">` no arquivo URDF para corresponder ao caminho `{ENV_REGEX_NS}/Robot` configurado no `env_cfg.py`.
   * Posição do LiDAR: O prim `{ENV_REGEX_NS}/Robot/Geometry/base_link` serve como referência para o sensor `RayCasterCfg`.

---

## 4. Ordem de Importação de Bibliotecas USD (pxr e SimulationApp)

O runtime em C++ do USD exige que a engine Omniverse seja carregada antes da manipulação de tipos USD no Python:

> **Restrição de Inicialização**: Nenhum módulo que importe a biblioteca USD (`pxr`) deve ser carregado antes da instanciação de `SimulationApp` ou `AppLauncher`.

### Consequência da Violação
Importar classes com dependência interna de `pxr` (como ambientes ou sensores concretos) antes da inicialização causa encerramento anormal do processo com erro de expressão regular na inicialização do Kit (`std::__throw_regex_error`, código de saída 139).

### Padrão de Implementação
Nos módulos de MDP (`observations.py`, `rewards.py`, `terminations.py`), use tipagem atrasada:
```python
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import RayCaster
```
No arquivo de configuração (`env_cfg.py`), importe apenas classes de configuração (`*Cfg`):
```python
from isaaclab.sensors.ray_caster import RayCasterCfg, patterns
```

---

## 5. Ação de Tração Diferencial Skid-Steer

A ação converte o vetor contínuo $[-1, 1]^2$ emitido pela política para comandos físicos $(v, \omega)$ e em seguida para velocidades angulares das rodas esquerda e direita:

$$v_{\text{left}} = \frac{v - \omega \cdot \frac{L}{2}}{R}, \quad v_{\text{right}} = \frac{v + \omega \cdot \frac{L}{2}}{R}$$

No `DifferentialDriveVelocityAction`, essas referências de velocidade angular são atribuídas simultaneamente às juntas dianteiras e traseiras (`front_left`, `rear_left`, `front_right`, `rear_right`).

---

## 6. Visualização: Headless e Interface Kit

* **Modo Headless**: A simulação executa sem interface gráfica. Os passos de física e os tensores operam diretamente na memória da GPU, permitindo alta taxa de amostragem.
* **Interface Kit (`--viz kit`)**: Abre a janela de visualização do Omniverse Kit.
  * Na primeira execução, o processo compila os shaders RTX para o driver de vídeo local.
  * Tecla de atalho **F**: Enquadra a câmera no prim selecionado.
  * **Botão direito do mouse + W, A, S, D, Q, E**: Navegação livre pela cena.

---

## 7. Guia de Comandos e Operação

Diretório base:
```bash
cd ~/Desktop/rl/rl_nav
```

### Treinamento da Política (RSL-RL PPO Mono-objetivo)
```bash
uv run isaaclab train --task RLNav-Jackal-v0 --num_envs 128
```

### Treinamento da Política Multiobjetivo (MOPPO / AMOR-Nav)
Treinamento nativo com o solucionador MOPPO integrado ao `rsl_rl`:
```bash
uv run isaaclab train --task RLNav-Jackal-MOPPO-v0 --num_envs 128
```

### Treinamento no Benchmark BARN (Clearpath Jackal - APPLR Oficial)
Treinamento da política LLP multiobjetivo nos 250 mundos de treino com sensor de 720 raios e $270^\circ$:
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128
```

Treinamento subsequente da política hierárquica (HLP - AMOR-Nav):
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 128
```

### Visualização da Política Treinada (Interface Kit)
```bash
uv run isaaclab play --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 2 --viz kit
```

### Monitoramento de Métricas em Tempo Real

Durante o treinamento, os eventos de métricas e perdas são exportados incrementalmente a cada iteração.

#### 1. TensorBoard Local (Sem cadastro, visualização offline)
Em um terminal separado:
```bash
cd ~/Desktop/rl/rl_nav
uv run tensorboard --logdir logs/rsl_rl/jackal_barn_moppo --port 6006
```
Abra no navegador em `http://localhost:6006`.

**Métricas atualizadas a cada iteração**:
* **Recompensas e Penalidades (BARN)**:
  * `Episode_Reward/safety_penalty`: Penaliza apenas o aumento do risco da pegada retangular projetada sobre o arco $(v, \omega)$ comandado, comparado com a folga na pose atual (DWA, Fox et al. 1997; SDF 2D de Quilez). Não depende de `a_b`.
  * `Episode_Reward/progress`: Avanço linear na direção do objetivo local do costmap/planejador (APPLR).
  * `Episode_Reward/target_reached` e `Episode_Reward/collision_penalty`: Desfechos de tarefa e colisão compartilhados pelos três objetivos.
  * `Episode_Reward/alive`: Desativado no BARN; sobrevivência passiva não é recompensada.
  * `speed_near_obstacle_penalty`: Permanece apenas nos ambientes base Jackal, não no BARN.
* **Terminações**:
  * `Episode_Termination/collision`: Taxa de colisão episódica.
  * `Episode_Termination/target_reached`: Taxa de chegada com sucesso ao alvo.
  * `Episode_Termination/time_out`: Taxa de esgotamento do tempo limite (50 s).
* **Convergência e Perdas**:
  * `Loss/value`: Erro quadrático da função de valor (estabilizado pelo crítico assimétrico com o caminho $A^*$).
  * `Loss/surrogate`: Perda do gradiente de política PPO/MOPPO.
  * `Episode Length`: Número de passos médios por episódio.

#### 2. Weights & Biases (WandB — Dashboard na Nuvem)
Para registrar o experimento diretamente na nuvem e acompanhar gráficos remotamente pelo navegador:
```bash
uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128 --logger wandb
```

---

### Benchmark BARN no Isaac Lab (300 Mundos em GPU — Clearpath Jackal)
O benchmark **BARN (Benchmark for Autonomous Robot Navigation)** da UT Austin (Perille et al., IEEE SSRR 2020; Xu et al., IEEE ICRA 2021) é instanciado proceduralmente em GPU a partir dos arquivos `grid_0..299.npy` e `path_0..299.npy` (armazenados em `rl_nav/assets/data/barn/BARN_dataset/`), sem necessidade do Gazebo:
* **Fidelidade Geométrica (Escala $1.0\times$ Jackal)**: Cada célula ocupada corresponde a um cilindro de raio $R = 0.075\text{ m}$ espaçado em $0.15\text{ m}$ ($30 \times 30$ células $= 4.5\text{ m} \times 4.5\text{ m}$). Cilindros internos cercados pelas 8 células vizinhas são filtrados (`is_interior_surrounded`), resultando em um pool máximo de `MAX_BARN_CYLINDERS = 209` colisores cilíndricos estáticos por ambiente (`AssetBaseCfg`, sem adicionar graus de liberdade extras `nv` à matriz de massa do MuJoCo).
* **Reset Vetorizado em GPU (`mdp.reset_barn_world`)**: Em cada fim de episódio, os cilindros ativos do mundo sorteado (ou fixado via `env.fixed_barn_world_ids`) têm suas transformações atualizadas em lote em `model.shape_transform` ($(x, y, z = 0.51\text{ m})$), enquanto os cilindros excedentes permanecem estacionados fora do alcance do LiDAR em $z = 5.0\text{ m}$.
* **Divisão de Mundos (APPLR / Xu et al., ICRA 2021)**: 250 de treino e 50 de teste não vistos, sorteados com `numpy.random.default_rng(0).permutation(300)[:50]` (`BARN_TEST_WORLDS` em `barn_loader.py`). A dificuldade cresce com o índice como tendência (Spearman entre −0,58 e −0,60 com as métricas de Perille et al.), então um teste contíguo (`250..299`) ficaria concentrado nos mais difíceis.
* **Estimativa de Tempo de Treinamento**:
  * Com `--num_envs 128`, cada iteração coleta $128 \times 64 = 8.192$ passos.
  * As $3.500$ iterações da rodada final ($28{,}7$ milhões de passos) levam cerca de **1 h 40 min** por treino (cerca de 1,7 s por iteração; o PPO da seed 3 levou 5.827 s). Rodar dois treinos em paralelo na mesma GPU não aumenta o throughput total (`docs/DIARIO_TREINOS.md`).
  * Os checkpoints são salvos a cada 50 iterações ($\sim 3$ minutos) em `logs/rsl_rl/jackal_barn_moppo/<timestamp>/model_<iter>.pt`.

* **Costmap e recompensas**: o costmap do ator é inflado pelo raio inscrito oficial do Jackal ($0{,}265$ m, `jackal_navigation`). Os pesos de recompensa e a divisão em objetivos estão em `barn_env_cfg.py` (`BarnRewardsCfg`) e `agents/moppo_cfg.py` (`BARN_OBJECTIVE_TERM_MAPPING`), documentados em `docs/ATRIBUICAO_E_ORIGEM.md`, Seções I e T.

* **Comandos de Treino e Avaliação**: ver o `README.md`, Seção 4. A avaliação roda em RL puro por padrão; `--enable_dwa` em `eval_barn.py` liga o filtro DWA e a recuperação, só para ablação.

### Treinamento da Política de Alto Nível (HLP — AMOR + APPLR)
A HLP congela os pesos da LLP multiobjetivo e aprende a selecionar dinamicamente as preferências de Pareto $w_t \in \Delta^2$ a cada macro-passo ($0.20\text{ s}$, $5\text{ Hz}$):
```bash
# Treino da HLP (64 ambientes, 600 iteracoes); o checkpoint da LLP congelada e obrigatorio
uv run isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 64 --max_iterations 600 \
  env.llp_checkpoint_path=$(realpath <dir_llp>/model_3499.pt)

# Monitoramento via TensorBoard
uv run tensorboard --logdir logs/rsl_rl/jackal_barn_hlp --port 6007
```

**Recompensa da HLP**: por macro-passo, a métrica oficial $S_{\text{BARN}}$ no sucesso, $-2$ em colisão, $-2$ em timeout, o shaping por potencial na distância restante do caminho de referência (escala 0,1, $\gamma = 0{,}99$ igual ao do PPO da HLP, potencial terminal zero; Ng et al., ICML 1999) e o custo de segurança da LLP (`safety_penalty` e `speed_near_obstacle_penalty`) com escala $\lambda = 0{,}38$ (`HLP_SAFETY_COST_SCALE`). O custo de segurança é o único termo do `RewardManager` da HLP; o resto é somado em `JackalBarnHLPEnv`. Fontes em `docs/ATRIBUICAO_E_ORIGEM.md`, Seção N.

**Observação da LLP**: a LLP congelada espera 745 entradas, e o grupo `policy` da HLP tem 746, porque a ação da HLP tem 3 dimensões. `assemble_llp_observation` substitui o `last_action` de 3-D pela última ação de 2-D da LLP e entrega à LLP o $w_t$ recém-processado pela HLP.

**LLP**: o BARN usa $\gamma = 0{,}995$ a 25 Hz (horizonte efetivo de cerca de 8 s). Qualquer mudança na LLP exige retreinar a HLP sobre o novo checkpoint em `llp_checkpoint_path`.



## 11. Arquitetura Hierárquica e Benchmark Oficial BARN (APPLR + AMOR)

### 11.1 Estrutura em Duas Camadas
1. **Low-Level Policy (LLP, MOPPO a 25 Hz)**: comanda $(v, \omega)$ do Jackal, com $v \in [0, 1{,}0]$ m/s e $\omega \in [-1{,}5, 1{,}5]$ rad/s, condicionada pelo vetor de preferências $\mathbf{w} \in \Delta^2$ = (velocidade, segurança, suavidade). Em RL puro: o filtro DWA e a recuperação por ré ficam desligados. O ator observa o LiDAR e três waypoints de um caminho de Dijkstra sobre um costmap construído só pelo LiDAR, como a meta local do APPLR.
2. **High-Level Policy (HLP, PPO a 5 Hz)**: a cada 5 passos da LLP ($0{,}20$ s), observa o mesmo estado e escolhe $\mathbf{w}_t$ por softmax de 3 logits. A recompensa está na Seção 7.

### 11.2 Comandos de Treinamento e Avaliação
Os comandos de treino da LLP e da HLP, de avaliação e de agregação estão no `README.md`, Seção 4. O protocolo é: 50 mundos de teste sorteados (`BARN_TEST_WORLDS` em `barn_loader.py`), 40 execuções por mundo, política determinística e último checkpoint.

### 11.3 Resultados
Os resultados atuais, com os arquivos de avaliação correspondentes, estão no `README.md` (Seção 4, item 7) e o histórico das rodadas em `docs/DIARIO_TREINOS.md`. Os números que constavam aqui (mundos 250..299, rodadas anteriores à v6) não tinham arquivo de avaliação e foram removidos.

### 11.4 Visualização Interativa 3D e Gravação de Telemetria ROS 2
```bash
# Execucao interativa em tempo real com janela 3D Omniverse Kit:
uv run python scripts/tools/play_barn.py --world 200

# Gravacao automatica de ROS 2 Bag multi-episodio com costmap, odom, cmd_vel, local_goal e clearance:
uv run python scripts/tools/play_barn.py --world 200 --record-bag bags/barn_world_200_final --max-episodes 5 --pose-jitter

# Diagnostico quantitativo e geracao de painel grafico de 6 figuras (PNG) a partir do bag:
/usr/bin/python3 scripts/tools/analyze_barn_bag.py bags/barn_world_200_final --world 200 --plot-out logs/barn_world_200_final_diagnostics.png
```
* **Antecipação de Gargalos ao Longo da Rota**: Avalia a folga líquida dos próximos $H=6$ waypoints ao longo da rota de referência. Se houver estrangulamento à frente ($c_{\text{eff}} \le 0.10\text{ m}$), o lookahead é antecipadamente reduzido para 2 passos ($\approx 0.35\text{ m}$), promovendo frenagem suave e segura antes da entrada em passagens estreitas de 45 cm.
* **Piso Analítico de Segurança na HLP com Pré-Rampa**: Garante $w_{\text{seg}} \ge 0.40$ sempre que a folga ao chassi $c \le 0.35\text{ m}$ (escalando até $0.70$ em $c \le 0.15\text{ m}$), impedindo colapso em $w_{\text{suav}} = 1.0$.
* **Suavização de Rota Global por Bandas Elásticas (Quinlan & Khatib, IEEE ICRA 1993)**: Suaviza quinas em escada da rota $A^*$ em grade e afasta waypoints da borda de cilindros ($d_0 = 0.52\text{ m}$), mantendo o *carrot point* centralizado no corredor livre sem alterar $L^*$.
* **Calibração de Atuadores e Atrito 4WD Skid-Steer (Mandow et al., IEEE/RSJ IROS 2007)**: Atuadores configurados com `velocity_limit = 25.0 rad/s`, `effort_limit = 40.0 N.m`, `damping = 15.0` e rampa de aceleração ($a_{\max} = 2.5\text{ m/s}^2$, $\alpha_{\max} = 8.0\text{ rad/s}^2$) sobre solo com $\mu_s = 0.60, \mu_d = 0.50$, garantindo rastreamento fiel de guinada ($\omega_z$) sem derrapagem lateral.

### 11.5 Próximos Passos de Pesquisa e Desenvolvimento
1. **Freio de segurança da LLP**: nos timeouts o robô para com espaço para girar; o objetivo de segurança precisa reduzir a velocidade sem congelar a política.
2. **Suavidade que responda a $\mathbf{w}$**: candidata não verificada, exploração correlacionada no tempo (gSDE; Raffin, Kober e Stulp, CoRL 2021).
3. **Adaptação da HLP entre seeds**: na rodada final com 3 seeds, a correlação entre $w_{\text{seg}}$ e a folga é negativa só na seed 1; nas seeds 2 e 3 a HLP mantém $w_{\text{seg}}$ alto também no aberto, onde $\mathbf{w}$ quase não muda a ação da LLP.
