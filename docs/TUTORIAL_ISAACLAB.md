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
* **Especificações do Fabricante**: Raio de roda $R = 0.098\text{ m}$ e bitola $L = 0.3755\text{ m}$, com atuadores independentes para as rodas dianteiras e traseiras.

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
O benchmark **BARN (Benchmark for Autonomous Robot Navigation)** da UT Austin (Perille et al., IEEE SSRR 2020; Xiao et al., IEEE RA-L 2021) é instanciado proceduralmente em GPU a partir dos arquivos `grid_0..299.npy` e `path_0..299.npy` (armazenados em `rl_nav/assets/data/barn/BARN_dataset/`), sem necessidade do Gazebo:
* **Fidelidade Geométrica (Escala $1.0\times$ Jackal)**: Cada célula ocupada corresponde a um cilindro de raio $R = 0.075\text{ m}$ espaçado em $0.15\text{ m}$ ($30 \times 30$ células $= 4.5\text{ m} \times 4.5\text{ m}$). Cilindros internos cercados pelas 8 células vizinhas são filtrados (`is_interior_surrounded`), resultando em um pool máximo de `MAX_BARN_CYLINDERS = 209` colisores cilíndricos estáticos por ambiente (`AssetBaseCfg`, sem adicionar graus de liberdade extras `nv` à matriz de massa do MuJoCo).
* **Reset Vetorizado em GPU (`mdp.reset_barn_world`)**: Em cada fim de episódio, os cilindros ativos do mundo sorteado (ou fixado via `env.fixed_barn_world_ids`) têm suas transformações atualizadas em lote em `model.shape_transform` ($(x, y, z = 0.51\text{ m})$), enquanto os cilindros excedentes permanecem estacionados fora do alcance do LiDAR em $z = 5.0\text{ m}$.
* **Divisão de Mundos (APPLR / Xu et al., ICRA 2021)**:
  * Treino: 250 mundos (`0..249`).
  * Teste: 50 mundos não vistos (`250..299`).
* **Estimativa de Tempo de Treinamento**:
  * Com `--num_envs 128`, cada iteração coleta $128 \times 64 = 8.192$ passos.
  * Para $2.000$ iterações ($16{,}38$ milhões de passos), a execução completa em GPU leva aproximadamente **60 minutos** (throughput de $\sim 4.500$ passos/s).
  * Os checkpoints são salvos a cada 100 iterações ($\sim 3$ minutos) em `logs/rsl_rl/jackal_barn_moppo/<timestamp>/model_<iter>.pt`.

* **Calibração de Recompensas e Desobstrução de Gaps (45 cm)**:
  * **Costmap Dinâmico**: Inflação reduzida para $0.14\text{ m}$ e liberação da célula inicial do robô no campo de distâncias, impedindo que passagens estreitas de $0.45\text{ m}$ fechem artificialmente no costmap. Fallback quando `is_inf` orientado pelo caminho $A^*$ de referência do dataset.
  * **MDP Balanceado**: `target_reached = 100.0`, `collision_penalty = -60.0`, `safety_margin = 0.18\text{ m}` e penalidade de tempo `alive = -0.05` por passo para eliminar paralisia e timeouts.

* **Comandos de Treino e Avaliação Oficial**:
  ```bash
  # Treino completo (128 ambientes, 2000 iteracoes)
  uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128

  # Treino rapido de validacao preliminar (ex: 500 iteracoes, ~15 min)
  uv run isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128 --max_iterations 500

  # Avaliação oficial nos 50 mundos de teste (com Filtro DWA ativo por padrao)
  uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-HLP-v0 --checkpoint latest --split test --num_envs 50

  # Avaliação sem o Filtro DWA (ablation / RL puro sem restrições analíticas)
  uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-HLP-v0 --checkpoint latest --split test --num_envs 50 --disable_dwa

  # Avaliação nos 250 mundos de treino
  uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-MOPPO-v0 --checkpoint latest --split train
  ```

### Treinamento da Política de Alto Nível (HLP — AMOR + APPLR)
A HLP congela os pesos da LLP multiobjetivo e aprende a selecionar dinamicamente as preferências de Pareto $w_t \in \Delta^2$ a cada macro-passo ($0.20\text{ s}$, $5\text{ Hz}$):
```bash
# Treino da HLP (64 ambientes, 300 iteracoes)
uv run isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 64 --max_iterations 300

# Monitoramento via TensorBoard
uv run tensorboard --logdir logs/rsl_rl/jackal_barn_hlp --port 6007
```

**Recompensa da HLP**: a HLP não herda a soma densa de recompensas da LLP. O único termo do `RewardManager` é `reference_path_potential` (shaping por potencial na distância restante do caminho $A^*$, com $\gamma = 1.0$ no termo para telescopar entre micro-passos). Os desfechos terminais são aplicados diretamente no ambiente: métrica oficial $S_{\text{BARN}}$ no sucesso, $-1$ em colisão e $-1$ em timeout. O PPO da HLP usa $\gamma = 0.99$ por macro-passo.

**Observação da LLP**: o checkpoint congelado espera 107 entradas, enquanto o grupo `policy` da HLP tem 108 (a ação da HLP é 3-D). `assemble_llp_observation` substitui o `last_action` de 3-D pela última ação de 2-D da LLP e descarta raios excedentes do fim do LiDAR quando necessário. A preferência entregue à LLP é o $w_t$ recém-processado pela HLP.

**Desempenho da LLP**: o BARN usa $\gamma = 0.998$ a 25 Hz (horizonte efetivo de $\approx 20$ s) e segurança condicionada à ação. Para que essas correções afetem a HLP, a LLP precisa ser retreinada antes de congelar um novo checkpoint em `llp_checkpoint_path`.



---

## 8. Integração com ROS 2 Humble e Visualização no RViz 2

### Compatibilidade de ABI (Python 3.12 vs Python 3.10)
O Isaac Lab executa sob Python 3.12, enquanto a compilação padrão do ROS 2 Humble no Ubuntu 22.04 LTS utiliza Python 3.10. A importação direta de `rclpy` no processo do Isaac Lab falha devido a diferenças na representação interna de strings (`PyUnicode_IS_READY`).

### Arquitetura de Relay IPC
Para contornar essa incompatibilidade:
1. **Simulação e Inferência (`play_barn.py`)**: Executada em Python 3.12 com suporte CUDA.
2. **Relay ROS 2 (`barn_ros2_relay.py`)**: Executado em subprocesso utilizando `/usr/bin/python3` (Python 3.10 nativo do sistema), acessando os nós e mensagens do ROS 2 Humble sem conflito binário.
3. **Comunicação por Socket UDP Local (`127.0.0.1:9876`)**: Troca de dados com latência inferior a 0.05 ms.

### Sincronização de Relógio e RViz 2
O relay utiliza o relógio ROS nativo (`node.get_clock().now()`) nas mensagens de odometria, laser e transformações de coordenadas, prevenindo o descarte de pacotes pelo `MessageFilter` do RViz.

A visualização fornece:
* Referencial fixo configurado para `odom`.
* Marcador 3D do chassi Jackal com indicador frontal amarelo.
* Varredura do LaserScan 360° em verde.
* Vetor de odometria e histórico de trajetória (`Path`).
* Árvore de transformações TF (`odom` $\rightarrow$ `base_link`).

### 8.1 Posicionamento da Política na Stack de Navegação Real (ROS 2 / Nav2)

A política treinada com o algoritmo MOPPO atua como um **Planejador Local / Controlador de Trajetória (*Local Planner / Path Follower*)**, ocupando o papel do nó `controller_server` na arquitetura padrão do ROS 2 Nav2:

| Camada da Stack Robótica | Função no Robô Real | Abordagem Clássica (Nav2) | Política MOPPO (AMOR-Nav) |
| :--- | :--- | :--- | :--- |
| **1. Localização e Odometria** | Estima a pose $(x, y, \theta)$ do robô via fusão sensorial | AMCL, Cartographer, EKF (`robot_localization`) | **Mantida intacta** (a política depende da pose para calcular a distância e orientação relativa à meta) |
| **2. Planejamento Global** | Traça o caminho contínuo (macro-rota) através de salas e corredores | NavFn ($A^*$), Smac Planner, Dijkstra | **Mantido intacto** (essencial para evitar mínimos locais e armadilhas em labirintos distantes) |
| **3. Representação Local** | Transforma feixes sensoriais em grade de custos discretizada | *Local Costmap* (inflação de obstáculos 2D) | **Substitui Parcialmente** (a rede consome tensores diretos de LiDAR 360° em tempo real) |
| **4. Planejamento Local / Controle** | Recebe sub-metas locais, lê sensores e emite comandos de velocidade ($25\text{ Hz}$) | **DWB (Dynamic Window Approach), TEB Local Planner, MPPI** | **SUBSTITUI TOTALMENTE** |
| **5. Atuadores e Hardware** | Converte `cmd_vel` em correntes de tração nas 4 rodas | Driver Clearpath Jackal (micro-ROS / CAN bus) | **Mantido intacto** |

#### Fluxo de Integração com o Nav2

```
[ Sensor LiDAR + Odometria de Rodas ]
                 │
                 ▼
      [ Localização (SLAM/AMCL) ]
                 │
                 ▼
      [ Planejador Global (A*) ]  ──► Gera rota macro no mapa
                 │
                 ▼ Sub-metas locais a cada 2~3 metros (`target_rel`)
┌────────────────────────────────────────────────────────────────────────┐
│                   CONTROLADOR LOCAL MOPPO (AMOR-Nav)                   │
│  (Substitui nós DWB / TEB / MPPI do Nav2)                             │
│                                                                        │
│  Entradas:                                                             │
│   • Sub-meta local relativa (`target_rel`, `target_dist_head`)         │
│   • Varredura LiDAR 2D direta                                          │
│   • Vetor de preferência de Pareto w = [w_vel, w_seg, w_suav]          │
│                                                                        │
│  Saída em tempo real (25 Hz):                                          │
│   • /jackal/cmd_vel (velocidade linear e angular)                      │
└────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
      [ Motores do Jackal ]
```

#### Vantagem Competitiva sobre os Controladores Clássicos (DWB/TEB)
* **Parâmetros Estáticos vs. Modulação Dinâmica:** Controladores convencionais (DWB/TEB) dependem de dezenas de parâmetros estáticos em arquivos `.yaml` (`max_vel_x`, `inflation_radius`, `path_distance_bias`). Alterar o perfil do robô de veloz para conservador exige parar a missão e recarregar nós.
* **Comutação Online via Tópico:** Na formulação MOPPO, o operador ou um módulo de inteligência de missão pode alterar instantaneamente o comportamento do robô publicando um novo vetor no tópico `/jackal/preference` ($w \in \Delta^3$) sem interromper a navegação contínua.

---

## 9. Resolução de Problemas (Troubleshooting)

| Sintoma / Erro | Causa Provável | Solução |
| :--- | :--- | :--- |
| **Encerramento imediato com código 139 (`std::regex_error`)** | Importação de `pxr` anterior à criação do `SimulationApp`. | Utilizar `from __future__ import annotations` e `TYPE_CHECKING` para tipagens em scripts de MDP. |
| **Instabilidade de contato e giro em falso** | Atrito instável em rodízio tipo caster com penalidade insuficiente de rotação. | Utilizar chassi de quatro rodas (Jackal) com penalidade de velocidade angular $\omega_z^2$. |
| **`RuntimeError: Expected 1 prims at Robot, found 0`** | Modelo convertido com `--make_instanceable=True`. | Reconverter o URDF utilizando `--make_instanceable=False` e prim raiz `<robot name="Robot">`. |
| **`Assertion PyUnicode_IS_READY(name_attr) failed`** | Incompatibilidade de ABI ao carregar `rclpy` (Python 3.10) sob Python 3.12. | Utilizar o relay nativo (`scripts/tools/barn_ros2_relay.py`) disparado via `/usr/bin/python3`. |
| **RViz sem exibição de tópicos ou com erro de frame** | Referencial padrão `map` inexistente e ausência de displays configurados. | Abrir o visualizador com RViz 2 e configurar o referencial fixo para `odom`. |
| **`unrecognized arguments: --headless`** | Argumento repassado indevidamente via linha de comando para scripts que utilizam Hydra. | Definir a variável de ambiente `HEADLESS=1` antes do comando. |

---

## 10. Estudos de Ablação e Parametrização MORL (Alegre et al., JAAMAS 2026)

Para avaliar o impacto individual dos mecanismos de amostragem de suporte e incerteza epistêmica nas rodadas de experimentos finais, o framework oferece parametrização desacoplada:

### 10.1 Modos de Amostragem de Preferências no Simplex
Configurável via termo de evento em `events.sample_preference_vector` (`env_cfg.py` ou `barn_env_cfg.py`):
```python
sample_preference = EventTerm(
    func=mdp.sample_preference_vector,
    mode="reset",
    params={
        "alpha": (1.0, 1.0, 1.0),
        "sampling_mode": "corner_weights",  # Opções: "dirichlet", "corner_weights", "extreme_weights"
    },
)
```
* `"dirichlet"`: Amostragem contínua uniforme estocástica tradicional $\mathbf{w} \sim \text{Dir}(\mathbf{1})$.
* `"corner_weights"`: Amostragem uniforme sobre um conjunto fixo de 7 pontos do simplex (3 vértices, 3 pontos médios de aresta e o baricentro). Apesar do nome, **não** são os *corner weights* de Alegre et al. (JAAMAS 2026, Definição 1), que são vértices de um poliedro calculado a partir dos vetores de valor das políticas já aprendidas; não há GPI-LS implementado. É contribuição própria (amostragem discreta do simplex).
* `"extreme_weights"`: Amostragem estritamente nos regimes canônicos $e_1, e_2, e_3$ (Progresso puro, Folga pura, Suavidade pura).

### 10.2 Penalidade Pessimista de Vantagem (inspirada em uGPI)
Configurável no runner do algoritmo (`moppo_cfg.py`):
```python
self.algorithm.use_ugpi_lcb = True          # Ativa penalização conservadora unilateral
self.algorithm.ugpi_confidence = 0.95        # Nível de confiança unilateral (1 - delta)
self.algorithm.ugpi_lcb_type = "t_test"      # "t_test" (distribuição Student-t) ou "std"
self.algorithm.ugpi_ensemble_size = 4        # Tamanho efetivo do ensemble E
self.algorithm.ugpi_lambda = 1.0             # Coeficiente se ugpi_lcb_type="std"
```
Quando ativo, as vantagens vetoriais recebem um desconto `mean - fator * std` antes da projeção por $\mathbf{w}$, onde `std` é o desvio padrão das vantagens **entre os ambientes do batch**. A fórmula vem da Eq. 12 de Alegre et al. (JAAMAS 2026), mas o uso é diferente: no paper o LCB é calculado sobre um ensemble de $E$ estimadores $Q$ independentes e aplicado na seleção de ação do GPI. Aqui não há ensemble (`ugpi_ensemble_size` só entra no valor crítico $t$) nem conjunto de políticas, portanto a garantia do Teorema 6 ($\frac{1}{1-\gamma}\epsilon(\delta)$) **não se aplica**. É uma heurística própria, sem efeito medido por ablação até o momento.

### 10.3 Avaliação com Métricas Formais de MORL
Os scripts de varredura e plot de Pareto incorporam a flag `--compute_morl_metrics`:
```bash
uv run python scripts/tools/plot_pareto.py --checkpoint latest --compute_morl_metrics
uv run python scripts/tools/pareto_sweep_barn.py --compute_morl_metrics
```
O cálculo registra `Expected Utility (EU)` e `Maximum Utility Loss (MUL)` nos sumários JSON e CSV correspondentes.

---

## 11. Arquitetura Hierárquica e Benchmark Oficial BARN (APPLR + AMOR)

### 11.1 Estrutura em Duas Camadas
A navegação autônoma em labirintos procedurais de 45 cm opera em duas escalas de abstração e tempo:
1. **Low-Level Policy (LLP - MOPPO a 25 Hz)**:
   * Controla a dinâmica não-holonômica do chassi Jackal ($v, \omega$), condicionada pelo vetor de Pareto $\mathbf{w} \in \Delta^2$.
   * Incorpora o **Filtro DWA Direcional de Velocidades Admissíveis**:
     - Frenagem frontal: $v \le \sqrt{2 a d_{\text{ahead}}}$ baseado na distância livre $d_{\text{ahead}}$ à frente do para-choque.
     - Proteção de quinas: limita $|\omega| \le 0.45\text{ rad/s}$ quando a folga lateral $d_{\text{side}} < 0.08\text{ m}$, impedindo que a rotação no próprio eixo varra o chassi retangular contra os cilindros.
   * Rastreia o waypoint de lookahead adaptativo ($0.6\text{ m}$ a $1.2\text{ m}$) extraído da rota global topológica $A^*$, espelhando o gerador de metas do ROS `move_base`.
2. **High-Level Policy (HLP - AMOR a 5 Hz)**:
   * Decimação macro $K=5$ ($\Delta t_{\text{macro}} = 0.20\text{ s}$).
   * Observa a geometria local do LiDAR e seleciona dinamicamente a preferência ótima $\mathbf{w}_t \in \Delta^2$ (priorizando progresso em retas amplas e segurança em passagens estreitas).
   * Recompensa de macro-passo baseada em potencial de progresso $A^*$ e métrica oficial $S_{\text{BARN}}$.

### 11.2 Comandos de Treinamento e Avaliação
```bash
# Pipeline automatizado de treinamento estendido (Caminho B: LLP 2.000 iters + HLP 1.500 iters + Avaliacao):
uv run python scripts/tools/run_extended_training.py --llp-iterations 2000 --hlp-iterations 1500

# Avaliacao oficial nos 50 mundos de teste confinados (250..299):
uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-HLP-v0 --checkpoint latest --split test --num_envs 50

# Avaliacao consolidada nos 300 mundos:
uv run python scripts/tools/eval_barn.py --task RLNav-Jackal-BARN-HLP-v0 --checkpoint latest --split all --num_envs 50
```

### 11.3 Resultados Empíricos no Benchmark Oficial BARN (Física Realista Calibrada)
* **50 Mundos de Treino (Amostra 0..49)**: **66.0% de sucesso**, 34.0% colisão, 0% timeout, tempo de travessia APPLR **29.52s**, tempo médio de sucesso **8.49s** ($1.30\text{ m/s}$ de velocidade média de avanço).
* **50 Mundos de Teste Confinados (250..299)**:
  * Sem antecipação de gargalo: **22.0% de sucesso**, tempo APPLR **57.69s**.
  * Com antecipação de gargalos (Opção C): **26.0% de sucesso**, tempo APPLR **55.47s**.
  * **Com Treinamento Estendido (Caminho B)**: **30.0% de sucesso**, tempo penalizado APPLR **51.86s**. Para referência, Xu et al. (ICRA 2021, Tabela I) reportam tempo médio de travessia de 23,69 s (APPLR) e 26,70 s (DWA padrão) em outra divisão aleatória de 50 mundos de teste, sem taxa de sucesso.
* **Mundo Desafiador 200 (10 episódios de teste)**: **70.0% a 90.0% de sucesso**, tempo APPLR de **17.92s a 25.56s**, tempo médio de conclusão de **5.80s**.
* **Consistência Dinâmica**: Derrapagem lateral $|v_y|$ contida em $\le 0.045\text{ m/s}$ e desaceleração controlada sob $a_{\max} = 2.5\text{ m/s}^2$ sem travamento de rodas.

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
1. **Camada Analítica de Velocidades Admissíveis (Filtro DWA Direcional)**: Introduzir restrição cinemática analítica de quinas ($|\omega| \le \omega_{\max}(d_{\text{side}})$ para $d_{\text{side}} < 0.05\text{ m}$), aproximando a garantia geométrica determinística que confere 68% ao APPLR nativo.
2. **Fine-Tuning com Aumento de Variedade Topológica**: Treinamento focado em perturbações aleatórias na largura dos obstáculos para generalização ultra-precisa em passagens de menos de 45 cm.






