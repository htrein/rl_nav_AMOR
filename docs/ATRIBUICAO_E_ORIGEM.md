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
| **Extensão Multiobjetivo (MOPPO)** | **Pesquisa Própria (AMOR-Nav)** | Em desenvolvimento | Expansão de MDP escalar para MOMDP com Pareto Critic |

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
