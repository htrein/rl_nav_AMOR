# Proposta de Integração: Política MOPPO no Workspace robotica2026_ws (Pioneer 3-DX)

Este documento descreve o plano técnico e os requisitos de engenharia para transferir e executar a política de navegação neural multiobjetivo (**MOPPO / AMOR-Nav**), treinada no simulador NVIDIA Isaac Lab com o robô Clearpath Husky A200, dentro da stack de robótica móvel do workspace **`robotica2026_ws`** com a plataforma **Pioneer 3-DX (P3-DX)** sob os ambientes **MobileSim** e **Gazebo**.

---

## 1. Visão Geral e Motivação

O workspace `robotica2026_ws` implementa uma stack clássica de navegação para o robô Pioneer 3-DX, contando com nós de controle reativo baseados em regras e campos potenciais, como o **VFH (*Vector Field Histogram*)** (`vfh_simplified.cpp`) e seguimento de parede via PID (`wall_follower_pid.cpp`).

A proposta consiste em introduzir um novo nó de controle reativo neural (**`moppo_navigator`**) no pacote `phi_p3dx_navigation`, substituindo ou servindo de alternativa de *benchmark* contra o VFH. 

A vantagem competitiva da política MOPPO em relação ao VFH é a capacidade de **comutar dinamicamente entre modos de operação** (alta velocidade, máxima margem de segurança ou suavidade com acelerações controladas) em tempo de execução via o vetor de Pareto:
$$\mathbf{w} = [w_{\text{vel}}, w_{\text{seg}}, w_{\text{suav}}] \in \Delta^3$$

---

## 2. Compatibilidade Cinemática e Interfaces ROS 2

Ambos os robôs operam sob a cinemática diferencial não-holonômica (*Unicycle Model*). Os comandos de velocidade angular e linear compartilham o mesmo tipo de mensagem e limites proporcionais:

| Propriedade | Treinamento Isaac Lab (Husky A200) | Ambiente Alvo (Pioneer 3-DX / Aria) | Compatibilidade |
| :--- | :--- | :--- | :--- |
| **Tipo de Controle** | Cinemática Unicycle $(v, \omega)$ | Cinemática Unicycle $(v, \omega)$ | 100% Idêntico |
| **Tópico de Saída** | `geometry_msgs/msg/Twist` (`cmd_vel`) | `geometry_msgs/msg/Twist` (`cmd_vel`) | Direto |
| **Velocidade Linear ($v$)** | $[-0.2, 1.0]\text{ m/s}$ | $[0.0, 0.7\text{ a }1.2]\text{ m/s}$ | Compatível |
| **Velocidade Angular ($\omega$)** | $[-2.0, 2.0]\text{ rad/s}$ | $[-2.0, 2.0]\text{ rad/s}$ | Compatível |
| **Massa da Base** | $46\text{ kg}$ (chassi pesado 4x4) | $9\text{ kg}$ (base leve de 2 rodas + caster) | Pioneer responde com menor inércia |
| **Driver de Motores** | Simulação Newton (juntas do chassi) | Nó `PhiROS2Aria` (MobileSim / Robô Real) | O Aria traduz `cmd_vel` nativamente |

---

## 3. Mapeamento do Vetor de Observação (49 Dimensões)

A política neural MLP treinada espera um vetor de observação com **49 elementos normalizados** a cada passo de controle ($20\text{ a }25\text{ Hz}$). O nó integrador no ROS 2 deve construir esse vetor a partir dos tópicos disponíveis no `robotica2026_ws`:

### 3.1 Composição dos Tensores de Entrada

1. **`target_rel` (Dimensão 2):**
   * Coordenadas $(x_{\text{rel}}, y_{\text{rel}})$ da meta no referencial da base do robô (`base_link`).
   * Calculado através da pose do robô na odometria $(x_r, y_r, \theta_r)$ e da pose da meta recebida pelo RViz $(x_g, y_g)$:
     $$\begin{bmatrix} x_{\text{rel}} \\ y_{\text{rel}} \end{bmatrix} = \begin{bmatrix} \cos(\theta_r) & \sin(\theta_r) \\ -\sin(\theta_r) & \cos(\theta_r) \end{bmatrix} \begin{bmatrix} x_g - x_r \\ y_g - y_r \end{bmatrix}$$
2. **`target_dist_head` (Dimensão 2):**
   * Distância euclidiana: $d = \sqrt{x_{\text{rel}}^2 + y_{\text{rel}}^2}$.
   * Erro angular de orientação: $\theta_{\text{head}} = \text{atan2}(y_{\text{rel}}, x_{\text{rel}})$.
3. **`base_vel` (Dimensão 3):**
   * Velocidades linear frontal, linear lateral e angular da base: $[v_x, v_y, \omega_z]$ extraídos diretamente de `/odom` (`twist.twist`).
4. **`joint_vel_rel` (Dimensão 3 ou 4):**
   * Velocidades relativas dos atuadores. Como o Pioneer possui 2 rodas tracionadas com raio $R \approx 0.0975\text{ m}$ e bitola $L \approx 0.38\text{ m}$, as velocidades angulares estimadas das rodas são:
     $$\omega_L = \frac{v_x - \omega_z \cdot L / 2}{R}, \quad \omega_R = \frac{v_x + \omega_z \cdot L / 2}{R}$$
5. **`lidar` (Dimensão 36 - Feixes Radiais 360°):**
   * No Isaac Lab, o sensor LiDAR foi configurado com 36 feixes espaçados a cada $10^\circ$, cobrindo o intervalo $[-180^\circ, 180^\circ]$ com alcance máximo de $4.0\text{ m}$.
   * **Reamostragem do tópico `/laser_scan`:**
     * O sensor LaserScan do MobileSim/Gazebo possui alta resolução (ex: 180 ou 360 feixes).
     * O nó deve interpolar o array `ranges` para obter exatamente 36 amostras nos ângulos $[-180^\circ, -170^\circ, \dots, +170^\circ]$.
     * Se o scanner do Pioneer for estritamente frontal (cobertura de $180^\circ$, de $-90^\circ$ a $+90^\circ$), os 18 feixes traseiros correspondentes devem ser preenchidos com o valor máximo de segurança ($4.0\text{ m}$, indicando ausência de obstáculos atrás).
     * Todos os valores devem ser limitados com $\text{clamp}(r, 0.05, 4.0)$ e valores `inf` ou `nan` convertidos para $4.0$.
6. **`preference` (Dimensão 3):**
   * Vetor de ponderação de objetivos $\mathbf{w} = [w_{\text{vel}}, w_{\text{seg}}, w_{\text{suav}}]$, normalizado para somar 1.0.

### 3.2 Normalização de Entrada (*Running Mean Normalizer*)

O modelo PyTorch (`model_2799.pt`) inclui um módulo interno `obs_normalizer` com médias ($\mu$) e variâncias ($\sigma^2$) salvas durante as 2800 iterações de treino:
$$s_{\text{norm}} = \frac{s - \mu}{\sqrt{\sigma^2 + 10^{-8}}}$$
Esses parâmetros devem ser mantidos congelados durante a inferência no ROS 2.

---

## 4. Arquitetura de Implementação: Nó `moppo_navigator`

O nó pode ser implementado em Python dentro de `phi_p3dx_navigation/scripts/moppo_navigator.py` utilizando `rclpy` e `torch` (ou `onnxruntime`):

```mermaid
flowchart LR
    subgraph Sensores e Comandos
        O["/odom (Odometria)"]
        L["/laser_scan (Laser 2D)"]
        G["/goal_pose (RViz 2D Nav Goal)"]
        P["/preference (Vector3)"]
    end

    subgraph Nó moppo_navigator
        PRE["Pré-Processamento<br/>• Reamostragem 36 raios<br/>• Cálculo do alvo local"]
        NORM["Normalizador de Obs<br/>(μ, σ² congelados)"]
        ACT["Ator MLP MOPPO<br/>π(a | s, w)"]
    end

    subgraph Execução Física
        CMD["/cmd_vel (Twist)"]
        ARIA["Driver PhiROS2Aria<br/>(MobileSim / Pioneer Real)"]
    end

    O --> PRE
    L --> PRE
    G --> PRE
    P --> PRE
    PRE --> NORM
    NORM --> ACT
    ACT --> CMD
    CMD --> ARIA
```

### Esboço Estrutural do Nó Integrador

```python
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import torch
import numpy as np
from geometry_msgs.msg import Twist, PoseStamped, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

class MOPPONavigatorNode(Node):
    def __init__(self):
        super().__init__('moppo_navigator')

        # Checkpoint treinado no Isaac Lab
        checkpoint_path = "/home/htrein/Desktop/rl/logs/rsl_rl/husky_nav_moppo/2026-10-06_16-27-09/model_2799.pt"
        self.load_policy(checkpoint_path)

        # Inscrições nos tópicos da stack do Pioneer
        self.create_subscription(Odometry, 'odom', self.odom_callback, 10)
        self.create_subscription(LaserScan, 'laser_scan', self.laser_callback, 10)
        self.create_subscription(PoseStamped, 'goal_pose', self.goal_callback, 10)
        self.create_subscription(Vector3, 'preference', self.pref_callback, 10)

        # Publicador de comandos de velocidade para o MobileSim
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)

        # Loop de controle a 25 Hz (dt = 0.04s)
        self.timer = self.create_timer(0.04, self.control_loop)
        self.pref_vector = np.array([0.5, 0.3, 0.2], dtype=np.float32)

    def control_loop(self):
        if not self.has_goal or self.laser_ranges is None:
            return
        
        # 1. Monta o vetor de 49 dimensões
        obs = self.build_observation_vector()

        # 2. Avalia a política neural
        with torch.no_grad():
            action = self.actor(obs)
            v_cmd, w_cmd = self.post_process_action(action)

        # 3. Publica comando Twist
        twist = Twist()
        twist.linear.x = v_cmd
        twist.angular.z = w_cmd
        self.cmd_pub.publish(twist)
```

---

## 5. Roteiro Prático de Execução e Testes

Para validar a política neural no ambiente de robótica:

1. **Iniciar a Simulação MobileSim:**
   ```bash
   cd ~/Desktop/robotica2026_ws
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   ros2 launch phi_p3dx_navigation bringup_mobilesim.launch.py map_name:=obstacles.map
   ```

2. **Iniciar o Navegador Neural MOPPO:**
   ```bash
   source /opt/ros/humble/setup.bash
   cd ~/Desktop/robotica2026_ws
   ros2 run phi_p3dx_navigation moppo_navigator.py
   ```

3. **Definir a Meta no RViz:**
   * Utilizar a ferramenta superior **"2D Goal Pose"** e clicar em uma região livre do mapa.

4. **Comutar as Preferências de Pareto em Tempo de Execução:**
   * **Modo Agressivo / Rápido:**
     ```bash
     ros2 topic pub --once /preference geometry_msgs/msg/Vector3 "{x: 1.0, y: 0.0, z: 0.0}"
     ```
   * **Modo Segurança Máxima:**
     ```bash
     ros2 topic pub --once /preference geometry_msgs/msg/Vector3 "{x: 0.0, y: 1.0, z: 0.0}"
     ```
   * **Modo Suave / Acelerações Limpas:**
     ```bash
     ros2 topic pub --once /preference geometry_msgs/msg/Vector3 "{x: 0.0, y: 0.0, z: 1.0}"
     ```

---

## 6. Considerações de Transferência e Limitações

1. **Diferença de Massa e Inércia:**
   * O Husky A200 possui $46\text{ kg}$, enquanto o Pioneer 3-DX possui cerca de $9\text{ kg}$. 
   * Na prática, o Pioneer reagirá com acelerações mais rápidas e menor escorregamento lateral do que o Husky, tornando o controle mais estável e responsivo.
2. **Geometria de Colisão:**
   * O raio do Pioneer ($R \approx 0.25\text{ m}$) é ligeiramente menor que o do Husky ($R \approx 0.35\text{ m}$). A margem de segurança aprendida pelo modelo proverá uma folga confortável adicional em passagens estreitas.
3. **Mínimos Locais em Mapas com Salas Fechadas:**
   * Conforme demonstrado na análise teórica, em distâncias maiores que 8 a 10 metros com paredes côncavas, a meta deve ser alimentada via *waypoints* intermediários gerados pelo planejador global da disciplina (`phi_p3dx_planning`), garantindo que o robô contorne corredores sem ficar retido de frente para paredes.
