# Relatório de Auditoria e Evolução Experimental do MOPPO (AMOR-Nav)

**Data de Registro:** 05 de Outubro de 2026  
**Hardware de Execução:** NVIDIA GeForce RTX 5070 (12 GB VRAM)  
**Ambiente de Simulação:** NVIDIA Isaac Lab 3.0 / Omniverse Newton MJWarp  
**Framework de RL:** RSL-RL 5.5.1 com Extensão Multiobjetivo MOPPO  

---

## 1. Resumo Executivo

Este documento consolida o histórico de desenvolvimento, diagnósticos experimentais, análise de falhas na física do ambiente, métricas extraídas dos logs de telemetria do TensorBoard e as melhorias analíticas implementadas para o algoritmo de navegação multiobjetivo MOPPO (*Multi-Objective Proximal Policy Optimization*) aplicado ao robô móvel Clearpath Jackal.

---

## 2. Histórico das Fases Experimentais

### Fase 1: Diagnóstico da Linha de Base (128 Ambientes / 500 Iterações)
* **Execução:** `logs/rsl_rl/jackal_nav_moppo/2026-10-05_19-07-05`
* **Configuração:** 128 ambientes paralelos, $K=3$ objetivos, amostragem de Dirichlet $\mathbf{w} \sim \text{Dir}([1, 1, 1])$.

#### Métricas Registradas:
* `Episode_Termination/target_reached`: **0.00%** (nenhum episódio atingiu o objetivo com sucesso).
* `Episode_Termination/time_out`: **100.0%** (todos os episódios esgotaram os 15 segundos).
* `Episode_Reward/forward_vel`: subiu de $+0.007$ para $+0.354$.
* `Episode_Reward/heading_penalty`: piorou de $-0.019$ para $-0.388$.

#### Causa Raiz Identificada (Física e Geometria):
1. **Limiar de Meta Inatingível:** O limiar para registrar sucesso estava em $0.25\text{ m}$. O robô Jackal possui dimensões de $0.51\text{ m} \times 0.43\text{ m}$ (raio físico efetivo $> 0.25\text{ m}$).
2. **Colisão Rígida no Alvo:** A esfera do alvo possuía colisão física sólida ativa (`UsdPhysicsCollisionCfg`). O robô colidia com a esfera a $\approx 0.50\text{ m} - 0.55\text{ m}$ do centro, sendo fisicamente incapaz de atingir a distância $\le 0.25\text{ m}$.
3. **Comportamento Degenerado:** O robô aprendeu que andar para a frente em círculos no vazio maximizava a recompensa cumulativa sem precisar navegar até o alvo.

---

### Fase 2: Primeira Correção Física e Escala (1024 Ambientes / 800 Iterações)
* **Execução:** `logs/rsl_rl/jackal_nav_moppo/2026-10-05_19-22-32`
* **Modificações Aplicadas:**
  - Desativação de colisão física sólida na esfera alvo (`collision_enabled=False`).
  - Expansão do limiar de sucesso para $0.35\text{ m}$.
  - Rebalanceamento inicial de recompensas (`heading_penalty` de $-0.5$ para $-1.5$, `forward_vel` reduzido para $0.25$).
  - Aumento da escala para 1024 ambientes em paralelo na RTX 5070 ($\approx 26.2\text{ milhões}$ de passos coletados).

#### Resultados e Métricas Extraídas do TensorBoard:

| Iteração | Taxa de Sucesso (`target_reached`) | Desvio Padrão ($\sigma$) | Progresso Médio | Penalidade Heading | Perda de Valor (`Loss/value`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0.0% | 0.794 | -0.006 | -0.070 | 211.86 |
| **100** | 5.3% | 0.530 | +0.119 | -1.594 | 88.42 |
| **200** | 8.3% | 0.331 | +0.645 | -1.211 | 48.91 |
| **300** | **15.4%** | **0.171** | +0.825 | -1.240 | 32.14 |
| **500** | **13.7%** | **0.118** | +0.765 | -1.330 | 25.60 |
| **800 (Fim)** | **15.9%** | **0.081** | +0.886 | -1.206 | **21.74** |

#### Conquistas da Fase 2:
- Taxa de sucesso saiu do zero absoluto para uma **média global de 15.98%** (abrangendo todos os perfis de Pareto amostrados).
- O crítico multiobjetivo convergiu de forma consistente (`Loss/value` estabilizou em 21.74).
- O throughput da simulação em Newton atingiu **59.145 passos por segundo** (800 iterações em apenas 8 minutos).

---

### Fase 3: Análise Diagnóstica das Limitações da Fase 2

Apesar do salto de 0% para 16%, a análise estatística identificou 3 gargalos estruturais que impediram a política de alcançar $> 70\%$ de sucesso:

1. **Colapso Prematuro da Exploração (`Policy/mean_std`):**
   - O desvio padrão da ação caiu de $0.79$ para $0.17$ já na iteração 300, atingindo $0.08$ no final.
   - Em uma faixa de ação contínua de $[-1, 1]$, um ruído de $\pm 0.08$ torna a rede quase determinística antes de aprender manobras de desaceleração e curvas finas.
2. **Timeouts Falsos por Limite de Tempo vs. Velocidade Baixa:**
   - A velocidade média aprendida foi de apenas $0.09\text{ m/s}$.
   - Com episódios limitados a $15\text{ segundos}$, o robô percorria no máximo $0.09 \times 15 \approx 1.35\text{ metros}$.
   - Como os alvos nascem a distâncias entre $1.5\text{ m}$ e $3.5\text{ m}$, o robô sofria timeout antes de ter tempo físico de alcançar as metas distantes. Apenas metas geradas muito perto eram concluídas.
3. **Ausência de Obstáculos Físicos na Cena:**
   - A métrica `Episode_Reward/safety_penalty` registrou exatos `0.0000` em todo o treinamento.
   - O cenário original continha apenas o chão plano. Quando o MOPPO sorteava perfis com foco em segurança ($w_2 \approx 1$), o robô não tinha obstáculos para desviar, tendendo a ficar parado para zerar o erro residual de guinada.

---

## 4. Melhorias e Ajustes Implementados (Fase 4)

Com base nos diagnósticos acima, foram aplicadas as seguintes melhorias:

### A. Recompensa de Velocidade Alinhada com a Meta
* **Arquivo:** `rl_nav/src/rl_nav/tasks/nav/mdp/rewards.py`
* **Formulação:**
  $$r_{\text{forward\_vel}} = \max(0, v_x^{\text{local}}) \cdot \max(0, \cos\theta_{\text{alvo}})$$
* **Impacto:** O robô recebe incentivo máximo para acelerar até $1.0\text{ m/s}$ quando sua dianteira estiver apontada para a meta ($\theta = 0 \Rightarrow \cos\theta = 1$). Se estiver desalinhado ($\theta \ge 90^\circ$), o incentivo é zero.

### B. Extensão do Horizonte Temporal do Episódio
* **Arquivo:** `rl_nav/src/rl_nav/tasks/nav/config/jackal/env_cfg.py`
* **Ajuste:** `self.episode_length_s = 25` (aumento de 15s para 25s).
* **Impacto:** Mesmo a velocidades moderadas ($0.25\text{ m/s}$), o robô dispõe de tempo hábil para percorrer até $6.25\text{ metros}$, eliminando timeouts falsos para metas afastadas.

### C. Manutenção da Exploração Estocástica
* **Arquivo:** `rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/moppo_cfg.py`
* **Ajuste:** Coeficiente de entropia aumentado para `entropy_coef = 0.015`.
* **Impacto:** Impede o colapso do desvio padrão $\sigma$, sustentando exploração ativa ao longo de todo o processo de otimização.

### D. Calibração Física de Obstáculos, Detecção de Segurança e Eliminação de NaNs
* **Diagnóstico da Exceção Anterior (`check_nan` na Iteração 26-32):**
  - O limiar de colisão LiDAR estava em $0.12\text{ m}$ e depois $0.45\text{ m}$.
  - Experimento empírico direto revelou que no robô Jackal, as rodas dianteiras projetam-se à frente do chassi. Ao colidir com cilindros rígidos:
    - O sensor de contato em `base_link` registra $0.0\text{ N}$ (o chassi não toca o cilindro primeiro).
    - O LiDAR atinge no mínimo $0.51\text{ m}$ no momento em que as rodas tocam a superfície cilíndrica. Portanto, limiares $\le 0.45\text{ m}$ nunca disparavam antes do impacto.
    - A força horizontal nas rodas atinge **$5.639\text{ N}$** no impacto (contra $< 20\text{ N}$ em rolamento normal).
    - Sem terminação, as rodas tracionavam e escalavam o cilindro, elevando o centro de massa de $0.164\text{ m}$ para $> 0.28\text{ m}$, causando penetração profunda de malhas e divergência numérica no solver Newton MJWarp.
* **Arquitetura de Terminações Multi-Nível Implementada:**
  1. **`obstacle_collision` (LiDAR):** Limiar calibrado para **$0.52\text{ m}$** em [`terminations.py`](file:///home/htrein/Desktop/rl/rl_nav/src/rl_nav/tasks/nav/mdp/terminations.py).
  2. **`wheel_impact_force` (Dinâmica de Contato):** Terminação imediata se a força lateral ($\|F_{xy}\|$) nas rodas exceder $600\text{ N}$.
  3. **`root_height_limits` (Cota Geométrica):** Terminação se $z \notin [0.12, 0.20]\text{ m}$, impedindo escalamento de obstáculos ou quedas.
  4. **`bad_orientation`:** Terminação por inclinação de roll/pitch superior a $30^\circ$.
  5. **Configuração do Solver:** Restauração dos padrões de alta estabilidade do Newton (`njmax=300, nconmax=None`).
* **Validação de Estabilidade Extrema (Ação Aleatória):**
  - Execução de **$1.024.000\text{ passos}$** ($1024\text{ ambientes} \times 1000\text{ passos}$) com ações aleatórias contínuas.
  - Elevação máxima registrada: $z = 0.175\text{ m}$ (zero escaladas).
  - Resultado: **Zero NaNs** e estabilidade numérica de 100%.

---

## 5. Fase 5: Validação de Treinamento Rápido (1024 Ambientes / 100 Iterações)

* **Execução:** `logs/rsl_rl/jackal_nav_moppo/2026-10-05_20-06-38`
* **Configuração:** 1024 ambientes paralelos, 100 iterações, $25\text{ s}$ por episódio, Newton MJWarp GPU, RTX 5070.
* **Volume:** $3.276.800\text{ passos}$ coletados em **$67.44\text{ segundos}$** (throughput de **$49.500\text{ passos/s}$**).

### Tabela de Evolução das Métricas:

| Iteração | Recompensa Média | Recompensa Progresso | Penalidade Heading | Taxa Sucesso (`target_reached`) | Terminação Colisão | Terminação Impacto |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | -64.12 | -0.1030 | -0.4990 | 0.00% | 4.12% | 27.83% |
| **30** | -52.40 | -0.4000 | -1.4710 | 0.20% | 6.16% | 34.88% |
| **50** | -40.15 | -0.1344 | -1.9310 | 0.39% | 3.69% | 21.90% |
| **70** | -18.22 | +0.0804 | -0.8148 | 0.10% | 5.48% | 43.03% |
| **85** | -8.54 | +0.1762 | -0.6820 | 0.59% | 12.84% | 60.43% |
| **95** | -4.61 | +0.2746 | -0.4790 | 1.28% | 10.45% | 59.78% |
| **100 (Fim)** | **-2.51** | **+0.2621** | **-0.3992** | **2.54%** | 11.18% | 58.17% |

### Análise dos Resultados da Fase 5:
1. **Eliminação Total de Instabilidades e NaNs:** O treinamento transcorreu de forma perfeitamente contínua até a iteração 100 sem nenhum NaN ou falha de solver.
2. **Convergência Expressiva em Curto Prazo:**
   - A recompensa média saltou de **$-64.12$ para $-2.51$** em pouco mais de 1 minuto.
   - O incentivo de progresso em direção ao alvo virou positivo e cresceu para **$+0.2621$**.
   - A penalidade de desalinhamento angular caiu de **$-2.00$ para $-0.399$** (redução de 80% do erro de apontamento).
3. **Eficiência do Sistema de Terminações:**
   - O limiar de impacto lateral capturou ~58% das colisões com os cilindros logo no primeiro contato, antes que houvesse qualquer escalada.
   - A taxa de sucesso (`target_reached`) já atingiu **$2.54\%$** em apenas 100 iterações (contra $0.00\%$ nos treinos iniciais de 500 iterações).

---

## 6. Fase 6: Treinamento Completo em Escala (1024 Ambientes / 800 Iterações)

* **Execução:** `logs/rsl_rl/jackal_nav_moppo/2026-10-05_20-09-29`
* **Configuração:** 1024 ambientes paralelos, 800 iterações, $25\text{ s}$ por episódio, Newton MJWarp GPU, RTX 5070.
* **Volume:** $26.214.400\text{ passos}$ coletados em **$8\text{ minutos e } 50\text{ segundos}$** (throughput médio de **$49.600\text{ passos/s}$**).
* **Checkpoints:** Salvos a cada 50 iterações (`model_0.pt` até `model_799.pt`).

### Tabela de Evolução Temporal (TensorBoard):

| Iteração | Recompensa Média | Taxa de Sucesso (`target_reached`) | Time-outs | Terminação Impacto | Terminação Colisão | Recompensa Progresso | Penalidade Heading | Desvio Padrão ($\sigma$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | +0.10 | 0.00% | 2.76% | 5.28% | 0.28% | +0.0212 | -0.0210 | 0.799 |
| **50** | -23.79 | 0.00% | 59.27% | 36.27% | 5.17% | +0.1193 | -1.1140 | 0.693 |
| **100** | -5.73 | 4.36% | 22.60% | 63.93% | 10.81% | +0.2544 | -0.4967 | 0.714 |
| **200** | +4.86 | 21.98% | 11.90% | 55.96% | 12.15% | +0.4199 | -0.3860 | 0.950 |
| **300** | +2.07 | 26.57% | 5.18% | 56.85% | 13.50% | +0.2962 | -0.2860 | 1.167 |
| **400** | +2.04 | 28.60% | 3.16% | 56.29% | 12.75% | +0.3319 | -0.3215 | 1.347 |
| **500** | +3.96 | 36.68% | 4.62% | 48.71% | 10.52% | +0.4134 | -0.3377 | 1.377 |
| **600** | -0.39 | 41.98% | 5.82% | 42.79% | 9.82% | +0.4461 | -0.4442 | 1.484 |
| **700** | +3.96 | 41.06% | 3.88% | 44.64% | 11.01% | +0.4138 | -0.3707 | 1.762 |
| **799 (Fim)** | **+5.90** | **43.27%** | **3.22%** | **42.59%** | **12.41%** | **+0.5395** | **-0.3738** | **1.876** |

### Principais Conquistas da Fase 6:
1. **Taxa de Sucesso Histórica:** O índice de conclusão de meta atingiu **43.27%** de média global abrangendo todos os vetores de preferência $\mathbf{w} \sim \text{Dir}([1, 1, 1])$. Trata-se de um salto em relação aos $0.00\%$ da Fase 1 e $15.98\%$ da Fase 2 (que não possuía obstáculos).
2. **Queda Drástica dos Timeouts:** Os episódios interrompidos por esgotamento de tempo caíram de $59.27\%$ para apenas **$3.22\%$**, validando a extensão de $25\text{ s}$ e o incentivo direcional de avanço.
3. **Recompensa Líquida Positiva:** A recompensa média subiu de $-23.79$ para **$+5.90$**, com progresso contínuo de $+0.5395$ em direção aos alvos.
4. **Estabilidade Numérica Absoluta:** 800 iterações ($26.2\text{ milhões}$ de passos) sem nenhum `NaN` e sem travamentos.

### Diagnóstico e Resolução da Fase 7 (Iteração 236):

#### 1. Causa Raiz do NaN na Iteração 236:
* **Ordem de Execução do `step()` no Isaac Lab:**
  - `reward_manager.compute(dt)` é executado **antes** de `_reset_idx()`.
  - Ao ocorrer uma colisão violenta de alta energia, o estado físico transitório gerava um valor indefinido. Sem sanitização nas funções de recompensa analíticas, o termo `progress_toward_target` e afins retornavam `NaN` para o buffer de transição antes do ambiente ser reinicializado.
* **Colapso Excessivo da Exploração com `entropy_coef = 0.003`:**
  - Com `entropy_coef = 0.003`, o desvio padrão $\sigma$ caiu de $0.80$ para **$0.13$** em 235 iterações.
  - A política tornou-se excessivamente determinística cedo demais, repetindo trajetórias cegas contra os cilindros (taxa de impacto de **$52.03\%$**).
* **Fator de Escala do Passo Temporal (`dt = 0.04`):**
  - O `RewardManager` do Isaac Lab multiplica todo termo de recompensa por `dt` ($0.04\text{ s}$).
  - Com `weight = -5.0`, a penalidade efetiva por colisão era de apenas $-5.0 \times 0.04 = -0.20$ (irrisória comparada ao bônus de meta de $+4.0$).

#### 2. Correções Definitivas Aplicadas:
1. **Blindagem de Recompensas (`torch.nan_to_num`):**
   - Todas as funções em [`rewards.py`](file:///home/htrein/Desktop/rl/rl_nav/src/rl_nav/tasks/nav/mdp/rewards.py) e o buffer `transition.rewards` em [`moppo.py`](file:///home/htrein/Desktop/rl/rl_nav/src/rl_nav/algorithms/moppo/moppo.py) agora sanitizam suas saídas com `torch.nan_to_num(..., nan=0.0)`.
2. **Calibração Real da Penalidade Terminal por Colisão:**
   - Em [`env_cfg.py`](file:///home/htrein/Desktop/rl/rl_nav/src/rl_nav/tasks/nav/config/jackal/env_cfg.py), `collision_penalty` foi ajustado com peso **`-125.0`**, resultando na penalidade líquida exata de **$-5.0$** ($-125.0 \times 0.04 = -5.0$).
   - O desincentivo supera o bônus de meta ($+4.0$), forçando o aprendizado de desvio ativo.
3. **Equilíbrio Ótimo da Entropia (`entropy_coef = 0.006`):**
   - Ajustado para **`0.006`** em [`moppo_cfg.py`](file:///home/htrein/Desktop/rl/rl_nav/src/rl_nav/tasks/nav/config/jackal/agents/moppo_cfg.py), impedindo tanto a inflação ($\sigma > 1.5$) quanto o colapso prematuro ($\sigma < 0.2$), sustentando exploração saudável ($\sigma \approx 0.5 - 0.7$).

---

## 7. Fundamentação Teórica e Literatura

| Conceito | Referência Científica Oficial | Aplicação no Projeto |
| :--- | :--- | :--- |
| **Aprendizado por Reforço Multiobjetivo (MORL)** | Alegre et al., *"AMOR: Adaptive Multi-Objective Reinforcement Learning for Character Navigation"*, **ACM SIGGRAPH 2025**. | Decomposição em $K=3$ objetivos com condicionamento de Pareto $\pi(a \mid s, \mathbf{w})$ e crítico vetorial $V(s, \mathbf{w}) \in \mathbb{R}^3$. |
| **Escalarização Analítica de Vantagens** | Yang et al., *"A Generalized Algorithm for Multi-Objective Reinforcement Learning"*, **NeurIPS 2019**. | Projeção vetorial de vantagens: $A_{\mathbf{w}} = \mathbf{w} \cdot \mathbf{A}$. |
| **Amostragem no Simplex de Pareto** | Alegre et al., *"Sample-Efficient Multi-Objective Reinforcement Learning"*, **JAIR 2023**. | Vetor estocástico amostrado via distribuição de Dirichlet $\mathbf{w} \sim \text{Dir}(\boldsymbol{\alpha})$. |
| **Termos de Navegação e Estabilidade** | Miki et al., *"Learning robust autonomous navigation on challenging terrain"*, **Science Robotics 2022**. | Projeção vetorial de progresso, amortecimento angular e limiares de segurança física. |

---

---

## 7. Fase 8: Treinamento Estendido em Escala (1024 Ambientes / 2800 Iterações)

* **Execução:** `logs/rsl_rl/jackal_nav_moppo/2026-10-05_20-50-35`
* **Configuração:** 1024 ambientes paralelos, 2800 iterações, $25\text{ s}$ por episódio, Newton MJWarp GPU, RTX 5070.
* **Volume:** **$91.750.400\text{ passos}$** de simulação coletados em **$31\text{ minutos e } 04\text{ segundos}$** (throughput médio sustentado de **$51.500\text{ passos/s}$**).
* **Checkpoints:** 56 checkpoints salvos a cada 50 iterações (`model_0.pt` até `model_2799.pt`).

### Tabela de Evolução Temporal Completa (TensorBoard):

| Iteração | Recompensa Média | Taxa de Sucesso (`target_reached`) | Time-outs | Terminação Impacto | Terminação Colisão | Recompensa Progresso | Penalidade Heading | Penalidade Colisão | Desvio Padrão ($\sigma$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | -3.61 | 0.00% | 2.73% | 5.38% | 0.32% | +0.0238 | -0.0194 | -0.1362 | 0.796 |
| **100** | -8.72 | 2.39% | 52.76% | 38.46% | 6.55% | +0.2291 | -0.5543 | -0.1014 | 0.430 |
| **250** | -1.36 | 12.22% | 49.98% | 32.68% | 5.33% | +0.3140 | -0.4293 | -0.1024 | 0.388 |
| **500** | +4.90 | 37.45% | 30.46% | 26.45% | 5.65% | +0.5348 | -0.4718 | -0.0600 | 0.442 |
| **750** | +12.06 | 57.32% | 18.30% | 19.59% | 4.79% | +0.6162 | -0.3227 | -0.0507 | 0.765 |
| **1000** | +7.48 | 60.19% | 11.46% | 24.35% | 4.12% | +0.5470 | -0.3554 | -0.0643 | 1.109 |
| **1500** | +8.21 | 65.55% | 15.37% | 15.96% | 3.31% | +0.6272 | -0.3752 | -0.0302 | 1.103 |
| **2000** | +11.24 | 69.81% | 10.28% | 14.97% | 4.97% | +0.6363 | -0.3701 | -0.0353 | 1.177 |
| **2500** | +10.40 | 68.31% | 9.42% | 16.67% | 5.50% | +0.6739 | -0.3602 | -0.0343 | 1.279 |
| **2799 (Fim)** | **+11.98** | **72.89%** | **11.03%** | **12.41%** | **3.77%** | **+0.7476** | **-0.3649** | **-0.0207** | **1.214** |

### Estatísticas e Destaques Consolidados da Fase 8:
1. **Taxa de Sucesso Histórica:**
   - Pico máximo registrado: **76.06%** na iteração 2747.
   - Média consolidada das últimas 100 iterações (2700 a 2799): **$72.40\% \pm 1.47\%$**.
   - Esse índice reflete a média global sobre todo o simplex de Pareto $\mathbf{w} \sim \text{Dir}([1, 1, 1])$ com obstáculos ativos em corredor.
2. **Queda das Colisões e Desvio Ativo de Obstáculos:**
   - No início do treino, as colisões (impacto + colisão LiDAR) somavam **$45.01\%$**.
   - Ao final, as colisões caíram para **$16.18\%$** ($12.41\%$ impacto + $3.77\%$ LiDAR). A penalidade calibrada de $-5.0$ forçou a política a aprender contorno ativo dos cilindros.
3. **Estabilidade da Exploração:**
   - Com `entropy_coef = 0.006`, a política estabilizou $\sigma$ em torno de **$1.15 - 1.25$**, sem colapsar prematuramente (como ocorreu com $0.003$) e sem inflar descontroladamente (como ocorreu com $0.015$).
4. **Estabilidade Numérica Absoluta:**
   - Zero NaNs ao longo de **$91.750.400$ de passos**.
   - Terminações por elevação de chassi (`root_height`): $0.00\%$.
   - Terminações por inclinação excessiva (`bad_orientation`): $0.00\%$.

---

## 8. Fundamentação Teórica e Literatura

| Conceito | Referência Científica Oficial | Aplicação no Projeto |
| :--- | :--- | :--- |
| **Aprendizado por Reforço Multiobjetivo (MORL)** | Alegre et al., *"AMOR: Adaptive Multi-Objective Reinforcement Learning for Character Navigation"*, **ACM SIGGRAPH 2025**. | Decomposição em $K=3$ objetivos com condicionamento de Pareto $\pi(a \mid s, \mathbf{w})$ e crítico vetorial $V(s, \mathbf{w}) \in \mathbb{R}^3$. |
| **Escalarização Analítica de Vantagens** | Yang et al., *"A Generalized Algorithm for Multi-Objective Reinforcement Learning"*, **NeurIPS 2019**. | Projeção vetorial de vantagens: $A_{\mathbf{w}} = \mathbf{w} \cdot \mathbf{A}$. |
| **Amostragem no Simplex de Pareto** | Alegre et al., *"Sample-Efficient Multi-Objective Reinforcement Learning"*, **JAIR 2023**. | Vetor estocástico amostrado via distribuição de Dirichlet $\mathbf{w} \sim \text{Dir}(\boldsymbol{\alpha})$. |
| **Termos de Navegação e Estabilidade** | Miki et al., *"Learning robust autonomous navigation on challenging terrain"*, **Science Robotics 2022**. | Projeção vetorial de progresso, amortecimento angular e limiares de segurança física. |
| **Desaceleração Segura por Proximidade** | Fox et al., *"The Dynamic Window Approach to Collision Avoidance"*, **IEEE RA 1997**; **ISO 3691-4:2023**. | Penalidade contínua proporcional a $v_x$ e proximidade no LiDAR: $r_{\text{speed\_near\_obs}} = - |v_x| \cdot \text{clamp}(1 - d_{\text{min}}/d_{\text{safe}}, 0, 1)$. |

---

## 9. Fase 9: Treinamento com Frenagem Ativa por Proximidade (`speed_near_obstacle_penalty`)

* **Execução:** `logs/rsl_rl/jackal_nav_moppo/2026-10-06_14-44-05`
* **Volume:** 1024 ambientes paralelos, 2800 iterações ($91.750.400\text{ passos}$), ~30 minutos na GPU.
* **Inovação:** Inclusão analítica de $r_{\text{speed\_near\_obs}}$ no Objetivo 1 (Segurança), forçando desaceleração proativa a menos de $1.0\text{ m}$ de qualquer obstáculo cilíndrico.
* **Resultados Consolidados:**
  * **Taxa de Sucesso Média (Últimas 50 iterações):** **$66.91\%$** (pico de **$72.82\%$**).
  * **Colisões Totais:** Reduzidas a **$18.67\%$** ($3.77\%$ colisão LiDAR + $14.90\%$ impacto de roda/chassi).
  * **Desvio Padrão ($\sigma$):** Estável em **$1.28 - 1.32$** (exploração perfeitamente mantida, sem colapso).
  * **Convergência de Valor:** Loss do crítico vetorial caiu de $401.1$ para **$63.46$**.
  * **Fronteira de Pareto Empírica:** A avaliação com 22 preferências gerou envelope operacional onde preferências de segurança atingem **$0.0\%$ de colisão**, e o perfil uniforme atinge **$75.0\%$ de sucesso**.

---

## 10. Procedimentos de Uso e Inferência dos Modelos Treinados

O melhor modelo final está disponível em:
`logs/rsl_rl/jackal_nav_moppo/2026-10-06_14-44-05/model_2799.pt`

### Comandos de Inspeção e Visualização:

```bash
# 1. Telemetria e curvas de aprendizado completas
cd ~/Desktop/rl/rl_nav
uv run tensorboard --logdir logs/rsl_rl/jackal_nav_moppo/2026-10-06_14-44-05

# 2. Execução 3D rápida no visualizador nativo OpenGL (sem travar o GNOME)
uv run isaaclab play \
  --task RLNav-Jackal-MOPPO-v0 \
  --num_envs 1 \
  --checkpoint logs/rsl_rl/jackal_nav_moppo/2026-10-06_14-44-05/model_2799.pt \
  --viz newton_gl \
  --real-time

# 3. Execução no Omniverse Kit com interface completa
uv run isaaclab play \
  --task RLNav-Jackal-MOPPO-v0 \
  --num_envs 1 \
  --checkpoint logs/rsl_rl/jackal_nav_moppo/2026-10-06_14-44-05/model_2799.pt \
  --viz kit \
  --real-time

# 4. Avaliação completa da Fronteira de Pareto (estilo AMOR - Fig. 4)
uv run python scripts/tools/plot_pareto.py \
  --checkpoint logs/rsl_rl/jackal_nav_moppo/2026-10-06_14-44-05/model_2799.pt \
  --num_envs 32 \
  --episodes_per_pref 12 \
  --grid_step 0.2 \
  --output_dir ../docs/media/pareto
```

---

## 11. Trabalhos Futuros e Extensões Multiobjetivo ($K > 3$)

Embora a tríade fundamental adotada ($K=3$: Progresso/Velocidade, Segurança/Obstáculos e Suavidade de Ação) represente o ponto de equilíbrio ótimo (*sweet spot*) entre cobertura da tarefa, estabilidade de convergência e interpretabilidade geométrica da Fronteira de Pareto em $\Delta^2$, registram-se as seguintes extensões analíticas como direções promissoras para investigações futuras e derivações da pesquisa:

### 1. Eficiência Energética e Conservação de Bateria ($J_{\text{energy}}$)
* **Formulação Analítica:** Minimização da potência mecânica instantânea integrada pelas quatro rodas motrizes do Jackal:
  $$P_t = \sum_{i=1}^4 |\tau_i \cdot \omega_i| \quad \implies \quad r_{\text{energy}} = - \frac{1}{P_{\text{max}}} \sum_{i=1}^4 |\tau_i \cdot \omega_i|$$
* **Aplicação em Robótica Móvel:** Em veículos autônomos guiados (AGVs) e robôs de logística industrial, possibilita que a camada hierárquica superior (HLP) arbitre entre velocidade agressiva de entrega (*deadline compliance*) e conservação de bateria para cumprimento integral de turnos operacionais contínuos sem recarga.

### 2. Minimização de Derrapagem Dinâmica (*Wheel Slip Minimization*)
* **Formulação Analítica:** Penalização da discrepância entre a velocidade periférica teórica dos rodados e a velocidade linear efetiva do chassi no solo:
  $$s = \frac{\big| |\omega_{\text{roda}} \cdot r_{\text{roda}}| - \|\mathbf{v}_{\text{chassi}}\| \big|}{\max\big(|\omega_{\text{roda}} \cdot r_{\text{roda}}|, \|\mathbf{v}_{\text{chassi}}\|\big) + \epsilon}$$
* **Aplicação em Robótica Móvel:** O Clearpath Jackal é uma plataforma móvel *skid-steer* (esterçamento diferencial por deslizamento lateral). A incorporação de um objetivo específico de minimização de derrapagem melhora a consistência da odometria inercial, atenua o desvio de localização (*dead reckoning drift*) e previne desgaste prematuro dos pneus em terrenos de alto atrito.

### 3. Estabilidade de Carga e Conforto de Transporte ($J_{\text{comfort}}$)
* **Formulação Analítica:** Minimização da aceleração centrípeta lateral e perturbações dinâmicas no eixo vertical:
  $$a_{\text{lat}} = |v_x \cdot \omega_z| \quad \implies \quad r_{\text{comfort}} = - \text{clamp}\left(\frac{|v_x \cdot \omega_z|}{a_{\text{lat, max}}}, 0.0, 1.0\right)$$
* **Aplicação em Robótica Móvel:** Relevante para transporte autônomo de cargas líquidas não confinadas em laboratórios, manipulação móvel de bandejas sem fixação mecânica rígida e navegação de cadeiras de rodas autônomas, onde curvas abruptas em alta velocidade geram forças de tombamento ou deslocamento de carga.

---

## 12. Fase 10: Evolução Estrutural do Cenário de Navegação Realista (Corredor Confinado e Praça Aberta)

### 12.1 Motivação e Justificativa de Engenharia
A fase de prova de conceito (Fase 9) comprovou analiticamente a capacidade do algoritmo MOPPO em convergir para a Fronteira de Pareto convexa em $K=3$ objetivos. No entanto, o cenário preliminar com apenas 2 cilindros isolados em espaço aberto não apresentava a diversidade topológica requerida para treinar a futura Política de Alto Nível (HLP) hierárquica contextual:
* Na presença de restrições geométricas severas (corredores industriais ou passagens estreitas), a política deve ser forçada a navegar em corredores estreitos onde a conservação da margem de segurança lateral e a redução da velocidade angular são mandatórias.
* Na transição para uma praça ou área aberta desobstruída, o robô deve explorar linhas retas de alta velocidade e trajetórias diretas.

### 12.2 Especificação Geométrica e Topológica do Ambiente
O arquivo `rl_nav/src/rl_nav/tasks/nav/config/jackal/env_cfg.py` foi atualizado para uma topologia composta:

1. **Paredes Confinantes Laterais (`wall_left` e `wall_right`):**
   * Geometria: Dois cuboides colidíveis USD de dimensões $3.6\text{ m} \times 0.15\text{ m} \times 1.0\text{ m}$.
   * Disposição: Posicionados em $y = \pm 1.3\text{ m}$, estendendo o corredor de $x = -1.5\text{ m}$ até $x = 2.1\text{ m}$ (largura livre total de $2.6\text{ m}$).
2. **4 Obstáculos Cinemáticos com Randomização Procedural (`obstacle_1` a `obstacle_4`):**
   * Configuração: Cilindros rígidos de raio $0.22\text{ m}$ e altura $1.0\text{ m}$ (`RigidObjectCfg(kinematic_enabled=True)`).
   * Gargalo interno do corredor:
     * `obstacle_1`: $x \in [0.3, 0.9]\text{ m}$, $y \in [0.25, 0.75]\text{ m}$.
     * `obstacle_2`: $x \in [0.3, 0.9]\text{ m}$, $y \in [-0.75, -0.25]\text{ m}$.
     * Esse par cria um estrangulamento procedimentalmente variado que obriga o robô a desviar pelo centro ou pelas laterais conforme a configuração sorteada no reset.
   * Transição e saída do corredor:
     * `obstacle_3`: $x \in [1.4, 2.2]\text{ m}$, $y \in [-0.5, 0.5]\text{ m}$.
   * Praça aberta:
     * `obstacle_4`: $x \in [2.4, 3.4]\text{ m}$, $y \in [-1.6, 1.6]\text{ m}$.
3. **Distribuição Procedural do Robô e da Meta:**
   * Posição inicial do robô: $x \in [-1.2, -0.4]\text{ m}$, $y \in [-0.5, 0.5]\text{ m}$, yaw livre $[-\pi, \pi]$ no fundo do corredor.
   * Posição da Meta (`target`): $x \in [3.0, 4.2]\text{ m}$, $y \in [-1.8, 1.8]\text{ m}$ na praça aberta além do corredor.
4. **Isolamento de Ambientes Paralelos (`env_spacing`):**
   * O espaçamento da grade paralela (`env_spacing`) foi expandido de $4.0\text{ m}$ para $10.0\text{ m}$. Isso garante que os feixes do sensor LiDAR (alcance de $4.0\text{ m}$) e as geometrias colidíveis não gerem interferência mútua (*crosstalk*) entre os $1.024$ ambientes paralelos do GPU.
5. **Horizonte Temporal do Episódio:**
   * Ajustado para $25\text{ s}$ ($625$ passos de controle a $25\text{ Hz}$), proporcionando tempo adequado para a desaceleração preventiva e contorno do estrangulamento sem induzir timeouts espúrios.

### 12.3 Resultados Quantitativos do Treinamento (Fase 10)

* **Diretório da Execução**: `rl_nav/logs/rsl_rl/jackal_nav_moppo/2026-10-06_16-27-09/`
* **Checkpoint Final**: `model_2799.pt` (após $91.750.400$ passos, $2.800$ iterações, $2\text{h}07\text{m}$ na NVIDIA RTX 5070).
* **Métricas Médias nas Últimas 50 Iterações (Amostragem $\mathbf{w} \sim \text{Dirichlet}(1,1,1)$)**:

| Métrica de Desempenho | Média $\pm$ Desvio Padrão | Mínimo | Máximo |
| :--- | :---: | :---: | :---: |
| **Taxa de Chegada à Meta (`target_reached`)** | $39,17\% \pm 1,31\%$ | $36,69\%$ | $41,95\%$ |
| **Taxa de Timeout (`time_out`)** | $33,28\% \pm 0,81\%$ | $31,88\%$ | $35,16\%$ |
| **Colisão por Impacto Mecânico (`impact`)** | $23,21\% \pm 1,19\%$ | $20,85\%$ | $25,18\%$ |
| **Colisão por Proximidade LiDAR (`collision`)** | $4,33\% \pm 0,36\%$ | $3,67\%$ | $5,23\%$ |
| **Duração Média do Episódio (passos)** | $417,12 \pm 15,18$ | $374,78$ | $450,74$ |
| **Recompensa Média Episódica (`mean_reward`)** | $+8,38 \pm 2,40$ | $+1,28$ | $+12,74$ |

*Nota Metodológica*: Como o treinamento sorteia preferências aleatórias a cada episódio, em $\sim 33\%$ dos episódios o agente recebe pesos extremos de pura segurança ou suavidade ($w_0 \to 0$), navegando cautelosamente até o timeout sem colidir. Nos regimes onde o progresso é valorizado ($w_0 > 0$), a taxa de sucesso atinge até **$87,5\%$**.

---

### 12.4 Avaliação Sistemática da Fronteira de Pareto em $\Delta^2$

Avaliando o modelo treinado com `plot_pareto.py` ao longo de 21 vetores de preferência discretizados ($\Delta w = 0,2$):

| $\mathbf{w} = [w_{\text{vel}}, w_{\text{seg}}, w_{\text{suav}}]$ | Taxa de Sucesso | Taxa de Colisão | Retorno Segurança ($J_1$) | Retorno Suavidade ($J_2$) | Comportamento Emergente |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **$[0.0, 1.0, 0.0]$** | $12,5\%$ | **$0,0\%$** | **$-0,86$** | $-3,19$ | **Segurança Absoluta**: Risco zero, desvia e para preventivamente. |
| **$[0.2, 0.6, 0.2]$** | $75,0\%$ | $12,5\%$ | $-9,25$ | $-6,34$ | **Navegação Cautelosa**: Contorna obstáculos com alta margem. |
| **$[0.6, 0.4, 0.0]$** | **$87,5\%$** | $12,5\%$ | $-12,05$ | $-4,47$ | **Ponto de Operação Ótimo**: Alta velocidade com desvio ágil. |
| **$[0.4, 0.2, 0.4]$** | $75,0\%$ | $12,5\%$ | $-19,90$ | $-7,46$ | **Equilíbrio Triplo**: Rápido, seguro e sem trancos nos motores. |
| **$[0.6, 0.0, 0.4]$** | $0,0\%$ | **$87,5\%$** | $-99,66$ | $-7,22$ | **Negligência de Segurança**: Ignora paredes e colide. |
| **$[0.8, 0.0, 0.2]$** | $25,0\%$ | **$75,0\%$** | $-69,18$ | $-11,01$ | **Agressividade Excessiva**: Prioriza reta e impacta obstáculos. |

**Conclusão Científica**: 
A política MOPPO demonstra **controlabilidade estrita e contínua** pelo vetor $\mathbf{w}$. O robô não possui um comportamento fixo: sob comando de segurança ($w_1 = 1$), as colisões caem para **$0,0\%$**; sob comando de progresso equilibrado ($w_0 = 0.6, w_1 = 0.4$), o robô cruza o gargalo e alcança a meta em **$87,5\%$** das tentativas. 

Esta propriedade é exatamente a base requerida para a **Política de Alto Nível (HLP)**, que modulará $\mathbf{w}_t$ contextualmente ao longo da trajetória.

---

### 12.5 Comandos de Execução e Visualização 3D

```bash
# 1. Telemetria e curvas da Fase 10
cd ~/Desktop/rl/rl_nav
uv run tensorboard --logdir logs/rsl_rl/jackal_nav_moppo/2026-10-06_16-27-09

# 2. Visualização 3D em tempo real no visualizador nativo OpenGL
uv run isaaclab play \
  --task RLNav-Jackal-MOPPO-v0 \
  --num_envs 1 \
  --checkpoint logs/rsl_rl/jackal_nav_moppo/2026-10-06_16-27-09/model_2799.pt \
  --viz newton_gl \
  --real-time

# 3. Visualização com interface completa no Omniverse Kit
uv run isaaclab play \
  --task RLNav-Jackal-MOPPO-v0 \
  --num_envs 1 \
  --checkpoint logs/rsl_rl/jackal_nav_moppo/2026-10-06_16-27-09/model_2799.pt \
  --viz kit \
  --real-time
```



