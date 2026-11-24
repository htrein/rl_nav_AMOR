# Plano de Pesquisa e Proposta Teórica: AMOR-Nav
## Navegação Contextual e Adaptação Contínua de Comportamento via Aprendizado por Reforço Hierárquico Multiobjetivo

---

## 1. Problema e Motivação

Robôs móveis autônomos precisam operar de forma confiável em ambientes heterogêneos e dinâmicos, o que exige negociações e equilíbrios constantes entre velocidade de avanço, eficiência energética e margem de segurança. 

Na prática operacional:
* Ao navegar por um corredor estreito com pedestres, o robô deve priorizar clearance (distância de segurança) e movimentos contidos.
* Ao alcançar um pátio ou galpão amplo e desimpedido, o robô deve acelerar para maximizar o progresso temporal.

Na robótica clássica, planejadores reativos amplamente difundidos — como o **Dynamic Window Approach (DWA)** e o **Timed Elastic Band (TEB)** — utilizam conjuntos estáticos de parâmetros ou comutação discreta de perfis de navegação baseada em máquinas de estados. Essa alteração abrupta de configurações gera descontinuidades cinemáticas, instabilidade transitória e solavancos mecânicos indesejados (*jerk* excessivo nos motores e na estrutura).

Por outro lado, abordagens de Controle Preditivo Baseado em Modelo Semântico (**SMPC - Semantic Model Predictive Control**) tentam resolver esse balanceamento online através de otimização não linear, porém enfrentam altíssima latência computacional, tornando-se inviáveis para processadores embarcados de baixo consumo.

---

## 2. A Ideia Principal: Troca de Domínio do Framework AMOR

O framework **AMOR** (*Adaptive Multi-Objective Reinforcement Learning*) foi originalmente concebido na literatura para o controle proprioceptivo e rastreamento de poses de personagens virtuais e robôs humanoides/bípedes, permitindo ajustar em tempo real os pesos das funções de recompensa para transições de locomoção.

A contribuição central deste projeto consiste em realizar uma **mudança de domínio e paradigma do AMOR**:

1. **Mudança do Espaço de Controle:**
   Em vez de atuar sobre torques articulares de humanoides com dezenas de graus de liberdade, a política de controle passa a governar diretamente a cinemática de um robô móvel terrestre (plataforma **Clearpath Jackal** com tração *skid-steer* em 4 rodas).

2. **Reconfiguração dos Objetivos de Navegação:**
   Substitui-se a imitação de poses corporais por objetivos fundamentais de navegação autônoma desacoplados:
   * **Objetivo de Progresso e Velocidade:** Incentiva o avanço longitudinal rápido em direção ao alvo.
   * **Objetivo de Margem de Segurança:** Incentiva a manutenção de distância confortável de obstáculos e paredes detectados pelo LiDAR.
   * **Objetivo de Suavidade Cinemática:** Penaliza variações bruscas de aceleração e comandos angulares (*anti-jerk*).

3. **Reinterpretação da Política de Alto Nível (HLP):**
   A HLP deixa de atuar sobre estados de equilíbrio bípede e passa a ler o contexto espacial do robô (através de varreduras do sensor LiDAR 2D ou mapas de custo locais do tipo Costmap2D), emitindo dinamicamente o vetor contínuo de preferências ideal para o ambiente.

---

## 3. Arquitetura do Sistema

O sistema é estruturado em uma hierarquia de duas políticas desacopladas temporalmente:

```mermaid
flowchart TD
    A["Contexto Espacial<br/>(LiDAR 2D / Costmap Local)"] --> B["Política de Alto Nível (HLP)<br/>Classificador Semântico Contextual"]
    B -->|"Vetor de Preferências Contínuo (w)"| C["Política de Baixo Nível (LLP - MOPPO)<br/>Controlador Universal Pré-Treinado"]
    D["Sensores Locais<br/>(Odometria, Velocidades, Feixes LiDAR)"] --> C
    C -->|"Comandos Contínuos (cmd_vel)"| E["Jackal (Cinemática Skid-Steer)"]
```

### 3.1 Política de Baixo Nível (LLP via MOPPO)
* **Algoritmo:** Multi-Objective Proximal Policy Optimization (**MOPPO**) com formulação de Envelope Value Function.
* **Treinamento:** Conduzido offline em simulação massiva paralelizada em GPU (NVIDIA Isaac Lab).
* **Entrada:** Vetor de observações do robô (leituras relativas da meta, velocidades da base, velocidades das 4 rodas e leituras dos feixes de LiDAR) concatenado com o vetor de preferências de objetivos.
* **Saída:** Ações cinemáticas contínuas (velocidade linear de avanço e velocidade angular de guinada), mapeadas diretamente para as 4 rodas do chassi Jackal.
* **Papel:** Aprender toda a **Fronteira de Pareto** de políticas ótimas. Uma vez treinada, a rede é congelada e é capaz de assumir qualquer perfil de navegação (desde ultra-cauteloso até veloz e agressivo) apenas variando o vetor de preferências de entrada.

### 3.2 Política de Alto Nível (HLP)
* **Papel:** Atua como um classificador semântico-espacial em malha fechada.
* **Frequência de Operação:** Opera em taxa temporal inferior à política de baixo nível (por exemplo, HLP a 2 Hz enquanto a LLP roda a 25 Hz), economizando ciclos de processamento.
* **Entrada:** Mapa de ocupação local, histograma de distâncias livres de obstáculos e estimativa de confinamento espacial (largura livre de passagem).
* **Saída:** Vetor contínuo de preferências projetado no simplex de pesos normalizados.
* **Comportamento Dinâmico:**
* *Espaço aberto e desimpedido:* Aloca peso predominante para o objetivo de velocidade.
* *Corredor estreito ou aproximação de pedestres:* Aloca peso predominante para o objetivo de segurança e margem de obstáculo.
* *Curvas e esquinas cegas:* Aloca peso para suavidade cinemática e redução de velocidade angular.
* *Transição entre zonas:* Modula os pesos de forma suave e contínua, eliminando descontinuidades de controle.

---

## 4. Formulação Conceitual dos Componentes de Aprendizado

A formalização do problema segue a estrutura de Processos de Decisão de Markov Multiobjetivo (**MOMDP**):

* **Espaço de Estados:**
  Composto pelas variáveis proprioceptivas do robô (velocidade linear da base, velocidade angular de guinada, velocidades angulares das 4 rodas do Jackal), variáveis de orientação em relação à meta (distância euclidiana e ângulo relativo de alinhamento frontal calculados no referencial do robô) e variáveis exteroceptivas (distâncias dos feixes radiais do sensor LiDAR 2D em 360 graus).

* **Espaço de Ações:**
  Comandos contínuos de velocidade linear e angular limitados pela capacidade dinâmica dos atuadores do Jackal, distribuídos para as rodas dianteiras e traseiras pelo modelo cinemático diferencial skid-steer.

* **Decomposição do Vetor de Recompensas:**
  Em vez da soma escalar convencional com ponderações fixas pré-definidas, o ambiente emite um vetor tridimensional de recompensas:
  1. *Componente de Progresso (Progress Reward):* Mede a projeção vetorial do avanço em direção ao alvo e adiciona bônus de conclusão quando o objetivo é alcançado.
  2. *Componente de Margem de Segurança (Safety Clearance):* Avalia a proximidade do feixe mais crítico do LiDAR em relação a uma distância de resguardo, aplicando penalidade progressiva caso haja aproximação excessiva e penalidade terminal em caso de colisão.
  3. *Componente de Suavidade (Smoothness Penalty):* Monitora as derivadas das ações para penalizar variações bruscas de comando e acelerações excessivas (*anti-jerk*).

* **Espaço de Preferências (Preference Simplex):**
  Espaço vetorial normalizado onde os pesos de preferência são não negativos e sua soma é unitária, permitindo interpolar continuamente qualquer combinação de trade-offs entre velocidade, segurança e suavidade.

* **Arquitetura da Rede Neural (MOPPO):**
  * *Rede Ator (Actor):* Rede neural MLP que recebe o estado do robô concatenado com o vetor de preferências e emite a distribuição de probabilidades das ações cinemáticas.
  * *Rede Crítico Vetorial (Vector Critic):* Rede neural com múltiplas cabeças lineares de saída que estima a função de valor esperada para cada um dos objetivos independentemente.
  * *Função de Vantagem Vetorial (Vector Generalized Advantage Estimation):* Calcula os resíduos temporais de Bellman para cada objetivo de forma isolada.
  * *Projeção Escalarizada:* Combina as vantagens vetoriais através do produto interno com o vetor de preferências ativo durante o passo de atualização da política.
  * *Funções de Perda (Loss Functions):* Função de perda com corte de probabilidade (PPO Clipped Objective) ponderada pelas preferências para o Ator, e função de perda quadrática média multiobjetivo para o Crítico.

---

## 5. Hipótese Científica

> **Hipótese:**  
> A reparametrização dinâmica e contínua do vetor de preferências em tempo de execução, conduzida por uma Política de Alto Nível sensível ao contexto espacial, reduzirá significativamente a variância de acelerações mecânicas indesejadas (*jerk*) e as infrações de margem de segurança ao transitar entre ambientes heterogêneos, superando a fluidez, a estabilidade e a robustez dos planejadores reativos clássicos com parâmetros estáticos ou troca discreta de perfis.

---

## 6. Potencial de Contribuição e Inovação

1. **Generalização do AMOR para Robótica Móvel:**
   Primeira demonstração prática de que controladores baseados em MOPPO e no framework AMOR não se limitam à estabilização de bípedes/humanoides, servindo como uma alternativa robusta e sem descontinuidades para planejadores locais de robôs terrestres.
2. **Eliminação do Chattering e Jerk na Navegação Contextual:**
   Solução elegante para o problema de troca de parâmetros em robótica móvel, substituindo heurísticas manuais e máquinas de estados rígidas por uma modulação contínua e diferenciável de objetivos.
3. **Ponte de Baixa Latência para Robótica Real:**
   Diferente do SMPC que demanda otimização pesada a cada ciclo, a inferência hierárquica (HLP + LLP) envolve apenas passos diretos de redes neurais (*feedforward*), permitindo execução a frequências elevadas em hardware embarcado modesto.
4. **Integração Nativamente Aberta com ROS 2 / Nav2:**
   O controlador pode ser integrado como um plugin de navegação local (*Controller Plugin*) no ecossistema ROS 2 Humble / Nav2, recebendo metas de navegadores globais e emitindo comandos de velocidade diretamente para os drivers do robô.

---

## 7. Fases de Execução e Metodologia Experimental

```mermaid
flowchart TD
    F1["Fase 1: Ambiente de Simulação e MDP Vetorial<br/>(Jackal, LiDAR 2D, Recompensas Desacopladas)"]
    F2["Fase 2: Implementação do Algoritmo MOPPO<br/>(Crítico Vetorial e Amostragem de Preferências no rsl-rl)"]
    F3["Fase 3: Mapeamento da Fronteira de Pareto da LLP<br/>(Validação de comportamentos variados sob rede única)"]
    F4["Fase 4: Modelagem e Treino da HLP Contextual<br/>(Classificador espacial modulador de preferências)"]
    F5["Fase 5: Benchmarking e Análise Comparativa<br/>(Avaliação contra DWA, TEB e PPO Mono-Objetivo)"]
    F6["Fase 6: Sim-to-Real e Publicação<br/>(Testes no ROS 2 Humble / RViz e redação do artigo)"]

    F1 --> F2
    F2 --> F3
    F3 --> F4
    F4 --> F5
    F5 --> F6
```

### 7.1 Cenário Experimental Heterogêneo
Para validação empírica, o ambiente no Isaac Lab integrará um circuito contínuo com três zonas complementares:
* **Zona Ampla (Hall Aberto):** Espaço amplo sem obstáculos estáticos, onde a métrica esperada é alta velocidade de cruzeiro e progresso agressivo.
* **Zona de Gargalo (Corredor Estreito):** Passagem estreita com margem lateral reduzida e quinas vivas, exigindo desaceleração e centralização rigorosa.
* **Zona de Obstáculos Dinâmicos e Esquinas:** Área com interferências pontuais, exigindo manobras reativas rápidas com suavidade angular.

### 7.2 Métricas de Avaliação Comparativa
Os testes serão conduzidos comparando a arquitetura AMOR-Nav contra três abordagens de referência:
1. **DWA Clássico (ROS 2 Nav2)** operando com parâmetros fixos.
2. **TEB Local Planner** com comutação discreta de perfis de velocidade.
3. **PPO Mono-Objetivo Estático** treinado com pesos imutáveis de recompensa.

Métricas registradas:
* **Índice de Jerk Cinemático:** Integral da taxa de variação de aceleração ao longo da trajetória (medindo solavancos nas transições de zona).
* **Taxa de Infrações de Segurança:** Percentual de tempo em que a distância para obstáculos ficou abaixo do limite seguro estipulado.
* **Tempo Total de Percurso (Time-to-Goal):** Eficiência temporal na conclusão do trajeto completo.
* **Taxa de Sucesso na Navegação:** Porcentagem de trajetórias concluídas sem qualquer toque em paredes ou obstáculos.

---

## 8. Extensões Teóricas e Integrações Futuras: Fundamentação em GPI e Incerteza (Alegre et al., JAAMAS 2026)

Com base nos avanços analíticos recentes consolidados por Alegre et al. (*Generalized policy improvement for efficient and robust multi-objective reinforcement learning*, Autonomous Agents and Multi-Agent Systems, 2026), quatro frentes de integração direta fortalecem a fundamentação do projeto AMOR-Nav:

### 8.1 Amostragem Estruturada de Preferências via Corner Weights (GPI-LS)
Atualmente, o treinamento sorteia $\mathbf{w}$ uniformemente entre 7 pontos fixos do simplex (modo `corner_weights`, que apesar do nome não implementa a Definição 1 do paper). Alegre et al. (2026) mostram empiricamente que escolher pesos por amostragem aleatória (como no Envelope) gera alta variância e convergência pior que a priorização via GPI-LS. Implementar GPI-LS exigiria avaliar os vetores de valor da LLP em vários $\mathbf{w}$ e calcular o poliedro da Eq. 6. É uma extensão proposta. A integração do esquema **GPI Linear Support (GPI-LS)** permite identificar iterativamente os *corner weights* ($\mathcal{W}_{\text{corner}}$) do politopo de Pareto onde a melhoria garantida via GPI é máxima:
$$\mathbf{w}^* = \arg\max_{\mathbf{w} \in \mathcal{W}_{\text{corner}}} \left( v_{\mathbf{w}}^{\text{GPI}} - \max_{\pi \in \Pi} v_{\mathbf{w}}^\pi \right)$$
Esse mecanismo prioriza o treinamento nos pontos da fronteira convexa (CCS) que minimizam a perda máxima de utilidade com garantias de convergência finita ($\epsilon$-CCS).

### 8.2 Mitigação de Chattering via Incerteza Epistêmica (uGPI com LCB)
A análise das rosbags identificou oscilações em degrau (*chattering*) em giros no próprio eixo. A hipótese de que a causa seja superestimação da função de valor **não foi verificada**. A formulação **uGPI (*Uncertainty-aware GPI*)** trata superestimação empregando um ensemble de estimadores de ação-valor com penalização por Limite Inferior de Confiança (*Lower Confidence Bound - LCB*):
$$\pi^{\text{uGPI}}(s; \mathbf{w}) \in \arg\max_{a \in \mathcal{A}} \max_{\pi \in \Pi} \text{LCB}\left( \{\hat{q}_{i, \mathbf{w}}^\pi(s, a)\}_{i=1}^E \right)$$
Calculado via distribuição t de Student com nível de confiança $1-\delta$:
$$\text{LCB} = \text{mean} - \frac{t_{1-\delta, E-1}}{\sqrt{E}} \text{std}$$
O Teorema 6 de Alegre et al. (2026) prova que o uGPI transforma os erros de aproximação em unilaterais, reduzindo a margem teórica de perda de utilidade de $\frac{2}{1-\gamma}\epsilon$ para $\frac{1}{1-\gamma}\epsilon(\delta)$. Essa garantia exige um ensemble de estimadores $Q$ independentes e um conjunto de políticas $\Pi$; a penalidade `use_ugpi_lcb` atual do MOPPO não satisfaz essas condições (ver `ATRIBUICAO_E_ORIGEM.md`, Seção O).

### 8.3 Fundamentação Matemática da Política de Alto Nível (HLP)
O Teorema 1 de Alegre et al. (2026, originalmente Teorema 7 de Roijers, 2016) afirma que, dado um conjunto finito de políticas $\Pi$, o peso $\mathbf{w}$ de maior perda de utilidade $\Delta(\mathbf{w}, \Pi)$ é um dos *corner weights* dos vetores de valor de $\Pi$. O teorema trata de onde **treinar** para melhorar um conjunto de políticas; ele **não** justifica restringir as escolhas de uma HLP contextual aos vértices do simplex, já que o $\mathbf{w}$ ótimo para um contexto de navegação pode ser qualquer ponto de $\Delta^2$. A aplicação do resultado à HLP permanece uma hipótese a investigar, não uma garantia.

### 8.4 Benchmarking com MOTD3 Contínuo Off-Policy
Para validação comparativa rigorosa da arquitetura MOPPO (que opera *On-Policy* vetorizado em GPU), o algoritmo **MOTD3** (*Multi-Objective Twin Delayed DDPG*, detalhado no Apêndice B.4 de Alegre et al., 2026 e disponível na biblioteca `morl-baselines`) servirá como baseline representativo do estado da arte de MORL *Off-Policy* contínuo.

---

## 9. Conclusão

O projeto une a robustez física de contato do Jackal simulado no Isaac Lab à flexibilidade matemática do aprendizado por reforço multiobjetivo. A arquitetura proposta estabelece um fluxo contínuo onde uma única política de controle aprende o espectro completo de comportamentos do robô, enquanto uma camada semântica contextual decide dinamicamente o equilíbrio ideal entre rapidez, conforto mecânico e segurança.

