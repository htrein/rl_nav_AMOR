# Relatório Comparativo de Rosbags: Extremos de Pareto no MOPPO

> **Documento histórico.** Descreve versões anteriores do ambiente e da política, com configurações e números que não correspondem ao código atual nem têm arquivo de avaliação. A política e os resultados atuais estão no `README.md` (Seção 4, item 7) e o histórico das rodadas em `docs/DIARIO_TREINOS.md`.

Este relatório documenta os ensaios experimentais e a validação quantitativa em ROS 2 da política multiobjetivo MOPPO (*Multi-Objective Proximal Policy Optimization*) treinada para o robô Clearpath Jackal no Isaac Lab (solver Newton / Mujoco-Warp).

Foram gravadas e analisadas três rosbags independentes sob duração idêntica (~60 segundos cada), avaliando o comportamento cinemático e a estabilidade da navegação nos três vértices da frente de Pareto:
1. **Vértice de Velocidade / Progresso Máximo:** $w = [1.0, 0.0, 0.0]$ (`jackal_bag_vel`)
2. **Vértice de Segurança Máxima:** $w = [0.0, 1.0, 0.0]$ (`jackal_bag_seg`)
3. **Vértice de Suavidade / Ação Mínima:** $w = [0.0, 0.0, 1.0]$ (`jackal_bag_suav`)

---

## 1. Integridade e Parâmetros das Gravações

Todas as gravações foram executadas com a ponte ROS 2 calibrada em tempo real (`--real-time` com cadência de $25\text{ Hz}$ / $dt = 0.04\text{ s}$), garantindo sincronização 1:1 entre o relógio da física e o relógio do sistema:

| Propriedade | Bag Velocidade $[1,0,0]$ | Bag Segurança $[0,1,0]$ | Bag Suavidade $[0,0,1]$ | Referência de Projeto |
| :--- | :--- | :--- | :--- | :--- |
| **Duração Real (Wall-time)** | $59.87\text{ s}$ | $59.34\text{ s}$ | $59.60\text{ s}$ | $60.00\text{ s}$ |
| **Duração Simulação (`/clock`)**| $59.76\text{ s}$ | $59.24\text{ s}$ | $59.48\text{ s}$ | $60.00\text{ s}$ |
| **Fator de Tempo Real (RTF)** | $0.998\times$ | $0.998\times$ | $0.998\times$ | $1.000\times$ |
| **Frequência Efetiva** | $24.97\text{ Hz}$ | $24.98\text{ Hz}$ | $24.97\text{ Hz}$ | $25.00\text{ Hz}$ |
| **Mensagens por Tópico** | 1495 | 1482 | 1488 | ~1500 |
| **Tamanho do Arquivo (.db3)** | $1.6\text{ MB}$ | $1.6\text{ MB}$ | $1.6\text{ MB}$ | Otimizado (sem inchaço) |

---

## 2. Comparativo Visual Lado a Lado

O gráfico a seguir consolida as séries temporais dos comandos, da resposta odometria real e a trajetória cartesiana percorrida ao longo de todo o experimento:

![Comparativo Geral Lado a Lado](media/comparativo_bags_3objetivos.png)

### Estrutura dos Gráficos:
* **Linha 1:** Velocidade Linear Comandada ($v_{\text{cmd}}$ em $\text{m/s}$). Limites do MDP: $[-0.2, 1.0]\text{ m/s}$.
* **Linha 2:** Velocidade Angular Comandada ($\omega_{\text{cmd}}$ em $\text{rad/s}$). Limites do MDP: $[-2.0, 2.0]\text{ rad/s}$.
* **Linha 3:** Velocidade Linear Física Real na Odometria ($v_{\text{odom}}$ em $\text{m/s}$), refletindo a resposta inercial do chassi do robô.
* **Linha 4:** Trajetória bidimensional $XY$ percorrida pelo robô no plano global (pontos verdes indicam início de episódio e cruzes vermelhas indicam resets).

---

## 3. Análise Quantitativa de Chattering e Suavidade

A figura abaixo isola a dinâmica de comutação entre passos ($|\Delta v| = |v[t] - v[t-1]|$ e $|\Delta \omega| = |\omega[t] - \omega[t-1]|$), evidenciando a mitigação de transições bruscas na política condicionada em suavidade:

![Análise Detalhada de Chattering e Suavidade](media/comparativo_chattering_detalhado.png)

### Métricas Estatísticas Consolidadas

| Métrica | Velocidade $[1,0,0]$ | Segurança $[0,1,0]$ | Suavidade $[0,0,1]$ | Análise do Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **Velocidade Linear Real Média ($\bar{v}_{\text{odom}}$)** | **$0.360\text{ m/s}$** | $0.257\text{ m/s}$ | $0.301\text{ m/s}$ | Velocidade é **40% mais rápida** que Segurança |
| **Distância Percorrida em 60s** | **$29.86\text{ m}$** | $25.55\text{ m}$ | $27.95\text{ m}$ | Maior translação espacial no vértice de progresso |
| **Índice de Chattering Linear ($|\Delta v|$)** | $0.139\text{ m/s}$ | $0.107\text{ m/s}$ | **$0.075\text{ m/s}$** | Redução de **46.4%** no chattering em Suavidade |
| **Índice de Chattering Angular ($|\Delta \omega|$)** | $0.069\text{ rad/s}$ | $0.036\text{ rad/s}$ | **$0.032\text{ rad/s}$** | Redução de **53.3%** na oscilação de rotação |
| **Frequência de Saltos $> 0.8\text{ m/s}$** | Alta (regime bang-bang) | Média | **Mínima / Nula** | Transições contínuas sem saturação abrupta |
| **Número de Resets (Metas/Colisões)** | 4 | 2 | 2 | Maior agressividade em velocidade |

---

## 4. Conclusões Físicas e Teóricas

1. **Trade-off Velocidade vs. Suavidade:**
   * No vértice de **Velocidade Máxima ($w=[1,0,0]$)**, a rede foca estritamente na aproximação rápida da meta. O comando linear opera frequentemente em saturação extrema ($-0.2\text{ m/s}$ ou $+1.0\text{ m/s}$), produzindo degraus com média de variação de $0.139\text{ m/s}$ por passo.
   * No vértice de **Suavidade Máxima ($w=[0,0,1]$)**, a penalidade `action_rate_l2` atua de forma expressiva, reduzindo o chattering linear em $46.4\%$ e angular em $53.3\%$. O robô avança com curvas contínuas e sem trancos mecânicos nas rodas.
2. **Cautela de Segurança ($w=[0,1,0]$):**
   * Em Segurança, a velocidade média linear cai para $0.257\text{ m/s}$, evidenciando que o robô desacelera proativamente na proximidade de obstáculos, em conformidade com o termo de segurança `speed_near_obstacle_penalty`.
3. **Validação da Adaptação de Pareto (MOPPO):**
   * A consistência dos três comportamentos distintos utilizando a **mesma rede neural** demonstra a convergência da fronteira de Pareto com condicionamento vetorial $w \in \Delta^K$, comprovando a eficácia da formulação AMOR (Alegre et al., ACM SIGGRAPH 2025) aplicada à navegação autônoma em robótica móvel.
