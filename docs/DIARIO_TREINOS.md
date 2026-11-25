# Diário de treinos e avaliações

Registro cronológico de cada rodada de treino: configuração, resultados medidos, diagnóstico e a decisão seguinte. Os números vêm dos arquivos `barn_summary.json` e `*_resultados.md` indicados em cada entrada. Nada daqui substitui a tabela agregada final.

Protocolo comum a todas as rodadas, salvo indicação em contrário:
- 50 mundos de teste (`BARN_TEST_WORLDS`) e política determinística.
- Seed de avaliação igual à de treino.
- Tempo limite de 50 s. No T_APPLR, a falha conta 70 s (50 s + 20 s, APPLR ICRA 2021, Sec. IV-B).
- S_BARN na regra da 3ª edição do BARN Challenge (IEEE RAM 2024; `run.py` oficial): clip em [2 T_opt, 8 T_opt], máximo 0,5. As edições de 2022 e 2023 usavam 4 T_opt.
- Literatura (Gazebo, outro sorteio dos mundos de teste): APPLR 23,69 s e DWA 26,70 s (APPLR, Tabela I).

---

## Rodada v1: 2026-11-24, seed 1

**Configuração.**
- LLP MOPPO: 3500 iterações × 128 ambientes, w ~ Dirichlet(1,1,1).
- HLP: 1500 iterações.
- PPO mono-objetivo com os mesmos termos e as mesmas amostras.

Checkpoints:
- LLP: `rl_nav/logs/rsl_rl/jackal_barn_moppo/2026-11-24_17-35-47/model_3499.pt`
- HLP: `rl_nav/logs/rsl_rl/jackal_barn_hlp/2026-11-24_19-51-56/model_1499.pt`
- PPO: `rl_nav/logs/rsl_rl/jackal_barn_ppo/2026-11-24_21-29-41/model_3499.pt`

**Avaliação.** 10 execuções por mundo, 500 episódios por linha. Arquivos em `rl_nav/logs/barn_eval/previa_seed1_*`.

| Política | Sucesso | Colisão | Timeout | T_APPLR | Jerk lin. | Jerk ang. | Folga < 10 cm |
|---|---|---|---|---|---|---|---|
| AMOR-Nav (HLP + LLP) | 33,0% | 47,2% | 19,8% | 50,4 s | 40,7 | 99,6 | 8,9% |
| MOPPO w = (1/3, 1/3, 1/3) | 31,4% | 50,6% | 18,0% | 51,4 s | 40,9 | 99,8 | 10,9% |
| MOPPO w = (0, 1, 0), só segurança | 29,6% | 48,8% | 21,6% | 52,5 s | 40,5 | 97,2 | 11,6% |
| MOPPO w = (1, 0, 0), só velocidade | 32,0% | 50,0% | 18,0% | 51,0 s | 40,4 | 97,4 | 10,7% |
| PPO mono-objetivo | 31,0% | 42,6% | 26,4% | 51,4 s | 23,9 | 66,3 | 11,4% |

**HLP.** Peso de segurança médio de 0,76 em trecho estreito e de 0,37 em área aberta. Correlação de Spearman entre o peso de segurança e a folga: ρ = −0,45.

**Diagnóstico.**
- Os vértices de w dão o mesmo comportamento: a LLP ignora w. Por isso a interpretabilidade da HLP é só aparente.
- Três causas encontradas no código:
  1. `MOPPO.process_env_step` lia `RewardManager._step_reward`, que no Isaac Lab é o termo sem o fator dt (`reward_manager.py:154`). A recompensa vetorial ficava 1/dt = 25 vezes maior que a do PPO, e a perda do crítico ia a 25–48 mil.
  2. Progresso, chegada, colisão e o termo de sobrevivência estavam nos três objetivos. Os termos que diferenciam os objetivos eram cerca de 20 vezes menores, então A·w quase não dependia de w.
  3. As escalas por episódio eram muito diferentes entre si: progresso cerca de +1,9, segurança cerca de −0,1 e suavidade cerca de −0,08. O AMOR (Alegre et al., SIGGRAPH 2025, Sec. 5) aponta que somar magnitudes tão diferentes com pesos lineares condiciona mal o problema.

## Rodada v2: iniciada em 2026-11-24, 23h50, seed 1

**Mudanças** (com testes em `rl_nav/tests/test_moppo.py`):
1. A recompensa vetorial passa a ser multiplicada por `step_dt`. Assim, a soma dos objetivos é igual à recompensa escalar do PPO.
2. Objetivos disjuntos. A penalidade de falha continua nos três, para que nenhum w torne a colisão vantajosa. É o papel do bônus de sobrevivência comum a todos os objetivos no AMOR (Sec. 5).

   | Objetivo | Termos |
   |---|---|
   | Progresso | `progress`, `forward_vel`, `target_reached`, `heading_penalty`, `alive`, `collision_penalty` |
   | Segurança | `safety_penalty`, `speed_near_obstacle_penalty`, `collision_penalty` |
   | Suavidade | `action_rate`, `spin_penalty`, `collision_penalty` |

3. `normalize_objective_rewards`: cada objetivo é dividido pelo desvio padrão corrente do seu retorno descontado. É o reward scaling do PPO (Engstrom et al., ICLR 2020; Andrychowicz et al., ICLR 2021), aplicado por componente. É uma adaptação própria para fazer o papel da escala prévia por objetivo do AMOR.

**Smoke test.** Com 15 iterações, a perda do crítico ficou em 0,1, contra cerca de 25 mil na v1.

**Pipeline.** O script está em `scratchpad/run_noturno.sh`, e a saída vai para `rl_nav/logs/barn_eval/v2_seed1_<data>/`. Sequência:
1. Treino da LLP e da HLP.
2. Vértices com 10 execuções por mundo.
3. HLP, w balanceado e PPO com 40 execuções por mundo.

O PPO da v1 é reaproveitado, porque o caminho de recompensa dele (`_reward_buf`) já estava correto.

**Critério de aceite.** Com w = (0, 1, 0), a folga tem que ser maior e a velocidade menor do que com w = (1, 0, 0).

**Resultados** (concluído em 2026-11-25 às 02h52).

Checkpoints:
- LLP: `rl_nav/logs/rsl_rl/jackal_barn_moppo/2026-11-24_23-51-18/model_3499.pt`
- HLP: `rl_nav/logs/rsl_rl/jackal_barn_hlp/2026-11-25_01-12-03/model_1499.pt`

Avaliações em `rl_nav/logs/barn_eval/v2_seed1_2026-11-24_23-51-14/`:

| Política | Execuções/mundo | Sucesso | Colisão | Timeout | T_APPLR | Jerk lin. | Folga < 10 cm |
|---|---|---|---|---|---|---|---|
| w = (1, 0, 0), velocidade | 10 | 15,8% | 20,2% | 64,0% | 61,0 s | 25,9 | 12,2% |
| w = (0, 1, 0), segurança | 10 | 0% | 0% | 100% | 70,0 s | 13,5 | 0% |
| w = (0, 0, 1), suavidade | 10 | 0% | 0% | 100% | 70,0 s | 14,2 | 0% |
| w = (1/3, 1/3, 1/3) | 40 | 6,0% | 1,1% | 92,9% | 66,6 s | 18,1 | 1,8% |
| AMOR-Nav (HLP + LLP) | 40 | 0% | 0% | 100% | 70,0 s | 14,2 | 0% |
| PPO (checkpoint da v1) | 40 | 28,8% | 43,8% | 27,5% | 52,7 s | 24,0 | 10,9% |

No treino, a LLP terminou com cerca de 9% de chegada, 87% de timeout e desvio padrão da ação em 0,10 (contra 0,38 na v1).

**Diagnóstico.**
- O critério de aceite passou só em parte. A LLP agora responde a w, mas de forma degenerada: com segurança ou suavidade, ela fica parada.
- Com objetivos disjuntos, parar é ótimo para dois dos três objetivos, porque não há penalidade de folga nem de jerk. Como w ~ Dirichlet quase sempre dá peso relevante a esses dois, a política aprende a ficar parada na maior parte do simplex.
- A HLP aprendeu a explorar isso: escolhe w que mantém o robô parado e nunca colide.
- A recompensa da HLP está coerente:
  - o +1,6 por episódio é a constante telescópica do shaping, igual à distância inicial, que não altera a política ótima (Ng et al., 1999);
  - sucesso vale até +0,5, e colisão ou timeout valem −2.
- Lição: no AMOR, todos os objetivos exigem cumprir a tarefa (rastrear o movimento) e o bônus de sobrevivência está em todos. Na navegação, a tarefa precisa estar em todos os objetivos.

## Rodada v3: iniciada em 2026-11-25, 03h05, seed 1

**Mudanças** em relação à v2, que mantêm a correção do dt:
1. Termos da tarefa (`progress`, `target_reached`, `heading_penalty`, `alive`, `collision_penalty`) com escala 1 nos três objetivos, como o bônus de sobrevivência do AMOR. Assim, nenhuma preferência torna parar vantajoso.
2. Termos diferenciais exclusivos de cada objetivo, com uma escala prévia fixa (AMOR, Sec. 5, "prior scaling"):

   | Objetivo | Termos diferenciais | Escala |
   |---|---|---|
   | Velocidade | `forward_vel` | 9,5 |
   | Segurança | `safety_penalty`, `speed_near_obstacle_penalty` | 13,7 |
   | Suavidade | `action_rate`, `spin_penalty` | 22,0 |

   Cada escala é a magnitude média por episódio da tarefa (+1,45) dividida pela do termo, medidas nas iterações 3000–3499 da LLP v1 (TensorBoard): forward_vel +0,154; segurança −0,106; suavidade −0,066. Com isso, no vértice de cada objetivo o termo diferencial pesa o mesmo que a tarefa. A regra de igualar magnitudes é uma escolha própria. O AMOR diz que usa escalas prévias, mas não diz como foram calculadas.
3. Removida a normalização corrente por objetivo da v2, que ficou sem uso.

**Smoke test.** Com 15 iterações, a perda do crítico ficou em 32 e o desvio padrão da ação em 0,57. Sem erros.

**Pipeline.** O script está em `rl_nav/logs/pipeline_logs/run_v3.sh` e o log em `run_v3.log`. A saída vai para `rl_nav/logs/barn_eval/v3_seed1_<data>/`.

**Critérios de aceite.**
- Os vértices diferem entre si: w de segurança dá mais folga e menos velocidade do que w de velocidade, e w de suavidade dá menos jerk.
- Nenhum vértice congela: sucesso acima de 0 e timeout abaixo de 90%.

**Resultados** (concluído em 2026-11-25 às 06h06).

Checkpoints:
- LLP: `rl_nav/logs/rsl_rl/jackal_barn_moppo/2026-11-25_02-55-45/model_3499.pt`
- HLP: `rl_nav/logs/rsl_rl/jackal_barn_hlp/2026-11-25_04-20-20/model_1499.pt`

Avaliações em `rl_nav/logs/barn_eval/v3_seed1_2026-11-25_02-55-41/`:

| Política | Execuções/mundo | Sucesso | Colisão | Timeout | T_APPLR | t sucesso | Jerk lin. | Jerk ang. | Folga < 10 cm |
|---|---|---|---|---|---|---|---|---|---|
| w = (1, 0, 0), velocidade | 10 | 36,2% | 47,4% | 16,4% | 48,9 s | 11,8 s | 30,8 | 76,5 | 13,1% |
| w = (0, 1, 0), segurança | 10 | 29,6% | **13,6%** | 56,8% | 53,2 s | 13,3 s | 22,4 | 51,3 | **4,1%** |
| w = (0, 0, 1), suavidade | 10 | 36,6% | 44,0% | 19,4% | 49,1 s | 12,9 s | 29,8 | 69,0 | 14,6% |
| w = (1/3, 1/3, 1/3) | 40 | **36,0%** | 40,2% | 23,8% | **49,4 s** | 12,9 s | 29,2 | 69,0 | 12,2% |
| AMOR-Nav (HLP + LLP) | 40 | 32,8% | **15,2%** | 52,0% | 51,3 s | 12,9 s | **22,9** | **55,4** | **4,7%** |
| PPO (checkpoint da v1) | 40 | 30,1% | 43,2% | 26,6% | 51,9 s | 10,0 s | 24,3 | 65,8 | 10,7% |

Com 2000 episódios, a margem de erro do sucesso é de cerca de ±2 pontos percentuais. Com 500, é de cerca de ±4.

**HLP.** Sucesso por dificuldade (fácil / médio / difícil): 60% / 19% / 23%. Correlação de Spearman entre o peso de segurança e a folga: ρ = −0,52 (p < 0,001). Pesos médios (velocidade, segurança, suavidade) por folga:

| Folga | w velocidade | w segurança | w suavidade |
|---|---|---|---|
| Estreita | 0,08 | 0,84 | 0,09 |
| Média | 0,17 | 0,71 | 0,12 |
| Aberta | 0,22 | 0,42 | 0,35 |

**Diagnóstico.**
- **O eixo velocidade × segurança funciona.** Com w de segurança, a colisão cai de 47% para 14%, o tempo com folga abaixo de 10 cm cai de 13% para 4%, o jerk cai e o robô fica mais lento. É a fronteira de Pareto esperada.
- **O eixo de suavidade não funciona.** O vértice (0, 0, 1) tem o mesmo jerk do balanceado. Análise dos passos da HLP v3 (`barn_steps.csv`):
  - O jerk medido tem cauda pesada: mediana de 1,5 m/s³, p90 de 24 e p99 de 91.
  - No p99, a aceleração angular medida chega a 5,2 rad/s², o dobro do limite comandado de 2,5. Esses picos vêm da física (contato, derrapagem com atrito randomizado, impactos), não do comando.
  - O RMS é dominado por esses picos, e os termos de suavidade (`action_rate` e `spin_penalty`) não os controlam. A métrica mede algo que a política de suavidade só influencia em parte.
  - Pendente de decisão com o usuário: reportar também o jerk do comando (saída do limitador), que é o que a política controla, ou usar uma estatística robusta (mediana ou p90), mantendo o RMS medido como métrica física.
- **A HLP é interpretável e agora tem efeito real:**
  - segurança alta em trechos estreitos e mais velocidade e suavidade em área aberta;
  - colisão de 15%, contra 40% do w balanceado e 43% do PPO;
  - jerk e tempo encostado em obstáculo bem menores.
- **Mas a HLP troca colisão por timeout** (52%), e o sucesso dela (33%) fica abaixo do w balanceado (36%).
- **Causa provável:** o horizonte da HLP. Ela decide a cada 0,2 s, e o episódio tem 50 s (250 passos). Com γ = 0,99, a penalidade de timeout no fim chega descontada por 0,99²⁵⁰ ≈ 0,08, enquanto a de colisão é imediata.
- **O MOPPO balanceado supera o PPO** em sucesso (36% contra 30%) e em T_APPLR, com o mesmo número de amostras.

## Rodada v4: iniciada em 2026-11-25, 06h15, seed 1

**Mudança.** O γ da HLP passa de 0,99 para 0,996, para que 1/(1−γ) = 250 passos cubra o episódio. É o mesmo critério usado para a LLP em `moppo_cfg.py`. O `potential_shaping_gamma` acompanha, como exige Ng et al. (1999). Teste: `test_hlp_discount_horizon_covers_episode`.

A LLP é a da v3, sem retreino. Script em `rl_nav/logs/pipeline_logs/run_v4.sh`.

**Critério de aceite.** O timeout da HLP cai mantendo a colisão bem abaixo da do w balanceado, e o sucesso fica no nível do w balanceado ou acima.

**Resultados.** Avaliação em `rl_nav/logs/barn_eval/v4_seed1_2026-11-25_06-07-52`, com 40 execuções por mundo. Checkpoint da HLP: `jackal_barn_hlp/2026-11-25_06-07-55/model_1499.pt`.

| HLP | Sucesso | Colisão | Timeout | T_APPLR (s) | Jerk lin. | Folga < 10 cm | ρ(w₁, folga) |
|---|---|---|---|---|---|---|---|
| v3 (γ = 0,99) | 32,8% | 15,2% | 52,0% | – | 22,9 | 4,7% | −0,52 |
| v4 (γ = 0,996) | 28,8% | 25,8% | 45,4% | 53,5 | 25,5 | 6,1% | +0,13 |

Na v4, o w médio por tercil de folga foi:
- estreito: w = (0,66; 0,12; 0,22);
- médio: w = (0,75; 0,13; 0,12);
- aberto: w = (0,87; 0,02; 0,11).

Por tercil de dificuldade, o sucesso foi 60% nos fáceis, 19% nos médios e 13% nos difíceis.

**Critério de aceite: não atendido.**
- O timeout caiu 7 pontos, mas a colisão subiu 11.
- O sucesso caiu 4 pontos.
- A interpretabilidade se perdeu: a HLP passou a pôr quase todo o peso em velocidade em qualquer contexto, e w₁ deixou de acompanhar a folga.

**Diagnóstico.** No treino, a v4 terminou com 52% de timeout e 15,5% de colisão, praticamente igual à v3 (49% e 14,5%). O γ maior, portanto, não mudou o comportamento estocástico de treino; mudou a política determinística avaliada.
- A HLP emite logits e o ambiente aplica softmax (`HLPPreferenceAction`), com desvio padrão final de cerca de 0,7 nos logits.
- Por isso a média dos w amostrados no treino difere do w da ação média usada na avaliação. A política determinística da v4 é mais extrema, puxada para velocidade.
- A hipótese de que o desconto escondia o timeout não se confirmou como causa principal.

**Decisão pendente com o usuário:**
- **(a) Voltar a HLP para γ = 0,99,** para que o código reproduza a v3, o melhor resultado medido.
- **(b) Manter 0,996** e investigar o descasamento entre treino e avaliação da HLP, por exemplo avaliando também com a política estocástica ou reduzindo o desvio padrão no fim do treino.

O código continua com 0,996.

## LLP v3, seed 2: iniciada em 2026-11-25, 07h35

Mesma configuração da LLP v3, porque o protocolo exige 3 seeds e a LLP não depende do γ da HLP. O script está em `rl_nav/logs/pipeline_logs/run_llp_seed2.sh` e o resumo vai para `rl_nav/logs/extended_training/v3_llp_seed2_*.json`. A HLP e a avaliação da seed 2 ficam para depois da decisão acima.

Concluída às 08h52 (3500 iterações, 83 min). Checkpoint: `jackal_barn_moppo/2026-11-25_07-28-59/model_3499.pt`.

## Decisão sobre a v4 e seed 2 completa: 2026-11-25

O usuário escolheu a opção (a).
- A HLP volta para γ = 0,99 (`hlp_ppo_cfg.py` e `potential_shaping_gamma`), e o código reproduz a v3.
- O teste do horizonte foi removido. O teste que exige γ do shaping igual ao γ da HLP continua.
- A suíte completa passou: 72 testes.

A seed 2 roda em `rl_nav/logs/pipeline_logs/run_seed2.sh` e grava em `rl_nav/logs/barn_eval/v3_seed2_*`. São três etapas:
1. treino da HLP sobre a LLP seed 2;
2. vértices de w, com 10 execuções por mundo;
3. HLP e w balanceado, com 40 execuções por mundo.

O PPO da seed 2 ainda não foi treinado.

## Rodada v5: iniciada em 2026-11-25, por volta das 10h30, seed 1

**Problema encontrado.** A recompensa da HLP tratava o tempo esgotado de dois jeitos ao mesmo tempo:
- Como fim de episódio, com penalidade de −2 e Φ = 0 no shaping.
- Como truncamento. Como `is_finite_horizon` é `False` por padrão, o wrapper do RSL-RL no Isaac Lab envia `time_outs`, e o PPO soma γ·V(s) a essa recompensa.

Resultado: o tempo esgotado custava menos que a colisão. Pode explicar parte dos 52% de timeout da HLP v3, mas isso não está provado.

**Mudança.** `is_finite_horizon = True` em `JackalBarnHLPEnvCfg`: no BARN, estourar os 50 s é uma falha que encerra a tentativa. Teste: `test_hlp_timeout_is_terminal_for_ppo`, que falha sem a correção. A LLP é a da v3 seed 1, sem retreino. Script em `rl_nav/logs/pipeline_logs/run_v5.sh`.

**Expectativa, sem garantia:** menos timeout e provavelmente mais colisão. Sucesso entre o da HLP v3 (32,8%) e o do w balanceado (36%).

**Critério de aceite:**
- Sucesso maior ou igual ao da HLP v3.
- Colisão bem abaixo da do w balanceado (40%).
- Interpretabilidade preservada: ρ(w₁, folga) negativo.

**Resultados.** A preencher.

## Seed 2 (configuração v3): concluída em 2026-11-25, 10h32

Avaliação em `rl_nav/logs/barn_eval/v3_seed2_2026-11-25_08-55-05`. HLP e w balanceado com 40 execuções por mundo; vértices com 10.

| Política | Sucesso | Colisão | Timeout |
|---|---|---|---|
| HLP | 43,0% | 18,0% | 39,1% |
| w balanceado | 45,0% | 24,2% | 30,8% |
| Vértice velocidade | 47,0% | 28,6% | 24,4% |
| Vértice segurança | 45,6% | 13,8% | 40,6% |
| Vértice suavidade | 44,6% | 31,8% | 23,6% |

- HLP: ρ(w₁, folga) = −0,42.
- A diferença em relação à seed 1 é de cerca de 10 pontos de sucesso, o que confirma a necessidade de 3 seeds.

## Diagnóstico: falhas sistemáticas por mundo (2026-11-25)

**Observação.** Na v3 seed 1 o resultado é bimodal: cada mundo dá cerca de 100% ou 0%. O mundo 0, o mais fácil do BARN, falha em 100% das tentativas nas três políticas. Pelo log por passo, o robô anda cerca de 2 m, para diante da primeira passagem e fica parado até o timeout.

**Geometria.** Calculei o gargalo do caminho de maior folga entre início e alvo, com cilindros e paredes do simulador. Em todos os 50 mundos de teste ele é de pelo menos 0,38 m por lado, maior que o raio circunscrito do Jackal (0,33 m). Todos os mundos de teste são transponíveis.

**Causa.** O planejador da meta local (`online_local_goal_in_robot_frame`) marca como letais só as células a até `inflation_radius_m = 0.14` m de um impacto do LiDAR. O Dijkstra então gera caminhos por frestas onde o centro do robô fica a 0,14 m do obstáculo, menos que a meia-largura do chassi (0,215 m).

Rodando o próprio planejador do projeto sobre o mapa completo de cada mundo:
- 44 mundos têm caminho com folga menor que 0,215 m: sucesso de 27% (w balanceado) e 24% (HLP);
- nos 6 restantes: sucesso de 100%.

Scripts em `scratchpad/diag/`, com cópias em `rl_nav/logs/pipeline_logs/`.

**Fontes oficiais:**
- ROS `costmap_2d` (wiki.ros.org/costmap_2d, seção Inflation): célula a menos do raio inscrito do robô significa colisão certa; acima dele, o custo decai exponencialmente até `inflation_radius`.
- Configuração oficial do Jackal (`jackal/jackal`, `jackal_navigation/params/costmap_common_params.yaml`): footprint 0,42 × 0,33 m, `footprint_padding: 0.1` (raio inscrito efetivo 0,265 m) e `inflation_radius: 0.30`.

**Teste em andamento.** A LLP v3 seed 1 é avaliada, com w balanceado e 10 execuções por mundo, com inflação de 0,14 (controle), 0,215 e 0,25 aplicada só na avaliação, sem retreino. Script em `rl_nav/logs/pipeline_logs/run_diag_inflacao.sh`.

**Resultado do teste de inflação** (só na avaliação, LLP v3 seed 1, w balanceado, 10 execuções por mundo; `logs/barn_eval/diag_inflacao_seed1_2026-11-25_10-35-06`):

| Inflação | Sucesso | Colisão | Timeout | Sucesso nos fáceis |
|---|---|---|---|---|
| 0,14 m | 36,2% | 42,4% | 21,4% | 61% |
| 0,215 m | 43,2% | 35,8% | 21,0% | 73% |
| 0,25 m | 45,0% | 29,8% | 25,2% | 73% |

Esse teste serve de diagnóstico, não para escolher o valor: escolher pelo teste seria ajustar no conjunto de teste. O valor final vem da fonte oficial.

## Rodada v6: iniciada em 2026-11-25, por volta das 10h55, seeds 1, 2 e 3 em paralelo

**Mudanças:**
- **Planejador:** `inflation_radius_m` passa de 0,14 para `JACKAL_NAV_INSCRIBED_RADIUS_M = 0.265`, o raio inscrito do footprint oficial do Jackal (0,165 + 0,1 de padding). Teste: `test_planner_does_not_route_through_gap_narrower_than_robot`. Confirmei à parte que com 0,14 o caminho passava pela fresta de 0,40 m.
- **HLP:** timeout terminal (`is_finite_horizon`), da v5.
- A v5 foi interrompida, porque o planejador corrigido invalida a comparação.

**O que é retreinado:** LLP, HLP e PPO nas três seeds, porque a observação mudou. Script `rl_nav/logs/pipeline_logs/run_v6_seed.sh <seed>`, com `run_name` `v6_s<seed>` para que as seeds paralelas não confundam os diretórios. Saída em `rl_nav/logs/barn_eval/v6_seed<seed>/`.

**Prazo:** tudo pronto até as 22h de 2026-11-25.

**Orçamento reduzido, decidido com o usuário.**
- **Por que reduzir:** as 3 seeds completas (LLP e PPO com 3500 iterações, HLP com 1500) somavam cerca de 13 h de GPU. Rodar em paralelo não ajuda: uma LLP sozinha faz 1,33 s/iteração, três juntas fazem cerca de 4,3 s cada, e a vazão total fica igual ou menor.
- **Novo orçamento:** LLP e PPO com 2500 iterações, HLP com 1000, o mesmo para todos os métodos.
- **Justificativa:** nas curvas da v3 o sucesso de treino estabiliza em cerca de 1000–1500 iterações (LLP), 500 (PPO) e 500 (HLP).
- **Currículo:** `CURRICULUM_STEPS` passa de 112 000 para 80 000, para continuar sendo metade do treino.
- **Execução:** as seeds rodam em sequência via `run_v6.sh`. A primeira tentativa paralela foi abortada e os diretórios parciais foram apagados.

**O que aconteceu na execução.**
- **Atraso:** um Gazebo com rviz2 ficou aberto na mesma máquina das 12h46 até cerca de 18h30. A HLP passou de ~3,5 para ~9,7 s por iteração e o PPO para ~4,4 s, e a seed 1 só terminou às 18h45.
- **Seeds 2 e 3:** não cabiam no prazo. A seed 2 foi iniciada em versão reduzida e depois interrompida, por decisão do usuário, para priorizar a HLP. Ficou tudo em uma seed.

**Resultados da seed 1** (`rl_nav/logs/barn_eval/v6_seed1/`; 40 execuções por mundo, exceto nos vértices, que têm 10):

| Política | Sucesso | Colisão | Timeout | T_APPLR (s) | S_BARN |
|---|---|---|---|---|---|
| HLP | 50,2% | 35,0% | 14,8% | 40,9 | 0,233 |
| w balanceado | 52,6% | 32,3% | 15,1% | 39,6 | 0,242 |
| Vértice velocidade | 53,8% | 35,6% | 10,6% | 38,8 | 0,250 |
| Vértice segurança | 46,4% | 28,4% | 25,2% | 43,2 | 0,212 |
| Vértice suavidade | 47,6% | 37,8% | 14,6% | 42,0 | 0,228 |
| PPO | 10,4% | 49,4% | 40,3% | 64,1 | 0,045 |

**Planejador.** Comparado com a v3 seed 2 (43–47% de sucesso e até 40% de timeout), o sucesso subiu e o timeout caiu: o robô deixou de parar diante de frestas. Em troca, a colisão subiu.

**LLP contra PPO.** Com o mesmo orçamento, a LLP tem cerca de 5 vezes o sucesso do PPO.

**HLP contra w balanceado.** A diferença média por mundo é −2,4 ± 1,7 pp (erro padrão, 50 mundos). A HLP fica abaixo do balanceado em 7 mundos e acima em 2, por mais de 10 pp. Não há ganho mensurável.

Sucesso por tercil de dificuldade:

| Tercil | HLP | w balanceado |
|---|---|---|
| Fácil | 70,5% | 69,7% |
| Médio | 45,0% | 47,8% |
| Difícil | 37,8% | 42,6% |

**Margem para a HLP.**
- O resultado por mundo é quase determinístico: com a HLP, 17 mundos falham sempre e 16 têm sempre sucesso.
- Escolher o melhor w fixo para cada mundo daria 58,6%. É um valor otimista, porque os vértices têm só 10 execuções por mundo.

**Comportamento de w.** Peso médio de segurança (w₁) por faixa de folga:

| Folga | w₁ |
|---|---|
| < 0,10 m | 0,14 |
| 0,10–0,20 m | 0,19 |
| 0,20–0,40 m | 0,36 |
| > 0,40 m | 0,35 |

A HLP reduz a segurança em passagens estreitas, o contrário da hipótese do projeto.

**Curvas de treino** (só do treino, sem olhar o teste):
- **LLP:** a colisão continua caindo depois que o currículo termina (0,39 na iteração 1250, 0,25 na 2500); não saturou.
- **PPO:** estável a partir de ~1250 iterações.
- **HLP:** recompensa plana do início ao fim (1,02–1,14).

## Experimento HLP sem EMA: iniciado em 2026-11-25, 18h50, sobre a LLP v6 seed 1

**Hipótese.** O w aplicado era uma média móvel exponencial (`ema_alpha = 0.40`) do w emitido pela HLP. Esse filtro não tem fonte no AMOR. Com ele, cada decisão pesa só 40% e chega atrasada, o que enfraquece a reação ao contexto e a atribuição de crédito no PPO.

**Variantes**, cada uma com 300 iterações (a curva da HLP v6 já estava plana nesse ponto) e avaliação com o protocolo da v6:
- **A:** `ema_alpha = 1.0`, ou seja, sem filtro.
- **B:** sem filtro e com `init_std = 1.0`, o padrão do RSL-RL, no lugar de 0,6, para explorar w mais extremos.

Script em `rl_nav/logs/pipeline_logs/run_hlp_exp.sh`. Saída em `rl_nav/logs/barn_eval/hlp_exp/`.

**Critério:** sucesso acima do w balanceado (52,6%) e w₁ crescendo nas passagens estreitas.

**Resultados** (`rl_nav/logs/barn_eval/hlp_exp/`; 40 execuções por mundo; diferença por mundo contra o w balanceado da v6, 52,6%, com erro padrão):

| HLP | Sucesso | Colisão | Timeout | T_APPLR (s) | S_BARN | vs. balanceado |
|---|---|---|---|---|---|---|
| v6 (EMA 0,40, 1000 it.) | 50,2% | 35,0% | 14,8% | 40,9 | 0,233 | −2,4 ± 1,7 pp |
| A: sem EMA (300 it.) | 53,8% | 33,2% | 13,0% | 39,2 | 0,243 | +1,3 ± 2,2 pp |
| B: sem EMA, init_std 1,0 (300 it.) | 50,2% | 33,4% | 16,4% | 41,2 | 0,228 | −2,3 ± 1,9 pp |

Peso de segurança w₁ por faixa de folga (< 0,10 / 0,10–0,20 / 0,20–0,40 / > 0,40 m):

| HLP | w₁ por faixa |
|---|---|
| v6 | 0,14 / 0,19 / 0,36 / 0,35 |
| A | 0,18 / 0,22 / 0,28 / 0,40 |
| B | 0,24 / 0,28 / 0,39 / 0,37 |

**Leitura.**
- **Variante A:** é a melhor combinação LLP + HLP até agora. Fica 3,6 pp acima da HLP com EMA, com um terço das iterações.
- **Contra o w fixo:** a vantagem sobre o w balanceado está dentro do ruído. Ainda não há ganho demonstrado.
- **Variante B:** mais exploração inicial não ajudou.
- **Comportamento de w:** em nenhuma variante w₁ sobe nas passagens estreitas. A hipótese "segurança em trechos estreitos" segue sem sustentação.

**Decisão.** `ema_alpha` passa a 1,0 por padrão. A ação volta a ser só o softmax dos logits, como no AMOR, e sai um filtro sem fonte.

## Diagnóstico: por que a HLP não tem o efeito esperado (2026-11-25, noite)

Base: LLP v6 seed 1, HLP sem EMA (variante A), logs por passo da avaliação. Referência conferida: Alegre et al., AMOR, SIGGRAPH CP'25, Sec. 6 e 7.3 (PDF em `docs/`).

**1. O que o AMOR promete.**
- A HLP é treinada com uma recompensa própria de alto nível (no artigo, um discriminador). Os pesos escolhidos mostram qual combinação de objetivos maximiza essa recompensa ("Reward Interpretability"). Nada garante que sigam a intuição do projetista: "segurança alta em trechos estreitos" é hipótese nossa.
- O ganho reportado da HLP sobre pesos uniformes é modesto: erro médio de pose de 10,02 para 9,55 graus (Tab. 2).
- No AMOR, HLP e LLP rodam a 50 Hz. Aqui a HLP roda a 5 Hz e a LLP a 25 Hz.

**2. Na LLP atual, w₁ alto faz parar, não passar com cuidado.**

Vértice de segurança contra vértice de velocidade, por tercil (10 execuções por mundo):

| Tercil | Timeout (seg. / vel.) | Colisão (seg. / vel.) |
|---|---|---|
| Médio | 34% / 2% | 30% / 49% |
| Difícil | 19% / 14% | 45% / 41% |

O termo `action_conditioned_safety_penalty` penaliza ações que aproximam o robô de um obstáculo e nunca penaliza ficar parado. No BARN a aproximação é inevitável, então maximizar esse objetivo é não entrar na fresta. O termo e suas constantes não têm fonte direta.

**3. A HLP usa w₁ de forma coerente com isso.**
- O robô fica parado (v ≤ 0,05 m/s) em 40% dos passos.
- Passos parados em área aberta coincidem com w₁ alto (0,48).
- Em movimento, w₁ médio é 0,23 com folga abaixo de 0,10 m e 0,39 acima de 0,40 m.
- A correlação "w₁ × folga" usada antes misturava passos travados e em movimento.

**4. Impasses que nenhum w resolve.**
- Nos últimos 5 s dos timeouts, o robô está parado (v = 0,00) a 0,08 m do obstáculo, com w₁ = 0,14. Sem ré e sem recuperação, nenhum w o tira dali.
- No último segundo antes das colisões, w₀ = 0,69.

**5. O treino da HLP quase não extrai ganho.** A HLP com uma única atualização de PPO (`model_0.pt`) foi avaliada com o mesmo protocolo (`rl_nav/logs/barn_eval/hlp_diag/hlpA_model0`):

| HLP | Sucesso | Colisão | Timeout | vs. balanceado | w médio |
|---|---|---|---|---|---|
| 1 atualização | 52,6% | 35,2% | 12,1% | +0,0 ± 1,6 pp | (0,25; 0,26; 0,49) |
| 300 iterações | 53,8% | 33,2% | 13,0% | +1,3 ± 2,2 pp | (0,41; 0,31; 0,28) |

O treino muda bastante o w escolhido, mas quase não muda o desfecho. Só em 18 dos 50 mundos a escolha de w fixo muda o sucesso em 30 pp ou mais.

**Conclusão.** A limitação está na LLP: o objetivo de segurança não produz o comportamento "passar devagar e com folga", e os impasses não têm saída. Com isso, a escolha de w pouco altera o desfecho, e a HLP não tem o que aprender.

**Próximos passos propostos:**
1. Redefinir o objetivo de segurança, com fonte, para que w₁ alto signifique reduzir a velocidade conforme a folga, em vez de evitar a aproximação.
2. Tratar os impasses (ré curta ou recuperação, com fonte).
3. Retreinar a LLP, medir a resposta a w (vértices e varredura de Pareto) e só então a HLP.
