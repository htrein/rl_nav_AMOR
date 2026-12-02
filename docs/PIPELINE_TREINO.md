# Pipeline de treino e avaliação da rodada final (3 seeds)

Este guia reproduz a rodada final do AMOR-Nav (2026-11-30 a 2026-12-01): LLP MOPPO, HLP e o baseline PPO, cada um com 3 seeds, avaliados nos 50 mundos de teste do BARN. Serve de roteiro para quem quiser alterar algo e retreinar mantendo a comparação válida.

- **Código de referência:** branch `refactor/consistencia-resultados`, commit `5ea4f99`.
- **Checkpoints prontos:** release [`final-3seeds`](https://github.com/htrein/rl_nav_AMOR/releases/tag/final-3seeds), com os 9 modelos, as configurações e as tabelas de resultado.
- **Por que cada decisão foi tomada:** `docs/DIARIO_TREINOS.md` (histórico das rodadas) e `docs/ATRIBUICAO_E_ORIGEM.md` (fonte de cada escolha).

## 1. Visão geral

Para cada seed (1, 2 e 3), nesta ordem:

| Etapa | O que faz | Tempo medido (por seed) |
|---|---|---|
| 1. Treino da LLP | MOPPO, 3500 iterações | ~1 h 36 min |
| 2. Avaliação da LLP | centro e 3 vértices do simplex (10 execuções por mundo) e centro com 40 execuções | ~20 min |
| 3. Treino da HLP | PPO sobre a LLP congelada da mesma seed, 600 iterações | ~36 min |
| 4. Avaliação da HLP | 40 execuções por mundo, com log por passo | ~12 min |
| 5. Treino do PPO | baseline mono-objetivo, 3500 iterações | ~1 h 37 min |
| 6. Avaliação do PPO | 40 execuções por mundo | ~10 min |

Uma seed leva cerca de 4 h 30 min, e as 3 seeds cerca de 13 h 30 min numa GPU. Depois vêm a varredura de preferências para a fronteira de Pareto (~50 min para as 3 seeds) e a agregação.

Rode as seeds **em sequência**. Dois treinos em paralelo na mesma GPU não aumentam a vazão total (rodada v6 do DIARIO).

## 2. Ambiente

```bash
git clone git@github.com:htrein/rl_nav_AMOR.git
cd rl_nav_AMOR
git checkout refactor/consistencia-resultados
./setup.sh          # ou, se o Isaac Lab ja estiver instalado: cd rl_nav && uv sync
cd rl_nav           # todos os comandos abaixo rodam daqui
```

- **`PYTHONPATH`:** uma instalação do ROS no sistema coloca pacotes próprios no `PYTHONPATH` e conflita com o ambiente do projeto. Os scripts da rodada final fazem `export PYTHONPATH=$PWD/src`, o que substitui o valor do sistema. Para comandos avulsos, use `env -u PYTHONPATH uv run ...`.
- **Testes:** antes de treinar, `env -u PYTHONPATH uv run pytest -q` deve passar (87 testes no commit `5ea4f99`).

## 3. Onde fica cada configuração

Todos os caminhos são relativos a `rl_nav/src/rl_nav/tasks/nav/`.

| O quê | Onde | Valor na rodada final |
|---|---|---|
| Termos e pesos de recompensa | `config/jackal/barn_env_cfg.py`, `BarnRewardsCfg` | ver ATRIBUICAO, Seções I e T |
| Divisão dos termos nos 3 objetivos e escalas | `config/jackal/agents/moppo_cfg.py`, `BARN_OBJECTIVE_TERM_MAPPING` | velocidade 9,5; segurança 13,7; suavidade 23 |
| Hiperparâmetros da LLP **e** do PPO | `config/jackal/agents/rsl_rl_ppo_cfg.py`, `JackalBarnPPORunnerCfg` | $\gamma = 0{,}995$, entropia 0,001, lr $10^{-3}$ adaptativo, vantagem normalizada por mini-batch, 64 passos por iteração, 3500 iterações |
| Parte multiobjetivo da LLP | `config/jackal/agents/moppo_cfg.py`, `JackalBarnMOPPORunnerCfg` | `use_ugpi_lcb = False`, `caps_temporal_coef = 0.0` (CAPS desligado) |
| Hiperparâmetros da HLP | `config/jackal/agents/hlp_ppo_cfg.py` | lr $3 \times 10^{-4}$ fixo, $\gamma = 0{,}99$, 32 decisões por iteração, MLP [256, 128] |
| Recompensa da HLP | `config/jackal/barn_hlp_env_cfg.py` e `barn_hlp_env.py` | custo de segurança com `HLP_SAFETY_COST_SCALE = 0.38` |
| Recompensa do PPO | `config/jackal/barn_env_cfg.py`, `JackalBarnPPOEnvCfg` | recompensa vetorial do MOPPO escalarizada com $w_i = 1/3$ |
| Currículo | `config/jackal/barn_env_cfg.py`, `CURRICULUM_STEPS` | 80 000 passos por ambiente, termina na iteração 1250 |
| Randomização | `config/jackal/barn_env_cfg.py`, `WHEEL_FRICTION_RANGE` e `PAYLOAD_MASS_RANGE_KG` | atrito 0,5 a 1,25; carga 0 a 5 kg |
| Mundos de teste | `barn_loader.py`, `BARN_TEST_WORLDS` | 50 mundos sorteados com `numpy.random.default_rng(0)` |

O `max_iterations` da HLP no arquivo é 1200, mas a rodada final passa `--max_iterations 600` na linha de comando.

## 4. Regras para a comparação continuar válida

1. **LLP e PPO usam a mesma receita.** O PPO herda `JackalBarnPPORunnerCfg.algorithm`, e o MOPPO só troca a classe do algoritmo e a parte multiobjetivo. O teste `test_ppo_baseline_shares_moppo_training_hyperparameters` (`tests/test_moppo.py`) falha se alguém mudar um e não o outro. Se mudar um hiperparâmetro, mude no bloco comum.
2. **Mudou a LLP, retreine a HLP.** A HLP é treinada sobre um checkpoint específico da LLP (`env.llp_checkpoint_path`) e não vale para outra LLP.
3. **Nada é escolhido nos mundos de teste.** Hiperparâmetros, escalas e ablações são decididos nos mundos de treino (`eval_barn.py --split train`), em treinos curtos (300 iterações nas ablações da rodada final). O teste só é rodado no fim, com o último checkpoint.
4. **Mesmo protocolo de avaliação:** `--split test --seed 1`, política determinística, último checkpoint (`model_3499.pt` da LLP e do PPO, `model_599.pt` da HLP), 40 execuções por mundo (10 na varredura de preferências fixas).
5. **3 seeds** (1, 2 e 3), reportando média ± desvio entre seeds.
6. **Documente.** Toda mudança relevante vai para o `DIARIO_TREINOS.md` (o que foi feito e o resultado) e para o `ATRIBUICAO_E_ORIGEM.md` (fonte, ou "própria"), conforme o `AGENTS.md`.

## 5. Passo a passo de uma seed

Os comandos abaixo usam a seed 1. Para as outras, troque `--seed 1`, `fin_s1` e `final_s1`. O `run_name` (`fin_s1`) vira sufixo da pasta do treino em `logs/rsl_rl/<experimento>/<data>_fin_s1/`, onde ficam `model_<iteracao>.pt` e `params/{env,agent}.yaml`.

```bash
export PYTHONPATH=$PWD/src
SEED=1
OUT=logs/barn_eval/final_s$SEED
mkdir -p $OUT
EVAL=".venv/bin/python scripts/tools/eval_barn.py --split test --num_envs 100 --seed 1"
```

A seed de **avaliação** é sempre 1, para todas as seeds de treino. Isso fixa os mesmos episódios de teste para todos os métodos.

### 5.1 Treino da LLP (MOPPO)

```bash
.venv/bin/isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128 --max_iterations 3500 --seed $SEED \
  agent.run_name=fin_s$SEED
```

- 128 ambientes × 64 passos × 3500 iterações = 28,7 milhões de passos.
- A cada episódio, $\mathbf{w}$ é sorteado de Dirichlet(1, 1, 1).
- O currículo começa com o terço mais fácil dos mundos de treino e libera os demais até a iteração 1250.
- Saída: `logs/rsl_rl/jackal_barn_moppo/<data>_fin_s1/model_3499.pt`.

Acompanhe com `env -u PYTHONPATH uv run tensorboard --logdir logs/rsl_rl/jackal_barn_moppo`.

### 5.2 Avaliação da LLP com preferências fixas

```bash
LLP=$(realpath $(ls -v logs/rsl_rl/jackal_barn_moppo/*_fin_s$SEED/model_*.pt | tail -1))

for p in "0.3333 0.3333 0.3334:balanceado" "1 0 0:velocidade" "0 1 0:seguranca" "0 0 1:suavidade"; do
  w=${p%%:*}; n=${p##*:}
  $EVAL --runs_per_world 10 --checkpoint $LLP --preference $w --output_dir $OUT/llp_$n > $OUT/llp_$n.log 2>&1
done

# Centro do simplex com o mesmo numero de execucoes do PPO e da HLP, para a tabela principal:
$EVAL --runs_per_world 40 --checkpoint $LLP --preference 0.3333 0.3333 0.3334 \
  --output_dir $OUT/llp_balanceado_40 > $OUT/llp_balanceado_40.log 2>&1
```

Cada pasta de saída tem `barn_summary.json` (médias), `barn_trials.csv` (um episódio por linha) e, com `--step_log`, `barn_steps.csv` (um passo de controle por linha).

### 5.3 Treino da HLP

```bash
.venv/bin/isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 64 --max_iterations 600 --seed $SEED \
  env.llp_checkpoint_path=$LLP agent.run_name=fin_s$SEED
```

- A LLP fica congelada. A HLP decide $\mathbf{w}$ a 5 Hz, uma decisão a cada 5 passos da LLP.
- O caminho da LLP é obrigatório. A rodada final passou o caminho absoluto (`realpath`).
- Saída: `logs/rsl_rl/jackal_barn_hlp/<data>_fin_s1/model_599.pt`.

### 5.4 Avaliação da HLP

```bash
HLP=$(realpath $(ls -v logs/rsl_rl/jackal_barn_hlp/*_fin_s$SEED/model_*.pt | tail -1))
$EVAL --runs_per_world 40 --task RLNav-Jackal-BARN-HLP-v0 --checkpoint $HLP --llp_checkpoint $LLP --step_log \
  --output_dir $OUT/hlp > $OUT/hlp.log 2>&1
```

O `--step_log` grava $\mathbf{w}_t$, velocidades e folga a cada passo, usados na análise de adaptação da HLP.

### 5.5 Treino do PPO

```bash
.venv/bin/isaaclab train --task RLNav-Jackal-BARN-v0 --num_envs 128 --max_iterations 3500 --seed $SEED \
  agent.run_name=fin_s$SEED
```

Mesmo ambiente, rede, currículo, orçamento e hiperparâmetros da LLP. A recompensa é a vetorial do MOPPO com pesos fixos $w_i = 1/3$. Saída: `logs/rsl_rl/jackal_barn_ppo/<data>_fin_s1/model_3499.pt`.

### 5.6 Avaliação do PPO

```bash
PPO=$(realpath $(ls -v logs/rsl_rl/jackal_barn_ppo/*_fin_s$SEED/model_*.pt | tail -1))
$EVAL --runs_per_world 40 --task RLNav-Jackal-BARN-v0 --checkpoint $PPO --output_dir $OUT/ppo > $OUT/ppo.log 2>&1
```

## 6. Script completo usado na rodada

Os scripts originais ficam em `logs/pipeline_logs/`, que não é versionado. Este é o conteúdo do `run_final_seed.sh`. Salve-o em `rl_nav/` e rode `./run_final_seed.sh 1`, depois `2` e `3`, ou as três em sequência:

```bash
for s in 1 2 3; do ./run_final_seed.sh $s || break; done > run_final.log 2>&1
```

```bash
#!/usr/bin/env bash
# Rodada final: LLP e PPO com 3500 iteracoes e os mesmos hiperparametros, HLP com 600 iteracoes.
# Avaliacao nos 50 mundos de teste, seed de avaliacao 1.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=$PWD/src
SEED=$1
TAG=fin_s${SEED}
OUT=logs/barn_eval/final_s${SEED}
mkdir -p $OUT
last() { realpath $(ls -v $(ls -d logs/rsl_rl/$1/*_${TAG} | tail -1)/model_*.pt | tail -1); }
EVAL=".venv/bin/python scripts/tools/eval_barn.py --split test --num_envs 100 --seed 1"

echo "[$(date +%H:%M)] LLP seed $SEED"
.venv/bin/isaaclab train --task RLNav-Jackal-BARN-MOPPO-v0 --num_envs 128 --max_iterations 3500 --seed $SEED \
  agent.run_name=$TAG || exit 1
LLP=$(last jackal_barn_moppo); echo "LLP=$LLP"
for p in "0.3333 0.3333 0.3334:balanceado" "1 0 0:velocidade" "0 1 0:seguranca" "0 0 1:suavidade"; do
  w=${p%%:*}; n=${p##*:}
  echo "[$(date +%H:%M)] LLP w=$n"
  $EVAL --runs_per_world 10 --checkpoint $LLP --preference $w --output_dir $OUT/llp_$n > $OUT/llp_$n.log 2>&1 || echo "falhou $n"
done
$EVAL --runs_per_world 40 --checkpoint $LLP --preference 0.3333 0.3333 0.3334 \
  --output_dir $OUT/llp_balanceado_40 > $OUT/llp_balanceado_40.log 2>&1 || echo "falhou bal40"

echo "[$(date +%H:%M)] HLP seed $SEED"
.venv/bin/isaaclab train --task RLNav-Jackal-BARN-HLP-v0 --num_envs 64 --max_iterations 600 --seed $SEED \
  env.llp_checkpoint_path=$LLP agent.run_name=$TAG || exit 1
HLP=$(last jackal_barn_hlp); echo "HLP=$HLP"
$EVAL --runs_per_world 40 --task RLNav-Jackal-BARN-HLP-v0 --checkpoint $HLP --llp_checkpoint $LLP --step_log \
  --output_dir $OUT/hlp > $OUT/hlp.log 2>&1 || echo "falhou hlp"

echo "[$(date +%H:%M)] PPO seed $SEED"
.venv/bin/isaaclab train --task RLNav-Jackal-BARN-v0 --num_envs 128 --max_iterations 3500 --seed $SEED \
  agent.run_name=$TAG || exit 1
PPO=$(last jackal_barn_ppo); echo "PPO=$PPO"
$EVAL --runs_per_world 40 --task RLNav-Jackal-BARN-v0 --checkpoint $PPO --output_dir $OUT/ppo > $OUT/ppo.log 2>&1 || echo "falhou ppo"
echo "[$(date +%H:%M)] fim seed $SEED"
```

As linhas `LLP=`, `HLP=` e `PPO=` do log registram qual checkpoint foi usado em cada seed. A varredura da Seção 7 lê esses caminhos.

Para interromper um treino em background, encontre o PID com `ps -eo pid,args | grep isaaclab | grep -v grep` e use `kill <PID>`. Evite `pkill -f <padrao>`: o padrão também casa com a linha de comando do próprio shell que o executa.

## 7. Fronteira de Pareto (varredura de preferências)

A Figura 3 do relatório usa uma grade de passo 1/3 no simplex: 10 preferências, das quais o centro e os 3 vértices já saem da Seção 5.2. As outras 6 vêm desta varredura (`run_pareto.sh`), com 10 execuções por mundo:

```bash
export PYTHONPATH=$PWD/src
for SEED in 1 2 3; do
  LLP=$(grep "^LLP=" run_final.log | grep "fin_s${SEED}/" | cut -d= -f2)
  OUT=logs/barn_eval/final_s${SEED}
  for w in "0.6667 0.3333 0" "0.6667 0 0.3333" "0.3333 0.6667 0" "0 0.6667 0.3333" "0.3333 0 0.6667" "0 0.3333 0.6667"; do
    n=llp_w_$(echo $w | tr ' .' '_p')
    .venv/bin/python scripts/tools/eval_barn.py --split test --num_envs 100 --seed 1 --runs_per_world 10 \
      --checkpoint $LLP --preference $w --output_dir $OUT/$n > $OUT/$n.log 2>&1
  done
done

# Figura (media das 3 seeds; pontos nao dominados destacados, X no peso uniforme):
env -u PYTHONPATH uv run python scripts/tools/plot_pareto_barn.py --output media/pareto_barn.pdf
```

## 8. Agregação dos resultados

```bash
env -u PYTHONPATH uv run python scripts/tools/aggregate_barn_results.py \
  logs/barn_eval/final_s{1,2,3}/{ppo,llp_balanceado_40,hlp,llp_velocidade,llp_seguranca,llp_suavidade} \
  --output logs/barn_results_final
```

Gera `logs/barn_results_final.csv` e `.md` (média e desvio por método) e `logs/barn_results_final_por_seed.csv` (uma linha por seed), com sucesso, colisão, timeout, $T_{\text{APPLR}}$, $S_{\text{BARN}}$, jerk, folga baixa e sucesso por tercil de dificuldade. Para a HLP, gera também a correlação de Spearman entre $w_{\text{seg}}$ e a folga e os pesos médios por tercil de folga, calculados só nos episódios de sucesso.

**Não passe `llp_balanceado` (10 execuções) junto com `llp_balanceado_40`.** O agregador agrupa as pastas pela preferência, e as duas seriam misturadas na mesma linha.

## 9. Testes estatísticos

As comparações do relatório usam o teste de Wilcoxon pareado por mundo: para cada método, a taxa de sucesso, colisão ou timeout (ou o jerk) de cada um dos 50 mundos é a média das 3 seeds, e os dois métodos são comparados com `scipy.stats.wilcoxon` sobre esses 50 pares. O critério da suavidade foi fixado antes da avaliação: redução de pelo menos 10% no jerk do vértice de velocidade para o de suavidade, com $p < 0{,}05$.

Esse cálculo ainda **não está em um script do repositório**: foi feito com um script avulso que lê os `barn_trials.csv` de `logs/barn_eval/final_s*/`. O procedimento é:

```python
import pandas as pd
from scipy.stats import wilcoxon

def per_world(method, column):
    trials = pd.concat(pd.read_csv(f"logs/barn_eval/final_s{s}/{method}/barn_trials.csv") for s in (1, 2, 3))
    return trials.groupby("world_idx")[column].mean()

print(wilcoxon(per_world("llp_balanceado_40", "success"), per_world("ppo", "success")).pvalue)
```

As colunas de `barn_trials.csv` incluem `success`, `collided`, `timeout`, `applr_time_s`, `nav_metric`, `rms_jerk_lin` e `rms_jerk_ang`.

## 10. Resultados de referência

Para conferir uma replicação (50 mundos de teste, média ± desvio entre 3 seeds):

| Política | Execuções por mundo | Sucesso | Colisão | Timeout |
|---|---|---|---|---|
| PPO | 40 | 52,6 ± 3,9% | 23,1 ± 1,6% | 24,4 ± 4,6% |
| LLP, $\mathbf{w}$ balanceado | 40 | 53,1 ± 4,0% | 26,3 ± 7,0% | 20,7 ± 3,1% |
| AMOR-Nav (LLP + HLP) | 40 | 51,2 ± 2,9% | 21,2 ± 7,3% | 27,6 ± 6,9% |
| LLP, $\mathbf{w} = (1, 0, 0)$ | 10 | 53,1 ± 6,9% | 34,7 ± 9,2% | 12,2 ± 2,4% |
| LLP, $\mathbf{w} = (0, 1, 0)$ | 10 | 46,8 ± 8,0% | 19,5 ± 4,5% | 33,7 ± 11,5% |
| LLP, $\mathbf{w} = (0, 0, 1)$ | 10 | 55,6 ± 2,6% | 26,2 ± 8,9% | 18,2 ± 6,8% |

Não verificamos se o treino na GPU é bit a bit determinístico. Espere números próximos, não necessariamente idênticos, numa nova rodada com as mesmas seeds. O desvio entre seeds chega a 9 pontos percentuais na colisão; diferenças menores que isso entre uma replicação e esta tabela não indicam erro.

## 11. Checklist para alterar algo e retreinar

1. Faça a mudança no lugar indicado na Seção 3. Se for hiperparâmetro de treino, mude no bloco comum de `JackalBarnPPORunnerCfg`, para valer para a LLP e o PPO.
2. Escreva ou atualize o teste correspondente e rode `env -u PYTHONPATH uv run pytest -q`.
3. Valide a ideia em treinos curtos (cerca de 300 iterações) avaliados com `--split train`, comparando com a configuração atual treinada da mesma forma.
4. Só então rode o pipeline completo das Seções 5 a 8, com as 3 seeds. Se a LLP mudou, a HLP e a varredura de Pareto precisam ser refeitas.
5. Registre a mudança e o resultado no `DIARIO_TREINOS.md`, a fonte no `ATRIBUICAO_E_ORIGEM.md`, e atualize o `README.md` (Seção 7) e o relatório se os números mudarem.
6. Commits seguem Conventional Commits (o hook em `.githooks/commit-msg` rejeita outros formatos). Checkpoints não entram no git: vão para uma release.
