#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Pipeline de Treinamento Estendido de RL Puro (LLP MOPPO + HLP AMOR) no BARN.
#
# Referencias Oficiais:
# - Xiao, X. et al., "APPLR: Adaptive Planner Parameter Learning from
#   Reinforcement", IEEE RA-L / ICRA 2021.
# - Alegre, L. N. et al., "AMOR: Adapting Multi-Objective Reinforcement Learning
#   for Character Animation and Locomotion", ACM TOG / SIGGRAPH 2025.
# - Perille, D. et al., "BARN: A Benchmark for Autonomous Robot Navigation",
#   IEEE SSRR 2020.
# ==============================================================================

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime


def resolve_latest_model(run_dir: str) -> str:
    """Retorna o caminho para o checkpoint com maior indice de iteracao no diretorio."""
    model_files = glob.glob(os.path.join(run_dir, "model_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"Nenhum checkpoint model_*.pt encontrado em: {run_dir}")

    def extract_iter(path: str) -> int:
        match = re.search(r"model_(\d+)\.pt$", path)
        return int(match.group(1)) if match else -1

    return max(model_files, key=extract_iter)


def find_newest_run_dir(base_dir: str, min_mtime: float) -> str:
    """Localiza o diretorio de run criado mais recentemente apos min_mtime."""
    candidates = []
    for entry in os.listdir(base_dir):
        full_path = os.path.join(base_dir, entry)
        if os.path.isdir(full_path):
            mtime = os.path.getmtime(full_path)
            if mtime >= min_mtime - 5.0:
                candidates.append((mtime, full_path))
    if not candidates:
        raise FileNotFoundError(f"Nenhum novo diretorio de execucao encontrado em: {base_dir}")
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def update_hlp_llp_checkpoint(config_file: str, new_llp_path: str) -> None:
    """Atualiza o caminho do checkpoint da LLP no arquivo de configuracao da HLP."""
    with open(config_file, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = r'llp_checkpoint_path:\s*str\s*=\s*"[^"]*"'
    replacement = f'llp_checkpoint_path: str = "{new_llp_path}"'

    if not re.search(pattern, content):
        raise ValueError(f"Padrao llp_checkpoint_path nao encontrado em: {config_file}")

    new_content = re.sub(pattern, replacement, content)
    with open(config_file, "w", encoding="utf-8") as f:
        f.write(new_content)
    print(f"[INFO] Configuracao da HLP atualizada: llp_checkpoint_path = {new_llp_path}")


def run_command_stream(cmd: list[str], cwd: str, env: dict[str, str]) -> int:
    """Executa comando com streaming em tempo real do stdout/stderr."""
    print(f"[EXEC] {' '.join(cmd)}")
    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in iter(process.stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
    process.stdout.close()
    return process.wait()


def main():
    parser = argparse.ArgumentParser(
        description="Treinamento estendido sequencial de RL Puro (LLP MOPPO + HLP AMOR) e avaliacao no BARN."
    )
    parser.add_argument("--llp-iterations", type=int, default=1500, help="Iteracoes adicionais para LLP MOPPO")
    parser.add_argument(
        "--llp-checkpoint",
        type=str,
        default="logs/rsl_rl/jackal_barn_moppo/2026-11-08_16-32-04/model_5497.pt",
        help="Checkpoint base da LLP para fine-tuning",
    )
    parser.add_argument("--llp-num-envs", type=int, default=128, help="Ambientes paralelos para treino da LLP")
    parser.add_argument("--hlp-iterations", type=int, default=1500, help="Iteracoes de treino para HLP AMOR")
    parser.add_argument(
        "--hlp-checkpoint",
        type=str,
        default="logs/rsl_rl/jackal_barn_hlp/2026-11-08_17-11-35/model_1998.pt",
        help="Checkpoint base da HLP para fine-tuning",
    )
    parser.add_argument("--hlp-num-envs", type=int, default=64, help="Ambientes paralelos para treino da HLP")
    parser.add_argument("--eval-num-envs", type=int, default=50, help="Ambientes paralelos para avaliacao")
    parser.add_argument("--skip-llp", action="store_true", help="Pula o treinamento da LLP")
    parser.add_argument("--skip-hlp", action="store_true", help="Pula o treinamento da HLP")
    parser.add_argument("--skip-eval", action="store_true", help="Pula a avaliacao final")
    parser.add_argument(
        "--output-summary",
        type=str,
        default="logs/extended_training/summary.json",
        help="Arquivo JSON para salvar o resumo do pipeline",
    )

    args = parser.parse_args()

    # Raiz do projeto rl_nav
    script_dir = os.path.dirname(os.path.abspath(__file__))
    rl_nav_root = os.path.abspath(os.path.join(script_dir, "..", ".."))

    subproc_env = os.environ.copy()
    subproc_env["PYTHONPATH"] = ""

    os.makedirs(os.path.dirname(os.path.abspath(args.output_summary)), exist_ok=True)
    summary_report = {
        "timestamp_start": datetime.now().isoformat(),
        "stages": {},
    }

    resolved_llp_model = args.llp_checkpoint
    hlp_cfg_file = os.path.join(
        rl_nav_root, "src", "rl_nav", "tasks", "nav", "config", "jackal", "barn_hlp_env_cfg.py"
    )

    # --------------------------------------------------------------------------
    # ESTAGIO 1: Treinamento Estendido da LLP (MOPPO)
    # --------------------------------------------------------------------------
    if not args.skip_llp:
        print("\n" + "=" * 80)
        print(f"[ESTAGIO 1/3] Treinamento Estendido da LLP MOPPO ({args.llp_iterations} iterações)")
        print(f"  -> Checkpoint base: {args.llp_checkpoint}")
        print(f"  -> Ambientes: {args.llp_num_envs}")
        print("=" * 80 + "\n")

        llp_base_log_dir = os.path.join(rl_nav_root, "logs", "rsl_rl", "jackal_barn_moppo")
        t0_llp = time.time()

        cmd_llp = [
            "uv",
            "run",
            "isaaclab",
            "train",
            "--task",
            "RLNav-Jackal-BARN-MOPPO-v0",
            "--num_envs",
            str(args.llp_num_envs),
            "--checkpoint",
            args.llp_checkpoint,
            "--max_iterations",
            str(args.llp_iterations),
        ]

        exit_code = run_command_stream(cmd_llp, cwd=rl_nav_root, env=subproc_env)
        if exit_code != 0:
            print(f"[ERRO] Treinamento da LLP falhou com codigo de saida: {exit_code}")
            sys.exit(exit_code)

        llp_run_dir = find_newest_run_dir(llp_base_log_dir, t0_llp)
        resolved_llp_model = resolve_latest_model(llp_run_dir)
        print(f"[SUCESSO] Treinamento da LLP concluido. Checkpoint: {resolved_llp_model}")

        summary_report["stages"]["llp"] = {
            "iterations": args.llp_iterations,
            "duration_s": round(time.time() - t0_llp, 2),
            "run_dir": llp_run_dir,
            "checkpoint": resolved_llp_model,
        }

        # Atualiza a referencia no arquivo barn_hlp_env_cfg.py
        update_hlp_llp_checkpoint(hlp_cfg_file, resolved_llp_model)
    else:
        print("[INFO] Estagio 1 (LLP) pulado por parametro CLI.")

    # --------------------------------------------------------------------------
    # ESTAGIO 2: Treinamento Estendido da HLP (AMOR)
    # --------------------------------------------------------------------------
    resolved_hlp_model = args.hlp_checkpoint
    if not args.skip_hlp:
        print("\n" + "=" * 80)
        print(f"[ESTAGIO 2/3] Treinamento Estendido da HLP AMOR ({args.hlp_iterations} iterações)")
        print(f"  -> Checkpoint base HLP: {args.hlp_checkpoint}")
        print(f"  -> LLP acoplada: {resolved_llp_model}")
        print(f"  -> Ambientes: {args.hlp_num_envs}")
        print("=" * 80 + "\n")

        hlp_base_log_dir = os.path.join(rl_nav_root, "logs", "rsl_rl", "jackal_barn_hlp")
        t0_hlp = time.time()

        cmd_hlp = [
            "uv",
            "run",
            "isaaclab",
            "train",
            "--task",
            "RLNav-Jackal-BARN-HLP-v0",
            "--num_envs",
            str(args.hlp_num_envs),
            "--checkpoint",
            args.hlp_checkpoint,
            "--max_iterations",
            str(args.hlp_iterations),
        ]

        exit_code = run_command_stream(cmd_hlp, cwd=rl_nav_root, env=subproc_env)
        if exit_code != 0:
            print(f"[ERRO] Treinamento da HLP falhou com codigo de saida: {exit_code}")
            sys.exit(exit_code)

        hlp_run_dir = find_newest_run_dir(hlp_base_log_dir, t0_hlp)
        resolved_hlp_model = resolve_latest_model(hlp_run_dir)
        print(f"[SUCESSO] Treinamento da HLP concluido. Checkpoint: {resolved_hlp_model}")

        summary_report["stages"]["hlp"] = {
            "iterations": args.hlp_iterations,
            "duration_s": round(time.time() - t0_hlp, 2),
            "run_dir": hlp_run_dir,
            "checkpoint": resolved_hlp_model,
        }
    else:
        print("[INFO] Estagio 2 (HLP) pulado por parametro CLI.")

    # --------------------------------------------------------------------------
    # ESTAGIO 3: Avaliacao Oficial no BARN (Mundos de Teste 250..299 e Mundo 200)
    # --------------------------------------------------------------------------
    if not args.skip_eval:
        print("\n" + "=" * 80)
        print(f"[ESTAGIO 3/3] Avaliacao Comparativa no Benchmark BARN")
        print(f"  -> Avaliando HLP: {resolved_hlp_model}")
        print("=" * 80 + "\n")

        # 1. 50 mundos de teste confinados (250..299)
        cmd_eval_test = [
            "uv",
            "run",
            "python",
            "scripts/tools/eval_barn.py",
            "--task",
            "RLNav-Jackal-BARN-HLP-v0",
            "--checkpoint",
            resolved_hlp_model,
            "--split",
            "test",
            "--num_envs",
            str(args.eval_num_envs),
        ]
        exit_code = run_command_stream(cmd_eval_test, cwd=rl_nav_root, env=subproc_env)
        if exit_code != 0:
            print(f"[AVISO] Avaliacao do split test retornou codigo {exit_code}")

        # 2. Mundo desafiador 200 (10 repetições)
        cmd_eval_200 = [
            "uv",
            "run",
            "python",
            "scripts/tools/eval_barn.py",
            "--task",
            "RLNav-Jackal-BARN-HLP-v0",
            "--checkpoint",
            resolved_hlp_model,
            "--world_start",
            "200",
            "--world_end",
            "201",
            "--runs_per_world",
            "10",
            "--num_envs",
            "10",
        ]
        exit_code = run_command_stream(cmd_eval_200, cwd=rl_nav_root, env=subproc_env)
        if exit_code != 0:
            print(f"[AVISO] Avaliacao do Mundo 200 retornou codigo {exit_code}")

    summary_report["timestamp_end"] = datetime.now().isoformat()
    with open(args.output_summary, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    print(f"\n[CONCLUIDO] Resumo geral salvo em: {args.output_summary}")


if __name__ == "__main__":
    main()
