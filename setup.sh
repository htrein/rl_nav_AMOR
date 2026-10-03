#!/usr/bin/env bash
# Script de instalacao e configuracao do ambiente AMOR-Nav (Isaac Lab + Husky)
set -e

echo "[1/5] Verificando pre-requisitos do sistema..."

# 1. Verifica GPU NVIDIA
if ! command -v nvidia-smi &> /dev/null; then
    echo "[ERRO] Placa de video NVIDIA ou driver nao detectado."
    echo "       Certifique-se de ter drivers NVIDIA instalados (versao >= 550)."
    exit 1
fi
echo "      GPU NVIDIA detectada:"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# 2. Instala uv se nao estiver presente
if ! command -v uv &> /dev/null; then
    echo "[INFO] Instalando gerenciador de pacotes uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
echo "      uv instalado: $(uv --version)"

# 3. Clona o repositorio oficial do IsaacLab na home se nao existir
cd "$HOME"
if [ ! -d "$HOME/IsaacLab" ]; then
    echo "[2/5] Clonando repositorio oficial do Isaac Lab..."
    git clone https://github.com/isaac-sim/IsaacLab.git
else
    echo "      Repositorio IsaacLab encontrado em $HOME/IsaacLab."
fi

# 4. Configura o ambiente virtual e instala o IsaacLab com suporte a Isaac Sim
echo "[3/5] Instalando dependencias e extensoes do Isaac Lab..."
cd "$HOME/IsaacLab"
./isaaclab.sh --install

# 5. Sincroniza o projeto rl_nav
echo "[4/5] Configurando ambiente do pacote rl_nav..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/rl_nav"
uv sync

# 6. Ativa os hooks de validacao de commit
cd "$SCRIPT_DIR"
git config core.hooksPath .githooks
echo "      Git hooks ativados (.githooks)."

echo "=============================================================================="
echo "[5/5] Instalacao concluida com sucesso."
echo "=============================================================================="
echo "Execucao:"
echo "   cd $SCRIPT_DIR/rl_nav"
echo "   uv run isaaclab play --task RLNav-Husky-v0 --num_envs 2 --experiment_name husky_nav --viz kit"
echo "=============================================================================="
