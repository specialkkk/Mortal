#!/usr/bin/env bash
# One-shot setup on a rented Linux GPU box (e.g. RTX 5090 / 4090 / A100 / H100).
#   bash setup.sh [workdir]
# Installs Rust + a CUDA build of PyTorch, clones this branch, builds libriichi
# and runs the test suite. RTX 50-series (Blackwell) needs CUDA >= 12.8 wheels.
set -euo pipefail
WORK=${1:-$HOME/hikari}
BRANCH=${HIKARI_BRANCH:-claude/project-thread-f0owjx}
CUDA_WHL=${CUDA_WHL:-cu128}
mkdir -p "$WORK" && cd "$WORK"

if ! command -v cargo >/dev/null; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  source "$HOME/.cargo/env"
fi
python3 -m venv venv && source venv/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url "https://download.pytorch.org/whl/${CUDA_WHL}"
pip install -q numpy toml tqdm tensorboard pytest

[ -d Mortal ] || git clone -b "$BRANCH" https://github.com/specialkkk/Mortal
cd Mortal && git pull -q
cargo build -p libriichi --lib --release
cp target/release/libriichi.so mortal/libriichi.so
cd mortal
python - <<'PY'
import torch, os
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'cpus', os.cpu_count())
PY
python -m pytest hikari/test_hikari.py -q -k "not end_to_end"
echo "ready: cd $WORK/Mortal/mortal && source $WORK/venv/bin/activate"
echo "put checkpoints in $WORK/models and run e.g.:"
echo "  python -m hikari.train -c hikari/cloud/config.cloud.toml selfplay"
