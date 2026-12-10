#!/usr/bin/env bash
# One-shot setup on a rented Linux GPU box (e.g. RTX 5090 / 4090 / A100 / H100).
#   bash setup.sh [workdir]            (default /root/data/hikari)
#   HIKARI_CN=1 bash setup.sh          use mainland China mirrors (rustup, pip, PyTorch wheels)
# Installs Rust + a CUDA build of PyTorch, clones this branch, builds libriichi
# and runs the test suite. RTX 50-series (Blackwell) needs CUDA >= 12.8 wheels.
set -euo pipefail
WORK=${1:-/root/data/hikari}
BRANCH=${HIKARI_BRANCH:-claude/project-thread-7t4b3j}   # integrated branch (PR #1-#4)
CUDA_WHL=${CUDA_WHL:-cu128}
mkdir -p "$WORK" && cd "$WORK"

PIP_EXTRA=()
TORCH_SRC=(--index-url "https://download.pytorch.org/whl/${CUDA_WHL}")
if [ "${HIKARI_CN:-0}" = "1" ]; then
  export RUSTUP_DIST_SERVER=https://mirrors.tuna.tsinghua.edu.cn/rustup
  export RUSTUP_UPDATE_ROOT=https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup
  mkdir -p "$HOME/.cargo"
  cat > "$HOME/.cargo/config.toml" <<'CFG'
[source.crates-io]
replace-with = "tuna"
[source.tuna]
registry = "sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/"
CFG
  PIP_EXTRA=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
  TORCH_SRC=(-f "https://mirrors.aliyun.com/pytorch-wheels/${CUDA_WHL}/" -i https://pypi.tuna.tsinghua.edu.cn/simple)
fi

if ! command -v cargo >/dev/null; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  source "$HOME/.cargo/env"
fi
python3 -m venv --system-site-packages venv && source venv/bin/activate
pip install -q --upgrade pip "${PIP_EXTRA[@]}"
# keep a preinstalled CUDA torch (common on cloud images) if it already works
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  pip install -q torch "${TORCH_SRC[@]}"
fi
pip install -q numpy toml tqdm tensorboard pytest "${PIP_EXTRA[@]}"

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
python -m pytest hikari/test_hikari.py hikari/test_duplicate.py hikari/test_integration.py -q -k "not end_to_end"
echo "ready: cd $WORK/Mortal/mortal && source $WORK/venv/bin/activate"
echo "put checkpoints in $WORK/models (paths in hikari/cloud/config.cloud.toml assume /root/data/hikari) and run e.g.:"
echo "  python -m hikari -c hikari/cloud/config.cloud.toml selfplay      (full runbook: hikari/README.md section 0)"
