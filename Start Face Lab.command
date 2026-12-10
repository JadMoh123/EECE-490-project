#!/bin/zsh
cd -- "${0:A:h}" || exit 1
export TORCH_HOME="$PWD/.runtime/torch"
export MPLCONFIGDIR="$PWD/.runtime/matplotlib"
export PYTHONUNBUFFERED=1
set -o pipefail
.venv/bin/python "start here.py" 2>&1 | tee .runtime/app.log
