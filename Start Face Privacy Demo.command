#!/bin/zsh
cd -- "${0:A:h}" || exit 1
set -o pipefail
.venv/bin/python -u train_face_privacy.py live "$@" 2>&1 | tee .runtime/face_privacy_live.log
