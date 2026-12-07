#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if [[ ! -f models/sentiment.joblib ]]; then
    .venv/bin/python train_model.py
fi
exec .venv/bin/python -m streamlit run app.py "$@"
