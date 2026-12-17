set -euo pipefail

MODEL=${MODEL:-qwen3}

exec "${TRAIN_PYTHON:-.venv-train/bin/python}" -m duet.train \
    --setting dual --family "$MODEL" \
    --data "${DATA:-data/mmfr_train}" \
    --out "${OUT:-runs/$MODEL-dual}" \
    --vllm-python "${VLLM_PYTHON-.venv-eval/bin/python}" \
    "$@"
