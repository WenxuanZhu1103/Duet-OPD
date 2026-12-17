set -euo pipefail

MODEL=${MODEL:-qwen3}

exec "${TRAIN_PYTHON:-.venv-train/bin/python}" -m duet.train \
    --setting single --family "$MODEL" \
    --data "${DATA:-data/mmfr_train}" \
    --out "${OUT:-runs/$MODEL-single}" \
    --vllm-python "${VLLM_PYTHON-.venv-eval/bin/python}" \
    "$@"
