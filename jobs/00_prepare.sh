set -euo pipefail

exec "${TRAIN_PYTHON:-.venv-train/bin/python}" -m duet.prepare \
    --parquet "${PARQUET:-data/raw/mmfine_reason_sampled_55k_text_prompt.parquet}" \
    --out "${DATA:-data/mmfr_train}" \
    "$@"
