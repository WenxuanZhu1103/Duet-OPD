set -euo pipefail

python=${VLLM_PYTHON:-.venv-eval/bin/python}
model=${MODEL:?}
ckpt=${CKPT:?}
bench=${BENCH:?}
config=${CONFIG:-evaluation/config.json}
data=${DATA:-data/$bench}
run=$(basename "$(dirname "$ckpt")")
out=${OUT:-results/$run/$(basename "$ckpt")/$(basename "$config" .json)}

if [[ $bench == cap_chairf ]]; then
    set -- --synonyms "${SYNONYMS:?}" "$@"
fi

"$python" -m evaluation.generate \
    --family "$model" --model "$ckpt" \
    --data "$data" --config "$config" \
    --out "$out/$bench.jsonl"

"$python" -m evaluation.score \
    --data "$data" --predictions "$out/$bench.jsonl" \
    "$@" | tee "$out/$bench.metrics.json"
