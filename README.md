# Duet-OPD: Seeing with VLM, Reasoning with LLM

Duet-OPD trains a vision-language student on its own responses. A language teacher supervises the reasoning steps. A model that sees the image supervises the positions where the next-token distribution depends most on the image.

## Method

The student samples a response to an image and a question. At each position, the scoring model reads the same response prefix twice, once with the image and once with the image removed. The second pass also removes the image placeholder. This applies to every model family.

Within each response, the top fraction $\rho$ of positions by Jensen–Shannon divergence form the visual group $V$. The other positions form the reasoning group $R$.

| Setting | Scoring model | Target on $V$ | Target on $R$ |
| --- | --- | --- | --- |
| `dual` | Current student | Frozen VLM teacher | Frozen text teacher |
| `single` | Frozen initial student | Frozen initial student | Frozen text teacher |

Both targets score the student's own prefix. The text teacher receives only the question and the prefix. Each group contributes the mean full-vocabulary reverse KL over its positions.

$$
\mathcal L(y) =
\frac{\lambda}{|V|}\sum_{t\in V} D_{\mathrm{KL}}(p_{\theta,t}\Vert p_{\mathrm{image},t})
+ \frac{1-\lambda}{|R|}\sum_{t\in R} D_{\mathrm{KL}}(p_{\theta,t}\Vert p_{\mathrm{text},t}).
$$

The trainer averages over responses and updates only the student. [duet/loss.py](duet/loss.py) implements the split and the memory-bounded backward pass.

## Installation

Run commands from the repository root on Linux with a CUDA GPU that supports bfloat16. Use separate Python environments for the trainer and vLLM.

```bash
python3.11 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements.txt

python3.12 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r evaluation/requirements.txt
```

The vLLM worker loads fresh student weights at each step and sleeps during optimization. It uses the same GPU as the trainer. Set `TMPDIR` to a local directory with room for a bfloat16 copy of the student. The worker uses vLLM's internal weight-loading interface. The original runs used development build `0.16.1rc1.dev212+g16d2ad1d3`. The evaluation requirements use the public `0.16.0` release. Omit `--vllm-python` to sample with Transformers in the training environment.

## Training data

Download `mmfine_reason_sampled_55k_text_prompt.parquet` from the [MMFineReason training split](https://huggingface.co/datasets/qixiangbupt/H-OPD-data). The converter reads only the ID, question and image. It selects 8,000 examples with seed 0 and preserves their order in the source file.

```bash
.venv-train/bin/python -m duet.prepare \
  --parquet data/raw/mmfine_reason_sampled_55k_text_prompt.parquet \
  --out data/mmfr_train
```

For a custom dataset, point `--data` at a directory containing `items.jsonl`. Each line holds one item. Image paths are relative to that directory. Include any desired answer-format instruction in the prompt.

```json
{"id": "example", "images": ["images/example.jpg"], "prompt": "Find the length of the marked side."}
```

## Training

| `--family` | Student | VLM teacher in dual mode |
| --- | --- | --- |
| `qwen25` | Qwen2.5-VL-3B-Instruct | Qwen2.5-VL-7B-Instruct |
| `qwen3` | Qwen3-VL-2B-Instruct | Qwen3-VL-4B-Instruct |
| `internvl` | InternVL3_5-2B-HF | InternVL3_5-4B-HF |

The shared text teacher is `Qwen/Qwen3-4B-Instruct-2507`. Use `--student`, `--text-teacher` and, in dual mode, `--image-teacher` for local checkpoints or compatible models. Models must share token IDs, and the VLM teacher must accept the student's visual inputs.

**Dual teacher**

```bash
.venv-train/bin/python -m duet.train \
  --family qwen3 --setting dual --data data/mmfr_train \
  --vllm-python .venv-eval/bin/python --out runs/qwen3-dual
```

**Single teacher**

```bash
.venv-train/bin/python -m duet.train \
  --family qwen3 --setting single --data data/mmfr_train \
  --vllm-python .venv-eval/bin/python --out runs/qwen3-single
```

| Training controls | Defaults |
| --- | --- |
| `--rho`, `--visual-weight` | 0.2, 0.5 |
| `--steps`, `--batch-size`, `--responses` | 300 steps, 16 questions per step, 4 responses per question |
| `--max-tokens`, `--temperature` | 4,096 new tokens, 1.0 |
| `--lr`, `--warmup`, `--weight-decay`, `--grad-clip` | AdamW, 3e-6, 10 warm-up steps, cosine decay to 10% of peak, zero weight decay, gradient norm cap 1.0 |
| `--micro-batch`, `--chunk-size` | 2 questions per micro-batch, 768 response positions per logits chunk |
| `--seed`, `--save-every`, `--vllm-memory` | 0, every 10 steps, 0.35 |

The default schedule uses 4,800 distinct questions. For lower peak GPU memory, reduce `--micro-batch` and `--chunk-size` or use `--offload-optimizer` (enabled by default for `qwen25`). The trainer moves frozen teachers to the GPU one at a time.

Use a fresh output directory for each run. It contains `args.json`, `log.jsonl`, a resumable `last.pt` and the final Hugging Face checkpoint `ckpt_<step>/`. To continue an interrupted run, repeat its command with `--resume`. Use `--save-every 0` to disable periodic state saves.

## Evaluation

### Prepare a benchmark

Use a local Parquet file or a directory containing only the intended split. The converters accept the following sources. You can also use an existing normalized dataset. Both paths exclude the 3D depth and distance tasks from CV-Bench.

| `--bench` | Source and split |
| --- | --- |
| `visualpuzzles` | [VisualPuzzles](https://huggingface.co/datasets/neulab/VisualPuzzles), the published train Parquet |
| `wemath` | [We-Math](https://huggingface.co/datasets/We-Math/We-Math), testmini |
| `mathvision` | [MathVision](https://huggingface.co/datasets/MathLLMs/MathVision), testmini |
| `rbench_mq` | [R-Bench](https://huggingface.co/datasets/R-Bench/R-Bench), `rbench-m_en` |
| `logicvista` | [LogicVista](https://huggingface.co/datasets/lscpku/LogicVista), test |
| `visulogic` | [VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic), directory with `data.jsonl` and `images.zip` |
| `mmstar`, `mmstar_r` | [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar), direct answer or step-by-step prompt |
| `cvbench` | [CV-Bench](https://huggingface.co/datasets/nyu-visionx/CV-Bench), `test_2d.parquet` |
| `blink` | [BLINK](https://huggingface.co/datasets/BLINK-Benchmark/BLINK), directory of validation shards |
| `cap_chairf` | [COCO Caption 2017](https://huggingface.co/datasets/lmms-lab/COCO-Caption2017), validation, with `--instances` pointing to COCO's `instances_val2017.json` |

```bash
.venv-eval/bin/python -m evaluation.prepare \
  --bench mathvision --source data/raw/mathvision/testmini.parquet
```

### Generate predictions

Copy the [blank configuration](evaluation/config.example.json) and fill in your own settings. Use a separate configuration and output path for each decoding protocol.

```bash
cp evaluation/config.example.json evaluation/config.json
```

- Set `batch_size` to the number of items per generation call. Leave `system_prompt` null to use the model's chat template without an additional system message.
- Fill in `engine` for vLLM and `sampling` for its `SamplingParams`. Set `n` to the number of responses per item. Allow enough context for the image, prompt, generated tokens and any continuation.
- Set `answer_forcing.enabled` to a boolean. When enabled, supply its `temperature` and `max_tokens`. Only responses without an extractable answer receive a final-answer cue and a continuation. Captioning skips this step.

```bash
.venv-eval/bin/python -m evaluation.generate \
  --family qwen3 --model runs/qwen3-dual/ckpt_300 \
  --data data/mathvision --config evaluation/config.json \
  --out results/mathvision.jsonl
```

### Score saved responses

```bash
.venv-eval/bin/python -m evaluation.score \
  --data data/mathvision --predictions results/mathvision.jsonl
```

Each prediction row contains `index`, `id` and a list of `texts`. Keep rows in dataset order because some benchmarks repeat IDs. The scorer reports mean accuracy across items, its standard error and the answer extraction rate. Each item contributes its fraction of correct samples.

For CHAIR, pass `--synonyms path/to/synonyms.txt` to the scorer using the [CHAIR synonym list](https://github.com/LisaAnne/Hallucination). The scorer combines COCO instance labels with objects named in reference captions. It reports CHAIR-i, CHAIR-s and object recall per run, along with their means and sample standard deviations.

## Tests

```bash
.venv-train/bin/python -m unittest discover -s tests -v
```

The CPU tests cover per-response routing, gradient agreement with the dense objective, image removal, teacher forcing, answer extraction and caption scoring.
