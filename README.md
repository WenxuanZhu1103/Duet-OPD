# 🎶 Duet-OPD: Seeing with VLM, Reasoning with LLM

[Method](#method) · [Training](#training) · [Evaluation](#evaluation) · [Benchmarks](#benchmarks)

This repository contains the training and evaluation code for **Duet-OPD**. We train a vision-language model on its own responses. A text-only LLM teaches the reasoning steps. For tokens that depend on the image, we use a VLM teacher or a frozen copy of the initial student.

## Method

Given the same question and response prefix, how much does removing the image change the next-token distribution? We measure this change with Jensen–Shannon divergence (JSD). Within each response, the top 20% of positions form the visual group. The remaining positions form the reasoning group.

| Experiment | Computes JSD | Visual tokens | Reasoning tokens |
| --- | --- | --- | --- |
| [Dual teacher](jobs/01_dual.sh) · Table 2 | Current student | Frozen VLM teacher | Frozen LLM teacher |
| [Single teacher](jobs/02_single.sh) · Table 3 | Frozen initial student | Frozen initial student | Frozen LLM teacher |

[Algorithm 1](duet/distill.py) scores the same sampled tokens under each teacher. The [loss](duet/loss.py) averages reverse KL separately over both groups, then weights the group means equally. The [input construction](duet/data.py) removes the image and its placeholder for the text-only scoring pass.

## Training

Run the commands from the repository root on Linux with a CUDA GPU that supports bfloat16. The trainer and vLLM use separate Python environments on the same GPU.

```bash
python3.11 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements.txt
python3.12 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r evaluation/requirements.txt
```

Download `mmfine_reason_sampled_55k_text_prompt.parquet` from [MMFineReason](https://huggingface.co/datasets/qixiangbupt/H-OPD-data) into `data/raw/`. The preparation script selects 8,000 questions with seed 0. Choose either training command below.

```bash
bash jobs/00_prepare.sh

MODEL=qwen3 bash jobs/01_dual.sh
MODEL=qwen3 bash jobs/02_single.sh
```

| `MODEL` | Student | VLM teacher for Table 2 |
| --- | --- | --- |
| `qwen25` | [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| `qwen3` | [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| `internvl` | [InternVL3.5-2B](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF) | [InternVL3.5-4B](https://huggingface.co/OpenGVLab/InternVL3_5-4B-HF) |

Both settings use [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) as the LLM teacher. The single-teacher run initializes its visual anchor from the student checkpoint.

### Training settings

[Training hyperparameters](configs/train.json) follow Table 2 of the supplementary material. We run 300 AdamW steps with 16 questions per step, 4 responses per question and a maximum response length of 4,096 tokens. The learning rate warms up to `3e-6` over 10 steps and then follows a cosine schedule.

Each run writes its effective arguments, training log, optimizer state and final Hugging Face checkpoint to `runs/<model>-<setting>/`. For example, the first training command produces `runs/qwen3-dual/ckpt_300`. Append `--resume` to continue from `last.pt`.

<details>
<summary>Custom data, checkpoints and memory settings</summary>

- Set `PARQUET` for the raw file, `DATA` for the prepared dataset and `OUT` for a fresh run directory. For custom data, supply `items.jsonl` under `DATA` with relative image paths, one record per line.
- Pass `--student`, `--text-teacher` and, for dual runs, `--image-teacher` to use local checkpoints. The teachers must share token IDs with the student. The VLM teacher must also accept the student's visual inputs.
- Use `--config path/to/train.json` to override individual training settings. Command-line flags take precedence. For example, `OUT=runs/rho10 bash jobs/01_dual.sh --rho 0.1` changes the visual fraction.
- Reduce `--micro-batch` and `--chunk-size` or enable `--offload-optimizer` to save GPU memory. The default for Qwen2.5-VL includes optimizer offloading.
- Use `TRAIN_PYTHON` and `VLLM_PYTHON` to point to existing environments. For Transformers rollouts, set `VLLM_PYTHON=""` on the training command. For vLLM, set `TMPDIR` to a directory large enough for a bfloat16 copy of the student. The [rollout worker](duet/rollout.py) uses an internal weight-loading interface. Our runs used `0.16.1rc1.dev212+g16d2ad1d3`. The evaluation environment pins the public release `0.16.0`.

```json
{"id": "example", "images": ["images/example.jpg"], "prompt": "Find the length of the marked side."}
```

</details>

## Evaluation

Prepare one benchmark and copy the [empty decoding configuration](evaluation/config.example.json). The example below uses MathVision.

```bash
.venv-eval/bin/python -m evaluation.prepare \
    --bench mathvision --source data/raw/mathvision/testmini.parquet
cp evaluation/config.example.json evaluation/config.json
```

Fill in `batch_size`, `engine`, `sampling` and `answer_forcing.enabled` before running generation. Leave `system_prompt` null to use the chat template without an extra system message. If answer forcing is enabled, set its temperature and token budget. Only responses without an extractable answer receive a continuation. CHAIR scores the full caption.

```bash
MODEL=qwen3 CKPT=runs/qwen3-dual/ckpt_300 BENCH=mathvision \
    bash jobs/03_eval.sh
```

The job saves predictions and metrics under `results/qwen3-dual/ckpt_300/config/`. Use `CONFIG` and `OUT` to select another decoding configuration and output directory. To score existing responses without loading a model, run

```bash
.venv-eval/bin/python -m evaluation.score \
    --data data/mathvision \
    --predictions results/qwen3-dual/ckpt_300/config/mathvision.jsonl
```

The scorer averages correctness over samples for each question, then reports accuracy and standard error across questions. Keep the original row order because some benchmarks repeat IDs.

### Benchmarks

Use the same benchmark name for `--bench` during preparation and `BENCH` during evaluation.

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

For CHAIR, set `SYNONYMS` to the [CHAIR synonym list](https://github.com/LisaAnne/Hallucination) when running the evaluation job. The scorer reports CHAIR-i, CHAIR-s and object recall across runs.

<details>
<summary>CPU tests</summary>

```bash
.venv-train/bin/python -m unittest discover -s tests -v
```

</details>
